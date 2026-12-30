/*
 * a7r4_sd_loader.c — Freestanding SD-card Stage-1.5 loader for Sony ILCE-7RM4 (FW 1.20)
 *
 * Loaded inside im.elf (either via USB Service Mode for RAM testing, or via
 * /tmp/a7r4_inj in Step 2 auto-boot).
 *
 * SAFETY DESIGN:
 *   - Constructor verifies /proc/self/comm == "im.elf", starts a single worker
 *     pthread via pthread_create, and returns immediately (<10 ms) so ptrace
 *     dlopen never stalls im.elf.
 *   - Worker supports BOTH FAT32 (PrFILE2) and exFAT (TNTFS) across ALL mounted
 *     SD card slots (/dev/mmc*), ignoring internal /dev/nflash* partitions.
 *   - Hard/soft kill switches:
 *       * /tmp_bt/addon_off            -> abort cleanly
 *       * No SD card / no A7R4_SD/     -> abort cleanly (100% stock camera)
 *       * A7R4_SD/OFF on ANY SD slot   -> abort cleanly (100% stock camera)
 *   - Strictly verifies A7R4_SD/manifest.txt + A7R4_SD/addon.so:
 *       * Exact byte size match (1024 .. 2 MiB)
 *       * ELF32 little-endian ARM ET_DYN header check
 *       * Exact FNV-1a-32 digest match
 *   - Copies verified payload to /tmp_bt/a7r4_addon_sd.so, releases temporary
 *     mmap buffer, and calls libdl dlopen(path, RTLD_NOW).
 *   - Zero libc/stdio calls (raw ARM EABI Linux syscalls + verified firmware
 *     offsets only; single external symbol: pthread_create).
 */
#include <stddef.h>
#include <stdint.h>

/* ARM Linux EABI syscall numbers */
#define SYS_read          3
#define SYS_write         4
#define SYS_open          5
#define SYS_close         6
#define SYS_unlink        10
#define SYS_munmap        91
#define SYS_nanosleep     162
#define SYS_mmap2         192
#define SYS_clock_gettime 263

#define O_RDONLY          0
#define O_WRONLY          1
#define O_CREAT           0100
#define O_TRUNC           01000
#define O_APPEND          02000

#define PROT_READ         1
#define PROT_WRITE        2
#define MAP_PRIVATE       0x02
#define MAP_ANONYMOUS     0x20
#define CLOCK_MONOTONIC   1
#define RTLD_NOW          2

/* Verified ILCE-7RM4 FW 1.20 offsets (profiles/a7r4_v120.json + tiny_ai/shutter_sfx) */
#define LIBDL_DLOPEN_OFF       0x00000BC9UL /* Thumb */
#define LIBDL_DLERROR_OFF      0x00000E05UL /* Thumb */

#define FSYS_GET_DRV_FROM_PATH 0x0001712DUL
#define FSYS_GET_DEV_MUTEX_ID  0x0001704DUL
#define FSYS_UNLOCK_DEVICE     0x000268C9UL
#define FSYS_SET_CONTEXT       0x00026A15UL
#define FSYS_GET_MOUNT_DRIVES  0x00018771UL
#define FSYS_PRFILE_FSFIRST    0x00021949UL
#define FSYS_PRFILE_FSNEXT     0x00021B3DUL
#define FSYS_PF2_FOPEN         0x0002EA95UL
#define FSYS_PF2_FREAD         0x0002EB41UL
#define FSYS_PF2_FCLOSE        0x0002E909UL
#define FSYS_TNTFS_FOPEN_GOT   0x0006DF58UL
#define FSYS_TNTFS_FREAD_GOT   0x0006E184UL
#define FSYS_TNTFS_FCLOSE_GOT  0x0006E0A8UL

#define MC_TNTFS_OPENDIR       0x0001A2C1UL
#define MC_TNTFS_CLOSEDIR      0x0001A3C5UL
#define MC_TNTFS_READDIR       0x0001A481UL
#define MC_TNTFS_FOPEN         0x0001AA99UL
#define MC_TNTFS_FCLOSE        0x0001ABC1UL
#define MC_TNTFS_FREAD         0x0001AC7DUL

#define SD_LOG_PATH            "/tmp_bt/sd_loader.log"
#define SD_GATE_OFF            "/tmp_bt/addon_off"
#define SD_OPTS_DST            "/tmp_bt/a7r4_opts"
#define SD_PAYLOAD_DST         "/tmp_bt/a7r4_addon_sd.so"
#define SD_MIN_PAYLOAD         1024u
#define SD_MAX_PAYLOAD         (2u * 1024u * 1024u)

extern int pthread_create(unsigned long *tid, const void *attr,
                          void *(*fn)(void *), void *arg)
    __attribute__((weak));

struct sd_timespec32 {
    long tv_sec;
    long tv_nsec;
};

typedef int      (*fsys_get_drv_fn)(const char *path, void **out_drv);
typedef int      (*fsys_get_mutex_fn)(void *dev_name);
typedef void     (*fsys_unlock_dev_fn)(int mutex_id);
typedef void     (*fsys_set_ctx_fn)(void *ctx);
typedef unsigned (*fsys_mount_drives_fn)(void);
typedef int      (*prfile_fsfirst_fn)(void *drv, const char *pat, uint8_t attr, void *info);
typedef int      (*prfile_fsnext_fn)(void *drv, void *info);
typedef void    *(*pf2_fopen_fn)(const char *path, const char *mode);
typedef uint32_t (*pf2_fread_fn)(void *buf, uint32_t sz, uint32_t cnt, void *fp);
typedef int      (*pf2_fclose_fn)(void *fp);
typedef void    *(*tntfs_opendir_fn)(const char *path);
typedef void    *(*tntfs_readdir_fn)(void *dir);
typedef int      (*tntfs_closedir_fn)(void *dir);
typedef void    *(*tntfs_fopen_fn)(const char *path, const char *mode);
typedef int      (*tntfs_fread_fn)(void *fp, void *buf, int len);
typedef int      (*tntfs_fclose_fn)(void *fp);
typedef void    *(*dlopen_fn)(const char *path, int flags);
typedef const char *(*dlerror_fn)(void);

/* ---------- Raw ARM EABI Linux syscalls ---------- */

static inline long sys1(long nr, long a0)
{
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r7) : "memory");
    return r0;
}

static inline long sys2(long nr, long a0, long a1)
{
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r7), "r"(r1) : "memory");
    return r0;
}

static inline long sys3(long nr, long a0, long a1, long a2)
{
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r7), "r"(r1), "r"(r2) : "memory");
    return r0;
}

static inline long sys6(long nr, long a0, long a1, long a2, long a3, long a4, long a5)
{
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    register long r4 __asm__("r4") = a4;
    register long r5 __asm__("r5") = a5;
    __asm__ volatile("svc #0"
                     : "+r"(r0)
                     : "r"(r7), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5)
                     : "memory");
    return r0;
}

static int s_open(const char *p, int flags, int mode)
{
    return (int)sys3(SYS_open, (long)p, flags, mode);
}

static void s_close(int fd)
{
    if (fd >= 0)
        (void)sys1(SYS_close, fd);
}

static long s_read(int fd, void *buf, size_t n)
{
    return sys3(SYS_read, fd, (long)buf, (long)n);
}

static long s_write(int fd, const void *buf, size_t n)
{
    return sys3(SYS_write, fd, (long)buf, (long)n);
}

static int s_file_exists(const char *p)
{
    int fd = s_open(p, O_RDONLY, 0);
    if (fd < 0)
        return 0;
    s_close(fd);
    return 1;
}

static void s_sleep_ms(unsigned ms)
{
    struct sd_timespec32 ts;
    unsigned sec = 0u;
    while (ms >= 1000u) {
        ms -= 1000u;
        sec++;
    }
    ts.tv_sec = (long)sec;
    ts.tv_nsec = (long)(ms * 1000000u);
    (void)sys2(SYS_nanosleep, (long)&ts, 0);
}

static void *s_mmap_anon(size_t len)
{
    long m = sys6(SYS_mmap2, 0, (long)len, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m < 0 && m > -4096)
        return NULL;
    return (void *)(uintptr_t)m;
}

static void s_munmap(void *p, size_t len)
{
    if (p)
        (void)sys2(SYS_munmap, (long)(uintptr_t)p, (long)len);
}

/* ---------- String / memory / logging helpers (zero libc) ---------- */

static void mem_zero(void *dst, size_t n)
{
    volatile uint8_t *p = (volatile uint8_t *)dst;
    size_t i;
    for (i = 0; i < n; i++)
        p[i] = 0u;
}

static size_t s_strlen(const char *s)
{
    size_t n = 0;
    while (s && s[n])
        n++;
    return n;
}

static void s_strcpy_cap(char *dst, const char *src, size_t cap)
{
    size_t i = 0;
    if (!cap)
        return;
    while (src && src[i] && i + 1u < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

static char to_lower(char c)
{
    return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}

static int streq_ci(const char *a, const char *b)
{
    while (*a && *b) {
        if (to_lower(*a) != to_lower(*b))
            return 0;
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

static int bytes_eq(const char *a, const char *b, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        if (a[i] != b[i])
            return 0;
    }
    return 1;
}

static int str_ends_with(const char *s, size_t slen, const char *suf)
{
    size_t n = s_strlen(suf);
    if (slen < n)
        return 0;
    return bytes_eq(s + slen - n, suf, n);
}

static int str_contains(const char *s, size_t slen, const char *needle)
{
    size_t n = s_strlen(needle);
    size_t i;
    if (n == 0 || slen < n)
        return 0;
    for (i = 0; i + n <= slen; i++) {
        if (bytes_eq(s + i, needle, n))
            return 1;
    }
    return 0;
}

static void log_init(void)
{
    int fd = s_open(SD_LOG_PATH, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    s_close(fd);
}

static void log_str(const char *s)
{
    int fd = s_open(SD_LOG_PATH, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        (void)s_write(fd, s, s_strlen(s));
        s_close(fd);
    }
}

static void log_hex(const char *prefix, uint32_t v)
{
    static const char hx[] = "0123456789abcdef";
    char buf[96];
    int p = 0, i;
    while (prefix && *prefix && p < 76)
        buf[p++] = *prefix++;
    buf[p++] = '0';
    buf[p++] = 'x';
    for (i = 28; i >= 0; i -= 4)
        buf[p++] = hx[(v >> (unsigned)i) & 0xfu];
    buf[p++] = '\n';
    buf[p] = '\0';
    log_str(buf);
}

static void log_kv(const char *k, const char *v)
{
    char buf[160];
    int p = 0;
    while (k && *k && p < 60)
        buf[p++] = *k++;
    while (v && *v && p < 156)
        buf[p++] = *v++;
    buf[p++] = '\n';
    buf[p] = '\0';
    log_str(buf);
}

/* ---------- Streaming /proc/self/maps reader & pointer safety ---------- */

#define PM_MAX_RANGES 2048

struct pm_range {
    uint32_t lo;
    uint32_t hi;
    uint8_t  writable;
};

static struct pm_range g_pm_rng[PM_MAX_RANGES];
static int g_pm_cnt;

static uint32_t parse_hex_u32(const char **pp)
{
    uint32_t v = 0u;
    const char *p = *pp;
    while (*p) {
        char c = *p;
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
        else break;
        v = (v << 4) | d;
        p++;
    }
    *pp = p;
    return v;
}

typedef void (*maps_line_cb)(const char *line, size_t len, void *ctx);

static char g_maps_io[4096];
static char g_maps_line[384];

static void scan_self_maps(maps_line_cb cb, void *ctx)
{
    size_t lpos = 0;
    int fd = s_open("/proc/self/maps", O_RDONLY, 0);
    if (fd < 0)
        return;
    for (;;) {
        long r = s_read(fd, g_maps_io, sizeof(g_maps_io));
        long i;
        if (r <= 0)
            break;
        for (i = 0; i < r; i++) {
            char c = g_maps_io[i];
            if (c == '\n') {
                g_maps_line[lpos] = '\0';
                cb(g_maps_line, lpos, ctx);
                lpos = 0;
            } else if (lpos + 1u < sizeof(g_maps_line)) {
                g_maps_line[lpos++] = c;
            }
        }
    }
    if (lpos > 0) {
        g_maps_line[lpos] = '\0';
        cb(g_maps_line, lpos, ctx);
    }
    s_close(fd);
}

static void pm_collect_cb(const char *line, size_t len, void *ctx)
{
    const char *p = line;
    uint32_t lo, hi;
    (void)ctx;
    if (g_pm_cnt >= PM_MAX_RANGES)
        return;
    lo = parse_hex_u32(&p);
    if ((size_t)(p - line) >= len || *p != '-')
        return;
    p++;
    hi = parse_hex_u32(&p);
    if ((size_t)(p - line) + 3u >= len || p[0] != ' ' || p[1] != 'r' || hi <= lo)
        return;
    g_pm_rng[g_pm_cnt].lo = lo;
    g_pm_rng[g_pm_cnt].hi = hi;
    g_pm_rng[g_pm_cnt].writable = (uint8_t)(p[2] == 'w' ? 1 : 0);
    g_pm_cnt++;
}

static void pm_reload(void)
{
    g_pm_cnt = 0;
    scan_self_maps(pm_collect_cb, NULL);
}

static int pm_check(const void *ptr, uint32_t len, int need_write)
{
    uint32_t a = (uint32_t)(uintptr_t)ptr;
    uint32_t b = a + len;
    int i;
    if (len == 0u || a < 0x8000u || b <= a)
        return 0;
    for (i = 0; i < g_pm_cnt; i++) {
        if ((!need_write || g_pm_rng[i].writable) && a >= g_pm_rng[i].lo && b <= g_pm_rng[i].hi)
            return 1;
    }
    return 0;
}

struct mod_find_ctx {
    const char *suffix;
    int         rx_only;
    uint32_t    base;
};

static void mod_find_cb(const char *line, size_t len, void *arg)
{
    struct mod_find_ctx *c = (struct mod_find_ctx *)arg;
    const char *p = line;
    uint32_t lo, hi;
    if (c->base != 0u)
        return;
    lo = parse_hex_u32(&p);
    if ((size_t)(p - line) >= len || *p != '-')
        return;
    p++;
    hi = parse_hex_u32(&p);
    (void)hi;
    if ((size_t)(p - line) + 5u >= len || p[0] != ' ')
        return;
    if (c->rx_only && !(p[1] == 'r' && p[2] == '-' && p[3] == 'x'))
        return;
    if (str_ends_with(line, len, c->suffix))
        c->base = lo;
}

static uint32_t find_mod_base(const char *suffix, int rx_only)
{
    struct mod_find_ctx c;
    c.suffix = suffix;
    c.rx_only = rx_only;
    c.base = 0u;
    scan_self_maps(mod_find_cb, &c);
    return c.base;
}

struct maps_has_ctx {
    const char *needle;
    int         found;
};

static void maps_has_cb(const char *line, size_t len, void *arg)
{
    struct maps_has_ctx *c = (struct maps_has_ctx *)arg;
    if (!c->found && str_contains(line, len, c->needle))
        c->found = 1;
}

static int maps_contains(const char *needle)
{
    struct maps_has_ctx c;
    c.needle = needle;
    c.found = 0;
    scan_self_maps(maps_has_cb, &c);
    return c.found;
}

/* ---------- FSYS (PrFILE2 FAT32 + TNTFS exFAT) ---------- */

static fsys_get_drv_fn      g_fsys_get_drv;
static fsys_get_mutex_fn    g_fsys_get_mutex;
static fsys_unlock_dev_fn   g_fsys_unlock_dev;
static fsys_set_ctx_fn      g_fsys_set_ctx;
static fsys_mount_drives_fn g_fsys_mount_drives;
static prfile_fsfirst_fn    g_prfile_fsfirst;
static prfile_fsnext_fn     g_prfile_fsnext;
static pf2_fopen_fn         g_pf2_fopen;
static pf2_fread_fn         g_pf2_fread;
static pf2_fclose_fn        g_pf2_fclose;
static tntfs_opendir_fn     g_tntfs_opendir;
static tntfs_readdir_fn     g_tntfs_readdir;
static tntfs_closedir_fn    g_tntfs_closedir;
static tntfs_fopen_fn       g_tntfs_fopen;
static tntfs_fread_fn       g_tntfs_fread;
static tntfs_fclose_fn      g_tntfs_fclose;

static uint8_t g_find_info[2112] __attribute__((aligned(16)));

static int init_fsys(uint32_t fsys, uint32_t mc)
{
    if (!fsys)
        return -1;
    g_fsys_get_drv      = (fsys_get_drv_fn)(uintptr_t)(fsys + FSYS_GET_DRV_FROM_PATH);
    g_fsys_get_mutex    = (fsys_get_mutex_fn)(uintptr_t)(fsys + FSYS_GET_DEV_MUTEX_ID);
    g_fsys_unlock_dev   = (fsys_unlock_dev_fn)(uintptr_t)(fsys + FSYS_UNLOCK_DEVICE);
    g_fsys_set_ctx      = (fsys_set_ctx_fn)(uintptr_t)(fsys + FSYS_SET_CONTEXT);
    g_fsys_mount_drives = (fsys_mount_drives_fn)(uintptr_t)(fsys + FSYS_GET_MOUNT_DRIVES);
    g_prfile_fsfirst    = (prfile_fsfirst_fn)(uintptr_t)(fsys + FSYS_PRFILE_FSFIRST);
    g_prfile_fsnext     = (prfile_fsnext_fn)(uintptr_t)(fsys + FSYS_PRFILE_FSNEXT);
    g_pf2_fopen         = (pf2_fopen_fn)(uintptr_t)(fsys + FSYS_PF2_FOPEN);
    g_pf2_fread         = (pf2_fread_fn)(uintptr_t)(fsys + FSYS_PF2_FREAD);
    g_pf2_fclose        = (pf2_fclose_fn)(uintptr_t)(fsys + FSYS_PF2_FCLOSE);
    if (mc) {
        g_tntfs_opendir  = (tntfs_opendir_fn)(uintptr_t)(mc + MC_TNTFS_OPENDIR);
        g_tntfs_readdir  = (tntfs_readdir_fn)(uintptr_t)(mc + MC_TNTFS_READDIR);
        g_tntfs_closedir = (tntfs_closedir_fn)(uintptr_t)(mc + MC_TNTFS_CLOSEDIR);
        g_tntfs_fopen    = (tntfs_fopen_fn)(uintptr_t)(mc + MC_TNTFS_FOPEN);
        g_tntfs_fread    = (tntfs_fread_fn)(uintptr_t)(mc + MC_TNTFS_FREAD);
        g_tntfs_fclose   = (tntfs_fclose_fn)(uintptr_t)(mc + MC_TNTFS_FCLOSE);
    } else {
        /* Fallback to GOT entries if libInfraMediaCommon.so base not found */
        const volatile uint32_t *g_fo = (const volatile uint32_t *)(uintptr_t)(fsys + FSYS_TNTFS_FOPEN_GOT);
        const volatile uint32_t *g_fr = (const volatile uint32_t *)(uintptr_t)(fsys + FSYS_TNTFS_FREAD_GOT);
        const volatile uint32_t *g_fc = (const volatile uint32_t *)(uintptr_t)(fsys + FSYS_TNTFS_FCLOSE_GOT);
        if (pm_check((const void *)g_fo, 4u, 0)) g_tntfs_fopen  = (tntfs_fopen_fn)(uintptr_t)(*g_fo);
        if (pm_check((const void *)g_fr, 4u, 0)) g_tntfs_fread  = (tntfs_fread_fn)(uintptr_t)(*g_fr);
        if (pm_check((const void *)g_fc, 4u, 0)) g_tntfs_fclose = (tntfs_fclose_fn)(uintptr_t)(*g_fc);
    }
    return 0;
}

static int acquire_drive(char drive, void **out_drv, int *out_mutex, uint8_t *out_fstype)
{
    char root[4];
    void *drv = NULL;
    root[0] = drive;
    root[1] = ':';
    root[2] = '\\';
    root[3] = '\0';
    if (g_fsys_get_drv(root, &drv) != 0 || !drv)
        return -1;
    if (!pm_check(drv, 0xec0u, 0)) {
        pm_reload();
        if (!pm_check(drv, 0xec0u, 0))
            return -2;
    }
    *out_drv = drv;
    *out_mutex = g_fsys_get_mutex((uint8_t *)drv + 0xe1c);
    *out_fstype = *((const uint8_t *)drv + 0xde8);
    return 0;
}

struct sd_slot_hit {
    int     found;
    int     kill_off;
    int     is_tntfs;
    char    log_drive;
    char    manifest_path[96];
    char    manifest_spath[96];
    char    addon_path[96];
    char    addon_spath[96];
    char    opts_path[96];
    char    opts_spath[96];
};

static void build_sd_path(char *dst, size_t cap, char drv_ch, const char *dir, const char *name)
{
    size_t k = 0;
    if (cap < 8)
        return;
    dst[k++] = drv_ch;
    dst[k++] = ':';
    dst[k++] = '\\';
    while (*dir && k + 2u < cap)
        dst[k++] = *dir++;
    dst[k++] = '\\';
    s_strcpy_cap(dst + k, name, cap - k);
}

static void scan_one_mmc_drive(char drive, struct sd_slot_hit *hit, int *out_mmc_seen)
{
    void *drv = NULL;
    int mutex_id = 0;
    uint8_t fs_type = 0u;

    if (acquire_drive(drive, &drv, &mutex_id, &fs_type) != 0)
        return;

    if (!bytes_eq((const char *)drv + 0xe1c, "/dev/mmc", 8u)) {
        g_fsys_unlock_dev(mutex_id);
        return;
    }

    (*out_mmc_seen)++;

    if (fs_type != 0x10u) {
        char pf_main = *((const char *)drv + 0x0a);
        char trial[3];
        int ti, ntrials = 0;
        if (pf_main < 'A' || pf_main > 'Z')
            pf_main = drive;
        trial[ntrials++] = pf_main;
        if (pf_main >= 'A' && pf_main < 'Z')
            trial[ntrials++] = (char)(pf_main + 1);
        if (drive != pf_main)
            trial[ntrials++] = drive;

        for (ti = 0; ti < ntrials; ti++) {
            char L = trial[ti];
            char pat[24];
            int rc, nent = 0;
            int has_man = 0, has_add = 0, has_opt = 0;
            char mp[96], msp[96], ap[96], asp[96], op[96], osp[96];
            mp[0] = msp[0] = ap[0] = asp[0] = op[0] = osp[0] = '\0';

            pat[0] = L; pat[1] = ':'; pat[2] = '\\';
            s_strcpy_cap(pat + 3, "A7R4_SD\\*", sizeof(pat) - 3u);
            if (pm_check((uint8_t *)drv + 0x254, 1u, 1))
                ((uint8_t *)drv)[0x254] = 0u;
            mem_zero(g_find_info, sizeof(g_find_info));
            rc = g_prfile_fsfirst(drv, pat, 0x80u, g_find_info);
            while (rc == 0 && nent < 64) {
                const char *fname = *(const char *const *)g_find_info;
                uint8_t fat_attr = g_find_info[0x26];
                nent++;
                if (fname && pm_check(fname, 1u, 0) && fname[0] != '.') {
                    const char *sname = NULL;
                    const char *sptr = (const char *)g_find_info + 0x4a2;
                    if (pm_check(sptr, 2u, 0) && sptr[0] && sptr[0] != '.')
                        sname = sptr;
                    if (streq_ci(fname, "OFF")) {
                        hit->kill_off = 1;
                        g_fsys_unlock_dev(mutex_id);
                        return;
                    }
                    if (!(fat_attr & 0x10u)) {
                        if (streq_ci(fname, "manifest.txt")) {
                            build_sd_path(mp, sizeof(mp), L, "A7R4_SD", fname);
                            if (sname) build_sd_path(msp, sizeof(msp), L, "A7R4_SD", sname);
                            has_man = 1;
                        } else if (streq_ci(fname, "addon.so")) {
                            build_sd_path(ap, sizeof(ap), L, "A7R4_SD", fname);
                            if (sname) build_sd_path(asp, sizeof(asp), L, "A7R4_SD", sname);
                            has_add = 1;
                        } else if (streq_ci(fname, "opts.txt")) {
                            build_sd_path(op, sizeof(op), L, "A7R4_SD", fname);
                            if (sname) build_sd_path(osp, sizeof(osp), L, "A7R4_SD", sname);
                            has_opt = 1;
                        }
                    }
                }
                rc = g_prfile_fsnext(drv, g_find_info);
            }
            if (has_man && has_add && !hit->found) {
                hit->found = 1;
                hit->is_tntfs = 0;
                hit->log_drive = drive;
                s_strcpy_cap(hit->manifest_path, mp, sizeof(hit->manifest_path));
                s_strcpy_cap(hit->manifest_spath, msp, sizeof(hit->manifest_spath));
                s_strcpy_cap(hit->addon_path, ap, sizeof(hit->addon_path));
                s_strcpy_cap(hit->addon_spath, asp, sizeof(hit->addon_spath));
                if (has_opt) {
                    s_strcpy_cap(hit->opts_path, op, sizeof(hit->opts_path));
                    s_strcpy_cap(hit->opts_spath, osp, sizeof(hit->opts_spath));
                }
                break;
            }
            if (nent > 0)
                break;
        }
    } else if (g_tntfs_opendir && g_tntfs_readdir && g_tntfs_closedir) {
        const char *dir_name = "A7R4_SD";
        char dpath[24];
        void *dir;

        dpath[0] = drive; dpath[1] = ':'; dpath[2] = '\\';
        s_strcpy_cap(dpath + 3, dir_name, sizeof(dpath) - 3u);
        dir = g_tntfs_opendir(dpath);
        if (!dir) {
            dir_name = "a7r4_sd";
            s_strcpy_cap(dpath + 3, dir_name, sizeof(dpath) - 3u);
            dir = g_tntfs_opendir(dpath);
        }
        if (dir) {
            int has_man = 0, has_add = 0, has_opt = 0;
            char mp[96], ap[96], op[96];
            mp[0] = ap[0] = op[0] = '\0';
            for (;;) {
                const uint8_t *ent = (const uint8_t *)g_tntfs_readdir(dir);
                const char *fname;
                if (!ent || !pm_check(ent, 0x14u, 0))
                    break;
                fname = (const char *)(ent + 0x13);
                if (fname[0] == '\0' || fname[0] == '.')
                    continue;
                if (streq_ci(fname, "OFF")) {
                    hit->kill_off = 1;
                    g_tntfs_closedir(dir);
                    g_fsys_unlock_dev(mutex_id);
                    return;
                }
                if (ent[0x12] != 4u) {
                    if (streq_ci(fname, "manifest.txt")) {
                        build_sd_path(mp, sizeof(mp), drive, dir_name, fname);
                        has_man = 1;
                    } else if (streq_ci(fname, "addon.so")) {
                        build_sd_path(ap, sizeof(ap), drive, dir_name, fname);
                        has_add = 1;
                    } else if (streq_ci(fname, "opts.txt")) {
                        build_sd_path(op, sizeof(op), drive, dir_name, fname);
                        has_opt = 1;
                    }
                }
            }
            g_tntfs_closedir(dir);
            if (has_man && has_add && !hit->found) {
                hit->found = 1;
                hit->is_tntfs = 1;
                hit->log_drive = drive;
                s_strcpy_cap(hit->manifest_path, mp, sizeof(hit->manifest_path));
                s_strcpy_cap(hit->addon_path, ap, sizeof(hit->addon_path));
                if (has_opt)
                    s_strcpy_cap(hit->opts_path, op, sizeof(hit->opts_path));
            }
        }
    }

    g_fsys_unlock_dev(mutex_id);
}

/* Read entire SD file into dst[0..cap-1]. Returns bytes read (>=0), or negative on open error. */
static long read_sd_file(char log_drive, int is_tntfs,
                         const char *path, const char *spath,
                         uint8_t *dst, uint32_t cap)
{
    void *drv = NULL;
    int mutex_id = 0;
    uint8_t fs_type = 0u;
    uint32_t total = 0u;

    if (acquire_drive(log_drive, &drv, &mutex_id, &fs_type) != 0)
        return -1;

    if (!is_tntfs && fs_type != 0x10u) {
        void *ctx = *(void *const *)((const uint8_t *)drv + 0x250);
        void *fp;
        g_fsys_set_ctx(ctx);
        fp = g_pf2_fopen(path, "r");
        if (!fp && spath && spath[0])
            fp = g_pf2_fopen(spath, "r");
        if (!fp) {
            g_fsys_unlock_dev(mutex_id);
            return -2;
        }
        while (total < cap) {
            uint32_t chunk = cap - total;
            uint32_t got;
            if (chunk > 32768u)
                chunk = 32768u;
            got = g_pf2_fread(dst + total, 1u, chunk, fp);
            if (got == 0u)
                break;
            total += got;
        }
        g_pf2_fclose(fp);
    } else if (g_tntfs_fopen && g_tntfs_fread && g_tntfs_fclose) {
        void *fp = g_tntfs_fopen(path, "rb");
        if (!fp) {
            g_fsys_unlock_dev(mutex_id);
            return -3;
        }
        while (total < cap) {
            uint32_t chunk = cap - total;
            int got;
            if (chunk > 32768u)
                chunk = 32768u;
            got = g_tntfs_fread(fp, dst + total, (int)chunk);
            if (got <= 0)
                break;
            total += (uint32_t)got;
        }
        g_tntfs_fclose(fp);
    } else {
        g_fsys_unlock_dev(mutex_id);
        return -4;
    }

    g_fsys_unlock_dev(mutex_id);
    return (long)total;
}

/* ---------- Manifest parser + FNV-1a-32 + ELF header validation ---------- */

static int parse_manifest(const char *txt, uint32_t len, uint32_t *out_size, uint32_t *out_fnv)
{
    uint32_t pos = 0u;
    while (pos < len) {
        uint32_t line_end = pos;
        uint32_t i, s0, e0, s1, e1, s2, e2;
        while (line_end < len && txt[line_end] != '\n')
            line_end++;
        i = pos;
        while (i < line_end && (txt[i] == ' ' || txt[i] == '\t' || txt[i] == '\r'))
            i++;
        if (i < line_end && txt[i] != '#') {
            s0 = i;
            while (i < line_end && txt[i] != ' ' && txt[i] != '\t' && txt[i] != '\r')
                i++;
            e0 = i;
            while (i < line_end && (txt[i] == ' ' || txt[i] == '\t' || txt[i] == '\r'))
                i++;
            s1 = i;
            while (i < line_end && txt[i] != ' ' && txt[i] != '\t' && txt[i] != '\r')
                i++;
            e1 = i;
            while (i < line_end && (txt[i] == ' ' || txt[i] == '\t' || txt[i] == '\r'))
                i++;
            s2 = i;
            while (i < line_end && txt[i] != ' ' && txt[i] != '\t' && txt[i] != '\r')
                i++;
            e2 = i;

            if (e0 > s0 && e1 > s1 && e2 > s2 && (e0 - s0) == 8u) {
                char nm[9];
                uint32_t k;
                for (k = 0; k < 8u; k++)
                    nm[k] = txt[s0 + k];
                nm[8] = '\0';
                if (streq_ci(nm, "addon.so")) {
                    uint32_t sz = 0u, fnv = 0u;
                    int ok = 1;
                    for (k = s1; k < e1; k++) {
                        if (txt[k] < '0' || txt[k] > '9') { ok = 0; break; }
                        if (sz > 100000000u) { ok = 0; break; }
                        sz = sz * 10u + (uint32_t)(txt[k] - '0');
                    }
                    k = s2;
                    if (k + 2u <= e2 && txt[k] == '0' && (txt[k + 1u] == 'x' || txt[k + 1u] == 'X'))
                        k += 2u;
                    if (k >= e2 || (e2 - k) > 8u)
                        ok = 0;
                    for (; ok && k < e2; k++) {
                        char c = txt[k];
                        uint32_t d;
                        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
                        else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
                        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
                        else { ok = 0; break; }
                        fnv = (fnv << 4) | d;
                    }
                    if (ok) {
                        *out_size = sz;
                        *out_fnv = fnv;
                        return 0;
                    }
                }
            }
        }
        pos = (line_end < len) ? (line_end + 1u) : len;
    }
    return -1;
}

static uint32_t fnv1a32(const uint8_t *data, uint32_t len)
{
    uint32_t h = 2166136261u;
    uint32_t i;
    for (i = 0u; i < len; i++) {
        h ^= (uint32_t)data[i];
        h *= 16777619u;
    }
    return h;
}

static int check_arm32_et_dyn(const uint8_t *buf, uint32_t len)
{
    uint16_t e_type, e_machine;
    if (len < 52u)
        return 0;
    if (buf[0] != 0x7fu || buf[1] != 'E' || buf[2] != 'L' || buf[3] != 'F')
        return 0;
    if (buf[4] != 1u || buf[5] != 1u) /* ELF32 little-endian */
        return 0;
    e_type    = (uint16_t)((uint16_t)buf[16] | ((uint16_t)buf[17] << 8));
    e_machine = (uint16_t)((uint16_t)buf[18] | ((uint16_t)buf[19] << 8));
    return (e_type == 3u && e_machine == 40u); /* ET_DYN, EM_ARM */
}

static int write_all_file(const char *path, const uint8_t *buf, uint32_t len, int mode)
{
    int fd = s_open(path, O_WRONLY | O_CREAT | O_TRUNC, mode);
    uint32_t done = 0u;
    if (fd < 0)
        return -1;
    while (done < len) {
        long w = s_write(fd, buf + done, (size_t)(len - done));
        if (w <= 0) {
            s_close(fd);
            (void)sys1(SYS_unlink, (long)path);
            return -2;
        }
        done += (uint32_t)w;
    }
    s_close(fd);
    return 0;
}

/* ---------- Worker thread ---------- */

static struct sd_slot_hit g_hit;
static uint8_t g_man_buf[4096];

static void *sd_loader_worker(void *arg)
{
    uint32_t fsys_base = 0u, mc_base = 0u, libdl_base = 0u;
    int poll, mmc_grace = 0;
    long man_len, add_len;
    uint32_t want_size = 0u, want_fnv = 0u, got_fnv = 0u;
    uint32_t map_len;
    uint8_t *payload_buf = NULL;
    dlopen_fn fn_dlopen;
    dlerror_fn fn_dlerror;
    void *handle;

    (void)arg;
    log_init();
    log_str("SD_LOADER_START a7r4_v120\n");

    if (s_file_exists(SD_GATE_OFF)) {
        log_str("SD_LOADER_ABORT gate=/tmp_bt/addon_off\n");
        return NULL;
    }

    if (maps_contains("a7r4_addon_sd.so") || maps_contains("addon_a7r4_stage2.so")) {
        log_str("SD_LOADER_SKIP already_loaded\n");
        return NULL;
    }

    /* Wait for core camera libraries to finish mapping (important during cold boot) */
    for (poll = 0; poll < 30; poll++) {
        fsys_base  = find_mod_base("/libInfraFsys.so", 0);
        mc_base    = find_mod_base("/libInfraMediaCommon.so", 0);
        libdl_base = find_mod_base("/libdl-2.11.2.so", 1);
        if (fsys_base && libdl_base &&
            find_mod_base("/libObj.so", 0) &&
            find_mod_base("/viewUnified2.so", 0)) {
            break;
        }
        s_sleep_ms(500u);
    }

    log_hex("SD_FSYS_BASE=", fsys_base);
    log_hex("SD_MC_BASE=", mc_base);
    log_hex("SD_LIBDL_BASE=", libdl_base);

    if (!fsys_base || !libdl_base) {
        log_str("SD_LOADER_ERR missing_libs\n");
        return NULL;
    }

    pm_reload();
    if (init_fsys(fsys_base, mc_base) != 0) {
        log_str("SD_LOADER_ERR init_fsys\n");
        return NULL;
    }

    /* Poll for SD card mount (up to 12s; once any /dev/mmc* is up, wait at most 3s for Slot 2) */
    mem_zero(&g_hit, sizeof(g_hit));
    for (poll = 0; poll < 24; poll++) {
        unsigned drives = g_fsys_mount_drives();
        int mmc_seen = 0;
        int i;

        mem_zero(&g_hit, sizeof(g_hit));
        pm_reload();
        for (i = 0; i < 26; i++) {
            if (!(drives & (1u << (unsigned)i)))
                continue;
            scan_one_mmc_drive((char)('A' + i), &g_hit, &mmc_seen);
            if (g_hit.kill_off)
                break;
        }
        if (g_hit.kill_off) {
            log_str("SD_LOADER_ABORT kill_switch=A7R4_SD/OFF\n");
            return NULL;
        }
        if (g_hit.found) {
            log_hex("SD_CARD_FOUND_POLL=", (uint32_t)poll);
            log_hex("SD_CARD_FSTYPE=", (uint32_t)(g_hit.is_tntfs ? 0x10u : 0x01u));
            log_kv("SD_MANIFEST=", g_hit.manifest_path);
            log_kv("SD_ADDON=", g_hit.addon_path);
            break;
        }
        if (mmc_seen > 0) {
            mmc_grace++;
            if (mmc_grace >= 6) { /* 3 seconds grace after first SD slot mounted */
                log_str("SD_LOADER_EXIT no_A7R4_SD_on_card\n");
                return NULL;
            }
        }
        s_sleep_ms(500u);
    }

    if (!g_hit.found) {
        log_str("SD_LOADER_EXIT no_sd_card\n");
        return NULL;
    }

    /* Optional A7R4_SD/opts.txt -> /tmp_bt/a7r4_opts (only if /tmp_bt/a7r4_opts absent) */
    if (g_hit.opts_path[0] && !s_file_exists(SD_OPTS_DST)) {
        uint8_t opt_buf[256];
        long opt_len = read_sd_file(g_hit.log_drive, g_hit.is_tntfs,
                                    g_hit.opts_path, g_hit.opts_spath,
                                    opt_buf, (uint32_t)sizeof(opt_buf));
        if (opt_len > 0) {
            (void)write_all_file(SD_OPTS_DST, opt_buf, (uint32_t)opt_len, 0644);
            log_hex("SD_OPTS_COPIED=", (uint32_t)opt_len);
        }
    }

    /* Read and parse manifest.txt */
    mem_zero(g_man_buf, sizeof(g_man_buf));
    man_len = read_sd_file(g_hit.log_drive, g_hit.is_tntfs,
                           g_hit.manifest_path, g_hit.manifest_spath,
                           g_man_buf, (uint32_t)(sizeof(g_man_buf) - 1u));
    if (man_len <= 0) {
        log_hex("SD_MANIFEST_READ_ERR=", (uint32_t)man_len);
        return NULL;
    }
    if (parse_manifest((const char *)g_man_buf, (uint32_t)man_len, &want_size, &want_fnv) != 0) {
        log_str("SD_MANIFEST_PARSE_ERR\n");
        return NULL;
    }
    log_hex("SD_WANT_SIZE=", want_size);
    log_hex("SD_WANT_FNV=", want_fnv);

    if (want_size < SD_MIN_PAYLOAD || want_size > SD_MAX_PAYLOAD) {
        log_str("SD_SIZE_OUT_OF_RANGE\n");
        return NULL;
    }

    /* Allocate temporary buffer via mmap2 (size + 4096 so we can detect oversized file) */
    map_len = (want_size + 4096u + 4095u) & ~4095u;
    payload_buf = (uint8_t *)s_mmap_anon(map_len);
    if (!payload_buf) {
        log_str("SD_MMAP_ERR\n");
        return NULL;
    }

    add_len = read_sd_file(g_hit.log_drive, g_hit.is_tntfs,
                           g_hit.addon_path, g_hit.addon_spath,
                           payload_buf, want_size + 1u);
    if (add_len < 0) {
        log_hex("SD_ADDON_READ_ERR=", (uint32_t)add_len);
        s_munmap(payload_buf, map_len);
        return NULL;
    }
    if ((uint32_t)add_len != want_size) {
        log_hex("SD_SIZE_MISMATCH_GOT=", (uint32_t)add_len);
        s_munmap(payload_buf, map_len);
        return NULL;
    }
    if (!check_arm32_et_dyn(payload_buf, want_size)) {
        log_str("SD_ELF_HEADER_BAD\n");
        s_munmap(payload_buf, map_len);
        return NULL;
    }
    got_fnv = fnv1a32(payload_buf, want_size);
    log_hex("SD_GOT_FNV=", got_fnv);
    if (got_fnv != want_fnv) {
        log_str("SD_FNV_MISMATCH\n");
        s_munmap(payload_buf, map_len);
        return NULL;
    }

    if (write_all_file(SD_PAYLOAD_DST, payload_buf, want_size, 0755) != 0) {
        log_str("SD_WRITE_TMPBT_ERR\n");
        s_munmap(payload_buf, map_len);
        return NULL;
    }
    s_munmap(payload_buf, map_len);
    payload_buf = NULL;
    log_str("SD_STAGE_OK path=/tmp_bt/a7r4_addon_sd.so\n");

    /* Load verified Stage 2 addon via libdl dlopen(path, RTLD_NOW) */
    fn_dlopen  = (dlopen_fn)(uintptr_t)(libdl_base + LIBDL_DLOPEN_OFF);
    fn_dlerror = (dlerror_fn)(uintptr_t)(libdl_base + LIBDL_DLERROR_OFF);
    handle = fn_dlopen(SD_PAYLOAD_DST, RTLD_NOW);
    log_hex("SD_DLOPEN_HANDLE=", (uint32_t)(uintptr_t)handle);
    if (!handle) {
        const char *err = fn_dlerror ? fn_dlerror() : NULL;
        log_kv("SD_DLOPEN_ERR=", err ? err : "(null)");
        return NULL;
    }

    log_str("SD_LOADER_DONE_OK\n");
    return NULL;
}

static int comm_is_im(void)
{
    char buf[32];
    int fd = s_open("/proc/self/comm", O_RDONLY, 0);
    long n;
    if (fd < 0)
        return 0;
    n = s_read(fd, buf, sizeof(buf) - 1u);
    s_close(fd);
    if (n < 6)
        return 0;
    return bytes_eq(buf, "im.elf", 6u) && (n == 6 || buf[6] == '\n' || buf[6] == '\0');
}

static volatile int g_sd_loader_started;

__attribute__((constructor, visibility("default")))
static void a7r4_sd_loader_init(void)
{
    unsigned long tid = 0UL;
    int (*volatile pcreate)(unsigned long *, const void *,
                            void *(*)(void *), void *) = pthread_create;
    if (!comm_is_im())
        return;
    if (__atomic_exchange_n(&g_sd_loader_started, 1, __ATOMIC_ACQ_REL) != 0)
        return;
    if (pcreate)
        (void)pcreate(&tid, NULL, sd_loader_worker, NULL);
}
