/*
 * a7r4_inj.c — On-camera bridge for Sony ILCE-7RM4 (FW 1.20).
 *
 * Launched either by a7r4_preload.so (production auto-boot) or manually by
 * `preload_mgr.py test-inj` (pure-RAM test):
 *
 *      /tmp/a7r4_inj [path/to/loader.so]
 *
 * What it does (all in RAM, ZERO Flash writes):
 *   1. Scans /proc for the process whose comm == "im.elf" and waits (up to
 *      30 s) until its maps contain libc / libdl / libInfraFsys / viewUnified2.
 *      If argv[1] is already mapped in im.elf (dlopen dedup), exits 0.
 *   2. Resolves libc r-xp base + 0x24F78 (svc #0, word must be 0xEF000000)
 *      and libdl r-xp base + 0xBC9 (dlopen) / + 0xE05 (dlerror).
 *   3. Remote mmap2(RWX, 64K) inside im.elf via ptrace + the stock SVC word.
 *   4. Writes a tiny dlopen(path, RTLD_NOW) stub (+ path) into that page via
 *      /proc/<pid>/mem (ptrace POKEDATA fallback), then remote cacheflush.
 *   5. ptrace-hijacks im.elf to execute the stub, waits for its `bkpt #0`,
 *      restores all 18 registers and detaches.
 *   6. Reads back the handle and munmaps the temporary page.
 *
 * Freestanding static ARM32 ELF: 0 DT_NEEDED (never triggers ld.so.preload
 * recursion), no DT_RELCOUNT, raw EABI syscalls only.
 *
 * Log: /tmp_bt/a7r4_inj.log. Exit code 0 on success.
 */
#include <stdint.h>

#define SYS_read          3
#define SYS_write         4
#define SYS_open          5
#define SYS_close         6
#define SYS_getpid        20
#define SYS_rt_sigaction  174
#define SYS_wait4         114
#define SYS_nanosleep     162
#define SYS__llseek       140
#define SYS_getdents64    217
#define SYS_ptrace        26
#define SYS_clock_gettime 263
#define SYS_exit_group    248

#define O_RDONLY          0
#define O_WRONLY          1
#define O_RDWR            2
#define O_CREAT           0100
#define O_TRUNC           01000
#define O_APPEND          02000

#define CLOCK_MONOTONIC   1

#define PTRACE_PEEKDATA   2
#define PTRACE_POKEDATA   5
#define PTRACE_CONT       7
#define PTRACE_GETREGS    12
#define PTRACE_SETREGS    13
#define PTRACE_ATTACH     16
#define PTRACE_DETACH     17
#define PTRACE_SYSCALL    24
#define PTRACE_SETOPTIONS 0x4200
#define PTRACE_O_TRACESYSGOOD 1

#define WAIT_FLAGS        0x40000001u /* __WALL | WNOHANG */

#define LOG_PATH          "/tmp_bt/a7r4_inj.log"
#define DEFAULT_LOADER    "/tmp/a7r4_sd_loader.so"

#define TARGET_COMM       "im.elf"
#define LIBC_SUFFIX       "/libc-2.11.2.so"
#define LIBDL_SUFFIX      "/libdl-2.11.2.so"
#define LIBFSYS_SUFFIX    "/libInfraFsys.so"
#define LIBVIEW_SUFFIX    "/viewUnified2.so"

#define OFF_LIBC_SVC      0x00024F78u
#define OFF_LIBDL_DLOPEN  0x00000BC9u
#define OFF_LIBDL_DLERROR 0x00000E05u

#define INJ_MMAP_LEN      0x10000u
#define INJ_STUB_SIZE     0x210u
#define INJ_STACK_TOP_OFF 0xF800u

#define WAIT_TIMEOUT_SEC  30u
#define MAPS_MAX          524288

struct k_timespec {
    long tv_sec;
    long tv_nsec;
};

struct k_regs {
    uint32_t r[18]; /* r0-r15, cpsr, orig_r0 */
};

/* ------------------------------------------------------------------ */
/* raw syscalls                                                        */
/* ------------------------------------------------------------------ */

static inline long sys0(long nr)
{
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0");
    __asm__ volatile("svc #0" : "=r"(r0) : "r"(r7) : "memory");
    return r0;
}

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

static inline long sys4(long nr, long a0, long a1, long a2, long a3)
{
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r7), "r"(r1), "r"(r2), "r"(r3) : "memory");
    return r0;
}

static inline long sys5(long nr, long a0, long a1, long a2, long a3, long a4)
{
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    register long r4 __asm__("r4") = a4;
    __asm__ volatile("svc #0"
                     : "+r"(r0)
                     : "r"(r7), "r"(r1), "r"(r2), "r"(r3), "r"(r4)
                     : "memory");
    return r0;
}

/* freestanding memory helpers (compiler may emit calls to these) */
void *memcpy(void *dst, const void *src, unsigned int n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    unsigned int i;
    for (i = 0; i < n; i++)
        d[i] = s[i];
    return dst;
}

void *memset(void *dst, int c, unsigned int n)
{
    unsigned char *d = (unsigned char *)dst;
    unsigned int i;
    for (i = 0; i < n; i++)
        d[i] = (unsigned char)c;
    return dst;
}

void *memmove(void *dst, const void *src, unsigned int n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (d < s) {
        unsigned int i;
        for (i = 0; i < n; i++)
            d[i] = s[i];
    } else if (d > s) {
        unsigned int i = n;
        while (i > 0) {
            i--;
            d[i] = s[i];
        }
    }
    return dst;
}

int memcmp(const void *a, const void *b, unsigned int n)
{
    const unsigned char *x = (const unsigned char *)a;
    const unsigned char *y = (const unsigned char *)b;
    unsigned int i;
    for (i = 0; i < n; i++) {
        if (x[i] != y[i])
            return (int)x[i] - (int)y[i];
    }
    return 0;
}

static int slen(const char *s)
{
    int n = 0;
    while (s[n])
        n++;
    return n;
}

/* ------------------------------------------------------------------ */
/* tiny logger                                                         */
/* ------------------------------------------------------------------ */

static char g_log[512];
static int g_log_pos;
static int g_log_first = 1;

static void log_reset(void)
{
    g_log_pos = 0;
}

static void log_s(const char *s)
{
    while (*s && g_log_pos < (int)sizeof(g_log) - 2)
        g_log[g_log_pos++] = *s++;
}

static void log_hex(uint32_t v)
{
    static const char hx[] = "0123456789abcdef";
    int i;
    log_s("0x");
    for (i = 28; i >= 0 && g_log_pos < (int)sizeof(g_log) - 2; i -= 4)
        g_log[g_log_pos++] = hx[(v >> (unsigned)i) & 0xfu];
}

static void log_u32(uint32_t v)
{
    char tmp[12];
    int n = 0;
    if (v == 0u) {
        if (g_log_pos < (int)sizeof(g_log) - 2)
            g_log[g_log_pos++] = '0';
        return;
    }
    {
        uint32_t x = v;
        while (x > 0u) {
            uint32_t q = 0u, r = x;
            while (r >= 10u) { r -= 10u; q += 1u; }
            if (n < 12)
                tmp[n++] = (char)('0' + r);
            x = q;
        }
    }
    while (n > 0 && g_log_pos < (int)sizeof(g_log) - 2)
        g_log[g_log_pos++] = tmp[--n];
}

static void log_flush(void)
{
    int fd;
    if (g_log_pos < (int)sizeof(g_log) - 1)
        g_log[g_log_pos++] = '\n';
    fd = (int)sys3(SYS_open, (long)LOG_PATH,
                   O_WRONLY | O_CREAT | (g_log_first ? O_TRUNC : O_APPEND), 0644);
    g_log_first = 0;
    if (fd >= 0) {
        (void)sys3(SYS_write, fd, (long)g_log, g_log_pos);
        (void)sys1(SYS_close, fd);
    }
}

static void log_kv(const char *tag, const char *key, uint32_t val)
{
    log_reset();
    log_s(tag);
    log_s(" ");
    log_s(key);
    log_s("=");
    log_hex(val);
    log_flush();
}

static void log_msg(const char *tag, const char *msg)
{
    log_reset();
    log_s(tag);
    if (msg) {
        log_s(" ");
        log_s(msg);
    }
    log_flush();
}

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static uint32_t now_sec(void)
{
    struct k_timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 0;
    (void)sys2(SYS_clock_gettime, CLOCK_MONOTONIC, (long)&ts);
    return (uint32_t)(ts.tv_sec > 0 ? ts.tv_sec : 0);
}

static void sleep_ms(uint32_t ms)
{
    struct k_timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = (long)(ms * 1000000u);
    (void)sys2(SYS_nanosleep, (long)&ts, 0);
}

static int is_digit(char c)
{
    return (c >= '0' && c <= '9');
}

static int ends_with(const char *s, int n, const char *suffix)
{
    int m = slen(suffix);
    int i;
    if (n < m)
        return 0;
    for (i = 0; i < m; i++) {
        if (s[n - m + i] != suffix[i])
            return 0;
    }
    return 1;
}

static int contains(const char *hay, int hlen, const char *needle)
{
    int nlen = slen(needle);
    int i;
    if (nlen <= 0 || hlen < nlen)
        return 0;
    for (i = 0; i <= hlen - nlen; i++) {
        int j = 0;
        while (j < nlen && hay[i + j] == needle[j])
            j++;
        if (j == nlen)
            return 1;
    }
    return 0;
}

static int file_exists(const char *path)
{
    int fd = (int)sys3(SYS_open, (long)path, O_RDONLY, 0);
    if (fd < 0)
        return 0;
    (void)sys1(SYS_close, fd);
    return 1;
}

/* ------------------------------------------------------------------ */
/* /proc inspection                                                    */
/* ------------------------------------------------------------------ */

/* returns index of first im.elf pid, or 0 if not found */
static int find_im_pid(void)
{
    char buf[4096];
    int fd, n;

    fd = (int)sys3(SYS_open, (long)"/proc", O_RDONLY, 0);
    if (fd < 0)
        return 0;

    for (;;) {
        int pos = 0;
        n = (int)sys3(SYS_getdents64, fd, (long)buf, (long)sizeof(buf));
        if (n <= 0)
            break;
        while (pos < n) {
            uint16_t reclen = *(uint16_t *)(buf + pos + 16);
            char *name = buf + pos + 19;
            int ok = 1, pid = 0, i;
            if (reclen == 0 || pos + (int)reclen > n)
                break;
            if (name[0] == '\0') {
                pos += reclen;
                continue;
            }
            for (i = 0; name[i] != '\0' && i < 16; i++) {
                if (!is_digit(name[i])) {
                    ok = 0;
                    break;
                }
                pid = pid * 10 + (name[i] - '0');
            }
            if (ok && pid > 0) {
                char path[32];
                char comm[32];
                int cfd, clen;
                /* build /proc/<pid>/comm */
                int p = 0;
                const char *pre = "/proc/";
                while (*pre)
                    path[p++] = *pre++;
                {
                    char tmp[12];
                    int tn = 0, x = pid;
                    while (x > 0 && tn < 12) {
                        tmp[tn++] = (char)('0' + (x % 10));
                        x /= 10;
                    }
                    while (tn > 0)
                        path[p++] = tmp[--tn];
                }
                {
                    const char *suf = "/comm";
                    while (*suf)
                        path[p++] = *suf++;
                }
                path[p] = '\0';
                cfd = (int)sys3(SYS_open, (long)path, O_RDONLY, 0);
                if (cfd >= 0) {
                    clen = (int)sys3(SYS_read, cfd, (long)comm, 31);
                    (void)sys1(SYS_close, cfd);
                    if (clen > 0) {
                        int want = slen(TARGET_COMM);
                        if (clen == want || (clen == want + 1 && comm[want] == '\n')) {
                            int j, same = 1;
                            for (j = 0; j < want; j++) {
                                if (comm[j] != TARGET_COMM[j]) {
                                    same = 0;
                                    break;
                                }
                            }
                            if (same) {
                                (void)sys1(SYS_close, fd);
                                return pid;
                            }
                        }
                    }
                }
            }
            pos += reclen;
        }
    }
    (void)sys1(SYS_close, fd);
    return 0;
}

static char g_maps[MAPS_MAX];

static int read_maps(int pid, int *out_len)
{
    char path[40];
    int p = 0, fd, total = 0;
    const char *pre = "/proc/";
    const char *suf = "/maps";
    char tmp[12];
    int tn = 0, x = pid;

    while (*pre)
        path[p++] = *pre++;
    while (x > 0 && tn < 12) {
        tmp[tn++] = (char)('0' + (x % 10));
        x /= 10;
    }
    while (tn > 0)
        path[p++] = tmp[--tn];
    while (*suf)
        path[p++] = *suf++;
    path[p] = '\0';

    fd = (int)sys3(SYS_open, (long)path, O_RDONLY, 0);
    if (fd < 0)
        return -1;
    for (;;) {
        long r;
        if (total >= MAPS_MAX - 1)
            break;
        r = sys3(SYS_read, fd, (long)(g_maps + total), (long)(MAPS_MAX - 1 - total));
        if (r <= 0)
            break;
        total += (int)r;
    }
    (void)sys1(SYS_close, fd);
    g_maps[total] = '\0';
    *out_len = total;
    return 0;
}

/* find the start address of the first `r-xp` mapping whose path ends with suffix */
static uint32_t maps_rx_base(const char *buf, int len, const char *suffix)
{
    int i = 0;
    while (i < len) {
        int ls = i, le = i;
        int p;
        uint32_t addr = 0;
        int got = 0;
        while (le < len && buf[le] != '\n')
            le++;
        p = ls;
        while (p < le) {
            char c = buf[p];
            uint32_t d;
            if (c >= '0' && c <= '9')
                d = (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f')
                d = (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F')
                d = (uint32_t)(c - 'A' + 10);
            else
                break;
            addr = (addr << 4) | d;
            got = 1;
            p++;
        }
        if (got && p < le && buf[p] == '-') {
            while (p < le && buf[p] != ' ')
                p++;
            while (p < le && buf[p] == ' ')
                p++;
            if (p + 4 <= le && buf[p] == 'r' && buf[p + 1] == '-' &&
                buf[p + 2] == 'x' && buf[p + 3] == 'p') {
                int pe = le, ps;
                while (pe > p && (buf[pe - 1] == ' ' || buf[pe - 1] == '\t'))
                    pe--;
                ps = pe;
                while (ps > p && buf[ps - 1] != ' ' && buf[ps - 1] != '\t')
                    ps--;
                if (ps < pe && ends_with(buf + ps, pe - ps, suffix))
                    return addr;
            }
        }
        i = le + 1;
    }
    return 0;
}

static int mem_read_bytes(int pid, uint32_t addr, void *dst, int len)
{
    char path[40];
    int p = 0, fd, got = 0;
    const char *pre = "/proc/";
    const char *suf = "/mem";
    char tmp[12];
    int tn = 0, x = pid;
    long seekres = -1;

    while (*pre)
        path[p++] = *pre++;
    while (x > 0 && tn < 12) {
        tmp[tn++] = (char)('0' + (x % 10));
        x /= 10;
    }
    while (tn > 0)
        path[p++] = tmp[--tn];
    while (*suf)
        path[p++] = *suf++;
    path[p] = '\0';

    fd = (int)sys3(SYS_open, (long)path, O_RDONLY, 0);
    if (fd < 0)
        return -1;
    if (sys5(SYS__llseek, fd, 0, (long)addr, (long)&seekres, 0) != 0 || seekres != (long)addr) {
        (void)sys1(SYS_close, fd);
        return -1;
    }
    while (got < len) {
        long r = sys3(SYS_read, fd, (long)((char *)dst + got), (long)(len - got));
        if (r <= 0)
            break;
        got += (int)r;
    }
    (void)sys1(SYS_close, fd);
    return got == len ? 0 : -1;
}

static int mem_write_bytes(int pid, uint32_t addr, const void *src, int len)
{
    char path[40];
    int p = 0, fd, sent = 0;
    const char *pre = "/proc/";
    const char *suf = "/mem";
    char tmp[12];
    int tn = 0, x = pid;
    long seekres = -1;

    while (*pre)
        path[p++] = *pre++;
    while (x > 0 && tn < 12) {
        tmp[tn++] = (char)('0' + (x % 10));
        x /= 10;
    }
    while (tn > 0)
        path[p++] = tmp[--tn];
    while (*suf)
        path[p++] = *suf++;
    path[p] = '\0';

    fd = (int)sys3(SYS_open, (long)path, O_RDWR, 0);
    if (fd < 0)
        return -1;
    if (sys5(SYS__llseek, fd, 0, (long)addr, (long)&seekres, 0) != 0 || seekres != (long)addr) {
        (void)sys1(SYS_close, fd);
        return -1;
    }
    while (sent < len) {
        long w = sys3(SYS_write, fd, (long)((const char *)src + sent), (long)(len - sent));
        if (w <= 0)
            break;
        sent += (int)w;
    }
    (void)sys1(SYS_close, fd);
    return sent == len ? 0 : -1;
}

/* ------------------------------------------------------------------ */
/* ptrace helpers                                                      */
/* ------------------------------------------------------------------ */

static long ptrace_call(long req, long pid, long addr, long data)
{
    return sys4(SYS_ptrace, req, pid, addr, data);
}

static long g_wait_ret;
static uint32_t g_wait_status;

/* returns stop signal (0..255) on success, -1 on error/timeout */
static int wait_stopped(long pid, uint32_t *status_out, int tries, uint32_t sleep_ms_v)
{
    int i;
    for (i = 0; i < tries; i++) {
        uint32_t st = 0;
        long r = sys4(SYS_wait4, pid, (long)&st, (long)WAIT_FLAGS, 0);
        g_wait_ret = r;
        g_wait_status = st;
        if (r == pid) {
            if ((st & 0xffu) != 0x7fu)
                return -1;
            *status_out = st;
            return (int)((st >> 8) & 0xffu);
        }
        if (r == 0) {
            sleep_ms(sleep_ms_v);
            continue;
        }
        if (r == -4) /* EINTR */
            continue;
        return -1;
    }
    return -1;
}

static void ignore_sighup(void)
{
    uint32_t sa[5];
    sa[0] = 1; /* SIG_IGN */
    sa[1] = 0;
    sa[2] = 0;
    sa[3] = 0;
    sa[4] = 0;
    (void)sys4(SYS_rt_sigaction, 1, (long)sa, 0, 8);
}

/* Run one raw syscall inside im.elf by hijacking its stopped thread to the
 * verified `svc #0` word in libc.  Returns syscall result (negative errno on
 * failure) or -0x7fffffff on ptrace failure. */
static long remote_syscall(long pid, uint32_t svc_addr, long nr,
                           uint32_t a0, uint32_t a1, uint32_t a2,
                           uint32_t a3, uint32_t a4, uint32_t a5,
                           const char **why)
{
    struct k_regs saved, r;
    uint32_t st = 0;
    int sig;
    long rc;

    ignore_sighup();
    if (ptrace_call(PTRACE_ATTACH, pid, 0, 0) != 0) {
        *why = "attach_failed";
        return -0x7fffffffL;
    }
    sig = wait_stopped(pid, &st, 250, 20);
    if (sig != 19) { /* SIGSTOP */
        (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
        *why = "no_sigstop";
        return -0x7fffffffL;
    }
    if (ptrace_call(PTRACE_SETOPTIONS, pid, 0, PTRACE_O_TRACESYSGOOD) != 0) {
        (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
        *why = "setoptions_failed";
        return -0x7fffffffL;
    }
    if (ptrace_call(PTRACE_GETREGS, pid, 0, (long)&saved) != 0) {
        (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
        *why = "getregs_failed";
        return -0x7fffffffL;
    }
    if ((saved.r[16] & 31u) != 16u) {
        (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
        *why = "target_not_arm_mode";
        return -0x7fffffffL;
    }

    r = saved;
    r.r[0] = a0;
    r.r[1] = a1;
    r.r[2] = a2;
    r.r[3] = a3;
    r.r[4] = a4;
    r.r[5] = a5;
    r.r[7] = (uint32_t)nr;
    r.r[15] = svc_addr;
    r.r[16] = r.r[16] & ~0x0600fc20u; /* ARM state, clear IT bits */
    r.r[17] = 0xFFFFFFFFu;

    *why = "setregs_failed";
    if (ptrace_call(PTRACE_SETREGS, pid, 0, (long)&r) != 0)
        goto out_restore;

    *why = "syscall_enter_failed";
    if (ptrace_call(PTRACE_SYSCALL, pid, 0, 0) != 0)
        goto out_restore;
    sig = wait_stopped(pid, &st, 500, 20);
    if (sig != 0x85)
        goto out_restore;

    *why = "syscall_exit_failed";
    if (ptrace_call(PTRACE_SYSCALL, pid, 0, 0) != 0)
        goto out_restore;
    sig = wait_stopped(pid, &st, 500, 20);
    if (sig != 0x85)
        goto out_restore;

    if (ptrace_call(PTRACE_GETREGS, pid, 0, (long)&r) != 0)
        goto out_restore;
    rc = (long)(int32_t)r.r[0];

    (void)ptrace_call(PTRACE_SETREGS, pid, 0, (long)&saved);
    {
        struct k_regs chk;
        if (ptrace_call(PTRACE_GETREGS, pid, 0, (long)&chk) == 0) {
            if (memcmp(&chk, &saved, sizeof(saved)) != 0)
                log_msg("A7R4_INJ_WARN", "regs_restore_mismatch");
        }
    }
    (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
    *why = "ok";
    return rc;

out_restore:
    (void)ptrace_call(PTRACE_SETREGS, pid, 0, (long)&saved);
    (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
    return -0x7fffffffL;
}

/* Execute the dlopen stub in im.elf and wait for its `bkpt #0`. */
static int remote_run_stub(long pid, uint32_t stub_addr, uint32_t stack_top,
                           uint32_t trap_addr, const char **why)
{
    struct k_regs saved, r;
    uint32_t st = 0;
    int sig;

    ignore_sighup();
    *why = "attach_failed";
    if (ptrace_call(PTRACE_ATTACH, pid, 0, 0) != 0)
        return -1;
    *why = "no_sigstop";
    sig = wait_stopped(pid, &st, 250, 20);
    if (sig != 19) {
        (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
        return -1;
    }
    *why = "getregs_failed";
    if (ptrace_call(PTRACE_GETREGS, pid, 0, (long)&saved) != 0) {
        (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
        return -1;
    }
    *why = "target_not_arm_mode";
    if ((saved.r[16] & 31u) != 16u) {
        (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
        return -1;
    }

    r = saved;
    r.r[13] = stack_top;
    r.r[15] = stub_addr;
    r.r[16] = r.r[16] & ~0x0600fc20u;
    r.r[17] = 0xFFFFFFFFu;

    *why = "setregs_failed";
    if (ptrace_call(PTRACE_SETREGS, pid, 0, (long)&r) != 0)
        goto out_restore;
    *why = "cont_failed";
    if (ptrace_call(PTRACE_CONT, pid, 0, 0) != 0)
        goto out_restore;

    *why = "trap_wait_failed";
    sig = wait_stopped(pid, &st, 500, 20);
    /* ARM Linux reports user `bkpt #0` as SIGTRAP on some kernels and
     * SIGILL on this one — accept either, then verify the trap PC. */
    if (sig != 5 && sig != 4)
        goto out_restore;
    *why = "getregs_failed";
    if (ptrace_call(PTRACE_GETREGS, pid, 0, (long)&r) != 0)
        goto out_restore;
    if (r.r[15] != trap_addr && r.r[15] != trap_addr + 4u) {
        log_kv("A7R4_INJ_ERR", "wrong_trap_pc", r.r[15]);
        *why = "wrong_trap_pc";
        goto out_restore;
    }

    (void)ptrace_call(PTRACE_SETREGS, pid, 0, (long)&saved);
    {
        struct k_regs chk;
        if (ptrace_call(PTRACE_GETREGS, pid, 0, (long)&chk) == 0) {
            if (memcmp(&chk, &saved, sizeof(saved)) != 0)
                log_msg("A7R4_INJ_WARN", "regs_restore_mismatch");
        }
    }
    (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
    *why = "ok";
    return 0;

out_restore:
    (void)ptrace_call(PTRACE_SETREGS, pid, 0, (long)&saved);
    (void)ptrace_call(PTRACE_DETACH, pid, 0, 0);
    return -1;
}

/* ------------------------------------------------------------------ */
/* dlopen stub construction                                            */
/* ------------------------------------------------------------------ */

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static uint32_t get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* ARM stub at stub_addr:
 *   ldr r0, =path; mov r1,#2; ldr r3,=dlopen; blx r3;
 *   r4 = res; [r4]=handle; [r4+4]=0; if (r0==0) [r4+4]=dlerror();
 *   bkpt #0    (trap at stub_addr + 0x34)
 * path string at stub_addr + 0x100, results at stub_addr + 0x200. */
static uint32_t build_stub(uint8_t *blob, uint32_t stub_addr,
                           uint32_t dlopen_addr, uint32_t dlerror_addr,
                           const char *path)
{
    int plen = slen(path);
    uint32_t path_addr = stub_addr + 0x100u;
    uint32_t res_addr = stub_addr + 0x200u;

    (void)memset(blob, 0, INJ_STUB_SIZE);
    put_u32(blob + 0x00, 0xE59F0038u); /* ldr r0, [pc, #0x38] -> 0x40 */
    put_u32(blob + 0x04, 0xE3A01002u); /* mov r1, #2 (RTLD_NOW) */
    put_u32(blob + 0x08, 0xE59F3034u); /* ldr r3, [pc, #0x34] -> 0x44 */
    put_u32(blob + 0x0c, 0xE12FFF33u); /* blx r3 */
    put_u32(blob + 0x10, 0xE59F4030u); /* ldr r4, [pc, #0x30] -> 0x48 */
    put_u32(blob + 0x14, 0xE5840000u); /* str r0, [r4] */
    put_u32(blob + 0x18, 0xE3A01000u); /* mov r1, #0 */
    put_u32(blob + 0x1c, 0xE5841004u); /* str r1, [r4, #4] */
    put_u32(blob + 0x20, 0xE3500000u); /* cmp r0, #0 */
    put_u32(blob + 0x24, 0x1A000002u); /* bne 0x34 */
    put_u32(blob + 0x28, 0xE59F301Cu); /* ldr r3, [pc, #0x1c] -> 0x4c */
    put_u32(blob + 0x2c, 0xE12FFF33u); /* blx r3 (dlerror) */
    put_u32(blob + 0x30, 0xE5840004u); /* str r0, [r4, #4] */
    put_u32(blob + 0x34, 0xE1200070u); /* bkpt #0 */
    put_u32(blob + 0x40, path_addr);
    put_u32(blob + 0x44, dlopen_addr);
    put_u32(blob + 0x48, res_addr);
    put_u32(blob + 0x4c, dlerror_addr);

    if (plen > 0x100 - 1)
        plen = 0x100 - 1;
    {
        int i;
        for (i = 0; i < plen; i++)
            blob[0x100 + i] = (uint8_t)path[i];
        blob[0x100 + plen] = 0;
    }
    return stub_addr + 0x34u;
}

/* ------------------------------------------------------------------ */
/* entry                                                               */
/* ------------------------------------------------------------------ */

int inj_main(int argc, char **argv)
{
    const char *target;
    long mypid = sys0(SYS_getpid);
    int pid = 0, maps_len = 0;
    uint32_t deadline, libc_base = 0, libdl_base = 0;
    uint32_t svc_addr, dlopen_addr, dlerror_addr;
    uint32_t svc_word = 0;
    long rc;
    uint32_t alloc_base = 0;
    uint32_t stub_addr, res_addr, trap_addr;
    uint8_t blob[INJ_STUB_SIZE];
    const char *why = "ok";

    target = (argc > 1 && argv[1] && argv[1][0]) ? argv[1] : DEFAULT_LOADER;

    log_reset();
    log_s("A7R4_INJ_START pid=");
    log_u32((uint32_t)(mypid > 0 ? mypid : 0));
    log_s(" target=");
    log_s(target);
    log_flush();

    if (!file_exists(target)) {
        log_msg("A7R4_INJ_ERR", "target_so_missing");
        return 2;
    }

    /* 1. locate im.elf and wait for its runtime libraries */
    deadline = now_sec() + WAIT_TIMEOUT_SEC;
    for (;;) {
        int found_pid = find_im_pid();
        if (found_pid > 0) {
            if (read_maps(found_pid, &maps_len) == 0 && maps_len > 0) {
                if (contains(g_maps, maps_len, target)) {
                    log_kv("A7R4_INJ_ALREADY_LOADED", "pid", (uint32_t)found_pid);
                    log_kv("A7R4_INJ_DONE", "rc", 0);
                    return 0;
                }
                if (contains(g_maps, maps_len, LIBC_SUFFIX) &&
                    contains(g_maps, maps_len, LIBDL_SUFFIX) &&
                    contains(g_maps, maps_len, LIBFSYS_SUFFIX) &&
                    contains(g_maps, maps_len, LIBVIEW_SUFFIX)) {
                    pid = found_pid;
                    break;
                }
            }
        }
        if (now_sec() >= deadline) {
            log_msg("A7R4_INJ_ERR", "timeout_waiting_im_elf_or_libs");
            return 2;
        }
        sleep_ms(100);
    }

    log_kv("A7R4_INJ_IM_PID", "pid", (uint32_t)pid);

    libc_base = maps_rx_base(g_maps, maps_len, LIBC_SUFFIX);
    libdl_base = maps_rx_base(g_maps, maps_len, LIBDL_SUFFIX);
    if (libc_base == 0 || libdl_base == 0) {
        log_msg("A7R4_INJ_ERR", "maps_rx_base_missing");
        return 3;
    }
    svc_addr = libc_base + OFF_LIBC_SVC;
    dlopen_addr = libdl_base + OFF_LIBDL_DLOPEN;
    dlerror_addr = libdl_base + OFF_LIBDL_DLERROR;

    if (mem_read_bytes(pid, svc_addr, &svc_word, 4) != 0) {
        log_msg("A7R4_INJ_ERR", "svc_word_read_failed");
        return 3;
    }
    if (svc_word != 0xEF000000u) {
        log_kv("A7R4_INJ_ERR", "svc_word_bad", svc_word);
        return 3;
    }
    log_reset();
    log_s("A7R4_INJ_SYMS libc=");
    log_hex(libc_base);
    log_s(" svc=");
    log_hex(svc_addr);
    log_s(" libdl=");
    log_hex(libdl_base);
    log_s(" dlopen=");
    log_hex(dlopen_addr);
    log_s(" dlerror=");
    log_hex(dlerror_addr);
    log_flush();

    /* 2. remote mmap2(0, 64K, RWX, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0) */
    rc = remote_syscall(pid, svc_addr, 192,
                        0u, INJ_MMAP_LEN, 7u, 0x22u, 0xFFFFFFFFu, 0u, &why);
    alloc_base = (uint32_t)rc;
    if (rc < 0 || (alloc_base & 0xFFFu) != 0u || alloc_base >= 0xBF000000u) {
        log_reset();
        log_s("A7R4_INJ_ERR mmap_failed rc=");
        log_hex((uint32_t)rc);
        log_s(" why=");
        log_s(why);
        log_flush();
        return 4;
    }
    log_kv("A7R4_INJ_MMAP", "base", alloc_base);

    /* 3. write dlopen stub + path into the temporary page */
    stub_addr = alloc_base;
    res_addr = stub_addr + 0x200u;
    trap_addr = build_stub(blob, stub_addr, dlopen_addr, dlerror_addr, target);

    if (mem_write_bytes(pid, stub_addr, blob, (int)INJ_STUB_SIZE) != 0) {
        log_msg("A7R4_INJ_WARN", "proc_mem_write_failed");
        goto fail_munmap;
    }

    /* 4. remote cacheflush(page, page+4K, 0) */
    rc = remote_syscall(pid, svc_addr, 0xF0002,
                        stub_addr, stub_addr + 0x1000u, 0u, 0u, 0u, 0u, &why);
    if (rc != 0) {
        log_reset();
        log_s("A7R4_INJ_ERR cacheflush_failed rc=");
        log_hex((uint32_t)rc);
        log_s(" why=");
        log_s(why);
        log_flush();
        goto fail_munmap;
    }
    log_msg("A7R4_INJ_CFLUSH", "ok");

    /* 5. execute the stub inside im.elf */
    if (remote_run_stub(pid, stub_addr, stub_addr + INJ_STACK_TOP_OFF, trap_addr, &why) != 0) {
        uint8_t rres[8];
        (void)memset(rres, 0, sizeof(rres));
        (void)mem_read_bytes(pid, res_addr, rres, 8);
        log_reset();
        log_s("A7R4_INJ_ERR stub_run_failed why=");
        log_s(why);
        log_s(" wret=");
        log_hex((uint32_t)g_wait_ret);
        log_s(" wst=");
        log_hex(g_wait_status);
        log_s(" res0=");
        log_hex(get_u32(rres));
        log_s(" res4=");
        log_hex(get_u32(rres + 4));
        log_flush();
        goto fail_munmap;
    }

    /* 6. read back handle + dlerror */
    {
        uint8_t res[8];
        uint32_t handle, derr;
        (void)memset(res, 0, sizeof(res));
        if (mem_read_bytes(pid, res_addr, res, 8) != 0) {
            log_msg("A7R4_INJ_ERR", "result_read_failed");
            goto fail_munmap;
        }
        handle = get_u32(res);
        derr = get_u32(res + 4);
        log_reset();
        log_s("A7R4_INJ_DLOPEN handle=");
        log_hex(handle);
        log_s(" dlerror=");
        log_hex(derr);
        log_flush();
        if (handle == 0u) {
            log_msg("A7R4_INJ_ERR", "dlopen_returned_null");
            goto fail_munmap;
        }
    }

    /* 7. munmap the temporary page */
    rc = remote_syscall(pid, svc_addr, 91, alloc_base, INJ_MMAP_LEN, 0u, 0u, 0u, 0u, &why);
    log_kv("A7R4_INJ_MUNMAP", "rc", (uint32_t)rc);
    log_kv("A7R4_INJ_DONE", "rc", 0);
    return 0;

fail_munmap:
    (void)remote_syscall(pid, svc_addr, 91, alloc_base, INJ_MMAP_LEN, 0u, 0u, 0u, 0u, &why);
    log_msg("A7R4_INJ_DONE", "rc=1");
    return 1;
}

__attribute__((naked)) void _start(void)
{
    __asm__ volatile(
        "ldr r0, [sp]\n\t"       /* argc */
        "add r1, sp, #4\n\t"     /* argv */
        "bl inj_main\n\t"
        "mov r7, #248\n\t"       /* SYS_exit_group */
        "svc #0\n\t"
    );
}
