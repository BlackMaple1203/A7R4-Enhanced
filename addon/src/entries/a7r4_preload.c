/*
 * a7r4_preload.c — Production bsa_server-only /etc/ld.so.preload trigger for
 * Sony ILCE-7RM4 (FW 1.20).
 *
 * SAFETY DESIGN:
 *   - ZERO external dependencies: 0 DT_NEEDED, 0 undefined symbols, no DT_RELCOUNT.
 *   - Raw ARM EABI Linux syscalls ONLY (no libc/malloc/stdio/pthreads).
 *   - Strict process whitelist via /proc/self/comm ONLY (never inspects argv, so
 *     `pidof bsa_server` is NOT matched):
 *       * Any process other than `bsa_server` (including launch_shell.elf,
 *         bootin.elf, im.elf, ash, busybox, USB Service Mode, updater) returns
 *         immediately in ~10 microseconds with ZERO side effects.
 *   - On `bsa_server` (runs ONLY when Bluetooth is ON / Airplane Mode OFF):
 *       1) Checks /tmp_bt/preload_off absent and both /tmp/a7r4_inj and
 *          /tmp/a7r4_sd_loader.so exist.
 *       2) Expands /tmp_bt from default 1024k to 16M via MS_REMOUNT.
 *       3) Atomically creates /tmp_bt/preload_done (O_CREAT|O_EXCL, once/boot).
 *       4) Double-forks and immediately execve()'s:
 *              /tmp/a7r4_inj /tmp/a7r4_sd_loader.so
 *          so bsa_server returns in ~1 ms with zero zombies, and
 *          /usr/bin/startBTCore.sh's `pidof bsa_server` loop only ever sees
 *          the single real bsa_server PID.
 */
#include <stdint.h>

#define SYS_fork          2
#define SYS_read          3
#define SYS_write         4
#define SYS_open          5
#define SYS_close         6
#define SYS_execve        11
#define SYS_getpid        20
#define SYS_mount         21
#define SYS_dup2          63
#define SYS_setsid        66
#define SYS_wait4         114
#define SYS_exit_group    248
#define SYS_clock_gettime 263

#define O_RDONLY          0
#define O_WRONLY          1
#define O_RDWR            2
#define O_CREAT           0100
#define O_EXCL            0200
#define O_APPEND          02000

#define MS_REMOUNT        0x20UL
#define CLOCK_MONOTONIC   1

#define PROD_HELPER       "/tmp/a7r4_inj"
#define PROD_LOADER       "/tmp/a7r4_sd_loader.so"
#define TEST_HELPER       "/tmp_bt/a7r4_inj"
#define TEST_LOADER       "/tmp_bt/a7r4_sd_loader.so"

struct pl_timespec32 {
    long tv_sec;
    long tv_nsec;
};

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

static int comm_eq(const char *buf, int n, const char *want, int wlen)
{
    int i;
    if (n != wlen && !(n == wlen + 1 && buf[wlen] == '\n'))
        return 0;
    for (i = 0; i < wlen; i++) {
        if (buf[i] != want[i])
            return 0;
    }
    return 1;
}

static int file_exists(const char *path)
{
    int fd = (int)sys3(SYS_open, (long)path, O_RDONLY, 0);
    if (fd < 0)
        return 0;
    (void)sys1(SYS_close, fd);
    return 1;
}

static int append_str(char *dst, int pos, int cap, const char *s)
{
    while (*s && pos < cap)
        dst[pos++] = *s++;
    return pos;
}

static int append_hex(char *dst, int pos, int cap, uint32_t v)
{
    static const char hx[] = "0123456789abcdef";
    int i;
    pos = append_str(dst, pos, cap, "0x");
    for (i = 28; i >= 0 && pos < cap; i -= 4)
        dst[pos++] = hx[(v >> (unsigned)i) & 0xfu];
    return pos;
}

static int append_u32(char *dst, int pos, int cap, uint32_t v)
{
    char tmp[12];
    int n = 0;
    if (v == 0u) {
        if (pos < cap) dst[pos++] = '0';
        return pos;
    }
    while (v > 0u && n < 12) {
        uint32_t q = 0u, rem = v;
        while (rem >= 100000000u) { rem -= 100000000u; q += 10000000u; }
        while (rem >= 10000000u)  { rem -= 10000000u;  q += 1000000u;  }
        while (rem >= 1000000u)   { rem -= 1000000u;   q += 100000u;   }
        while (rem >= 100000u)    { rem -= 100000u;    q += 10000u;    }
        while (rem >= 10000u)     { rem -= 10000u;     q += 1000u;     }
        while (rem >= 1000u)      { rem -= 1000u;      q += 100u;      }
        while (rem >= 100u)       { rem -= 100u;       q += 10u;       }
        while (rem >= 10u)        { rem -= 10u;        q += 1u;        }
        tmp[n++] = (char)('0' + rem);
        v = q;
    }
    while (n > 0 && pos < cap)
        dst[pos++] = tmp[--n];
    return pos;
}

static void log_trigger(const char *tag, const char *helper, long remount_rc)
{
    char line[192];
    int p = 0, fd;
    long pid = sys0(SYS_getpid);
    struct pl_timespec32 ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 0;
    (void)sys2(SYS_clock_gettime, CLOCK_MONOTONIC, (long)&ts);

    p = append_str(line, p, (int)sizeof(line) - 2, "PRELOAD_TRIG tag=");
    p = append_str(line, p, (int)sizeof(line) - 2, tag);
    p = append_str(line, p, (int)sizeof(line) - 2, " pid=");
    p = append_u32(line, p, (int)sizeof(line) - 2, (uint32_t)(pid > 0 ? pid : 0));
    p = append_str(line, p, (int)sizeof(line) - 2, " up_s=");
    p = append_u32(line, p, (int)sizeof(line) - 2, (uint32_t)(ts.tv_sec > 0 ? ts.tv_sec : 0));
    p = append_str(line, p, (int)sizeof(line) - 2, " remount=");
    p = append_hex(line, p, (int)sizeof(line) - 2, (uint32_t)remount_rc);
    p = append_str(line, p, (int)sizeof(line) - 2, " exec=");
    p = append_str(line, p, (int)sizeof(line) - 2, helper);
    line[p++] = '\n';

    fd = (int)sys3(SYS_open, (long)"/tmp_bt/a7r4_preload.log",
                   O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        (void)sys3(SYS_write, fd, (long)line, p);
        (void)sys1(SYS_close, fd);
    }
}

__attribute__((constructor, visibility("default")))
static void a7r4_preload_init(void)
{
    char comm[32];
    int fd, n;
    int is_bsa, is_test;
    const char *helper;
    const char *loader;
    long mrc, pid1, pid2;

    fd = (int)sys3(SYS_open, (long)"/proc/self/comm", O_RDONLY, 0);
    if (fd < 0)
        return;
    n = (int)sys3(SYS_read, fd, (long)comm, (long)(sizeof(comm) - 1u));
    (void)sys1(SYS_close, fd);
    if (n <= 0)
        return;

    is_bsa  = comm_eq(comm, n, "bsa_server", 10);
    is_test = comm_eq(comm, n, "a7r4_bt_test", 12);
    if (!is_bsa && !is_test)
        return;

    if (file_exists("/tmp_bt/preload_off"))
        return;

    helper = is_bsa ? PROD_HELPER : TEST_HELPER;
    loader = is_bsa ? PROD_LOADER : TEST_LOADER;
    if (!file_exists(helper) || !file_exists(loader))
        return;

    /* Expand /tmp_bt from default 1024k to 16M before staging payload */
    mrc = sys5(SYS_mount, 0, (long)"/tmp_bt", 0, (long)MS_REMOUNT, (long)"size=16M");

    if (is_bsa) {
        int lock_fd = (int)sys3(SYS_open, (long)"/tmp_bt/preload_done",
                                O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (lock_fd < 0)
            return;
        (void)sys1(SYS_close, lock_fd);
    }

    log_trigger(is_bsa ? "bsa" : "ram_test", helper, mrc);

    pid1 = sys0(SYS_fork);
    if (pid1 < 0)
        return;
    if (pid1 > 0) {
        int st = 0;
        (void)sys4(SYS_wait4, pid1, (long)&st, 0, 0);
        return;
    }

    pid2 = sys0(SYS_fork);
    if (pid2 != 0)
        (void)sys1(SYS_exit_group, 0);

    (void)sys0(SYS_setsid);
    {
        int dn = (int)sys3(SYS_open, (long)"/dev/null", O_RDWR, 0);
        if (dn >= 0) {
            (void)sys2(SYS_dup2, dn, 0);
            (void)sys2(SYS_dup2, dn, 1);
            (void)sys2(SYS_dup2, dn, 2);
            if (dn > 2)
                (void)sys1(SYS_close, dn);
        }
    }
    {
        const char *argv[3];
        const char *envp[1] = { 0 };
        argv[0] = helper;
        argv[1] = loader;
        argv[2] = 0;
        (void)sys3(SYS_execve, (long)helper, (long)argv, (long)envp);
    }
    (void)sys1(SYS_exit_group, 127);
}
