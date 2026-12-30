/*
 * a7r4_preload_probe.c — Step 0/1 ultra-minimal freestanding LD_PRELOAD probe
 * for Sony ILCE-7RM4 (FW 1.20).
 *
 * SAFETY DESIGN:
 *   - 0 undefined symbols, 0 DT_NEEDED, 0 heap allocation, 0 threads, 0 hooks.
 *   - Raw ARM EABI Linux syscalls ONLY.
 *   - Reads /proc/self/cmdline on load: if NOT "bsa_server" (and not our Step-0
 *     RAM test binary "/tmp_bt/preload_test_target"), returns immediately in
 *     ~10 microseconds with ZERO side effects.
 *   - When triggered by bsa_server, ONLY appends one timestamp/PID log line to
 *     /tmp_bt/preload_probe.log — does NOT touch im.elf or any camera memory!
 */
#include <stdint.h>

#define SYS_read          3
#define SYS_write         4
#define SYS_open          5
#define SYS_close         6
#define SYS_getpid        20
#define SYS_clock_gettime 263

#define O_RDONLY          0
#define O_WRONLY          1
#define O_CREAT           0100
#define O_APPEND          02000
#define CLOCK_MONOTONIC   1

struct probe_timespec {
    long tv_sec;
    long tv_nsec;
};

static inline long sys1(long n, long a0)
{
    register long r7 __asm__("r7") = n;
    register long r0 __asm__("r0") = a0;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r7) : "memory");
    return r0;
}

static inline long sys2(long n, long a0, long a1)
{
    register long r7 __asm__("r7") = n;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r7), "r"(r1) : "memory");
    return r0;
}

static inline long sys3(long n, long a0, long a1, long a2)
{
    register long r7 __asm__("r7") = n;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r7), "r"(r1), "r"(r2) : "memory");
    return r0;
}

static int contains_sub(const char *hay, int hlen, const char *needle)
{
    int i, j;
    for (i = 0; i < hlen; i++) {
        for (j = 0; needle[j] != '\0'; j++) {
            if (i + j >= hlen || hay[i + j] != needle[j])
                break;
        }
        if (needle[j] == '\0')
            return 1;
    }
    return 0;
}

static int append_str(char *dst, int pos, int cap, const char *s)
{
    while (*s && pos < cap)
        dst[pos++] = *s++;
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
        /* Avoid libgcc __aeabi_uidivmod */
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

__attribute__((constructor, visibility("default")))
static void a7r4_preload_probe_init(void)
{
    char cmd[128];
    int fd, n, i;
    int is_bsa, is_test;

    fd = (int)sys3(SYS_open, (long)"/proc/self/cmdline", O_RDONLY, 0);
    if (fd < 0)
        return;
    n = (int)sys3(SYS_read, fd, (long)cmd, (long)(sizeof(cmd) - 1u));
    (void)sys1(SYS_close, fd);
    if (n <= 0)
        return;
    for (i = 0; i < n; i++) {
        if (cmd[i] == '\0')
            cmd[i] = ' ';
    }
    cmd[n] = '\0';

    is_bsa  = contains_sub(cmd, n, "bsa_server");
    is_test = contains_sub(cmd, n, "preload_test_target");
    if (!is_bsa && !is_test)
        return;

    /* Target matched: append ONE diagnostic line to /tmp_bt/preload_probe.log */
    {
        char line[192];
        int p = 0;
        long pid = sys1(SYS_getpid, 0);
        struct probe_timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = 0;
        (void)sys2(SYS_clock_gettime, CLOCK_MONOTONIC, (long)&ts);

        p = append_str(line, p, (int)sizeof(line) - 2, "PRELOAD_PROBE_HIT tag=");
        p = append_str(line, p, (int)sizeof(line) - 2, is_bsa ? "bsa" : "ram_test");
        p = append_str(line, p, (int)sizeof(line) - 2, " pid=");
        p = append_u32(line, p, (int)sizeof(line) - 2, (uint32_t)(pid > 0 ? pid : 0));
        p = append_str(line, p, (int)sizeof(line) - 2, " up_s=");
        p = append_u32(line, p, (int)sizeof(line) - 2, (uint32_t)(ts.tv_sec > 0 ? ts.tv_sec : 0));
        p = append_str(line, p, (int)sizeof(line) - 2, " cmd=");
        for (i = 0; i < n && i < 80 && p < (int)sizeof(line) - 2; i++)
            line[p++] = cmd[i];
        line[p++] = '\n';

        fd = (int)sys3(SYS_open, (long)"/tmp_bt/preload_probe.log",
                       O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd >= 0) {
            (void)sys3(SYS_write, fd, (long)line, p);
            (void)sys1(SYS_close, fd);
        }
    }
}
