#ifndef A7R4_SYS_H
#define A7R4_SYS_H

#include <stddef.h>
#include <stdint.h>

/* ARM Linux EABI syscall numbers */
#define A7R4_SYS_READ          3
#define A7R4_SYS_WRITE         4
#define A7R4_SYS_OPEN          5
#define A7R4_SYS_CLOSE         6
#define A7R4_SYS_UNLINK        10
#define A7R4_SYS_MMAP2         192
#define A7R4_SYS_MUNMAP        91
#define A7R4_SYS_NANOSLEEP     162
#define A7R4_SYS_CLOCK_GETTIME 263
#define A7R4_SYS_FUTEX         240

#define A7R4_FUTEX_WAIT_PRIV   128
#define A7R4_FUTEX_WAKE_PRIV   129

#define A7R4_O_RDONLY          0
#define A7R4_O_WRONLY          1
#define A7R4_O_RDWR            2
#define A7R4_O_CREAT           0100
#define A7R4_O_TRUNC           01000
#define A7R4_O_APPEND          02000
#define A7R4_O_SYNC            0x00101000 /* O_DSYNC (0x1000) | __O_SYNC (0x100000) on ARM Linux 3.0 */
#define A7R4_O_RDWR_SYNC       (A7R4_O_RDWR | A7R4_O_SYNC)

#define A7R4_PROT_READ         1
#define A7R4_PROT_WRITE        2
#define A7R4_MAP_SHARED        1

#define A7R4_CLOCK_MONOTONIC   1

struct a7r4_timespec32 {
    int tv_sec;
    int tv_nsec;
};

long a7r4_sys2(long nr, long a1, long a2);
long a7r4_sys3(long nr, long a1, long a2, long a3);
long a7r4_sys4(long nr, long a1, long a2, long a3, long a4, long a5, long a6);

int  a7r4_open(const char *path, int flags, int mode);
int  a7r4_close(int fd);
long a7r4_read(int fd, void *buf, size_t n);
long a7r4_write(int fd, const void *buf, size_t n);
void a7r4_unlink(const char *path);
int  a7r4_file_exists(const char *path);

void *a7r4_mmap2(void *addr, size_t len, int prot, int flags, int fd, unsigned long pgoff);
int   a7r4_munmap(void *addr, size_t len);
void  a7r4_nanosleep_ms(unsigned ms);
unsigned a7r4_now_ms(void);
void  a7r4_futex_wait(volatile unsigned *addr, unsigned expected, unsigned timeout_ms);
void  a7r4_futex_wake(volatile unsigned *addr);
void  a7r4_futex_wake_all(volatile unsigned *addr);

static inline void a7r4_dsb(void)
{
    __asm__ volatile("dsb" ::: "memory");
}

/* Process verification and /proc/self/maps safety table */
int  a7r4_comm_is_im(void);
void a7r4_maps_reload(void);
unsigned a7r4_maps_last_len(void);
int a7r4_maps_was_truncated(void);
unsigned long a7r4_mod_base(const char *needle);
int  a7r4_pm_readable(const void *p, unsigned len);
int  a7r4_pm_writable(const void *p, unsigned len);

/* Simple freestanding logger -> /tmp_bt/... (no stdio/libc PLT calls) */
void a7r4_log_init(const char *path);
void a7r4_log_str(const char *s);
void a7r4_log_hex(const char *prefix, unsigned long v);

int a7r4_bytes_eq(const char *a, const char *b, unsigned n);
int a7r4_str_has(const char *s, const char *needle);

#endif /* A7R4_SYS_H */
