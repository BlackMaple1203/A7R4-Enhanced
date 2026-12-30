#include "a7r4_af_timer.h"
#include "a7r4_focus_bracket.h"
#include "a7r4_input.h"
#include "a7r4_menu_touch.h"
#include "a7r4_shutter_sfx.h"
#include "a7r4_sys.h"

/* A7R4 v1.20 OSAL QID_INPUT_MAIN (0x007a0020) 远程快门键码
 * 实机 libObj.so 键码表 @ 0x14248d4 / 0x14248dc 验证：
 *   0x1a00000d = KEY_REMOTE_S1（半按对焦）
 *   0x1a00000e = KEY_REMOTE_S2（全按快门） */
#define AFT_KEY_S1              0x1a00000du
#define AFT_KEY_S2              0x1a00000eu

#define AFT_EXIT_WAIT_MS        350u   /* 等二级确认弹窗收起后再自动按 MENU */
#define AFT_EXIT_RETRY_MS       700u   /* 首次自动 MENU 未退时重试间隔 */
#define AFT_EXIT_FALLBACK_MS    3500u  /* 兜底超时 */
#define AFT_POST_EXIT_MS        350u   /* 退出菜单后等待实时取景稳定 */
#define AFT_S2_MIN_HOLD_MS      60u    /* 确认触发快门后的最小 S2 保持时长 */
#define AFT_S2_MAX_HOLD_MS      350u   /* 未收到快门回调时的 S2 最长按住时长 */
#define AFT_S2_RELEASE_GAP_MS   250u   /* 间隔单拍松开 S2 后到下次触发的最小间隔 */
#define AFT_BURST_PROBE_MS      320u   /* 持续连拍首张后等待原生连拍出第 2 张的探测窗口 */
#define AFT_BURST_POST_SHOT_MS  40u    /* 重触发连拍：确认出图后短暂保持再松 S2 */
#define AFT_BURST_RECYCLE_MS    60u    /* 重触发连拍：S2 松开到再次按下的间隔（S1 始终保持） */
#define AFT_BURST_STALL_MS      1200u  /* 单次按住 S2 超过该时长无出图则重试一次 */
#define AFT_FINISH_GAP_MS       100u   /* S2 松开后等待一小段再松开 S1 */

static const int g_delay_secs[A7R4_AFT_DELAY_NUM] = {
    1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 90, 120
};
static const char *const g_delay_labels[A7R4_AFT_DELAY_NUM] = {
    "1 秒", "2 秒", "3 秒", "5 秒", "8 秒", "10 秒", "15 秒",
    "20 秒", "30 秒", "45 秒", "60 秒", "90 秒", "120 秒"
};

static const int g_interval_secs[A7R4_AFT_INTERVAL_NUM] = {
    1, 2, 3, 5, 8, 10, 15, 20, 30, 60
};
static const char *const g_interval_labels[A7R4_AFT_INTERVAL_NUM] = {
    "1 秒", "2 秒", "3 秒", "5 秒", "8 秒", "10 秒", "15 秒",
    "20 秒", "30 秒", "60 秒"
};

static const int g_target_counts[A7R4_AFT_COUNT_NUM] = {
    1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 100
};
static const char *const g_count_labels[A7R4_AFT_COUNT_NUM] = {
    "1 张", "2 张", "3 张", "5 张", "8 张", "10 张",
    "15 张", "20 张", "30 张", "50 张", "100 张"
};

static const int g_dur_secs[A7R4_AFT_DUR_NUM] = {
    1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 120, 300
};
static const char *const g_dur_labels[A7R4_AFT_DUR_NUM] = {
    "1 秒", "2 秒", "3 秒", "5 秒", "8 秒", "10 秒", "15 秒",
    "20 秒", "30 秒", "45 秒", "60 秒", "120 秒", "300 秒"
};

/* 用户配置参数（默认值：间隔单拍 / 延迟5秒 / 间隔3秒 / 按张数停 / 10张 / 时长5秒） */
static volatile int g_aft_mode         = A7R4_AFT_MODE_INTERVAL;
static volatile int g_aft_delay_idx    = 3; /* 5 秒 */
static volatile int g_aft_interval_idx = 2; /* 3 秒 */
static volatile int g_aft_stop_mode    = A7R4_AFT_STOP_COUNT;
static volatile int g_aft_count_idx    = 5; /* 10 张 */
static volatile int g_aft_dur_idx      = 3; /* 5 秒 */

/* 运行态 */
static volatile int g_aft_running;
static volatile int g_aft_done;
static volatile int g_aft_abort_armed;
static volatile int g_aft_abort_req;
static volatile int g_aft_swallow_menu_up;

enum {
    ST_IDLE = 0,
    ST_EXIT_MENU,      /* 等待/自动退出设置菜单回到拍摄界面 */
    ST_POST_EXIT,      /* 退回拍摄界面后短暂稳定 */
    ST_DELAY,          /* S1 持续半按对焦，倒计时等待首张延迟 */
    ST_INT_S2_DOWN,    /* 间隔单拍：S2 按下，等触发/释放 */
    ST_INT_WAIT,       /* 间隔单拍：S2 已松开、S1 仍保持，等下一张间隔 */
    ST_BURST_HOLD,     /* 持续连拍：S1 + S2 同时保持 */
    ST_BURST_RECYCLE,  /* 持续连拍：远程键单触发回退——保持 S1 不松，短松 S2 再按 */
    ST_FINISH          /* S2 已松开，短暂等待后松开 S1 收尾 */
};

static int      g_st = ST_IDLE;
static unsigned g_st_t0;
static unsigned g_shoot_t0;
static unsigned g_shot_start_ms;
static unsigned g_shot_base;
static unsigned g_pre_shot_cnt;
static int      g_pulse_done;
static int      g_burst_native;
static int      g_burst_retrig;
static int      g_burst_hold_shots;
static int      g_burst_last_cnt;
static unsigned g_burst_last_ms;
static int      g_held_s1;
static int      g_held_s2;
static int      g_had_menu_track;
static int      g_menu_sent;
static unsigned g_menu_sent_ms;

static void aft_ev(unsigned key, unsigned press)
{
    int rc = a7r4_input_send_ev(key, press, 0u);
    if (rc != 0)
        a7r4_log_hex("A7R4_AFT_EVFAIL=", ((unsigned long)(key & 0xffffu) << 16) | (press & 0xffu));
}

int a7r4_aft_get_mode(void)
{
    int v = g_aft_mode;
    return (v == A7R4_AFT_MODE_BURST) ? A7R4_AFT_MODE_BURST : A7R4_AFT_MODE_INTERVAL;
}

void a7r4_aft_set_mode(int m)
{
    if (g_aft_running)
        return;
    g_aft_mode = (m == A7R4_AFT_MODE_BURST) ? A7R4_AFT_MODE_BURST : A7R4_AFT_MODE_INTERVAL;
    a7r4_log_hex("A7R4_AFT_SET_MODE=", (unsigned long)g_aft_mode);
}

int a7r4_aft_get_delay_idx(void)
{
    int v = g_aft_delay_idx;
    if (v < 0 || v >= A7R4_AFT_DELAY_NUM)
        v = 3;
    return v;
}

void a7r4_aft_set_delay_idx(int idx)
{
    if (g_aft_running)
        return;
    if (idx < 0)
        idx = 0;
    if (idx >= A7R4_AFT_DELAY_NUM)
        idx = A7R4_AFT_DELAY_NUM - 1;
    g_aft_delay_idx = idx;
    a7r4_log_hex("A7R4_AFT_SET_DELAY=", (unsigned long)g_delay_secs[idx]);
}

int a7r4_aft_delay_sec(void)
{
    return g_delay_secs[a7r4_aft_get_delay_idx()];
}

int a7r4_aft_get_interval_idx(void)
{
    int v = g_aft_interval_idx;
    if (v < 0 || v >= A7R4_AFT_INTERVAL_NUM)
        v = 2;
    return v;
}

void a7r4_aft_set_interval_idx(int idx)
{
    if (g_aft_running)
        return;
    if (idx < 0)
        idx = 0;
    if (idx >= A7R4_AFT_INTERVAL_NUM)
        idx = A7R4_AFT_INTERVAL_NUM - 1;
    g_aft_interval_idx = idx;
    a7r4_log_hex("A7R4_AFT_SET_INTV=", (unsigned long)g_interval_secs[idx]);
}

int a7r4_aft_interval_sec(void)
{
    return g_interval_secs[a7r4_aft_get_interval_idx()];
}

int a7r4_aft_get_stop_mode(void)
{
    int v = g_aft_stop_mode;
    if (v < 0 || v >= A7R4_AFT_STOP_MODE_COUNT)
        v = A7R4_AFT_STOP_COUNT;
    return v;
}

void a7r4_aft_set_stop_mode(int sm)
{
    if (g_aft_running)
        return;
    if (sm < 0 || sm >= A7R4_AFT_STOP_MODE_COUNT)
        sm = A7R4_AFT_STOP_COUNT;
    g_aft_stop_mode = sm;
    a7r4_log_hex("A7R4_AFT_SET_SMODE=", (unsigned long)sm);
}

int a7r4_aft_get_stopval_idx(void)
{
    int sm = a7r4_aft_get_stop_mode();
    if (sm == A7R4_AFT_STOP_COUNT) {
        int v = g_aft_count_idx;
        if (v < 0 || v >= A7R4_AFT_COUNT_NUM)
            v = 5;
        return v;
    }
    if (sm == A7R4_AFT_STOP_SECS) {
        int v = g_aft_dur_idx;
        if (v < 0 || v >= A7R4_AFT_DUR_NUM)
            v = 3;
        return v;
    }
    return 0;
}

void a7r4_aft_set_stopval_idx(int idx)
{
    int sm;
    if (g_aft_running)
        return;
    sm = a7r4_aft_get_stop_mode();
    if (sm == A7R4_AFT_STOP_COUNT) {
        if (idx < 0)
            idx = 0;
        if (idx >= A7R4_AFT_COUNT_NUM)
            idx = A7R4_AFT_COUNT_NUM - 1;
        g_aft_count_idx = idx;
        a7r4_log_hex("A7R4_AFT_SET_CNT=", (unsigned long)g_target_counts[idx]);
    } else if (sm == A7R4_AFT_STOP_SECS) {
        if (idx < 0)
            idx = 0;
        if (idx >= A7R4_AFT_DUR_NUM)
            idx = A7R4_AFT_DUR_NUM - 1;
        g_aft_dur_idx = idx;
        a7r4_log_hex("A7R4_AFT_SET_DUR=", (unsigned long)g_dur_secs[idx]);
    }
}

int a7r4_aft_stopval_visible_count(void)
{
    int sm = a7r4_aft_get_stop_mode();
    if (sm == A7R4_AFT_STOP_COUNT)
        return A7R4_AFT_COUNT_NUM;
    if (sm == A7R4_AFT_STOP_SECS)
        return A7R4_AFT_DUR_NUM;
    return 2;
}

int a7r4_aft_target_count(void)
{
    int v = g_aft_count_idx;
    if (v < 0 || v >= A7R4_AFT_COUNT_NUM)
        v = 5;
    return g_target_counts[v];
}

int a7r4_aft_target_dur_sec(void)
{
    int v = g_aft_dur_idx;
    if (v < 0 || v >= A7R4_AFT_DUR_NUM)
        v = 3;
    return g_dur_secs[v];
}

int a7r4_aft_is_running(void)
{
    return g_aft_running ? 1 : 0;
}

int a7r4_aft_shots_done(void)
{
    int v = g_aft_done;
    return (v < 0) ? 0 : v;
}

extern void a7r4_hdr_stop(void) __attribute__((weak));

void a7r4_aft_start(void)
{
    if (g_aft_running)
        return;
    /* 与焦点包围、HDR 包围互斥，避免同时抢占 S1/S2 */
    if (a7r4_fbr_is_running())
        a7r4_fbr_stop();
    if (a7r4_hdr_stop)
        a7r4_hdr_stop();

    g_aft_done = 0;
    g_pulse_done = 0;
    g_held_s1 = 0;
    g_held_s2 = 0;
    g_aft_abort_armed = 0;
    g_aft_abort_req = 0;
    g_aft_swallow_menu_up = 0;
    g_had_menu_track = a7r4_menu_touch_menu_open();
    g_menu_sent = 0;
    g_menu_sent_ms = 0u;
    g_st = ST_EXIT_MENU;
    g_st_t0 = a7r4_now_ms();
    a7r4_dsb();
    g_aft_running = 1;
    a7r4_dsb();

    a7r4_log_str("A7R4_AFT_START\n");
    a7r4_log_hex("A7R4_AFT_CFG=",
                 ((unsigned long)a7r4_aft_get_mode() << 24) |
                 ((unsigned long)a7r4_aft_get_stop_mode() << 16) |
                 ((unsigned long)a7r4_aft_delay_sec() << 8) |
                 (unsigned long)(a7r4_aft_interval_sec() & 0xff));
}

void a7r4_aft_stop(void)
{
    int was_running = g_aft_running;
    g_aft_abort_armed = 0;
    g_aft_abort_req = 0;
    a7r4_dsb();
    if (g_held_s2) {
        aft_ev(AFT_KEY_S2, 0u);
        g_held_s2 = 0;
    }
    if (g_held_s1) {
        aft_ev(AFT_KEY_S1, 0u);
        g_held_s1 = 0;
    }
    g_st = ST_IDLE;
    g_aft_running = 0;
    a7r4_dsb();
    if (was_running)
        a7r4_log_hex("A7R4_AFT_STOP=", (unsigned long)g_aft_done);
}

void a7r4_aft_reset(void)
{
    if (g_aft_running)
        return;
    g_aft_mode         = A7R4_AFT_MODE_INTERVAL;
    g_aft_delay_idx    = 3;
    g_aft_interval_idx = 2;
    g_aft_stop_mode    = A7R4_AFT_STOP_COUNT;
    g_aft_count_idx    = 5;
    g_aft_dur_idx      = 3;
    g_aft_done         = 0;
}

int a7r4_aft_on_input_key(unsigned key_code, unsigned status)
{
    if (key_code != A7R4_KEY_MENU)
        return 0;

    if (g_aft_abort_armed && g_aft_running) {
        if (status == 1u) {
            g_aft_abort_armed = 0;
            g_aft_swallow_menu_up = 1;
            a7r4_dsb();
            g_aft_abort_req = 1;
            a7r4_dsb();
            return 1;
        }
    }
    if (g_aft_swallow_menu_up) {
        if (status == 0u) {
            g_aft_swallow_menu_up = 0;
            a7r4_dsb();
        }
        return 1;
    }
    return 0;
}

void a7r4_aft_tick(void)
{
    unsigned now;

    if (g_aft_abort_req) {
        g_aft_abort_req = 0;
        a7r4_dsb();
        a7r4_log_hex("A7R4_AFT_ABORT_MENU=", (unsigned long)g_aft_done);
        a7r4_aft_stop();
        return;
    }

    if (!g_aft_running)
        return;

    now = a7r4_now_ms();
    switch (g_st) {
    case ST_EXIT_MENU:
        if (g_had_menu_track) {
            if (!a7r4_menu_touch_menu_open()) {
                g_st = ST_POST_EXIT;
                g_st_t0 = now;
            } else if (g_menu_sent == 0 && (unsigned)(now - g_st_t0) >= AFT_EXIT_WAIT_MS) {
                a7r4_input_send_key_click(A7R4_KEY_MENU, 25u);
                g_menu_sent = 1;
                g_menu_sent_ms = now;
                a7r4_log_str("A7R4_AFT_AUTO_EXIT_MENU\n");
            } else if (g_menu_sent == 1 && (unsigned)(now - g_menu_sent_ms) >= AFT_EXIT_RETRY_MS) {
                a7r4_input_send_key_click(A7R4_KEY_MENU, 25u);
                g_menu_sent = 2;
                g_menu_sent_ms = now;
            } else if ((unsigned)(now - g_st_t0) >= AFT_EXIT_FALLBACK_MS) {
                g_st = ST_POST_EXIT;
                g_st_t0 = now;
            }
        } else {
            if ((unsigned)(now - g_st_t0) >= 3000u) {
                g_st = ST_POST_EXIT;
                g_st_t0 = now;
            }
        }
        break;

    case ST_POST_EXIT:
        if ((unsigned)(now - g_st_t0) >= AFT_POST_EXIT_MS) {
            g_aft_abort_req = 0;
            g_aft_swallow_menu_up = 0;
            a7r4_dsb();
            g_aft_abort_armed = 1;
            a7r4_dsb();
            aft_ev(AFT_KEY_S1, 1u);
            g_held_s1 = 1;
            g_st_t0 = now;
            g_st = ST_DELAY;
            a7r4_log_hex("A7R4_AFT_S1_HOLD_SEC=", (unsigned long)a7r4_aft_delay_sec());
        }
        break;

    case ST_DELAY: {
        unsigned delay_ms = (unsigned)a7r4_aft_delay_sec() * 1000u;
        if ((unsigned)(now - g_st_t0) >= delay_ms) {
            g_shoot_t0 = now;
            g_shot_base = a7r4_shutter_sfx_shot_count();
            g_pulse_done = 0;
            g_aft_done = 0;
            if (a7r4_aft_get_mode() == A7R4_AFT_MODE_BURST) {
                g_burst_native = 0;
                g_burst_retrig = 0;
                g_burst_hold_shots = 0;
                g_burst_last_cnt = 0;
                g_burst_last_ms = now;
                aft_ev(AFT_KEY_S2, 1u);
                g_held_s2 = 1;
                g_st_t0 = now;
                g_st = ST_BURST_HOLD;
                a7r4_log_hex("A7R4_AFT_BURST_ON=", (unsigned long)g_shot_base);
            } else {
                g_shot_start_ms = now;
                g_pre_shot_cnt = g_shot_base;
                aft_ev(AFT_KEY_S2, 1u);
                g_held_s2 = 1;
                g_st_t0 = now;
                g_st = ST_INT_S2_DOWN;
                a7r4_log_hex("A7R4_AFT_INT_S2=", 1UL);
            }
        }
        break;
    }

    case ST_INT_S2_DOWN: {
        unsigned cur_cnt = a7r4_shutter_sfx_shot_count();
        unsigned held_ms = (unsigned)(now - g_st_t0);
        int fired = (cur_cnt != g_pre_shot_cnt);
        if ((fired && held_ms >= AFT_S2_MIN_HOLD_MS) || held_ms >= AFT_S2_MAX_HOLD_MS) {
            int real_shots, sm;
            aft_ev(AFT_KEY_S2, 0u);
            g_held_s2 = 0;
            g_pulse_done++;
            real_shots = (int)(cur_cnt - g_shot_base);
            g_aft_done = (real_shots > g_pulse_done) ? real_shots : g_pulse_done;
            a7r4_log_hex("A7R4_AFT_INT_DONE=",
                         ((unsigned long)(unsigned)real_shots << 16) |
                         ((unsigned long)(unsigned)g_pulse_done & 0xffffu));

            sm = a7r4_aft_get_stop_mode();
            if (sm == A7R4_AFT_STOP_COUNT && g_aft_done >= a7r4_aft_target_count()) {
                g_st_t0 = now;
                g_st = ST_FINISH;
            } else if (sm == A7R4_AFT_STOP_SECS &&
                       (unsigned)(now - g_shoot_t0) >= (unsigned)a7r4_aft_target_dur_sec() * 1000u) {
                g_st_t0 = now;
                g_st = ST_FINISH;
            } else {
                g_st_t0 = now;
                g_st = ST_INT_WAIT;
            }
        }
        break;
    }

    case ST_INT_WAIT: {
        int sm = a7r4_aft_get_stop_mode();
        int real_shots = (int)(a7r4_shutter_sfx_shot_count() - g_shot_base);
        if (real_shots > g_aft_done)
            g_aft_done = real_shots;

        if (sm == A7R4_AFT_STOP_COUNT && g_aft_done >= a7r4_aft_target_count()) {
            g_st_t0 = now;
            g_st = ST_FINISH;
            break;
        }
        if (sm == A7R4_AFT_STOP_SECS &&
            (unsigned)(now - g_shoot_t0) >= (unsigned)a7r4_aft_target_dur_sec() * 1000u) {
            g_st_t0 = now;
            g_st = ST_FINISH;
            break;
        }
        if ((unsigned)(now - g_shot_start_ms) >= (unsigned)a7r4_aft_interval_sec() * 1000u &&
            (unsigned)(now - g_st_t0) >= AFT_S2_RELEASE_GAP_MS) {
            g_shot_start_ms = now;
            g_pre_shot_cnt = a7r4_shutter_sfx_shot_count();
            aft_ev(AFT_KEY_S2, 1u);
            g_held_s2 = 1;
            g_st_t0 = now;
            g_st = ST_INT_S2_DOWN;
            a7r4_log_hex("A7R4_AFT_INT_S2=", (unsigned long)(g_pulse_done + 1));
        }
        break;
    }

    case ST_BURST_HOLD: {
        int sm = a7r4_aft_get_stop_mode();
        int real_shots = (int)(a7r4_shutter_sfx_shot_count() - g_shot_base);
        if (real_shots > g_burst_last_cnt) {
            int delta = real_shots - g_burst_last_cnt;
            g_burst_last_cnt = real_shots;
            g_burst_last_ms = now;
            g_burst_hold_shots += delta;
            if (!g_burst_native && g_burst_hold_shots >= 2) {
                g_burst_native = 1;
                a7r4_log_hex("A7R4_AFT_BURST_NATIVE=", (unsigned long)real_shots);
            }
        }
        g_aft_done = real_shots;

        if (sm == A7R4_AFT_STOP_SECS) {
            unsigned dur_ms = (unsigned)a7r4_aft_target_dur_sec() * 1000u;
            if ((unsigned)(now - g_shoot_t0) >= dur_ms) {
                aft_ev(AFT_KEY_S2, 0u);
                g_held_s2 = 0;
                g_st_t0 = now;
                g_st = ST_FINISH;
                a7r4_log_hex("A7R4_AFT_BURST_STOP_SEC=", (unsigned long)real_shots);
                break;
            }
        } else if (sm == A7R4_AFT_STOP_COUNT) {
            if (real_shots >= a7r4_aft_target_count()) {
                aft_ev(AFT_KEY_S2, 0u);
                g_held_s2 = 0;
                g_st_t0 = now;
                g_st = ST_FINISH;
                a7r4_log_hex("A7R4_AFT_BURST_STOP_CNT=", (unsigned long)real_shots);
                break;
            }
        }

        /* 若原生按住 S2 未自动连发（如远程键仅上升沿触发或机身在单拍档），
         * 则在保持 S1=1 半按对焦的前提下快速松按 S2 持续连拍。 */
        if (!g_burst_native) {
            int need_recycle = 0;
            if (g_burst_hold_shots >= 1) {
                unsigned wait_ms = g_burst_retrig ? AFT_BURST_POST_SHOT_MS : AFT_BURST_PROBE_MS;
                if ((unsigned)(now - g_burst_last_ms) >= wait_ms) {
                    if (!g_burst_retrig) {
                        g_burst_retrig = 1;
                        a7r4_log_hex("A7R4_AFT_BURST_RETRIG=", (unsigned long)real_shots);
                    }
                    need_recycle = 1;
                }
            } else if ((unsigned)(now - g_st_t0) >= AFT_BURST_STALL_MS) {
                need_recycle = 1;
            }
            if (need_recycle) {
                aft_ev(AFT_KEY_S2, 0u);
                g_held_s2 = 0;
                g_st_t0 = now;
                g_st = ST_BURST_RECYCLE;
            }
        }
        break;
    }

    case ST_BURST_RECYCLE: {
        int sm = a7r4_aft_get_stop_mode();
        int real_shots = (int)(a7r4_shutter_sfx_shot_count() - g_shot_base);
        if (real_shots > g_burst_last_cnt) {
            g_burst_last_cnt = real_shots;
            g_burst_last_ms = now;
        }
        g_aft_done = real_shots;

        if (sm == A7R4_AFT_STOP_SECS &&
            (unsigned)(now - g_shoot_t0) >= (unsigned)a7r4_aft_target_dur_sec() * 1000u) {
            g_st_t0 = now;
            g_st = ST_FINISH;
            a7r4_log_hex("A7R4_AFT_BURST_STOP_SEC=", (unsigned long)real_shots);
            break;
        }
        if (sm == A7R4_AFT_STOP_COUNT && real_shots >= a7r4_aft_target_count()) {
            g_st_t0 = now;
            g_st = ST_FINISH;
            a7r4_log_hex("A7R4_AFT_BURST_STOP_CNT=", (unsigned long)real_shots);
            break;
        }
        if ((unsigned)(now - g_st_t0) >= AFT_BURST_RECYCLE_MS) {
            g_burst_hold_shots = 0;
            g_burst_last_ms = now;
            aft_ev(AFT_KEY_S2, 1u);
            g_held_s2 = 1;
            g_st_t0 = now;
            g_st = ST_BURST_HOLD;
        }
        break;
    }

    case ST_FINISH:
        if ((unsigned)(now - g_st_t0) >= AFT_FINISH_GAP_MS) {
            g_aft_abort_armed = 0;
            a7r4_dsb();
            if (g_held_s2) {
                aft_ev(AFT_KEY_S2, 0u);
                g_held_s2 = 0;
            }
            if (g_held_s1) {
                aft_ev(AFT_KEY_S1, 0u);
                g_held_s1 = 0;
            }
            g_st = ST_IDLE;
            g_aft_running = 0;
            a7r4_dsb();
            a7r4_log_hex("A7R4_AFT_FINISH=", (unsigned long)g_aft_done);
        }
        break;

    default:
        a7r4_aft_stop();
        break;
    }
}

const char *a7r4_aft_mode_name(int m)
{
    return (m == A7R4_AFT_MODE_BURST) ? "持续连拍" : "间隔单拍";
}

const char *a7r4_aft_stop_mode_name(int sm)
{
    if (sm == A7R4_AFT_STOP_SECS)
        return "按秒数停";
    if (sm == A7R4_AFT_STOP_MANUAL)
        return "手动停止";
    return "按张数停";
}

const char *a7r4_aft_delay_label(int idx)
{
    if (idx < 0 || idx >= A7R4_AFT_DELAY_NUM)
        return g_delay_labels[3];
    return g_delay_labels[idx];
}

const char *a7r4_aft_interval_label(int idx)
{
    if (idx < 0 || idx >= A7R4_AFT_INTERVAL_NUM)
        return g_interval_labels[2];
    return g_interval_labels[idx];
}

const char *a7r4_aft_stopval_label(int idx)
{
    int sm = a7r4_aft_get_stop_mode();
    if (sm == A7R4_AFT_STOP_COUNT) {
        if (idx < 0 || idx >= A7R4_AFT_COUNT_NUM)
            return g_count_labels[0];
        return g_count_labels[idx];
    }
    if (sm == A7R4_AFT_STOP_SECS) {
        if (idx < 0 || idx >= A7R4_AFT_DUR_NUM)
            return g_dur_labels[0];
        return g_dur_labels[idx];
    }
    return "按 MENU 停";
}
