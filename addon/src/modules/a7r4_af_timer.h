#ifndef A7R4_AF_TIMER_H
#define A7R4_AF_TIMER_H

/*
 * 持续半按对焦定时/连拍模块（AF-Hold Timer / Burst Shooting）
 *
 * 工作流：
 *   点击「开始」→ 自动退回拍摄界面 → 立即保持半按快门 S1 (0x1a00000d) 持续自动对焦 →
 *   等待用户设定的首张延迟秒数 → 保持 S1 不松，按设定执行：
 *     - 间隔单拍：按设定间隔反复触发 S2 (0x1a00000e)
 *     - 持续连拍：按住 S2 持续连拍（需机身处于连拍驱动模式）
 *   停止条件支持三选一：按张数停 / 按秒数停 / 手动停止。
 *   运行期间随时按机身 MENU 键即可立即急停并释放 S2 / S1。
 */

#define A7R4_AFT_MODE_INTERVAL      0
#define A7R4_AFT_MODE_BURST         1
#define A7R4_AFT_MODE_COUNT         2

#define A7R4_AFT_STOP_COUNT         0
#define A7R4_AFT_STOP_SECS          1
#define A7R4_AFT_STOP_MANUAL        2
#define A7R4_AFT_STOP_MODE_COUNT    3

#define A7R4_AFT_DELAY_NUM          13
#define A7R4_AFT_INTERVAL_NUM       10
#define A7R4_AFT_COUNT_NUM          11
#define A7R4_AFT_DUR_NUM            13
#define A7R4_AFT_STOPVAL_MAX        13

int  a7r4_aft_get_mode(void);
void a7r4_aft_set_mode(int m);

int  a7r4_aft_get_delay_idx(void);
void a7r4_aft_set_delay_idx(int idx);
int  a7r4_aft_delay_sec(void);

int  a7r4_aft_get_interval_idx(void);
void a7r4_aft_set_interval_idx(int idx);
int  a7r4_aft_interval_sec(void);

int  a7r4_aft_get_stop_mode(void);
void a7r4_aft_set_stop_mode(int sm);

int  a7r4_aft_get_stopval_idx(void);
void a7r4_aft_set_stopval_idx(int idx);
int  a7r4_aft_stopval_visible_count(void);
int  a7r4_aft_target_count(void);
int  a7r4_aft_target_dur_sec(void);

int  a7r4_aft_is_running(void);
int  a7r4_aft_shots_done(void);
void a7r4_aft_start(void);
void a7r4_aft_stop(void);
void a7r4_aft_reset(void);
void a7r4_aft_tick(void);

/* 输入线程钩子：运行期间拦截物理 MENU 键作为急停键（返回 1 表示吞掉该按键消息） */
int  a7r4_aft_on_input_key(unsigned key_code, unsigned status);

const char *a7r4_aft_mode_name(int m);
const char *a7r4_aft_stop_mode_name(int sm);
const char *a7r4_aft_delay_label(int idx);
const char *a7r4_aft_interval_label(int idx);
const char *a7r4_aft_stopval_label(int idx);

#endif /* A7R4_AF_TIMER_H */
