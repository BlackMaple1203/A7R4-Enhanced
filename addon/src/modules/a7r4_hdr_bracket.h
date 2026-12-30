#ifndef A7R4_HDR_BRACKET_H
#define A7R4_HDR_BRACKET_H

/* A7R4 HDR 多重曝光包围模块（纯内存、免触碰三脚架防抖、支持 EV 补偿 & M 档快门步进） */

enum {
    A7R4_HDR_METHOD_EV      = 0, /* EV 曝光补偿（A/S/P/M+AutoISO，±5 EV，A 档锁光圈） */
    A7R4_HDR_METHOD_SHUTTER = 1, /* M 档快门步进（纯 M/S 档，突破 ±5 EV，锁光圈与 ISO） */
    A7R4_HDR_METHOD_COUNT   = 2
};

enum {
    A7R4_HDR_ORDER_DARK_BRIGHT = 0, /* 暗 → 中 → 亮 */
    A7R4_HDR_ORDER_ZERO_FIRST  = 1, /* 中 → 暗 → 亮 */
    A7R4_HDR_ORDER_COUNT       = 2
};

#define A7R4_HDR_COUNT_NUM  4  /* 3 / 5 / 7 / 9 张 */
#define A7R4_HDR_STEP_NUM   9  /* 0.3 / 0.7 / 1.0 / 1.3 / 1.7 / 2.0 / 2.3 / 2.7 / 3.0 EV */
#define A7R4_HDR_DELAY_NUM  4  /* 0 / 2 / 5 / 10 秒 */

/* 调光方式 */
int  a7r4_hdr_get_method(void);
void a7r4_hdr_set_method(int m);

/* 拍摄张数（索引 0..3 -> 3/5/7/9 张） */
int  a7r4_hdr_get_count_idx(void);
void a7r4_hdr_set_count_idx(int idx);
int  a7r4_hdr_target_count(void);

/* EV 步长（索引 0..6 -> 0.7..3.0 EV） */
int  a7r4_hdr_get_step_idx(void);
void a7r4_hdr_set_step_idx(int idx);

/* 拍摄顺序 */
int  a7r4_hdr_get_order(void);
void a7r4_hdr_set_order(int order);

/* 开拍延迟（索引 0..3 -> 0/2/5/10 秒） */
int  a7r4_hdr_get_delay_idx(void);
void a7r4_hdr_set_delay_idx(int idx);
int  a7r4_hdr_delay_sec(void);

/* 菜单文案查询 */
const char *a7r4_hdr_method_label(int m);
const char *a7r4_hdr_count_label(int idx);
const char *a7r4_hdr_step_label(int idx);
const char *a7r4_hdr_order_label(int order);
const char *a7r4_hdr_delay_label(int idx);

/* 运行控制与状态 */
int  a7r4_hdr_is_running(void);
int  a7r4_hdr_shots_done(void);
void a7r4_hdr_start(void);
void a7r4_hdr_stop(void);
void a7r4_hdr_reset(void);

/* 后台 15ms 状态机推进 */
void a7r4_hdr_tick(void);

/* 由相机主输入线程（a7r4_input.c 的 osal_rcv 钩子）代跑 viewUnified2 模型接口 */
void a7r4_hdr_main_tick(void);

/* 由输入钩子调用：运行期间按下机身 MENU 键时拦截事件并触发安全还原停止 */
int  a7r4_hdr_on_input_key(unsigned key_code, unsigned status);

#endif /* A7R4_HDR_BRACKET_H */
