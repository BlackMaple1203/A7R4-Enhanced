#include "a7r4_hdr_bracket.h"
#include "a7r4_input.h"
#include "a7r4_menu_touch.h"
#include "a7r4_shutter_sfx.h"
#include "a7r4_sys.h"

/*
 * A7R4 FW 1.20 HDR 多重曝光包围模块
 *
 * 1. EV 曝光补偿模式（推荐 A/S/P/M+AutoISO）：
 *    - 通过相机主输入线程（a7r4_hdr_main_tick）调用 viewUnified2.so 模型接口：
 *      getExposureBias (0x4ea3f5) / getEvStep (0x564555)
 *      requestModelExecute(0xb, 0x2e, { 0x1af: evStep, 0x1ac: bias, 0x1a9: mode })
 *    - 不调用 BackupManager::Bkup_Write，零 Flash 写入；
 *    - 首帧自动回读 getExposureBias() 验证 0x1a9 参数（依次尝试 2 -> 0 -> 1），
 *      若仍无效则自动回退到远程键 KEY_REMOTE_EXP_COMP_PLUS/MINUS (0x1a000004/03)。
 *
 * 2. M 档快门步进模式（纯 M/S 档，突破 ±5 EV 上限）：
 *    - 通过相机主输入线程调用 CmnViewModelWrpCameraShutter：
 *      getShutterSpeed (0x55deed) / getShutterSpeedDenom (0x55df37)
 *      requestModelExecute(0xb, 0x2c, { 0x1a8: ±1 })
 *    - 首步自动比对 (num1/den1) vs (num0/den0) 自校准增亮/变暗方向；
 *    - 每步回读真实快门分子/分母，自动检测 1/8000s / 30" 边界并防止误入 BULB 门；
 *    - 拍摄结束或按 MENU 急停时精确还原原始曝光参数。
 *
 * 3. 长曝光自适应等待：
 *    - 每张快门触发前实时读取 (num, den) 计算物理曝光时间 exp_ms，
 *      保证暗帧快拍、+3/+6 EV 长曝光帧绝不被提前打断或带拍切参数。
 */

/* 已实机校验的 A7R4 v1.20 libObj.so 远程键码（OSAL QID_INPUT_MAIN = 0x007a0020） */
#define HDR_KEY_EXP_MINUS       0x1a000003u /* KEY_REMOTE_EXP_COMP_MINUS */
#define HDR_KEY_EXP_PLUS        0x1a000004u /* KEY_REMOTE_EXP_COMP_PLUS */
#define HDR_KEY_S1              0x1a00000du /* KEY_REMOTE_S1（半按对焦） */
#define HDR_KEY_S2              0x1a00000eu /* KEY_REMOTE_S2（全按快门） */
#define HDR_KEY_SS_MINUS        0x1a00000fu /* KEY_REMOTE_SS_MINUS */
#define HDR_KEY_SS_PLUS         0x1a000010u /* KEY_REMOTE_SS_PLUS */

/* 已反汇编校验的 A7R4 FW 1.20 viewUnified2.so 内部地址 */
#define VU2_STUB_NEW            0x174cb8UL  /* _Znwj (ARM PLT) */
#define VU2_STUB_PL_CTOR        0x179d98UL  /* ParamList::ParamList(unsigned) (ARM PLT) */
#define VU2_STUB_PL_ADD         0x1792a8UL  /* ParamList::add(ulong, ParamBase*) (ARM PLT) */
#define VU2_FN_PARAMINT_CTR     0x17e6a9UL  /* ParamInt::ParamInt(int) (Thumb) */
#define VU2_FN_REQ_EXEC         0x425fd9UL  /* CmnViewModelIfWrapper::requestModelExecute (Thumb) */
#define VU2_FN_GET_EXP_MODE     0x35f351UL  /* CmnViewModelWrpCameraExposureMode::getExposureModeActVal() */
#define VU2_FN_GET_EXP_BIAS     0x4ea3f5UL  /* CmnViewModelWrpCameraExposureBias::getExposureBias() */
#define VU2_FN_GET_BIAS_STEP    0x4ea461UL  /* CmnViewModelWrpCameraExposureBias::getExposureBiasStep() */
#define VU2_FN_GET_SS_NUM       0x55deedUL  /* CmnViewModelWrpCameraShutter::getShutterSpeed() */
#define VU2_FN_GET_SS_DEN       0x55df37UL  /* CmnViewModelWrpCameraShutter::getShutterSpeedDenom() */
#define VU2_FN_GET_EV_STEP      0x564555UL  /* CmnViewModelWrpCameraEvStep::getEvStep() */

/* 时序参数（毫秒） */
#define HDR_EXIT_WAIT_MS        350u   /* 等二次确认弹窗收起再发 MENU */
#define HDR_EXIT_RETRY_MS       700u   /* 首次自动 MENU 未退时重试间隔 */
#define HDR_EXIT_FALLBACK_MS    3500u  /* 退出菜单兜底超时 */
#define HDR_POST_EXIT_MS        450u   /* 退回实时取景后短暂稳定 */
#define HDR_RPC_TIMEOUT_MS      1500u  /* 等待主输入线程执行模型调用的超时 */
#define HDR_EV_SETTLE_MS        220u   /* EV 补偿修改后等待测光稳定 */
#define HDR_SS_STEP_WAIT_MS     85u    /* 单格快门步进后等待模型层更新 */
#define HDR_SS_CAL_WAIT_MS      140u   /* 快门方向探针等待时长 */
#define HDR_SS_SETTLE_MS        200u   /* 快门步进到位后额外稳定 */
#define HDR_RKEY_HOLD_MS        35u    /* 远程步进键按下时长 */
#define HDR_RKEY_GAP_MS         70u    /* 远程步进键松开后间隔 */
#define HDR_S1_HOLD_MS          260u   /* 半按 S1 稳定测光/防抖/对焦 */
#define HDR_S2_HOLD_MS          180u   /* 全按 S2 触发快门 */
#define HDR_SHOT_MIN_FIRED_MS   1100u  /* 已检测到快门触发时的最小等待（不含长曝） */
#define HDR_SHOT_MIN_SILENT_MS  1800u  /* 静音模式无快门音时的最小等待（不含长曝） */
#define HDR_MAX_EXP_MS          35000u /* 单张曝光等待上限（含 30s 长曝） */
#define HDR_ABORT_SETTLE_MS     260u   /* 急停释放快门后再还原曝光的短暂间隔 */
#define HDR_MAX_SHOTS           9

static const int g_hdr_counts[A7R4_HDR_COUNT_NUM] = { 3, 5, 7, 9 };
static const char *const g_hdr_count_labels[A7R4_HDR_COUNT_NUM] = {
    "3 张", "5 张", "7 张", "9 张"
};

/* EV 步长在 1/3 EV（3 格/EV）与 1/2 EV（2 格/EV）下对应的精确档格数 */
static const int g_hdr_step_ticks3[A7R4_HDR_STEP_NUM] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
static const int g_hdr_step_ticks2[A7R4_HDR_STEP_NUM] = { 1, 1, 2, 3, 3, 4, 5, 5, 6 };
static const char *const g_hdr_step_labels[A7R4_HDR_STEP_NUM] = {
    "0.3 EV", "0.7 EV", "1.0 EV", "1.3 EV", "1.7 EV", "2.0 EV", "2.3 EV", "2.7 EV", "3.0 EV"
};

static const int g_hdr_delays[A7R4_HDR_DELAY_NUM] = { 0, 2, 5, 10 };
static const char *const g_hdr_delay_labels[A7R4_HDR_DELAY_NUM] = {
    "0 秒", "2 秒", "5 秒", "10 秒"
};

/* 用户配置（默认：EV 补偿 / 3 张 / 2.0 EV / 暗→中→亮 / 2 秒防抖延迟） */
static volatile int g_hdr_method    = A7R4_HDR_METHOD_EV;
static volatile int g_hdr_count_idx = 0; /* 3 张 */
static volatile int g_hdr_step_idx  = 5; /* 2.0 EV */
static volatile int g_hdr_order     = A7R4_HDR_ORDER_DARK_BRIGHT;
static volatile int g_hdr_delay_idx = 1; /* 2 秒 */

/* 运行态 */
static volatile int g_hdr_running;
static volatile int g_hdr_done;
static volatile int g_hdr_abort_armed;
static volatile int g_hdr_abort_req;
static volatile int g_hdr_swallow_menu_up;

/* 主输入线程 RPC 通道（严格避免从 worker 线程直接调 getModelInfo / requestModelExecute） */
enum {
    RPC_NONE     = 0,
    RPC_SNAPSHOT = 1, /* 读 expMode / evStep / expBias / ssNum / ssDen */
    RPC_SET_BIAS = 2, /* requestModelExecute(0xb, 0x2e, {0x1af, 0x1ac, 0x1a9}) */
    RPC_SHIFT_SS = 3  /* requestModelExecute(0xb, 0x2c, {0x1a8: delta}) */
};

static volatile int g_rpc_cmd;
static volatile int g_rpc_done;
static volatile int g_rpc_rc;
static volatile int g_rpc_arg0;
static volatile int g_rpc_arg1;
static volatile int g_rpc_arg2;
static volatile int g_rpc_expmode;
static volatile int g_rpc_evstep;
static volatile int g_rpc_bias;
static volatile unsigned g_rpc_ss_num;
static volatile unsigned g_rpc_ss_den;

/* 状态机定义 */
enum {
    ST_IDLE = 0,
    ST_EXIT_MENU,
    ST_POST_EXIT,
    ST_INIT_SNAP_WAIT,
    ST_DELAY,
    /* EV 曝光补偿通道 */
    ST_PREP_SHOT,
    ST_EV_SET_RPC,
    ST_EV_SETTLE,
    ST_EV_VERIFY_SNAP,
    ST_EV_RKEY_DOWN,
    ST_EV_RKEY_UP,
    /* M 档快门步进通道 */
    ST_SS_CAL_SEND,
    ST_SS_CAL_WAIT,
    ST_SS_CAL_SNAP,
    ST_SS_CAL_UNDO,
    ST_SS_CAL_UNDO_WAIT,
    ST_SS_STEP_RPC,
    ST_SS_STEP_WAIT,
    ST_SS_STEP_SNAP,
    ST_SS_UNDO_BULB,
    ST_SS_UNDO_BULB_WAIT,
    ST_SS_RKEY_DOWN,
    ST_SS_RKEY_UP,
    ST_SS_SETTLE,
    /* 拍摄单帧 */
    ST_PRE_SHOT_SNAP,
    ST_S1_DOWN,
    ST_S2_DOWN,
    ST_SHOT_WAIT,
    /* 结束/急停还原曝光参数 */
    ST_RESTORE_PREP,
    ST_RESTORE_EV_RPC,
    ST_RESTORE_EV_SETTLE,
    ST_RESTORE_RKEY_DOWN,
    ST_RESTORE_RKEY_UP,
    ST_RESTORE_SS_RPC,
    ST_RESTORE_SS_WAIT,
    ST_RESTORE_SS_SNAP
};

static int      g_st = ST_IDLE;
static unsigned g_st_t0;
static int      g_held_s1;
static int      g_held_s2;
static int      g_had_menu_track;
static int      g_menu_sent;
static unsigned g_menu_sent_ms;

/* 本次拍摄会话快照与进度 */
static int      g_session_method;
static int      g_init_done;
static int      g_aborted;
static int      g_total_shots;
static int      g_cur_shot;
static int      g_ev_step;
static int      g_max_bias;
static int      g_orig_bias;
static int      g_cur_bias;
static int      g_target_bias;
static int      g_offsets[HDR_MAX_SHOTS];

/* EV 写入模式自适应（0x1a9: 2 -> 0 -> 1 -> remote key） */
static int      g_ev_mode_idx;
static int      g_ev_mode_ok;
static int      g_ev_use_remote;
static int      g_rkey_rem;
static unsigned g_rkey_code;

/* 快门步进会话状态 */
static unsigned g_orig_ss_num;
static unsigned g_orig_ss_den;
static unsigned g_cur_ss_num;
static unsigned g_cur_ss_den;
static unsigned g_prev_ss_num;
static unsigned g_prev_ss_den;
static int      g_cur_offset;
static int      g_target_offset;
static int      g_ss_bright_sign; /* +1 表示 delta=+1 变亮(更慢)，-1 表示 delta=-1 变亮 */
static int      g_ss_cal_phase;   /* 0=试+1, 1=试-1, 2=远程键+1, 3=远程键-1 */
static int      g_ss_use_remote;
static int      g_ss_last_delta;
static int      g_ss_last_evdir;
static int      g_restore_budget;

/* 单帧快门计数与长曝光等待 */
static unsigned g_pre_shot_cnt;
static unsigned g_cur_exp_ms;

extern int  a7r4_fbr_is_running(void) __attribute__((weak));
extern void a7r4_fbr_stop(void) __attribute__((weak));
extern int  a7r4_aft_is_running(void) __attribute__((weak));
extern void a7r4_aft_stop(void) __attribute__((weak));

/* 32 位无符号除法（纯整数移位减法，避免 freestanding 下引入 __aeabi_uidiv） */
static unsigned hdr_udiv32(unsigned num, unsigned den)
{
    unsigned q = 0u;
    unsigned r = 0u;
    int i;
    if (den == 0u)
        return 0u;
    for (i = 31; i >= 0; i--) {
        r = (r << 1) | ((num >> i) & 1u);
        if (r >= den) {
            r -= den;
            q |= (1u << i);
        }
    }
    return q;
}

static unsigned hdr_calc_exp_ms(unsigned num, unsigned den)
{
    unsigned ms;
    if (num == 0u || den == 0u)
        return 0u;
    if (num >= 4000000u)
        return HDR_MAX_EXP_MS;
    ms = hdr_udiv32(num * 1000u, den);
    if (ms > HDR_MAX_EXP_MS)
        ms = HDR_MAX_EXP_MS;
    return ms;
}

static int hdr_ss_is_bulb(unsigned num, unsigned den)
{
    if (num == 0u || den == 0u)
        return 1;
    if ((uint64_t)num > (uint64_t)den * 30ULL)
        return 1;
    return 0;
}

/* 比较快门时长：(n1/d1) vs (n0/d0)。返回 >0 表示 n1/d1 更长(更亮)，<0 更短(更暗)，0 相等 */
static int hdr_ss_cmp(unsigned n1, unsigned d1, unsigned n0, unsigned d0)
{
    uint64_t lhs, rhs;
    if (d1 == 0u || d0 == 0u)
        return 0;
    lhs = (uint64_t)n1 * (uint64_t)d0;
    rhs = (uint64_t)n0 * (uint64_t)d1;
    if (lhs > rhs)
        return 1;
    if (lhs < rhs)
        return -1;
    return 0;
}

static void hdr_ev(unsigned key, unsigned press)
{
    int rc = a7r4_input_send_ev(key, press, 0u);
    if (rc != 0)
        a7r4_log_hex("A7R4_HDR_EVFAIL=", ((unsigned long)(key & 0xffffu) << 16) | (press & 0xffu));
}

static void hdr_release_shutter(void)
{
    if (g_held_s2) {
        hdr_ev(HDR_KEY_S2, 0u);
        g_held_s2 = 0;
    }
    if (g_held_s1) {
        hdr_ev(HDR_KEY_S1, 0u);
        g_held_s1 = 0;
    }
}

/* ---------- 以下函数仅由相机主输入线程 a7r4_hdr_main_tick() 调用 ---------- */

static int hdr_vu2_snapshot(void)
{
    unsigned long b = a7r4_mod_base("/viewUnified2.so");
    int (*fn_get_bias)(void);
    int (*fn_get_bstep)(void);
    int (*fn_get_evstep)(void);
    int (*fn_get_mode)(void);
    unsigned (*fn_get_ssn)(void);
    unsigned (*fn_get_ssd)(void);
    int step;

    if (!b)
        return -1;
    fn_get_bias   = (int (*)(void))(b + VU2_FN_GET_EXP_BIAS);
    fn_get_bstep  = (int (*)(void))(b + VU2_FN_GET_BIAS_STEP);
    fn_get_evstep = (int (*)(void))(b + VU2_FN_GET_EV_STEP);
    fn_get_mode   = (int (*)(void))(b + VU2_FN_GET_EXP_MODE);
    fn_get_ssn    = (unsigned (*)(void))(b + VU2_FN_GET_SS_NUM);
    fn_get_ssd    = (unsigned (*)(void))(b + VU2_FN_GET_SS_DEN);

    g_rpc_expmode = fn_get_mode();
    step = fn_get_evstep();
    if (step != 2 && step != 3)
        step = fn_get_bstep();
    if (step != 2 && step != 3)
        step = 3;
    g_rpc_evstep = step;
    g_rpc_bias   = fn_get_bias();
    g_rpc_ss_num = fn_get_ssn();
    g_rpc_ss_den = fn_get_ssd();
    return 0;
}

static int hdr_vu2_set_bias(int bias, int ev_step, int mode_1a9)
{
    unsigned long b = a7r4_mod_base("/viewUnified2.so");
    void *(*pnew)(unsigned);
    void (*pl_ctor)(void *, unsigned);
    void (*pl_add)(void *, unsigned long, void *);
    void (*pint_ctor)(void *, int);
    void (*req_exec)(int, unsigned long, void *);
    void *pl, *p_step, *p_bias, *p_mode;

    if (!b)
        return -1;
    pnew      = (void *(*)(unsigned))(b + VU2_STUB_NEW);
    pl_ctor   = (void (*)(void *, unsigned))(b + VU2_STUB_PL_CTOR);
    pl_add    = (void (*)(void *, unsigned long, void *))(b + VU2_STUB_PL_ADD);
    pint_ctor = (void (*)(void *, int))(b + VU2_FN_PARAMINT_CTR);
    req_exec  = (void (*)(int, unsigned long, void *))(b + VU2_FN_REQ_EXEC);

    pl = pnew(0x14u);
    if (!pl)
        return -2;
    pl_ctor(pl, 0u);

    p_step = pnew(0x14u);
    if (!p_step)
        return -3;
    pint_ctor(p_step, ev_step);
    pl_add(pl, 0x1afUL, p_step);

    p_bias = pnew(0x14u);
    if (!p_bias)
        return -4;
    pint_ctor(p_bias, bias);
    pl_add(pl, 0x1acUL, p_bias);

    p_mode = pnew(0x14u);
    if (!p_mode)
        return -5;
    pint_ctor(p_mode, mode_1a9);
    pl_add(pl, 0x1a9UL, p_mode);

    req_exec(0xb, 0x2eUL, pl);
    return 0;
}

static int hdr_vu2_shift_ss(int delta)
{
    unsigned long b = a7r4_mod_base("/viewUnified2.so");
    void *(*pnew)(unsigned);
    void (*pl_ctor)(void *, unsigned);
    void (*pl_add)(void *, unsigned long, void *);
    void (*pint_ctor)(void *, int);
    void (*req_exec)(int, unsigned long, void *);
    void *pl, *p_delta;

    if (!b)
        return -1;
    pnew      = (void *(*)(unsigned))(b + VU2_STUB_NEW);
    pl_ctor   = (void (*)(void *, unsigned))(b + VU2_STUB_PL_CTOR);
    pl_add    = (void (*)(void *, unsigned long, void *))(b + VU2_STUB_PL_ADD);
    pint_ctor = (void (*)(void *, int))(b + VU2_FN_PARAMINT_CTR);
    req_exec  = (void (*)(int, unsigned long, void *))(b + VU2_FN_REQ_EXEC);

    pl = pnew(0x14u);
    if (!pl)
        return -2;
    pl_ctor(pl, 0u);

    p_delta = pnew(0x14u);
    if (!p_delta)
        return -3;
    pint_ctor(p_delta, delta);
    pl_add(pl, 0x1a8UL, p_delta);

    req_exec(0xb, 0x2cUL, pl);
    return 0;
}

/* 由相机主输入线程（a7r4_input.c 的 nm_osal_rcv_hook）调用 */
void a7r4_hdr_main_tick(void)
{
    int cmd = g_rpc_cmd;
    int rc = -1;
    if (cmd == RPC_NONE)
        return;
    g_rpc_cmd = RPC_NONE;
    a7r4_dsb();
    if (cmd == RPC_SNAPSHOT) {
        rc = hdr_vu2_snapshot();
    } else if (cmd == RPC_SET_BIAS) {
        rc = hdr_vu2_set_bias(g_rpc_arg0, g_rpc_arg1, g_rpc_arg2);
    } else if (cmd == RPC_SHIFT_SS) {
        rc = hdr_vu2_shift_ss(g_rpc_arg0);
    }
    g_rpc_rc = rc;
    a7r4_dsb();
    g_rpc_done = 1;
}

static void hdr_rpc_post(int cmd, int a0, int a1, int a2, unsigned now)
{
    g_rpc_arg0 = a0;
    g_rpc_arg1 = a1;
    g_rpc_arg2 = a2;
    g_rpc_rc   = -99;
    g_rpc_done = 0;
    a7r4_dsb();
    g_rpc_cmd  = cmd;
    a7r4_dsb();
    g_st_t0 = now;
}

static int hdr_ev_mode_val(int idx)
{
    static const int modes[3] = { 2, 0, 1 };
    if (idx < 0 || idx >= 3)
        return 2;
    return modes[idx];
}

static void hdr_build_schedule(void)
{
    int count = g_total_shots;
    int sidx = a7r4_hdr_get_step_idx();
    int step_ticks = (g_ev_step == 2) ? g_hdr_step_ticks2[sidx] : g_hdr_step_ticks3[sidx];
    int half = count / 2;
    int i, k = 0;

    if (a7r4_hdr_get_order() == A7R4_HDR_ORDER_ZERO_FIRST) {
        g_offsets[k++] = 0;
        for (i = -half; i < 0 && k < count; i++)
            g_offsets[k++] = i * step_ticks;
        for (i = 1; i <= half && k < count; i++)
            g_offsets[k++] = i * step_ticks;
    } else {
        for (i = -half; i <= half && k < count; i++)
            g_offsets[k++] = i * step_ticks;
    }
}

static void hdr_finish_now(void)
{
    hdr_release_shutter();
    g_rpc_cmd = RPC_NONE;
    g_hdr_abort_armed = 0;
    g_hdr_abort_req = 0;
    g_hdr_swallow_menu_up = 0;
    g_st = ST_IDLE;
    a7r4_dsb();
    g_hdr_running = 0;
    a7r4_dsb();
    if (g_aborted)
        a7r4_log_hex("A7R4_HDR_ABORTED=", (unsigned long)g_hdr_done);
    else
        a7r4_log_hex("A7R4_HDR_FINISH=", (unsigned long)g_hdr_done);
}

static void hdr_begin_restore(unsigned now)
{
    hdr_release_shutter();
    g_rpc_cmd = RPC_NONE;
    if (!g_init_done) {
        hdr_finish_now();
        return;
    }
    if (g_session_method == A7R4_HDR_METHOD_EV) {
        if (g_cur_bias == g_orig_bias) {
            hdr_finish_now();
            return;
        }
        g_st_t0 = now;
        g_st = ST_RESTORE_PREP;
    } else {
        if (g_ss_bright_sign == 0 || g_cur_offset == 0) {
            hdr_finish_now();
            return;
        }
        g_restore_budget = ((g_cur_offset < 0) ? -g_cur_offset : g_cur_offset) + 4;
        g_st_t0 = now;
        g_st = ST_RESTORE_PREP;
    }
}

static void hdr_start_shot(unsigned now)
{
    g_cur_exp_ms = hdr_calc_exp_ms(g_cur_ss_num, g_cur_ss_den);
    g_pre_shot_cnt = a7r4_shutter_sfx_shot_count();
    a7r4_log_hex("A7R4_HDR_SHOT=",
                 ((unsigned long)(g_cur_shot + 1) << 24) |
                 ((unsigned long)(g_cur_exp_ms & 0xffffffu)));
    hdr_ev(HDR_KEY_S1, 1u);
    g_held_s1 = 1;
    g_st_t0 = now;
    g_st = ST_S1_DOWN;
}

/* ---------- 配置项访问接口 ---------- */

int a7r4_hdr_get_method(void)
{
    return (g_hdr_method == A7R4_HDR_METHOD_SHUTTER) ? A7R4_HDR_METHOD_SHUTTER : A7R4_HDR_METHOD_EV;
}

void a7r4_hdr_set_method(int m)
{
    if (g_hdr_running)
        return;
    g_hdr_method = (m == A7R4_HDR_METHOD_SHUTTER) ? A7R4_HDR_METHOD_SHUTTER : A7R4_HDR_METHOD_EV;
    a7r4_log_hex("A7R4_HDR_SET_METHOD=", (unsigned long)g_hdr_method);
}

int a7r4_hdr_get_count_idx(void)
{
    int v = g_hdr_count_idx;
    if (v < 0 || v >= A7R4_HDR_COUNT_NUM)
        v = 0;
    return v;
}

void a7r4_hdr_set_count_idx(int idx)
{
    if (g_hdr_running)
        return;
    if (idx < 0)
        idx = 0;
    if (idx >= A7R4_HDR_COUNT_NUM)
        idx = A7R4_HDR_COUNT_NUM - 1;
    g_hdr_count_idx = idx;
    a7r4_log_hex("A7R4_HDR_SET_CNT=", (unsigned long)g_hdr_counts[idx]);
}

int a7r4_hdr_target_count(void)
{
    return g_hdr_counts[a7r4_hdr_get_count_idx()];
}

int a7r4_hdr_get_step_idx(void)
{
    int v = g_hdr_step_idx;
    if (v < 0 || v >= A7R4_HDR_STEP_NUM)
        v = 5;
    return v;
}

void a7r4_hdr_set_step_idx(int idx)
{
    if (g_hdr_running)
        return;
    if (idx < 0)
        idx = 0;
    if (idx >= A7R4_HDR_STEP_NUM)
        idx = A7R4_HDR_STEP_NUM - 1;
    g_hdr_step_idx = idx;
    a7r4_log_hex("A7R4_HDR_SET_STEP=", (unsigned long)idx);
}

int a7r4_hdr_get_order(void)
{
    return (g_hdr_order == A7R4_HDR_ORDER_ZERO_FIRST) ? A7R4_HDR_ORDER_ZERO_FIRST : A7R4_HDR_ORDER_DARK_BRIGHT;
}

void a7r4_hdr_set_order(int order)
{
    if (g_hdr_running)
        return;
    g_hdr_order = (order == A7R4_HDR_ORDER_ZERO_FIRST) ? A7R4_HDR_ORDER_ZERO_FIRST : A7R4_HDR_ORDER_DARK_BRIGHT;
    a7r4_log_hex("A7R4_HDR_SET_ORDER=", (unsigned long)g_hdr_order);
}

int a7r4_hdr_get_delay_idx(void)
{
    int v = g_hdr_delay_idx;
    if (v < 0 || v >= A7R4_HDR_DELAY_NUM)
        v = 1;
    return v;
}

void a7r4_hdr_set_delay_idx(int idx)
{
    if (g_hdr_running)
        return;
    if (idx < 0)
        idx = 0;
    if (idx >= A7R4_HDR_DELAY_NUM)
        idx = A7R4_HDR_DELAY_NUM - 1;
    g_hdr_delay_idx = idx;
    a7r4_log_hex("A7R4_HDR_SET_DELAY=", (unsigned long)g_hdr_delays[idx]);
}

int a7r4_hdr_delay_sec(void)
{
    return g_hdr_delays[a7r4_hdr_get_delay_idx()];
}

const char *a7r4_hdr_method_label(int m)
{
    return (m == A7R4_HDR_METHOD_SHUTTER) ? "M 档快门步进" : "EV 曝光补偿";
}

const char *a7r4_hdr_count_label(int idx)
{
    if (idx < 0 || idx >= A7R4_HDR_COUNT_NUM)
        idx = 0;
    return g_hdr_count_labels[idx];
}

const char *a7r4_hdr_step_label(int idx)
{
    if (idx < 0 || idx >= A7R4_HDR_STEP_NUM)
        idx = 5;
    return g_hdr_step_labels[idx];
}

const char *a7r4_hdr_order_label(int order)
{
    return (order == A7R4_HDR_ORDER_ZERO_FIRST) ? "中→暗→亮" : "暗→中→亮";
}

const char *a7r4_hdr_delay_label(int idx)
{
    if (idx < 0 || idx >= A7R4_HDR_DELAY_NUM)
        idx = 1;
    return g_hdr_delay_labels[idx];
}

int a7r4_hdr_is_running(void)
{
    return g_hdr_running ? 1 : 0;
}

int a7r4_hdr_shots_done(void)
{
    int v = g_hdr_done;
    return (v < 0) ? 0 : v;
}

void a7r4_hdr_start(void)
{
    if (g_hdr_running)
        return;
    /* 与焦点包围、对焦定时拍互斥，防止争抢快门与模型队列 */
    if (a7r4_fbr_is_running && a7r4_fbr_is_running())
        a7r4_fbr_stop();
    if (a7r4_aft_is_running && a7r4_aft_is_running())
        a7r4_aft_stop();

    g_session_method = a7r4_hdr_get_method();
    g_total_shots    = a7r4_hdr_target_count();
    g_cur_shot       = 0;
    g_hdr_done       = 0;
    g_init_done      = 0;
    g_aborted        = 0;
    g_held_s1        = 0;
    g_held_s2        = 0;
    g_rpc_cmd        = RPC_NONE;
    g_rpc_done       = 0;
    g_ev_step        = 3;
    g_max_bias       = 15;
    g_orig_bias      = 0;
    g_cur_bias       = 0;
    g_target_bias    = 0;
    g_ev_mode_idx    = 0;
    g_ev_mode_ok     = 0;
    g_ev_use_remote  = 0;
    g_rkey_rem       = 0;
    g_rkey_code      = 0u;
    g_orig_ss_num    = 0u;
    g_orig_ss_den    = 0u;
    g_cur_ss_num     = 0u;
    g_cur_ss_den     = 0u;
    g_cur_offset     = 0;
    g_target_offset  = 0;
    g_ss_bright_sign = 0;
    g_ss_cal_phase   = 0;
    g_ss_use_remote  = 0;
    g_cur_exp_ms     = 0u;

    g_hdr_abort_armed     = 0;
    g_hdr_abort_req       = 0;
    g_hdr_swallow_menu_up = 0;
    g_had_menu_track      = a7r4_menu_touch_menu_open();
    g_menu_sent           = 0;
    g_menu_sent_ms        = 0u;
    g_st                  = ST_EXIT_MENU;
    g_st_t0               = a7r4_now_ms();
    a7r4_dsb();
    g_hdr_running = 1;
    a7r4_dsb();

    a7r4_log_str("A7R4_HDR_START\n");
    a7r4_log_hex("A7R4_HDR_CFG=",
                 ((unsigned long)g_session_method << 24) |
                 ((unsigned long)g_total_shots << 16) |
                 ((unsigned long)a7r4_hdr_get_step_idx() << 8) |
                 ((unsigned long)a7r4_hdr_get_order() << 4) |
                 ((unsigned long)a7r4_hdr_get_delay_idx() & 0x0fu));
}

/* 立即安全停止（供关机/休眠/卸载/功能互斥调用，不阻塞） */
void a7r4_hdr_stop(void)
{
    int done = g_hdr_done;
    int was_running = g_hdr_running;
    hdr_release_shutter();
    g_rpc_cmd             = RPC_NONE;
    g_hdr_abort_armed     = 0;
    g_hdr_abort_req       = 0;
    g_hdr_swallow_menu_up = 0;
    g_st                  = ST_IDLE;
    a7r4_dsb();
    g_hdr_running = 0;
    a7r4_dsb();
    if (was_running)
        a7r4_log_hex("A7R4_HDR_STOP=", (unsigned long)done);
}

void a7r4_hdr_reset(void)
{
    if (g_hdr_running)
        return;
    g_hdr_method    = A7R4_HDR_METHOD_EV;
    g_hdr_count_idx = 0;
    g_hdr_step_idx  = 5;
    g_hdr_order     = A7R4_HDR_ORDER_DARK_BRIGHT;
    g_hdr_delay_idx = 1;
    g_hdr_done      = 0;
}

/* 输入主线程回调：运行中按机身 MENU 键急停并自动还原曝光参数 */
int a7r4_hdr_on_input_key(unsigned key_code, unsigned status)
{
    if (!g_hdr_running) {
        if (g_hdr_swallow_menu_up && key_code == A7R4_KEY_MENU && status == 0u) {
            g_hdr_swallow_menu_up = 0;
            return 1;
        }
        return 0;
    }
    if (!g_hdr_abort_armed)
        return 0;
    if (key_code == A7R4_KEY_MENU) {
        if (status != 0u) {
            g_hdr_abort_req++;
            g_hdr_swallow_menu_up = 1;
            a7r4_dsb();
            a7r4_log_hex("A7R4_HDR_MENU_ABORT=", (unsigned long)g_hdr_done);
        } else {
            g_hdr_swallow_menu_up = 0;
        }
        return 1;
    }
    return 0;
}

/* 后台 15ms 状态机推进 */
void a7r4_hdr_tick(void)
{
    unsigned now;
    if (!g_hdr_running)
        return;
    now = a7r4_now_ms();

    /* 处理机身 MENU 急停：首次按 MENU 安全还原曝光后停止；还原途中再次按 MENU 立即强停 */
    if (g_hdr_abort_req) {
        int in_restore = (g_st >= ST_RESTORE_PREP);
        if (!in_restore) {
            g_aborted = 1;
            g_hdr_abort_req = 0;
            a7r4_dsb();
            hdr_begin_restore(now);
            return;
        } else if (g_hdr_abort_req >= 1) {
            g_aborted = 1;
            hdr_finish_now();
            return;
        }
    }

    switch (g_st) {
    case ST_EXIT_MENU: {
        unsigned elapsed = (unsigned)(now - g_st_t0);
        int menu_open = a7r4_menu_touch_menu_open();
        if (menu_open)
            g_had_menu_track = 1;
        if (g_had_menu_track && !menu_open) {
            g_st_t0 = now;
            g_st = ST_POST_EXIT;
            a7r4_log_hex("A7R4_HDR_MENU_CLOSED=", (unsigned long)elapsed);
            break;
        }
        if (elapsed >= HDR_EXIT_WAIT_MS && !g_menu_sent) {
            if (menu_open) {
                (void)a7r4_input_send_key_click(A7R4_KEY_MENU, 35u);
                g_menu_sent = 1;
                g_menu_sent_ms = now;
                a7r4_log_str("A7R4_HDR_AUTO_MENU=1\n");
            } else {
                g_st_t0 = now;
                g_st = ST_POST_EXIT;
                a7r4_log_str("A7R4_HDR_AUTO_MENU=0\n");
            }
            break;
        }
        if (g_menu_sent == 1 && menu_open &&
            (unsigned)(now - g_menu_sent_ms) >= HDR_EXIT_RETRY_MS) {
            (void)a7r4_input_send_key_click(A7R4_KEY_MENU, 35u);
            g_menu_sent = 2;
            g_menu_sent_ms = now;
            a7r4_log_str("A7R4_HDR_AUTO_MENU=2\n");
            break;
        }
        if (elapsed >= HDR_EXIT_FALLBACK_MS) {
            g_st_t0 = now;
            g_st = ST_POST_EXIT;
            a7r4_log_str("A7R4_HDR_MENU_FALLBACK=1\n");
        }
        break;
    }

    case ST_POST_EXIT:
        if ((unsigned)(now - g_st_t0) >= HDR_POST_EXIT_MS) {
            g_hdr_abort_armed = 1;
            a7r4_dsb();
            hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
            g_st = ST_INIT_SNAP_WAIT;
        }
        break;

    case ST_INIT_SNAP_WAIT:
        if (g_rpc_done) {
            if (g_rpc_rc != 0) {
                a7r4_log_hex("A7R4_HDR_SNAP_FAIL=", (unsigned long)g_rpc_rc);
                hdr_finish_now();
                break;
            }
            g_ev_step     = (g_rpc_evstep == 2) ? 2 : 3;
            g_max_bias    = (g_ev_step == 2) ? 10 : 15;
            g_orig_bias   = g_rpc_bias;
            if (g_orig_bias < -g_max_bias) g_orig_bias = -g_max_bias;
            if (g_orig_bias >  g_max_bias) g_orig_bias =  g_max_bias;
            g_cur_bias    = g_orig_bias;
            g_orig_ss_num = g_rpc_ss_num;
            g_orig_ss_den = g_rpc_ss_den;
            g_cur_ss_num  = g_orig_ss_num;
            g_cur_ss_den  = g_orig_ss_den;
            g_init_done   = 1;
            hdr_build_schedule();

            a7r4_log_hex("A7R4_HDR_INIT=",
                         (((unsigned long)(g_rpc_expmode & 0xff)) << 24) |
                         (((unsigned long)(g_ev_step & 0x0f)) << 20) |
                         (((unsigned long)(g_orig_bias & 0xff)) << 8) |
                         ((unsigned long)(g_total_shots & 0xff)));
            a7r4_log_hex("A7R4_HDR_SS0=",
                         ((unsigned long)(g_orig_ss_num & 0xffffu) << 16) |
                         ((unsigned long)(g_orig_ss_den & 0xffffu)));

            if (g_session_method == A7R4_HDR_METHOD_SHUTTER &&
                hdr_ss_is_bulb(g_orig_ss_num, g_orig_ss_den)) {
                a7r4_log_str("A7R4_HDR_SS_BULB_INIT\n");
                hdr_finish_now();
                break;
            }
            g_st_t0 = now;
            if (a7r4_hdr_delay_sec() > 0)
                g_st = ST_DELAY;
            else
                g_st = ST_PREP_SHOT;
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            a7r4_log_str("A7R4_HDR_INIT_TIMEOUT\n");
            hdr_finish_now();
        }
        break;

    case ST_DELAY: {
        unsigned delay_ms = (unsigned)a7r4_hdr_delay_sec() * 1000u;
        if ((unsigned)(now - g_st_t0) >= delay_ms)
            g_st = ST_PREP_SHOT;
        break;
    }

    /* ---------------- 准备当前帧曝光参数 ---------------- */
    case ST_PREP_SHOT:
        if (g_cur_shot >= g_total_shots) {
            hdr_begin_restore(now);
            break;
        }
        if (g_session_method == A7R4_HDR_METHOD_EV) {
            int want = g_orig_bias + g_offsets[g_cur_shot];
            if (want < -g_max_bias) want = -g_max_bias;
            if (want >  g_max_bias) want =  g_max_bias;
            g_target_bias = want;
            if (g_target_bias == g_cur_bias) {
                hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
                g_st = ST_PRE_SHOT_SNAP;
            } else if (!g_ev_use_remote) {
                hdr_rpc_post(RPC_SET_BIAS, g_target_bias, g_ev_step,
                             hdr_ev_mode_val(g_ev_mode_idx), now);
                g_st = ST_EV_SET_RPC;
            } else {
                int diff = g_target_bias - g_cur_bias;
                g_rkey_code = (diff > 0) ? HDR_KEY_EXP_PLUS : HDR_KEY_EXP_MINUS;
                g_rkey_rem  = (diff > 0) ? diff : -diff;
                hdr_ev(g_rkey_code, 1u);
                g_st_t0 = now;
                g_st = ST_EV_RKEY_DOWN;
            }
        } else {
            /* M 档快门步进模式 */
            g_target_offset = g_offsets[g_cur_shot];
            if (g_ss_bright_sign == 0) {
                /* 首次拍摄前自动探针 1 格校准方向 */
                g_prev_ss_num = g_cur_ss_num;
                g_prev_ss_den = g_cur_ss_den;
                g_ss_cal_phase = 0;
                g_st = ST_SS_CAL_SEND;
                break;
            }
            if (g_cur_offset == g_target_offset) {
                hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
                g_st = ST_PRE_SHOT_SNAP;
            } else {
                int ev_dir = (g_target_offset > g_cur_offset) ? 1 : -1;
                int delta  = ev_dir * g_ss_bright_sign;
                g_prev_ss_num   = g_cur_ss_num;
                g_prev_ss_den   = g_cur_ss_den;
                g_ss_last_evdir = ev_dir;
                g_ss_last_delta = delta;
                if (!g_ss_use_remote) {
                    hdr_rpc_post(RPC_SHIFT_SS, delta, 0, 0, now);
                    g_st = ST_SS_STEP_RPC;
                } else {
                    g_rkey_code = (delta > 0) ? HDR_KEY_SS_PLUS : HDR_KEY_SS_MINUS;
                    hdr_ev(g_rkey_code, 1u);
                    g_st_t0 = now;
                    g_st = ST_SS_RKEY_DOWN;
                }
            }
        }
        break;

    /* ---------------- EV 曝光补偿执行与校验 ---------------- */
    case ST_EV_SET_RPC:
        if (g_rpc_done) {
            g_st_t0 = now;
            g_st = ST_EV_SETTLE;
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            a7r4_log_str("A7R4_HDR_EV_RPC_TMO\n");
            hdr_begin_restore(now);
        }
        break;

    case ST_EV_SETTLE:
        if ((unsigned)(now - g_st_t0) >= HDR_EV_SETTLE_MS) {
            hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
            g_st = ST_EV_VERIFY_SNAP;
        }
        break;

    case ST_EV_VERIFY_SNAP:
        if (g_rpc_done) {
            int got = g_rpc_bias;
            g_cur_ss_num = g_rpc_ss_num;
            g_cur_ss_den = g_rpc_ss_den;
            if (got == g_target_bias || (g_ev_mode_ok && got != g_cur_bias)) {
                if (!g_ev_mode_ok) {
                    g_ev_mode_ok = 1;
                    a7r4_log_hex("A7R4_HDR_EV_MODE_OK=",
                                 (unsigned long)hdr_ev_mode_val(g_ev_mode_idx));
                }
                g_cur_bias = got;
                hdr_start_shot(now);
            } else if (!g_ev_use_remote && !g_ev_mode_ok && g_ev_mode_idx < 2) {
                g_ev_mode_idx++;
                hdr_rpc_post(RPC_SET_BIAS, g_target_bias, g_ev_step,
                             hdr_ev_mode_val(g_ev_mode_idx), now);
                g_st = ST_EV_SET_RPC;
            } else if (!g_ev_use_remote) {
                /* 3 种 0x1a9 值均未生效，自动回退到远程 EV 补偿键 */
                int diff = g_target_bias - g_cur_bias;
                g_ev_use_remote = 1;
                a7r4_log_hex("A7R4_HDR_EV_FALLBACK_RK=", (unsigned long)(got & 0xff));
                g_rkey_code = (diff > 0) ? HDR_KEY_EXP_PLUS : HDR_KEY_EXP_MINUS;
                g_rkey_rem  = (diff > 0) ? diff : -diff;
                hdr_ev(g_rkey_code, 1u);
                g_st_t0 = now;
                g_st = ST_EV_RKEY_DOWN;
            } else {
                if (got != g_cur_bias) {
                    g_cur_bias = got;
                    hdr_start_shot(now);
                } else {
                    /* EV 补偿被锁定（例如纯 M 档手动 ISO 或物理 EV 拨盘未置 0） */
                    a7r4_log_hex("A7R4_HDR_EV_LOCKED=", (unsigned long)(got & 0xff));
                    g_aborted = 1;
                    hdr_begin_restore(now);
                }
            }
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            hdr_start_shot(now);
        }
        break;

    case ST_EV_RKEY_DOWN:
        if ((unsigned)(now - g_st_t0) >= HDR_RKEY_HOLD_MS) {
            hdr_ev(g_rkey_code, 0u);
            g_st_t0 = now;
            g_st = ST_EV_RKEY_UP;
        }
        break;

    case ST_EV_RKEY_UP:
        if ((unsigned)(now - g_st_t0) >= HDR_RKEY_GAP_MS) {
            g_rkey_rem--;
            if (g_rkey_rem > 0) {
                hdr_ev(g_rkey_code, 1u);
                g_st_t0 = now;
                g_st = ST_EV_RKEY_DOWN;
            } else {
                g_st_t0 = now;
                g_st = ST_EV_SETTLE;
            }
        }
        break;

    /* ---------------- M 档快门方向自校准 ---------------- */
    case ST_SS_CAL_SEND: {
        int probe_delta = (g_ss_cal_phase == 0 || g_ss_cal_phase == 2) ? 1 : -1;
        g_ss_last_delta = probe_delta;
        if (g_ss_cal_phase < 2) {
            g_ss_use_remote = 0;
            hdr_rpc_post(RPC_SHIFT_SS, probe_delta, 0, 0, now);
            g_st = ST_SS_CAL_WAIT;
        } else {
            g_ss_use_remote = 1;
            g_rkey_code = (probe_delta > 0) ? HDR_KEY_SS_PLUS : HDR_KEY_SS_MINUS;
            hdr_ev(g_rkey_code, 1u);
            g_st_t0 = now;
            g_st = ST_SS_RKEY_DOWN;
        }
        break;
    }

    case ST_SS_CAL_WAIT:
        if (g_rpc_done) {
            if ((unsigned)(now - g_st_t0) >= HDR_SS_CAL_WAIT_MS) {
                hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
                g_st = ST_SS_CAL_SNAP;
            }
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            a7r4_log_str("A7R4_HDR_SS_CAL_TMO\n");
            hdr_finish_now();
        }
        break;

    case ST_SS_CAL_SNAP:
        if (g_rpc_done) {
            unsigned nn = g_rpc_ss_num;
            unsigned nd = g_rpc_ss_den;
            int probe_delta = g_ss_last_delta;
            if (hdr_ss_is_bulb(nn, nd)) {
                /* 探针步入 BULB：说明 probe_delta 是变亮(更慢)方向，立即回退 1 格 */
                g_ss_bright_sign = probe_delta;
                a7r4_log_hex("A7R4_HDR_SS_DIR_BULB=", (unsigned long)(g_ss_bright_sign & 0xff));
                if (!g_ss_use_remote) {
                    hdr_rpc_post(RPC_SHIFT_SS, -probe_delta, 0, 0, now);
                    g_st = ST_SS_CAL_UNDO;
                } else {
                    g_rkey_code = (-probe_delta > 0) ? HDR_KEY_SS_PLUS : HDR_KEY_SS_MINUS;
                    hdr_ev(g_rkey_code, 1u);
                    g_st_t0 = now;
                    g_st = ST_SS_CAL_UNDO;
                }
                break;
            }
            {
                int cmp = hdr_ss_cmp(nn, nd, g_prev_ss_num, g_prev_ss_den);
                if (cmp != 0) {
                    /* cmp > 0 表示新快门更慢(更亮)，cmp < 0 表示更快(更暗) */
                    g_ss_bright_sign = (cmp > 0) ? probe_delta : -probe_delta;
                    g_cur_offset     = (cmp > 0) ? 1 : -1;
                    g_cur_ss_num     = nn;
                    g_cur_ss_den     = nd;
                    a7r4_log_hex("A7R4_HDR_SS_CAL_OK=",
                                 (((unsigned long)(g_ss_use_remote & 1)) << 16) |
                                 (((unsigned long)(g_ss_bright_sign & 0xff)) << 8) |
                                 ((unsigned long)(g_cur_offset & 0xff)));
                    g_st = ST_PREP_SHOT;
                    break;
                }
            }
            /* 未变化：依次尝试反方向和远程快门键 */
            if (g_ss_cal_phase < 3) {
                g_ss_cal_phase++;
                g_st = ST_SS_CAL_SEND;
            } else {
                a7r4_log_str("A7R4_HDR_SS_LOCKED\n");
                g_aborted = 1;
                hdr_finish_now();
            }
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            hdr_finish_now();
        }
        break;

    case ST_SS_CAL_UNDO:
        if (!g_ss_use_remote) {
            if (g_rpc_done) {
                g_st_t0 = now;
                g_st = ST_SS_CAL_UNDO_WAIT;
            } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
                g_rpc_cmd = RPC_NONE;
                hdr_finish_now();
            }
        } else if ((unsigned)(now - g_st_t0) >= HDR_RKEY_HOLD_MS) {
            hdr_ev(g_rkey_code, 0u);
            g_st_t0 = now;
            g_st = ST_SS_CAL_UNDO_WAIT;
        }
        break;

    case ST_SS_CAL_UNDO_WAIT:
        if ((unsigned)(now - g_st_t0) >= HDR_SS_CAL_WAIT_MS) {
            g_cur_offset = 0;
            g_cur_ss_num = g_orig_ss_num;
            g_cur_ss_den = g_orig_ss_den;
            g_st = ST_PREP_SHOT;
        }
        break;

    /* ---------------- M 档快门逐格步进 ---------------- */
    case ST_SS_STEP_RPC:
        if (g_rpc_done) {
            g_st_t0 = now;
            g_st = ST_SS_STEP_WAIT;
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            hdr_begin_restore(now);
        }
        break;

    case ST_SS_RKEY_DOWN:
        if ((unsigned)(now - g_st_t0) >= HDR_RKEY_HOLD_MS) {
            hdr_ev(g_rkey_code, 0u);
            g_st_t0 = now;
            g_st = ST_SS_RKEY_UP;
        }
        break;

    case ST_SS_RKEY_UP:
        if ((unsigned)(now - g_st_t0) >= HDR_SS_STEP_WAIT_MS) {
            hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
            if (g_ss_bright_sign == 0)
                g_st = ST_SS_CAL_SNAP;
            else
                g_st = ST_SS_STEP_SNAP;
        }
        break;

    case ST_SS_STEP_WAIT:
        if ((unsigned)(now - g_st_t0) >= HDR_SS_STEP_WAIT_MS) {
            hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
            g_st = ST_SS_STEP_SNAP;
        }
        break;

    case ST_SS_STEP_SNAP:
        if (g_rpc_done) {
            unsigned nn = g_rpc_ss_num;
            unsigned nd = g_rpc_ss_den;
            if (g_ss_last_evdir > 0 && hdr_ss_is_bulb(nn, nd)) {
                /* 触及 30" 尽头误入 BULB：立刻退回 1 格并按当前上限拍摄 */
                a7r4_log_str("A7R4_HDR_SS_BULB_GUARD\n");
                if (!g_ss_use_remote) {
                    hdr_rpc_post(RPC_SHIFT_SS, -g_ss_last_delta, 0, 0, now);
                    g_st = ST_SS_UNDO_BULB;
                } else {
                    g_rkey_code = (-g_ss_last_delta > 0) ? HDR_KEY_SS_PLUS : HDR_KEY_SS_MINUS;
                    hdr_ev(g_rkey_code, 1u);
                    g_st_t0 = now;
                    g_st = ST_SS_UNDO_BULB;
                }
                break;
            }
            if (nn != g_prev_ss_num || nd != g_prev_ss_den) {
                g_cur_ss_num = nn;
                g_cur_ss_den = nd;
                g_cur_offset += g_ss_last_evdir;
                if (g_cur_offset == g_target_offset) {
                    g_st_t0 = now;
                    g_st = ST_SS_SETTLE;
                } else {
                    g_st = ST_PREP_SHOT;
                }
            } else {
                /* 已触达快门极限（如 1/8000s 或 30"），就地拍下此帧 */
                a7r4_log_hex("A7R4_HDR_SS_CLAMP=", (unsigned long)(g_cur_offset & 0xff));
                g_st_t0 = now;
                g_st = ST_SS_SETTLE;
            }
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            g_st_t0 = now;
            g_st = ST_SS_SETTLE;
        }
        break;

    case ST_SS_UNDO_BULB:
        if (!g_ss_use_remote) {
            if (g_rpc_done) {
                g_st_t0 = now;
                g_st = ST_SS_UNDO_BULB_WAIT;
            } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
                g_rpc_cmd = RPC_NONE;
                g_st_t0 = now;
                g_st = ST_SS_SETTLE;
            }
        } else if ((unsigned)(now - g_st_t0) >= HDR_RKEY_HOLD_MS) {
            hdr_ev(g_rkey_code, 0u);
            g_st_t0 = now;
            g_st = ST_SS_UNDO_BULB_WAIT;
        }
        break;

    case ST_SS_UNDO_BULB_WAIT:
        if ((unsigned)(now - g_st_t0) >= HDR_SS_SETTLE_MS) {
            g_cur_ss_num = g_prev_ss_num;
            g_cur_ss_den = g_prev_ss_den;
            hdr_start_shot(now);
        }
        break;

    case ST_SS_SETTLE:
        if ((unsigned)(now - g_st_t0) >= HDR_SS_SETTLE_MS)
            hdr_start_shot(now);
        break;

    /* ---------------- 拍摄单帧并等待曝光完成 ---------------- */
    case ST_PRE_SHOT_SNAP:
        if (g_rpc_done) {
            g_cur_ss_num = g_rpc_ss_num;
            g_cur_ss_den = g_rpc_ss_den;
            hdr_start_shot(now);
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            hdr_start_shot(now);
        }
        break;

    case ST_S1_DOWN:
        if ((unsigned)(now - g_st_t0) >= HDR_S1_HOLD_MS) {
            hdr_ev(HDR_KEY_S2, 1u);
            g_held_s2 = 1;
            g_st_t0 = now;
            g_st = ST_S2_DOWN;
        }
        break;

    case ST_S2_DOWN:
        if ((unsigned)(now - g_st_t0) >= HDR_S2_HOLD_MS) {
            hdr_release_shutter();
            g_st_t0 = now;
            g_st = ST_SHOT_WAIT;
        }
        break;

    case ST_SHOT_WAIT: {
        unsigned elapsed = (unsigned)(now - g_st_t0);
        int fired = (a7r4_shutter_sfx_shot_count() != g_pre_shot_cnt);
        unsigned extra = (g_cur_exp_ms >= 2000u) ? 1400u : 900u;
        unsigned need_ms = g_cur_exp_ms + extra;
        if (fired) {
            if (need_ms < HDR_SHOT_MIN_FIRED_MS)
                need_ms = HDR_SHOT_MIN_FIRED_MS;
        } else {
            if (need_ms < HDR_SHOT_MIN_SILENT_MS)
                need_ms = HDR_SHOT_MIN_SILENT_MS;
        }
        if (elapsed >= need_ms) {
            g_hdr_done++;
            g_cur_shot++;
            a7r4_log_hex("A7R4_HDR_SHOT_DONE=", (unsigned long)g_hdr_done);
            if (g_cur_shot >= g_total_shots)
                hdr_begin_restore(now);
            else
                g_st = ST_PREP_SHOT;
        }
        break;
    }

    /* ---------------- 还原初始曝光参数 ---------------- */
    case ST_RESTORE_PREP:
        if ((unsigned)(now - g_st_t0) >= HDR_ABORT_SETTLE_MS) {
            if (g_session_method == A7R4_HDR_METHOD_EV) {
                if (!g_ev_use_remote) {
                    hdr_rpc_post(RPC_SET_BIAS, g_orig_bias, g_ev_step,
                                 hdr_ev_mode_val(g_ev_mode_idx), now);
                    g_st = ST_RESTORE_EV_RPC;
                } else {
                    int diff = g_orig_bias - g_cur_bias;
                    if (diff == 0) {
                        hdr_finish_now();
                        break;
                    }
                    g_rkey_code = (diff > 0) ? HDR_KEY_EXP_PLUS : HDR_KEY_EXP_MINUS;
                    g_rkey_rem  = (diff > 0) ? diff : -diff;
                    hdr_ev(g_rkey_code, 1u);
                    g_st_t0 = now;
                    g_st = ST_RESTORE_RKEY_DOWN;
                }
            } else {
                if (g_cur_offset == 0 || g_restore_budget <= 0 ||
                    (g_cur_ss_num == g_orig_ss_num && g_cur_ss_den == g_orig_ss_den)) {
                    hdr_finish_now();
                    break;
                }
                {
                    int ev_dir = (0 > g_cur_offset) ? 1 : -1;
                    int delta  = ev_dir * g_ss_bright_sign;
                    g_ss_last_evdir = ev_dir;
                    g_ss_last_delta = delta;
                    g_prev_ss_num   = g_cur_ss_num;
                    g_prev_ss_den   = g_cur_ss_den;
                    g_restore_budget--;
                    if (!g_ss_use_remote) {
                        hdr_rpc_post(RPC_SHIFT_SS, delta, 0, 0, now);
                        g_st = ST_RESTORE_SS_RPC;
                    } else {
                        g_rkey_code = (delta > 0) ? HDR_KEY_SS_PLUS : HDR_KEY_SS_MINUS;
                        g_rkey_rem  = 1;
                        hdr_ev(g_rkey_code, 1u);
                        g_st_t0 = now;
                        g_st = ST_RESTORE_RKEY_DOWN;
                    }
                }
            }
        }
        break;

    case ST_RESTORE_EV_RPC:
        if (g_rpc_done || (unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            g_cur_bias = g_orig_bias;
            g_st_t0 = now;
            g_st = ST_RESTORE_EV_SETTLE;
        }
        break;

    case ST_RESTORE_EV_SETTLE:
        if ((unsigned)(now - g_st_t0) >= HDR_EV_SETTLE_MS)
            hdr_finish_now();
        break;

    case ST_RESTORE_RKEY_DOWN:
        if ((unsigned)(now - g_st_t0) >= HDR_RKEY_HOLD_MS) {
            hdr_ev(g_rkey_code, 0u);
            g_st_t0 = now;
            g_st = ST_RESTORE_RKEY_UP;
        }
        break;

    case ST_RESTORE_RKEY_UP:
        if ((unsigned)(now - g_st_t0) >= HDR_RKEY_GAP_MS) {
            if (g_session_method == A7R4_HDR_METHOD_EV) {
                g_rkey_rem--;
                if (g_rkey_rem > 0) {
                    hdr_ev(g_rkey_code, 1u);
                    g_st_t0 = now;
                    g_st = ST_RESTORE_RKEY_DOWN;
                } else {
                    g_cur_bias = g_orig_bias;
                    hdr_finish_now();
                }
            } else {
                hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
                g_st = ST_RESTORE_SS_SNAP;
            }
        }
        break;

    case ST_RESTORE_SS_RPC:
        if (g_rpc_done) {
            g_st_t0 = now;
            g_st = ST_RESTORE_SS_WAIT;
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            hdr_finish_now();
        }
        break;

    case ST_RESTORE_SS_WAIT:
        if ((unsigned)(now - g_st_t0) >= HDR_SS_STEP_WAIT_MS) {
            hdr_rpc_post(RPC_SNAPSHOT, 0, 0, 0, now);
            g_st = ST_RESTORE_SS_SNAP;
        }
        break;

    case ST_RESTORE_SS_SNAP:
        if (g_rpc_done) {
            unsigned nn = g_rpc_ss_num;
            unsigned nd = g_rpc_ss_den;
            if (nn != g_prev_ss_num || nd != g_prev_ss_den) {
                g_cur_ss_num = nn;
                g_cur_ss_den = nd;
                g_cur_offset += g_ss_last_evdir;
                if (g_cur_offset == 0 ||
                    (nn == g_orig_ss_num && nd == g_orig_ss_den) ||
                    g_restore_budget <= 0) {
                    hdr_finish_now();
                } else {
                    g_st_t0 = now - HDR_ABORT_SETTLE_MS;
                    g_st = ST_RESTORE_PREP;
                }
            } else {
                hdr_finish_now();
            }
        } else if ((unsigned)(now - g_st_t0) >= HDR_RPC_TIMEOUT_MS) {
            g_rpc_cmd = RPC_NONE;
            hdr_finish_now();
        }
        break;

    default:
        hdr_finish_now();
        break;
    }
}
