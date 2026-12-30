/*
 * a7r4_newmenu.c — Sony A7R5-style modern 3-column menu UI + Main Status Dashboard
 * for Sony ILCE-7RM4 (FW 1.20), rendered directly on 640x480 RGBA4444 display surface.
 *
 * v2 upgrades:
 *   - Dual-size large crisp PingFang SC typography: 22px Semibold main UI + 18px Medium hints
 *   - Runs cleanly over Sony's static ViewSettingMenu state -> ZERO AF-frame bleed-through
 *     (Expanded Flexible Spot / Eye-AF hardware overlay turns completely off!) & ZERO Live-View spam
 *   - Double-buffered RAM canvas + lock-free diff-blit -> 2-4ms zero-flicker updates
 *   - 1-click instant switch to Sony stock menu (Fn / 原厂菜单) and <100ms native subpage jumps
 */

#include "a7r4_newmenu.h"
#include "a7r4_newmenu_data.h"
#include "a7r4_menu_font.h"
#include "a7r4_fb.h"
#include "a7r4_sys.h"
#include "a7r4_input.h"
#include "a7r4_native_tab7.h"
#include "a7r4_menu_touch.h"
#include "a7r4_shutter_sfx.h"
#include "a7r4_frame_mask.h"
#include "a7r4_dual_hud.h"
#include "a7r4_pb_focus.h"
#include "a7r4_pbctx.h"
#include "a7r4_focus_bracket.h"
#include "a7r4_af_timer.h"
#include "a7r4_hdr_bracket.h"
#include "a7r4_tiny_ai.h"
#include "a7r4_lut.h"

#define NM_OFF_FLAG_PATH "/tmp_bt/newmenu_off"
#define NM_FAV_CFG_PATH  "/tmp/a7r4_menu.cfg"
#define NM_MAX_FAVS      24u
#define NM_RPC_MAX_BATCH 16u
#define NM_MAP_PRIV_ANON 0x22 /* MAP_PRIVATE | MAP_ANONYMOUS on ARM Linux */

/* ---- Sony A7R5 Dark High-Contrast Palette (RGBA4444) ---- */
#define COL_BG         NM_C(1, 1, 2, 15)
#define COL_TOPBAR     NM_C(2, 2, 3, 15)
#define COL_RAIL_BG    NM_C(1, 1, 1, 15)
#define COL_MID_BG     NM_C(2, 2, 2, 15)
#define COL_CARD_BG    NM_C(2, 2, 3, 15)
#define COL_SEL_BG     NM_C(4, 2, 1, 15)
#define COL_SEL_MID    NM_C(3, 3, 4, 15)
#define COL_BORDER     NM_C(4, 4, 5, 15)
#define COL_BORDER_LT  NM_C(6, 6, 7, 15)
#define COL_ORANGE     NM_C(15, 7, 0, 15)
#define COL_ORANGE_HI  NM_C(15, 11, 2, 15)
#define COL_TEXT       NM_C(15, 15, 15, 15)
#define COL_TEXT_DIM   NM_C(11, 11, 12, 15)
#define COL_TEXT_GRAY  NM_C(6, 6, 7, 15)
#define COL_PILL_ON    NM_C(15, 7, 0, 15)
#define COL_PILL_OFF   NM_C(4, 4, 5, 15)
#define COL_PILL_VAL   NM_C(3, 4, 5, 15)
#define COL_STAR_ON    NM_C(15, 12, 1, 15)
#define COL_STAR_OFF   NM_C(6, 6, 7, 15)
#define COL_JUMP_BG    NM_C(2, 4, 6, 15)
#define COL_JUMP_FG    NM_C(6, 13, 15, 15)
#define COL_ACT_BG     NM_C(12, 5, 0, 15)
#define COL_ACT_RUN    NM_C(14, 2, 2, 15)
#define COL_MODAL_BG   NM_C(1, 2, 2, 15)
#define COL_TOAST_BG   NM_C(13, 6, 0, 15)
#define COL_WHITE      NM_C(15, 15, 15, 15)
#define COL_STOCK_BTN  NM_C(2, 3, 5, 15)
#define COL_EXIT_BTN   NM_C(4, 2, 2, 15)
#define COL_LUT_BG     NM_C(1, 5, 5, 15)
#define COL_LUT_FG     NM_C(5, 15, 14, 15)

/* ---- Layout Geometry for 22px Semibold Typography (640x480) ---- */
#define L_TOP_H        46
#define L_BOT_Y        436
#define L_RAIL_W       118
#define L_RAIL_Y0      48
#define L_RAIL_PITCH   48
#define L_RAIL_H       45
#define L_MID_X0       118
#define L_MID_W        134
#define L_MID_Y0       52
#define L_MID_PITCH    64
#define L_MID_H        58
#define L_LIST_X0      252
#define L_LIST_Y0      50
#define L_LIST_PITCH   64
#define L_LIST_H       58
#define L_LIST_VIS     6
#define L_FAV_X0       124
#define L_FAV_Y0       94
#define L_FAV_PITCH    66
#define L_FAV_H        60
#define L_FAV_VIS      5
#define L_DASH_X0      124
#define L_DASH_X1      382
#define L_DASH_W       250
#define L_DASH_Y0      94
#define L_DASH_PITCH   67
#define L_DASH_H       62
#define L_MODAL_W      476
#define L_MODAL_VIS    6
#define L_MODAL_PITCH  56

/* ---- Zero-libgcc integer helpers ---- */
static unsigned nm_udivmod(unsigned num, unsigned den, unsigned *rem_out)
{
    unsigned q = 0u, r = 0u;
    int i;
    if (den == 0u) {
        if (rem_out) *rem_out = 0u;
        return 0u;
    }
    for (i = 31; i >= 0; i--) {
        r = (r << 1) | ((num >> (unsigned)i) & 1u);
        if (r >= den) {
            r -= den;
            q |= (1u << (unsigned)i);
        }
    }
    if (rem_out) *rem_out = r;
    return q;
}

static int nm_sdiv(int num, int den)
{
    int neg = 0;
    unsigned un, ud, q;
    if (den == 0) return 0;
    if (num < 0) { neg = !neg; un = (unsigned)(-num); } else un = (unsigned)num;
    if (den < 0) { neg = !neg; ud = (unsigned)(-den); } else ud = (unsigned)den;
    q = nm_udivmod(un, ud, NULL);
    return neg ? -(int)q : (int)q;
}

static unsigned nm_cstr_append(char *dst, unsigned pos, unsigned cap, const char *s)
{
    if (!dst || !s || cap == 0u) return pos;
    while (*s && pos + 1u < cap)
        dst[pos++] = *s++;
    dst[pos] = '\0';
    return pos;
}

static unsigned nm_uint_append(char *dst, unsigned pos, unsigned cap, unsigned v)
{
    char tmp[12];
    unsigned n = 0u;
    if (v == 0u)
        return nm_cstr_append(dst, pos, cap, "0");
    while (v > 0u && n < sizeof(tmp)) {
        unsigned r = 0u;
        v = nm_udivmod(v, 10u, &r);
        tmp[n++] = (char)('0' + r);
    }
    while (n > 0u && pos + 1u < cap)
        dst[pos++] = tmp[--n];
    dst[pos] = '\0';
    return pos;
}

static int nm_str_eq(const char *a, const char *b)
{
    if (!a || !b) return 0;
    while (*a && *b) {
        if (*a != *b) return 0;
        a++; b++;
    }
    return *a == *b;
}

/* ---- Module State ---- */
static volatile int g_nm_installed;
static volatile int g_nm_enabled = 1;
static volatile int g_nm_open;
static volatile int g_nm_arm_open;      /* 1 = MENU pressed, letting ViewSettingMenu open cleanly */
static volatile int g_nm_arm_released;  /* 1 = MENU release passed through to im.elf */
static volatile unsigned g_nm_arm_t0;
static volatile int g_nm_want_stock;
static volatile int g_nm_ext_dismissed;
static volatile int g_nm_swallowed_fn_down;
static volatile unsigned g_nm_passthrough_until_ms;

static int g_vsm_seen_open;             /* 1 = confirmed Sony ViewSettingMenu opened underneath */
static int g_pending_exit_vsm;          /* 1 = send MENU click to close ViewSettingMenu -> Live View */
static int g_pending_stock_open;        /* 1 = reveal/repaint Sony stock menu */
static int g_pending_jump;              /* 1 = jump straight into native (cat,page,row,enter) */
static int g_jump_cat, g_jump_page, g_jump_row, g_jump_enter;
static int g_pending_bracket_start;     /* 1=FBR, 2=AFT, 3=HDR (after exiting ViewSettingMenu) */

/* Double-buffered offscreen 640x480 RGBA4444 canvases in cached RAM (2 x 614 KB) */
static uint16_t *g_canvas_buf[2];
static uint16_t *g_draw_fb;             /* currently drawing target */
static int       g_canvas_idx;          /* index of last presented canvas */
static int       g_has_prev_frame;      /* 1 = previous presented canvas valid for diff-blit */
static int       g_force_full_blit;     /* 1 = force full blit on next present */

/* Live native setting cache */
struct nm_live_entry {
    int16_t  val;
    uint8_t  valid;
    uint8_t  grayout;
    unsigned hold_until_ms; /* Optimistic commit holdoff for async Sony Model writes */
};
static struct nm_live_entry g_live[NM_ITEM_COUNT];

/* Main-thread RPC state (worker -> QID_INPUT_MAIN) */
#define NM_RPC_NONE      0
#define NM_RPC_BATCH_GET 1
#define NM_RPC_SET_VAL   2

static volatile int      g_rpc_cmd;
static volatile int      g_rpc_done;
static volatile int      g_rpc_changed;
static volatile unsigned g_rpc_count;
static uint16_t          g_rpc_idxs[NM_RPC_MAX_BATCH];
static volatile int      g_rpc_proc;
static volatile int      g_rpc_val;
static volatile int      g_rpc_set_rc;
static int               g_rpc_logged_once;
static unsigned          g_delayed_refresh_ms;

/* Navigation State */
static int g_cat;
static int g_sub[7];
static int g_focus;     /* 0=left rail, 1=mid rail / cat0 sub-tabs, 2=right items / dash cards */
static int g_item_sel;
static int g_item_top;
static int g_dash_sel;
static int g_dirty;
static int g_need_refresh;
static unsigned g_last_refresh_ms;

/* Inline Option Picker Modal State */
static int g_modal_open;
static int g_modal_item_idx;
static int g_modal_sel;
static int g_modal_top;
static int g_modal_cur_val;
static int g_modal_n_opts;

/* Touch & Swipe Tracking */
static int g_tch_active;
static int g_tch_x0, g_tch_y0;
static int g_tch_last_y;
static int g_tch_dragged;
static int g_tch_drag_acc;

/* Toast Message */
static char     g_toast[96];
static unsigned g_toast_until_ms;

/* Favorites Persistence (/tmp/a7r4_menu.cfg) */
static uint16_t g_favs[NM_MAX_FAVS];
static unsigned g_fav_cnt;

/* ---- Item Lookup Helpers ---- */
static int find_item_idx_by_id(uint16_t id)
{
    unsigned i;
    for (i = 0u; i < NM_ITEM_COUNT; i++) {
        if (g_nm_items[i].id == id)
            return (int)i;
    }
    return -1;
}

static unsigned collect_cat_sub_items(int cat, int sub, uint16_t *out, unsigned cap)
{
    unsigned i, n = 0u;
    for (i = 0u; i < NM_ITEM_COUNT && n < cap; i++) {
        if ((int)g_nm_items[i].cat == cat && (int)g_nm_items[i].sub == sub)
            out[n++] = (uint16_t)i;
    }
    return n;
}

static void show_toast(const char *msg, unsigned dur_ms)
{
    if (!msg) return;
    nm_cstr_append(g_toast, 0u, (unsigned)sizeof(g_toast), msg);
    g_toast_until_ms = a7r4_now_ms() + dur_ms;
    g_dirty = 1;
}

/* ---- Favorites Persistence (/tmp/a7r4_menu.cfg on /dev/nflasha10) ---- */
static int fav_find(uint16_t id)
{
    unsigned i;
    for (i = 0u; i < g_fav_cnt; i++) {
        if (g_favs[i] == id)
            return (int)i;
    }
    return -1;
}

static void fav_load_defaults(void)
{
    unsigned i, def_n = (unsigned)(sizeof(g_nm_default_favs) / sizeof(g_nm_default_favs[0]));
    g_fav_cnt = 0u;
    for (i = 0u; i < def_n && g_fav_cnt < NM_MAX_FAVS; i++) {
        if (find_item_idx_by_id(g_nm_default_favs[i]) >= 0)
            g_favs[g_fav_cnt++] = g_nm_default_favs[i];
    }
}

static void fav_load_file(void)
{
    char buf[256];
    int fd, n, i = 0;
    fd = a7r4_open(NM_FAV_CFG_PATH, A7R4_O_RDONLY, 0);
    if (fd < 0) {
        fav_load_defaults();
        return;
    }
    n = (int)a7r4_read(fd, buf, sizeof(buf) - 1u);
    a7r4_close(fd);
    if (n < 7 || !a7r4_bytes_eq(buf, "NMFAV1:", 7u)) {
        fav_load_defaults();
        return;
    }
    buf[n] = '\0';
    g_fav_cnt = 0u;
    i = 7;
    while (i < n && g_fav_cnt < NM_MAX_FAVS) {
        unsigned v = 0u, digs = 0u;
        while (i < n && (buf[i] == ',' || buf[i] == ' ' || buf[i] == '\n' || buf[i] == '\r'))
            i++;
        while (i < n && buf[i] >= '0' && buf[i] <= '9') {
            v = v * 10u + (unsigned)(buf[i] - '0');
            digs++;
            i++;
        }
        if (digs > 0u && v > 0u && v <= 999u &&
            find_item_idx_by_id((uint16_t)v) >= 0 && fav_find((uint16_t)v) < 0) {
            g_favs[g_fav_cnt++] = (uint16_t)v;
        }
    }
}

static void fav_save_file(void)
{
    char buf[256];
    unsigned pos = 0u, i;
    int fd;
    pos = nm_cstr_append(buf, pos, (unsigned)sizeof(buf), "NMFAV1:");
    for (i = 0u; i < g_fav_cnt; i++) {
        if (i > 0u)
            pos = nm_cstr_append(buf, pos, (unsigned)sizeof(buf), ",");
        pos = nm_uint_append(buf, pos, (unsigned)sizeof(buf), (unsigned)g_favs[i]);
    }
    pos = nm_cstr_append(buf, pos, (unsigned)sizeof(buf), "\n");
    fd = a7r4_open(NM_FAV_CFG_PATH, A7R4_O_WRONLY | A7R4_O_CREAT | A7R4_O_TRUNC, 0644);
    if (fd >= 0) {
        (void)a7r4_write(fd, buf, pos);
        a7r4_close(fd);
    }
}

static void fav_toggle(uint16_t id)
{
    int idx = fav_find(id);
    if (idx >= 0) {
        unsigned i;
        for (i = (unsigned)idx; i + 1u < g_fav_cnt; i++)
            g_favs[i] = g_favs[i + 1u];
        g_fav_cnt--;
        fav_save_file();
        show_toast("已从「我的收藏」移除", 1500u);
    } else {
        if (g_fav_cnt >= NM_MAX_FAVS) {
            show_toast("收藏已满（最多 24 项）", 1800u);
            return;
        }
        g_favs[g_fav_cnt++] = id;
        fav_save_file();
        show_toast("★ 已加入「我的收藏」（重启保留）", 1600u);
    }
}

/* ---- Addon Settings Dispatch ---- */
static const char *addon_sfx_mode_label(int v)
{
    switch (v) {
    case A7R4_SFX_MODE_MECH:  return "机械快门";
    case A7R4_SFX_MODE_ESHUT: return "电子快门";
    case A7R4_SFX_MODE_BOTH:  return "均启用";
    default:                  return "关";
    }
}

static const char *addon_vol_label(int v)
{
    if (v == 0) return "低";
    if (v == 2) return "高";
    return "中";
}

static const char *addon_mask_ratio_label(int v)
{
    switch (v) {
    case A7R4_FRAME_MASK_4_3:   return "4:3";
    case A7R4_FRAME_MASK_1_1:   return "1:1";
    case A7R4_FRAME_MASK_235_1: return "2.35:1";
    default:                    return "关";
    }
}

static const char *addon_mask_style_label(int v)
{
    switch (v) {
    case A7R4_FRAME_MASK_STYLE_SOLID: return "纯黑遮罩";
    case A7R4_FRAME_MASK_STYLE_LINE:  return "仅框线";
    default:                          return "半透明";
    }
}

static const char *addon_pb_focus_label(int v)
{
    if (v == 1) return "小框";
    if (v == 2) return "大框+点";
    return "关";
}

static const char *addon_lut_lvl_label(int idx)
{
    static const char *const k_lvl[7] = { "-6", "-4", "-2", "0", "+2", "+4", "+6" };
    if (idx < 0 || idx > 6) return "0";
    return k_lvl[idx];
}

static const char *addon_lut_mode_label(int idx)
{
    static const char *const k_mode[4] = { "经典", "相对", "PP叠加", "PP日志" };
    if (idx < 0 || idx > 3) return "相对";
    return k_mode[idx];
}

static int lut_active_look_count(void)
{
    int cnt;
    if (!a7r4_lut_is_ready())
        return 0;
    cnt = a7r4_lut_count();
    return (cnt > 1) ? (cnt - 1) : 0;
}

static int lut_ensure_ready_with_scan(int force_rescan)
{
    if (!a7r4_lut_get_enabled() || !a7r4_lut_is_ready()) {
        a7r4_lut_set_enabled(1);
    } else if (force_rescan || a7r4_lut_count() <= 1) {
        (void)a7r4_lut_rescan_sd_sync();
    }
    return a7r4_lut_is_ready() ? lut_active_look_count() : -1;
}

static int addon_opt_count(int ad_id)
{
    switch (ad_id) {
    case NM_AD_AI_MODE:        return A7R4_AI_MODE_COUNT;
    case NM_AD_AI_CLS:         return a7r4_ai_target_cls_count() > 0 ? a7r4_ai_target_cls_count() : 1;
    case NM_AD_AI_SENS:        return A7R4_AI_SENS_COUNT;
    case NM_AD_AI_MODEL:       return a7r4_ai_model_count() > 0 ? a7r4_ai_model_count() : 1;
    case NM_AD_SFX_MODE:       return 4;
    case NM_AD_SFX_VOL:        return 3;
    case NM_AD_SFX_SEL:        return a7r4_shutter_sfx_count() > 0 ? a7r4_shutter_sfx_count() : 1;
    case NM_AD_MASK_RATIO:     return 4;
    case NM_AD_MASK_STYLE:     return 3;
    case NM_AD_DUAL_HUD:       return 2;
    case NM_AD_PB_FOCUS:       return 3;
    case NM_AD_MENU_TOUCH:     return 2;
    case NM_AD_EV_SHIELD:      return 2;
    case NM_AD_FB_COUNT:       return A7R4_FBR_COUNT_NUM;
    case NM_AD_FB_STEP:        return A7R4_FBR_STEP_COUNT;
    case NM_AD_FB_DIR:         return A7R4_FBR_DIR_COUNT;
    case NM_AD_AFT_MODE:       return A7R4_AFT_MODE_COUNT;
    case NM_AD_AFT_DELAY:      return A7R4_AFT_DELAY_NUM;
    case NM_AD_AFT_INTV:       return A7R4_AFT_INTERVAL_NUM;
    case NM_AD_AFT_SMODE:      return A7R4_AFT_STOP_MODE_COUNT;
    case NM_AD_AFT_SVAL:       return a7r4_aft_stopval_visible_count();
    case NM_AD_HDR_METHOD:     return A7R4_HDR_METHOD_COUNT;
    case NM_AD_HDR_COUNT:      return A7R4_HDR_COUNT_NUM;
    case NM_AD_HDR_STEP:       return A7R4_HDR_STEP_NUM;
    case NM_AD_HDR_ORDER:      return A7R4_HDR_ORDER_COUNT;
    case NM_AD_HDR_DELAY:      return A7R4_HDR_DELAY_NUM;
    case NM_AD_NEWMENU_EN:     return 2;
    case NM_AD_LUT_ENABLE:     return 2;
    case NM_AD_LUT_SELECT:     return a7r4_lut_count() > 0 ? a7r4_lut_count() : 1;
    case NM_AD_LUT_PACK:       return a7r4_lut_pack_count() > 0 ? a7r4_lut_pack_count() : 1;
    case NM_AD_LUT_STRENGTH:   return (a7r4_lut_get_abi() == 1) ? 10 : 20;
    case NM_AD_LUT_CONTRAST:   return 7;
    case NM_AD_LUT_SAT:        return 7;
    case NM_AD_LUT_HIGHLIGHTS: return 7;
    case NM_AD_LUT_SHADOWS:    return 7;
    case NM_AD_LUT_FADE:       return 10;
    case NM_AD_LUT_MODE:       return A7R4_LUT_MODE_COUNT;
    default:                   return 0;
    }
}

static int addon_opt_val(int ad_id, int idx)
{
    if (ad_id == NM_AD_FB_COUNT)
        return A7R4_FBR_COUNT_MIN + idx;
    return idx;
}

static void addon_opt_label(int ad_id, int idx, char *buf, unsigned cap)
{
    const char *s = NULL;
    buf[0] = '\0';
    switch (ad_id) {
    case NM_AD_AI_MODE:        s = a7r4_ai_mode_label(idx); break;
    case NM_AD_AI_CLS:         s = a7r4_ai_target_cls_label(idx); break;
    case NM_AD_AI_SENS:        s = a7r4_ai_sens_label(idx); break;
    case NM_AD_AI_MODEL:       s = a7r4_ai_model_name(idx); break;
    case NM_AD_SFX_MODE:       s = addon_sfx_mode_label(idx); break;
    case NM_AD_SFX_VOL:        s = addon_vol_label(idx); break;
    case NM_AD_SFX_SEL:        s = a7r4_shutter_sfx_name(idx); break;
    case NM_AD_MASK_RATIO:     s = addon_mask_ratio_label(idx); break;
    case NM_AD_MASK_STYLE:     s = addon_mask_style_label(idx); break;
    case NM_AD_DUAL_HUD:       s = (idx == 0) ? "关" : "开"; break;
    case NM_AD_PB_FOCUS:       s = addon_pb_focus_label(idx); break;
    case NM_AD_MENU_TOUCH:     s = (idx == 0) ? "关" : "开"; break;
    case NM_AD_EV_SHIELD:      s = (idx == 0) ? "关" : "开"; break;
    case NM_AD_FB_COUNT: {
        unsigned p = nm_uint_append(buf, 0u, cap, (unsigned)(A7R4_FBR_COUNT_MIN + idx));
        nm_cstr_append(buf, p, cap, " 张");
        return;
    }
    case NM_AD_FB_STEP:        s = a7r4_fbr_step_name(idx); break;
    case NM_AD_FB_DIR:         s = a7r4_fbr_dir_name(idx); break;
    case NM_AD_AFT_MODE:       s = a7r4_aft_mode_name(idx); break;
    case NM_AD_AFT_DELAY:      s = a7r4_aft_delay_label(idx); break;
    case NM_AD_AFT_INTV:       s = a7r4_aft_interval_label(idx); break;
    case NM_AD_AFT_SMODE:      s = a7r4_aft_stop_mode_name(idx); break;
    case NM_AD_AFT_SVAL:       s = a7r4_aft_stopval_label(idx); break;
    case NM_AD_HDR_METHOD:     s = a7r4_hdr_method_label(idx); break;
    case NM_AD_HDR_COUNT:      s = a7r4_hdr_count_label(idx); break;
    case NM_AD_HDR_STEP:       s = a7r4_hdr_step_label(idx); break;
    case NM_AD_HDR_ORDER:      s = a7r4_hdr_order_label(idx); break;
    case NM_AD_HDR_DELAY:      s = a7r4_hdr_delay_label(idx); break;
    case NM_AD_NEWMENU_EN:     s = (idx == 0) ? "关" : "开"; break;
    case NM_AD_LUT_ENABLE:     s = (idx == 0) ? "关" : "开"; break;
    case NM_AD_LUT_SELECT:
        if (!a7r4_lut_is_ready()) { s = "点击加载"; break; }
        s = (idx <= 0) ? "关闭" : a7r4_lut_get_name(idx);
        break;
    case NM_AD_LUT_PACK:
        if (!a7r4_lut_is_ready()) { s = "点击扫描"; break; }
        s = (a7r4_lut_pack_count() > 0) ? a7r4_lut_pack_name(idx) : "未发现包";
        break;
    case NM_AD_LUT_STRENGTH: {
        unsigned p = nm_uint_append(buf, 0u, cap, (unsigned)((idx + 1) * 10));
        nm_cstr_append(buf, p, cap, "%");
        return;
    }
    case NM_AD_LUT_CONTRAST:
    case NM_AD_LUT_SAT:
    case NM_AD_LUT_HIGHLIGHTS:
    case NM_AD_LUT_SHADOWS:    s = addon_lut_lvl_label(idx); break;
    case NM_AD_LUT_FADE:
        nm_uint_append(buf, 0u, cap, (unsigned)(idx >= 0 ? idx : 0));
        return;
    case NM_AD_LUT_MODE:       s = addon_lut_mode_label(idx); break;
    default:                   s = "--"; break;
    }
    nm_cstr_append(buf, 0u, cap, s ? s : "--");
}

static int addon_get_val(int ad_id)
{
    switch (ad_id) {
    case NM_AD_AI_MODE:        return a7r4_ai_get_mode();
    case NM_AD_AI_CLS:         return a7r4_ai_get_target_cls();
    case NM_AD_AI_SENS:        return a7r4_ai_get_sens();
    case NM_AD_AI_MODEL:       return a7r4_ai_get_selected_model();
    case NM_AD_SFX_MODE:       return a7r4_shutter_sfx_get_mode();
    case NM_AD_SFX_VOL:        return a7r4_shutter_sfx_get_volume();
    case NM_AD_SFX_SEL:        return a7r4_shutter_sfx_get_selected();
    case NM_AD_MASK_RATIO:     return a7r4_frame_mask_get_ratio();
    case NM_AD_MASK_STYLE:     return a7r4_frame_mask_get_style();
    case NM_AD_DUAL_HUD:       return a7r4_dual_hud_get_enabled() ? 1 : 0;
    case NM_AD_PB_FOCUS:       return a7r4_pb_focus_get_mode();
    case NM_AD_MENU_TOUCH:     return a7r4_menu_touch_get_enabled() ? 1 : 0;
    case NM_AD_EV_SHIELD:      return a7r4_input_get_ev_dial_shield() ? 1 : 0;
    case NM_AD_FB_COUNT:       return a7r4_fbr_get_count();
    case NM_AD_FB_STEP:        return a7r4_fbr_get_step();
    case NM_AD_FB_DIR:         return a7r4_fbr_get_dir();
    case NM_AD_AFT_MODE:       return a7r4_aft_get_mode();
    case NM_AD_AFT_DELAY:      return a7r4_aft_get_delay_idx();
    case NM_AD_AFT_INTV:       return a7r4_aft_get_interval_idx();
    case NM_AD_AFT_SMODE:      return a7r4_aft_get_stop_mode();
    case NM_AD_AFT_SVAL:       return a7r4_aft_get_stopval_idx();
    case NM_AD_HDR_METHOD:     return a7r4_hdr_get_method();
    case NM_AD_HDR_COUNT:      return a7r4_hdr_get_count_idx();
    case NM_AD_HDR_STEP:       return a7r4_hdr_get_step_idx();
    case NM_AD_HDR_ORDER:      return a7r4_hdr_get_order();
    case NM_AD_HDR_DELAY:      return a7r4_hdr_get_delay_idx();
    case NM_AD_NEWMENU_EN:     return g_nm_enabled ? 1 : 0;
    case NM_AD_LUT_ENABLE:     return a7r4_lut_get_enabled() ? 1 : 0;
    case NM_AD_LUT_SELECT:     return a7r4_lut_is_ready() ? a7r4_lut_get_selected() : 0;
    case NM_AD_LUT_PACK:       return a7r4_lut_is_ready() ? a7r4_lut_pack_selected() : 0;
    case NM_AD_LUT_STRENGTH:   return a7r4_lut_get_strength();
    case NM_AD_LUT_CONTRAST:   return a7r4_lut_get_contrast();
    case NM_AD_LUT_SAT:        return a7r4_lut_get_sat();
    case NM_AD_LUT_HIGHLIGHTS: return a7r4_lut_get_highlights();
    case NM_AD_LUT_SHADOWS:    return a7r4_lut_get_shadows();
    case NM_AD_LUT_FADE:       return a7r4_lut_get_fade();
    case NM_AD_LUT_MODE:       return a7r4_lut_get_mode();
    default:                   return 0;
    }
}

static void addon_set_val(int ad_id, int val)
{
    char msg[72];
    unsigned p;
    switch (ad_id) {
    case NM_AD_AI_MODE:        a7r4_ai_set_mode(val); break;
    case NM_AD_AI_CLS:         a7r4_ai_set_target_cls(val); break;
    case NM_AD_AI_SENS:        a7r4_ai_set_sens(val); break;
    case NM_AD_AI_MODEL:       a7r4_ai_select_model(val); break;
    case NM_AD_SFX_MODE:       a7r4_shutter_sfx_set_mode(val); break;
    case NM_AD_SFX_VOL:        a7r4_shutter_sfx_set_volume(val); break;
    case NM_AD_SFX_SEL:        a7r4_shutter_sfx_select(val); break;
    case NM_AD_MASK_RATIO:     a7r4_frame_mask_set_ratio(val); break;
    case NM_AD_MASK_STYLE:     a7r4_frame_mask_set_style(val); break;
    case NM_AD_DUAL_HUD:       a7r4_dual_hud_set_enabled(val ? 1 : 0); break;
    case NM_AD_PB_FOCUS:       a7r4_pb_focus_set_mode(val); break;
    case NM_AD_MENU_TOUCH:     a7r4_menu_touch_set_enabled(val ? 1 : 0); break;
    case NM_AD_EV_SHIELD:      a7r4_input_set_ev_dial_shield(val ? 1 : 0); break;
    case NM_AD_FB_COUNT:       a7r4_fbr_set_count(val); break;
    case NM_AD_FB_STEP:        a7r4_fbr_set_step(val); break;
    case NM_AD_FB_DIR:         a7r4_fbr_set_dir(val); break;
    case NM_AD_AFT_MODE:       a7r4_aft_set_mode(val); break;
    case NM_AD_AFT_DELAY:      a7r4_aft_set_delay_idx(val); break;
    case NM_AD_AFT_INTV:       a7r4_aft_set_interval_idx(val); break;
    case NM_AD_AFT_SMODE:      a7r4_aft_set_stop_mode(val); break;
    case NM_AD_AFT_SVAL:       a7r4_aft_set_stopval_idx(val); break;
    case NM_AD_HDR_METHOD:     a7r4_hdr_set_method(val); break;
    case NM_AD_HDR_COUNT:      a7r4_hdr_set_count_idx(val); break;
    case NM_AD_HDR_STEP:       a7r4_hdr_set_step_idx(val); break;
    case NM_AD_HDR_ORDER:      a7r4_hdr_set_order(val); break;
    case NM_AD_HDR_DELAY:      a7r4_hdr_set_delay_idx(val); break;
    case NM_AD_NEWMENU_EN:
        g_nm_enabled = val ? 1 : 0;
        a7r4_dsb();
        if (!g_nm_enabled)
            show_toast("已关闭新菜单接管，下次按 MENU 将直进原厂", 2200u);
        break;
    case NM_AD_LUT_ENABLE:
        a7r4_lut_set_enabled(val ? 1 : 0);
        if (val) {
            int n_looks = lut_active_look_count();
            int n_packs = a7r4_lut_pack_count();
            if (!a7r4_lut_is_ready()) {
                show_toast("LUT 引擎加载失败，请检查日志", 2200u);
            } else if (n_looks > 0) {
                p = nm_cstr_append(msg, 0u, (unsigned)sizeof(msg), "LUT 引擎已开启：发现 ");
                p = nm_uint_append(msg, p, (unsigned)sizeof(msg), (unsigned)n_packs);
                p = nm_cstr_append(msg, p, (unsigned)sizeof(msg), " 个包，当前 ");
                p = nm_uint_append(msg, p, (unsigned)sizeof(msg), (unsigned)n_looks);
                nm_cstr_append(msg, p, (unsigned)sizeof(msg), " 个 LUT");
                show_toast(msg, 2200u);
            } else {
                show_toast("LUT 引擎已开，但 SD 卡 /LUT 或 /ZVC 暂无 .zplook/.bin", 2400u);
            }
        } else {
            show_toast("已关闭 LUT 效果，恢复索尼原厂色彩", 1800u);
        }
        break;
    case NM_AD_LUT_SELECT:
        a7r4_lut_select(val);
        if (val > 0) {
            p = nm_cstr_append(msg, 0u, (unsigned)sizeof(msg), "已应用 LUT: ");
            nm_cstr_append(msg, p, (unsigned)sizeof(msg), a7r4_lut_get_name(val));
            show_toast(msg, 1600u);
        } else {
            show_toast("已关闭机内 LUT，恢复原厂创意风格", 1500u);
        }
        break;
    case NM_AD_LUT_PACK: {
        int cnt = a7r4_lut_pack_select(val);
        if (cnt > 0) {
            p = nm_cstr_append(msg, 0u, (unsigned)sizeof(msg), "已切换 LUT 包（含 ");
            p = nm_uint_append(msg, p, (unsigned)sizeof(msg), (unsigned)cnt);
            nm_cstr_append(msg, p, (unsigned)sizeof(msg), " 个风格）");
            show_toast(msg, 2000u);
        } else {
            show_toast("切换 LUT 包失败或该包为空", 1800u);
        }
        break;
    }
    case NM_AD_LUT_STRENGTH:   a7r4_lut_set_strength(val); break;
    case NM_AD_LUT_CONTRAST:   a7r4_lut_set_contrast(val); break;
    case NM_AD_LUT_SAT:        a7r4_lut_set_sat(val); break;
    case NM_AD_LUT_HIGHLIGHTS: a7r4_lut_set_highlights(val); break;
    case NM_AD_LUT_SHADOWS:    a7r4_lut_set_shadows(val); break;
    case NM_AD_LUT_FADE:       a7r4_lut_set_fade(val); break;
    case NM_AD_LUT_MODE:       a7r4_lut_set_mode(val); break;
    default: break;
    }
}

static int addon_is_grayout(int ad_id)
{
    if (ad_id == NM_AD_DUAL_HUD && !a7r4_dual_hud_has_payload())
        return 1;
    if (ad_id >= NM_AD_LUT_STRENGTH && ad_id <= NM_AD_LUT_MODE && !a7r4_lut_is_ready())
        return 1;
    if ((ad_id == NM_AD_FB_COUNT || ad_id == NM_AD_FB_STEP || ad_id == NM_AD_FB_DIR) &&
        a7r4_fbr_is_running())
        return 1;
    if (ad_id >= NM_AD_AFT_MODE && ad_id <= NM_AD_AFT_SVAL && a7r4_aft_is_running())
        return 1;
    if (ad_id == NM_AD_AFT_INTV && a7r4_aft_get_mode() == A7R4_AFT_MODE_BURST)
        return 1;
    if (ad_id == NM_AD_AFT_SVAL && a7r4_aft_get_stop_mode() == A7R4_AFT_STOP_MANUAL)
        return 1;
    if (ad_id >= NM_AD_HDR_METHOD && ad_id <= NM_AD_HDR_DELAY && a7r4_hdr_is_running())
        return 1;
    return 0;
}

static int item_is_native_readable(int item_idx)
{
    uint8_t k = g_nm_items[item_idx].kind;
    return (k == NM_KIND_NATIVE_ENUM || k == NM_KIND_NATIVE_READ_JUMP || k == NM_KIND_CSTYLE_LUT);
}

static int item_is_grayout(int item_idx)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    if (it->kind == NM_KIND_CSTYLE_LUT)
        return 0; /* Always clickable so user can pick SD LUTs even when PP is on */
    if (it->kind == NM_KIND_NATIVE_ENUM || it->kind == NM_KIND_NATIVE_READ_JUMP)
        return g_live[item_idx].valid ? (int)g_live[item_idx].grayout : 0;
    if (it->kind == NM_KIND_ADDON_ENUM)
        return addon_is_grayout(it->proc_id);
    return 0;
}

static int item_opt_count(int item_idx)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    if (it->kind == NM_KIND_CSTYLE_LUT)
        return (int)it->n_opts + lut_active_look_count();
    if (it->kind == NM_KIND_NATIVE_ENUM || it->kind == NM_KIND_NATIVE_READ_JUMP)
        return (int)it->n_opts;
    if (it->kind == NM_KIND_ADDON_ENUM)
        return addon_opt_count(it->proc_id);
    return 0;
}

static int item_opt_val(int item_idx, int opt_i)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    if (it->kind == NM_KIND_CSTYLE_LUT && it->opts) {
        int nl = lut_active_look_count();
        if (nl <= 0)
            return (opt_i >= 0 && opt_i < (int)it->n_opts) ? (int)it->opts[opt_i].val : 0;
        if (opt_i == 0)
            return (int)it->opts[0].val; /* Sony Standard (turns LUT off) */
        if (opt_i >= 1 && opt_i <= nl)
            return 1000 + opt_i;         /* Custom SD LUT index */
        {
            int si = opt_i - nl;         /* Remaining Sony Creative Styles 1..11 */
            if (si >= 1 && si < (int)it->n_opts)
                return (int)it->opts[si].val;
        }
        return 0;
    }
    if ((it->kind == NM_KIND_NATIVE_ENUM || it->kind == NM_KIND_NATIVE_READ_JUMP) &&
        it->opts && opt_i >= 0 && opt_i < (int)it->n_opts)
        return (int)it->opts[opt_i].val;
    if (it->kind == NM_KIND_ADDON_ENUM)
        return addon_opt_val(it->proc_id, opt_i);
    return opt_i;
}

static void item_opt_label(int item_idx, int opt_i, char *buf, unsigned cap)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    buf[0] = '\0';
    if (it->kind == NM_KIND_CSTYLE_LUT && it->opts) {
        int nl = lut_active_look_count();
        if (nl <= 0) {
            if (opt_i >= 0 && opt_i < (int)it->n_opts)
                nm_cstr_append(buf, 0u, cap, it->opts[opt_i].label);
            return;
        }
        if (opt_i == 0) {
            nm_cstr_append(buf, 0u, cap, "原厂 · 标准 (关闭LUT)");
            return;
        }
        if (opt_i >= 1 && opt_i <= nl) {
            unsigned p = nm_cstr_append(buf, 0u, cap, "LUT · ");
            nm_cstr_append(buf, p, cap, a7r4_lut_get_name(opt_i));
            return;
        }
        {
            int si = opt_i - nl;
            if (si >= 1 && si < (int)it->n_opts) {
                unsigned p = nm_cstr_append(buf, 0u, cap, "原厂 · ");
                nm_cstr_append(buf, p, cap, it->opts[si].label);
                return;
            }
        }
        nm_cstr_append(buf, 0u, cap, "--");
        return;
    }
    if ((it->kind == NM_KIND_NATIVE_ENUM || it->kind == NM_KIND_NATIVE_READ_JUMP) &&
        it->opts && opt_i >= 0 && opt_i < (int)it->n_opts) {
        nm_cstr_append(buf, 0u, cap, it->opts[opt_i].label);
        return;
    }
    if (it->kind == NM_KIND_ADDON_ENUM) {
        addon_opt_label(it->proc_id, opt_i, buf, cap);
        return;
    }
    nm_cstr_append(buf, 0u, cap, "--");
}

static int item_get_cur_val(int item_idx, int *out_valid)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    if (it->kind == NM_KIND_CSTYLE_LUT) {
        if (a7r4_lut_is_ready() && a7r4_lut_get_selected() > 0) {
            if (out_valid) *out_valid = 1;
            return 1000 + a7r4_lut_get_selected();
        }
        if (out_valid) *out_valid = g_live[item_idx].valid ? 1 : 0;
        return (int)g_live[item_idx].val;
    }
    if (it->kind == NM_KIND_NATIVE_ENUM || it->kind == NM_KIND_NATIVE_READ_JUMP) {
        if (out_valid) *out_valid = g_live[item_idx].valid ? 1 : 0;
        return (int)g_live[item_idx].val;
    }
    if (it->kind == NM_KIND_ADDON_ENUM) {
        if (out_valid) *out_valid = 1;
        return addon_get_val(it->proc_id);
    }
    if (out_valid) *out_valid = 0;
    return 0;
}

static void item_cur_label(int item_idx, char *buf, unsigned cap)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    int valid = 0, val, i, n;
    buf[0] = '\0';
    if (it->kind == NM_KIND_CSTYLE_LUT) {
        if (a7r4_lut_is_ready() && a7r4_lut_get_selected() > 0) {
            nm_cstr_append(buf, 0u, cap, a7r4_lut_get_name(a7r4_lut_get_selected()));
            return;
        }
        if (!g_live[item_idx].valid) {
            nm_cstr_append(buf, 0u, cap, "...");
            return;
        }
        val = (int)g_live[item_idx].val;
        for (i = 0; i < (int)it->n_opts; i++) {
            if ((int)it->opts[i].val == val) {
                nm_cstr_append(buf, 0u, cap, it->opts[i].label);
                return;
            }
        }
        nm_cstr_append(buf, 0u, cap, "自定义");
        return;
    }
    if (it->kind == NM_KIND_NATIVE_JUMP) {
        nm_cstr_append(buf, 0u, cap, "原厂 ▶");
        return;
    }
    if (it->kind == NM_KIND_ADDON_ACTION) {
        switch (it->proc_id) {
        case NM_AD_AI_RESCAN:
        case NM_AD_SFX_RESCAN:
        case NM_AD_LUT_RESCAN:  nm_cstr_append(buf, 0u, cap, "刷新"); break;
        case NM_AD_SFX_PREVIEW: nm_cstr_append(buf, 0u, cap, "试听"); break;
        case NM_AD_FB_START:    nm_cstr_append(buf, 0u, cap, a7r4_fbr_is_running() ? "停止" : "开始"); break;
        case NM_AD_AFT_START:   nm_cstr_append(buf, 0u, cap, a7r4_aft_is_running() ? "停止" : "开始"); break;
        case NM_AD_HDR_START:   nm_cstr_append(buf, 0u, cap, a7r4_hdr_is_running() ? "停止" : "开始"); break;
        case NM_AD_OPEN_STOCK:  nm_cstr_append(buf, 0u, cap, "切换 ▶"); break;
        case NM_AD_RESET_ALL:   nm_cstr_append(buf, 0u, cap, "重置"); break;
        default:                nm_cstr_append(buf, 0u, cap, "执行"); break;
        }
        return;
    }
    val = item_get_cur_val(item_idx, &valid);
    if (!valid) {
        nm_cstr_append(buf, 0u, cap, "...");
        return;
    }
    n = item_opt_count(item_idx);
    for (i = 0; i < n; i++) {
        if (item_opt_val(item_idx, i) == val) {
            item_opt_label(item_idx, i, buf, cap);
            return;
        }
    }
    if (it->proc_id == 0x0028) {
        nm_cstr_append(buf, 0u, cap, "自定义");
    } else {
        unsigned p = nm_cstr_append(buf, 0u, cap, "#");
        nm_uint_append(buf, p, cap, (unsigned)(val & 0xffff));
    }
}

static int item_binary_toggle_state(int item_idx)
{
    char l0[16], l1[16];
    int valid = 0, val, is_onoff = 0, on_idx = -1;
    if (item_opt_count(item_idx) != 2)
        return -1;
    item_opt_label(item_idx, 0, l0, (unsigned)sizeof(l0));
    item_opt_label(item_idx, 1, l1, (unsigned)sizeof(l1));
    if ((nm_str_eq(l0, "开") && nm_str_eq(l1, "关")) ||
        (nm_str_eq(l0, "打开") && nm_str_eq(l1, "关闭")) ||
        (nm_str_eq(l0, "允许") && nm_str_eq(l1, "禁止"))) {
        is_onoff = 1;
        on_idx = 0;
    } else if ((nm_str_eq(l0, "关") && nm_str_eq(l1, "开")) ||
               (nm_str_eq(l0, "关闭") && nm_str_eq(l1, "打开"))) {
        is_onoff = 1;
        on_idx = 1;
    }
    if (!is_onoff)
        return -1;
    val = item_get_cur_val(item_idx, &valid);
    if (!valid)
        return -1;
    return (val == item_opt_val(item_idx, on_idx)) ? 1 : 0;
}

/* ---- Main-Thread Native RPC (QID_INPUT_MAIN) ---- */
void a7r4_newmenu_main_tick(void)
{
    int cmd = g_rpc_cmd;
    unsigned now;
    if (cmd == NM_RPC_NONE)
        return;
    g_rpc_cmd = NM_RPC_NONE;
    a7r4_dsb();
    now = a7r4_now_ms();

    if (cmd == NM_RPC_BATCH_GET) {
        unsigned i, n = g_rpc_count;
        int changed = 0;
        if (n > NM_RPC_MAX_BATCH) n = NM_RPC_MAX_BATCH;
        if (a7r4_native_mgr_ready()) {
            for (i = 0u; i < n; i++) {
                uint16_t idx = g_rpc_idxs[i];
                int v = -9999, rc, gr;
                if (idx >= NM_ITEM_COUNT) continue;
                if (!item_is_native_readable((int)idx)) continue;
                rc = a7r4_native_mgr_get(g_nm_items[idx].proc_id, &v);
                gr = a7r4_native_mgr_grayout(g_nm_items[idx].proc_id);
                if (!g_rpc_logged_once) {
                    g_rpc_logged_once = 1;
                    a7r4_log_hex("A7R4_NM_FIRST_GET_PROC=", (unsigned long)(unsigned)g_nm_items[idx].proc_id);
                    a7r4_log_hex("A7R4_NM_FIRST_GET_RC=", (unsigned long)(unsigned)rc);
                    a7r4_log_hex("A7R4_NM_FIRST_GET_VAL=", (unsigned long)(unsigned)v);
                }
                if (rc >= 0 && v != -9999) {
                    /* Respect optimistic holdoff window while Sony's async Model thread commits */
                    int in_hold = ((int)(g_live[idx].hold_until_ms - now) > 0);
                    uint8_t new_gr = gr ? 1u : 0u;
                    if (!in_hold) {
                        if (!g_live[idx].valid || g_live[idx].val != (int16_t)v) {
                            g_live[idx].val = (int16_t)v;
                            changed = 1;
                        }
                    } else if (g_live[idx].val == (int16_t)v) {
                        /* Hardware caught up with optimistic value -> clear holdoff early */
                        g_live[idx].hold_until_ms = 0u;
                    }
                    if (!g_live[idx].valid || g_live[idx].grayout != new_gr) {
                        g_live[idx].valid = 1u;
                        g_live[idx].grayout = new_gr;
                        changed = 1;
                    }
                } else if (g_live[idx].valid) {
                    g_live[idx].valid = 0u;
                    g_live[idx].grayout = 0u;
                    changed = 1;
                }
            }
        }
        g_rpc_changed = changed;
    } else if (cmd == NM_RPC_SET_VAL) {
        int rc = -1;
        if (a7r4_native_mgr_ready()) {
            rc = a7r4_native_mgr_set(g_rpc_proc, g_rpc_val);
            a7r4_log_hex("A7R4_NM_SET=",
                         ((unsigned long)(unsigned)g_rpc_proc << 16) |
                         ((unsigned long)(unsigned)g_rpc_val & 0xffffUL));
            a7r4_log_hex("A7R4_NM_SET_RC=", (unsigned long)(unsigned)rc);
        }
        g_rpc_set_rc = rc;
    }

    a7r4_dsb();
    g_rpc_done = 1;
    a7r4_dsb();
}

static unsigned collect_visible_native_idxs(uint16_t *out, unsigned cap)
{
    unsigned n = 0u;
    if (g_cat == 0) {
        if (g_sub[0] == 0) {
            unsigned i;
            for (i = 0u; i < 10u && n < cap; i++) {
                int idx = find_item_idx_by_id(g_nm_dash_ids[i]);
                if (idx >= 0 && item_is_native_readable(idx))
                    out[n++] = (uint16_t)idx;
            }
        } else {
            unsigned i;
            for (i = 0u; i < g_fav_cnt && n < cap; i++) {
                int idx = find_item_idx_by_id(g_favs[i]);
                if (idx >= 0 && item_is_native_readable(idx))
                    out[n++] = (uint16_t)idx;
            }
        }
    } else {
        uint16_t tmp[32];
        unsigned i, cnt = collect_cat_sub_items(g_cat, g_sub[g_cat], tmp, 32u);
        for (i = 0u; i < cnt && n < cap; i++) {
            if (item_is_native_readable((int)tmp[i]))
                out[n++] = tmp[i];
        }
    }
    return n;
}

static int rpc_wait_done(unsigned timeout_ms)
{
    unsigned start = a7r4_now_ms();
    while (!g_rpc_done && (unsigned)(a7r4_now_ms() - start) < timeout_ms)
        a7r4_nanosleep_ms(5u);
    return g_rpc_done ? 1 : 0;
}

static void rpc_refresh_visible(void)
{
    unsigned n;
    if (!a7r4_native_mgr_ready())
        return;
    n = collect_visible_native_idxs(g_rpc_idxs, NM_RPC_MAX_BATCH);
    if (n == 0u)
        return;
    g_rpc_count = n;
    g_rpc_changed = 0;
    g_rpc_done = 0;
    a7r4_dsb();
    g_rpc_cmd = NM_RPC_BATCH_GET;
    a7r4_dsb();
    if (rpc_wait_done(180u) && g_rpc_changed)
        g_dirty = 1;
    g_last_refresh_ms = a7r4_now_ms();
}

static int rpc_set_native(int item_idx, int new_val)
{
    if (!a7r4_native_mgr_ready()) {
        show_toast("相机数据服务未就绪，请稍候", 1500u);
        return -1;
    }
    g_rpc_proc = g_nm_items[item_idx].proc_id;
    g_rpc_val = new_val;
    g_rpc_set_rc = -1;
    g_rpc_done = 0;
    a7r4_dsb();
    g_rpc_cmd = NM_RPC_SET_VAL;
    a7r4_dsb();
    if (!rpc_wait_done(240u))
        return -1;
    if (g_rpc_set_rc > 0) {
        /* Optimistically reflect the committed value immediately; Sony's Model thread
         * finishes async commit within ~100-250ms, synced cleanly by g_delayed_refresh_ms. */
        unsigned now = a7r4_now_ms();
        g_live[item_idx].val = (int16_t)new_val;
        g_live[item_idx].valid = 1u;
        g_live[item_idx].hold_until_ms = now + 900u;
        g_delayed_refresh_ms = now + 450u;
        g_dirty = 1;
        return 1;
    }
    return 0;
}

/* ---- Software 2D Primitives & Dual-Size (22px / 18px) UTF-8 Renderer ---- */
static void fb_fill(uint16_t col)
{
    uint32_t pair = ((uint32_t)col << 16) | (uint32_t)col;
    uint32_t *p = (uint32_t *)g_draw_fb;
    unsigned i;
    if (!p) return;
    for (i = 0u; i < (A7R4_FB_PIXELS / 2u); i++)
        p[i] = pair;
}

static void fb_darken_all(void)
{
    uint32_t *p = (uint32_t *)g_draw_fb;
    unsigned i;
    if (!p) return;
    for (i = 0u; i < (A7R4_FB_PIXELS / 2u); i++) {
        uint32_t v = p[i];
        p[i] = ((v >> 1) & 0x77707770u) | 0x000f000fu;
    }
}

static void fb_rect(int x, int y, int w, int h, uint16_t col)
{
    int x0 = x, y0 = y, x1 = x + w, y1 = y + h, row, cx;
    if (!g_draw_fb || w <= 0 || h <= 0) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int)A7R4_FB_W) x1 = (int)A7R4_FB_W;
    if (y1 > (int)A7R4_FB_H) y1 = (int)A7R4_FB_H;
    for (row = y0; row < y1; row++) {
        uint16_t *dst = g_draw_fb + (unsigned)row * A7R4_FB_W;
        for (cx = x0; cx < x1; cx++)
            dst[cx] = col;
    }
}

static void fb_frame(int x, int y, int w, int h, int t, uint16_t col)
{
    fb_rect(x, y, w, t, col);
    fb_rect(x, y + h - t, w, t, col);
    fb_rect(x, y, t, h, col);
    fb_rect(x + w - t, y, t, h, col);
}

static void fb_rrect(int x, int y, int w, int h, uint16_t col)
{
    if (w < 6 || h < 6) {
        fb_rect(x, y, w, h, col);
        return;
    }
    fb_rect(x + 2, y, w - 4, 1, col);
    fb_rect(x + 1, y + 1, w - 2, 1, col);
    fb_rect(x, y + 2, w, h - 4, col);
    fb_rect(x + 1, y + h - 2, w - 2, 1, col);
    fb_rect(x + 2, y + h - 1, w - 4, 1, col);
}

static inline uint16_t blend4444(uint16_t bg, uint16_t fg, unsigned q)
{
    unsigned fr, fg_c, fb, br, bg_c, bb, w_fg, w_bg;
    if (q >= 3u) return fg;
    w_fg = (q == 2u) ? 11u : 5u;
    w_bg = 16u - w_fg;
    fr   = (fg >> 12) & 0xfu;
    fg_c = (fg >> 8)  & 0xfu;
    fb   = (fg >> 4)  & 0xfu;
    br   = (bg >> 12) & 0xfu;
    bg_c = (bg >> 8)  & 0xfu;
    bb   = (bg >> 4)  & 0xfu;
    return NM_C((fr * w_fg + br * w_bg + 8u) >> 4,
                (fg_c * w_fg + bg_c * w_bg + 8u) >> 4,
                (fb * w_fg + bb * w_bg + 8u) >> 4,
                15u);
}

static const struct nm_glyph *find_glyph(const struct nm_glyph *tbl, unsigned cnt, uint16_t cp)
{
    unsigned lo = 0u, hi = cnt;
    while (lo < hi) {
        unsigned mid = (lo + hi) >> 1;
        uint16_t v = tbl[mid].cp;
        if (v == cp)
            return &tbl[mid];
        if (v < cp)
            lo = mid + 1u;
        else
            hi = mid;
    }
    return NULL;
}

static uint16_t utf8_next(const char **pp)
{
    const uint8_t *s = (const uint8_t *)(*pp);
    uint8_t c0 = s[0];
    if (c0 == 0u) return 0u;
    if (c0 < 0x80u) {
        *pp = (const char *)(s + 1);
        return (uint16_t)c0;
    }
    if ((c0 & 0xe0u) == 0xc0u && s[1] != 0u) {
        *pp = (const char *)(s + 2);
        return (uint16_t)(((unsigned)(c0 & 0x1fu) << 6) | (unsigned)(s[1] & 0x3fu));
    }
    if ((c0 & 0xf0u) == 0xe0u && s[1] != 0u && s[2] != 0u) {
        *pp = (const char *)(s + 3);
        return (uint16_t)(((unsigned)(c0 & 0x0fu) << 12) |
                          ((unsigned)(s[1] & 0x3fu) << 6) |
                          (unsigned)(s[2] & 0x3fu));
    }
    *pp = (const char *)(s + 1);
    return (uint16_t)'?';
}

static int text_width_sz(int sz, const char *s)
{
    const struct nm_glyph *tbl = (sz <= 18) ? g_nm_glyphs18 : g_nm_glyphs22;
    unsigned cnt = (sz <= 18) ? NM_FONT18_COUNT : NM_FONT22_COUNT;
    int w = 0;
    const char *p = s;
    if (!p) return 0;
    while (*p) {
        uint16_t cp = utf8_next(&p);
        const struct nm_glyph *g = find_glyph(tbl, cnt, cp);
        if (!g) g = find_glyph(tbl, cnt, (uint16_t)'?');
        w += g ? (int)g->adv : 10;
    }
    return w;
}

static int draw_text_sz(int sz, int x, int y, int max_x, uint16_t fg, const char *s)
{
    const struct nm_glyph *tbl = (sz <= 18) ? g_nm_glyphs18 : g_nm_glyphs22;
    const uint8_t *font_bits   = (sz <= 18) ? g_nm_font18_bits : g_nm_font22_bits;
    unsigned cnt = (sz <= 18) ? NM_FONT18_COUNT : NM_FONT22_COUNT;
    unsigned fh  = (sz <= 18) ? NM_FONT18_H : NM_FONT22_H;
    const char *p = s;
    if (!g_draw_fb || !p) return x;
    while (*p) {
        uint16_t cp = utf8_next(&p);
        const struct nm_glyph *g = find_glyph(tbl, cnt, cp);
        unsigned gw, stride, gy, gx;
        const uint8_t *bits;
        if (!g) g = find_glyph(tbl, cnt, (uint16_t)'?');
        if (!g) { x += 10; continue; }
        gw = g->w;
        if (x + (int)g->adv > max_x)
            break;
        stride = (gw + 3u) >> 2;
        bits = font_bits + g->off;
        for (gy = 0u; gy < fh; gy++) {
            int py = y + (int)gy;
            uint16_t *row;
            if (py < 0 || py >= (int)A7R4_FB_H) continue;
            row = g_draw_fb + (unsigned)py * A7R4_FB_W;
            for (gx = 0u; gx < gw; gx++) {
                int px = x + (int)gx;
                unsigned q;
                if (px < 0 || px >= max_x || px >= (int)A7R4_FB_W) continue;
                q = (bits[gy * stride + (gx >> 2)] >> ((gx & 3u) * 2u)) & 3u;
                if (q != 0u)
                    row[px] = blend4444(row[px], fg, q);
            }
        }
        x += (int)g->adv;
    }
    return x;
}

/* Draw at 22px if it fits, otherwise automatically step down to 18px so nothing clips */
static void draw_text_fit(int x, int y_box, int h_box, int max_x, uint16_t fg, const char *s)
{
    int avail = max_x - x;
    int sz = (text_width_sz(22, s) <= avail) ? 22 : 18;
    int ty = y_box + ((h_box - sz) >> 1);
    draw_text_sz(sz, x, ty, max_x, fg, s);
}

static void draw_text_centered_fit(int x, int y, int w, int h, uint16_t fg, const char *s)
{
    int tw22 = text_width_sz(22, s);
    int sz = (tw22 <= w - 6) ? 22 : 18;
    int tw = (sz == 22) ? tw22 : text_width_sz(18, s);
    int tx = x + ((w - tw) >> 1);
    int ty = y + ((h - sz) >> 1);
    if (tx < x + 2) tx = x + 2;
    draw_text_sz(sz, tx, ty, x + w - 2, fg, s);
}

static void draw_text_centered_sz(int sz, int x, int y, int w, int h, uint16_t fg, const char *s)
{
    int tw = text_width_sz(sz, s);
    int tx = x + ((w - tw) >> 1);
    int ty = y + ((h - sz) >> 1);
    if (tx < x + 2) tx = x + 2;
    draw_text_sz(sz, tx, ty, x + w - 2, fg, s);
}

/* ---- Widget Helpers ---- */
static void draw_toggle_pill(int x, int y, int on, int grayout)
{
    /* 74x32 large pill capsule with 22px 开/关 text */
    uint16_t bg = grayout ? COL_BORDER : (on ? COL_PILL_ON : COL_PILL_OFF);
    uint16_t knob = grayout ? COL_TEXT_GRAY : COL_WHITE;
    uint16_t tc = grayout ? COL_TEXT_GRAY : COL_TEXT;
    fb_rrect(x, y, 74, 32, bg);
    if (on) {
        fb_rrect(x + 47, y + 4, 23, 24, knob);
        draw_text_sz(22, x + 13, y + 5, x + 45, tc, "开");
    } else {
        fb_rrect(x + 4, y + 4, 23, 24, knob);
        draw_text_sz(22, x + 37, y + 5, x + 70, tc, "关");
    }
}

static void draw_item_row(int rx, int ry, int rw, int rh, int item_idx, int selected, int show_cat_dot)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    int gray = item_is_grayout(item_idx);
    int is_fav = (fav_find(it->id) >= 0);
    int bin_st = item_binary_toggle_state(item_idx);
    uint16_t row_bg = selected ? COL_SEL_BG : COL_CARD_BG;
    uint16_t title_col = gray ? COL_TEXT_GRAY : (selected ? COL_WHITE : COL_TEXT);
    int star_x = rx + rw - 32;
    int val_x1 = star_x - 4;
    int val_w = 122;
    int val_x0 = val_x1 - val_w;
    int tx = rx + 10;
    char vbuf[40];

    fb_rrect(rx, ry, rw, rh, row_bg);
    if (selected)
        fb_frame(rx, ry, rw, rh, 2, COL_ORANGE);
    else
        fb_frame(rx, ry, rw, rh, 1, COL_BORDER);

    if (show_cat_dot && it->cat >= 1u && it->cat <= 6u) {
        fb_rrect(rx + 8, ry + 18, 6, rh - 36, g_nm_cats[it->cat].accent);
        tx = rx + 20;
    }

    draw_text_fit(tx, ry, rh, val_x0 - 6, title_col, it->name);

    /* Right control / value pill */
    if (bin_st >= 0 && it->kind != NM_KIND_NATIVE_JUMP &&
        it->kind != NM_KIND_NATIVE_READ_JUMP && it->kind != NM_KIND_ADDON_ACTION) {
        draw_toggle_pill(val_x1 - 76, ry + ((rh - 32) >> 1), bin_st, gray);
    } else if (it->kind == NM_KIND_NATIVE_JUMP) {
        fb_rrect(val_x0 + 12, ry + 10, val_w - 12, rh - 20, COL_JUMP_BG);
        fb_frame(val_x0 + 12, ry + 10, val_w - 12, rh - 20, 1, COL_JUMP_FG);
        draw_text_centered_fit(val_x0 + 12, ry + 10, val_w - 12, rh - 20, COL_JUMP_FG, "原厂 ▶");
    } else if (it->kind == NM_KIND_NATIVE_READ_JUMP) {
        char jbuf[44];
        unsigned p;
        item_cur_label(item_idx, vbuf, (unsigned)sizeof(vbuf));
        p = nm_cstr_append(jbuf, 0u, (unsigned)sizeof(jbuf), vbuf);
        nm_cstr_append(jbuf, p, (unsigned)sizeof(jbuf), "▶");
        fb_rrect(val_x0, ry + 10, val_w, rh - 20, COL_JUMP_BG);
        fb_frame(val_x0, ry + 10, val_w, rh - 20, 1, COL_JUMP_FG);
        draw_text_centered_fit(val_x0, ry + 10, val_w, rh - 20, COL_JUMP_FG, jbuf);
    } else if (it->kind == NM_KIND_ADDON_ACTION) {
        int running = (it->proc_id == NM_AD_FB_START && a7r4_fbr_is_running()) ||
                      (it->proc_id == NM_AD_AFT_START && a7r4_aft_is_running()) ||
                      (it->proc_id == NM_AD_HDR_START && a7r4_hdr_is_running());
        uint16_t abg = running ? COL_ACT_RUN : COL_ACT_BG;
        item_cur_label(item_idx, vbuf, (unsigned)sizeof(vbuf));
        fb_rrect(val_x0 + 16, ry + 10, val_w - 16, rh - 20, abg);
        draw_text_centered_fit(val_x0 + 16, ry + 10, val_w - 16, rh - 20, COL_WHITE, vbuf);
    } else {
        int lut_on = (it->kind == NM_KIND_CSTYLE_LUT ||
                      (it->kind == NM_KIND_ADDON_ENUM && it->proc_id == NM_AD_LUT_SELECT)) &&
                     a7r4_lut_is_ready() && a7r4_lut_get_selected() > 0;
        item_cur_label(item_idx, vbuf, (unsigned)sizeof(vbuf));
        fb_rrect(val_x0, ry + 10, val_w, rh - 20,
                 gray ? COL_MID_BG : (lut_on ? COL_LUT_BG : COL_PILL_VAL));
        if (lut_on)
            fb_frame(val_x0, ry + 10, val_w, rh - 20, 1, COL_LUT_FG);
        draw_text_centered_fit(val_x0, ry + 10, val_w, rh - 20,
                               gray ? COL_TEXT_GRAY :
                               (lut_on ? COL_LUT_FG : (selected ? COL_ORANGE_HI : COL_TEXT)),
                               vbuf);
    }

    /* Favorite Star Icon */
    draw_text_centered_sz(22, star_x, ry, 32, rh, is_fav ? COL_STAR_ON : COL_STAR_OFF, is_fav ? "★" : "☆");
}

static void draw_scrollbar(int x, int y, int h, int top, int vis, int total)
{
    int th, ty, max_top;
    if (total <= vis || total <= 0) return;
    fb_rect(x, y, 4, h, COL_BORDER);
    th = nm_sdiv(h * vis, total);
    if (th < 26) th = 26;
    max_top = total - vis;
    ty = y + nm_sdiv((h - th) * top, max_top);
    fb_rrect(x, ty, 4, th, COL_ORANGE);
}

/* ---- Main Screen Rendering ---- */
static void render_modal(void)
{
    const struct nm_item_def *it = &g_nm_items[g_modal_item_idx];
    int vis = g_modal_n_opts;
    int mw = L_MODAL_W, mh, mx, my, i;
    int title_max_x;
    if (vis > L_MODAL_VIS) vis = L_MODAL_VIS;
    if (vis < 1) vis = 1;
    mh = 54 + vis * L_MODAL_PITCH + 14;
    mx = ((int)A7R4_FB_W - mw) >> 1;
    my = ((int)A7R4_FB_H - mh) >> 1;

    fb_darken_all();
    fb_rrect(mx, my, mw, mh, COL_MODAL_BG);
    fb_frame(mx, my, mw, mh, 2, COL_ORANGE);
    fb_rect(mx + 2, my + 2, mw - 4, 4, COL_ORANGE);

    title_max_x = mx + mw - 56;
    if (g_modal_n_opts > L_MODAL_VIS) {
        char cbuf[20];
        unsigned cp = nm_uint_append(cbuf, 0u, (unsigned)sizeof(cbuf), (unsigned)(g_modal_sel + 1));
        cp = nm_cstr_append(cbuf, cp, (unsigned)sizeof(cbuf), "/");
        nm_uint_append(cbuf, cp, (unsigned)sizeof(cbuf), (unsigned)g_modal_n_opts);
        draw_text_centered_sz(18, mx + mw - 122, my + 12, 70, 30, COL_TEXT_DIM, cbuf);
        title_max_x = mx + mw - 126;
    }

    draw_text_fit(mx + 16, my + 6, 44, title_max_x, COL_WHITE, it->name);
    fb_rrect(mx + mw - 48, my + 11, 36, 32, COL_EXIT_BTN);
    draw_text_centered_sz(22, mx + mw - 48, my + 11, 36, 32, COL_TEXT, "✕");
    fb_rect(mx + 10, my + 50, mw - 20, 1, COL_BORDER);

    for (i = 0; i < vis; i++) {
        int oi = g_modal_top + i;
        int ry = my + 56 + i * L_MODAL_PITCH;
        int is_sel = (oi == g_modal_sel);
        int opt_v = item_opt_val(g_modal_item_idx, oi);
        int is_cur = (opt_v == g_modal_cur_val);
        int is_lut_row = (it->kind == NM_KIND_CSTYLE_LUT && opt_v >= 1000) ||
                         (it->kind == NM_KIND_ADDON_ENUM && it->proc_id == NM_AD_LUT_SELECT && opt_v > 0);
        char lbl[48];
        if (oi >= g_modal_n_opts) break;
        item_opt_label(g_modal_item_idx, oi, lbl, (unsigned)sizeof(lbl));
        fb_rrect(mx + 12, ry, mw - 30, L_MODAL_PITCH - 6, is_sel ? COL_SEL_BG : COL_CARD_BG);
        if (is_sel)
            fb_frame(mx + 12, ry, mw - 30, L_MODAL_PITCH - 6, 2, COL_ORANGE);
        else
            fb_frame(mx + 12, ry, mw - 30, L_MODAL_PITCH - 6, 1, COL_BORDER);
        if (is_cur)
            draw_text_sz(22, mx + 22, ry + 14, mx + 48, is_lut_row ? COL_LUT_FG : COL_ORANGE_HI, "✓");
        draw_text_fit(mx + 50, ry, L_MODAL_PITCH - 6, mx + mw - 26,
                      is_sel ? COL_WHITE :
                      (is_cur ? (is_lut_row ? COL_LUT_FG : COL_ORANGE_HI) :
                       (is_lut_row ? COL_LUT_FG : COL_TEXT)),
                      lbl);
    }
    draw_scrollbar(mx + mw - 12, my + 56, vis * L_MODAL_PITCH - 6, g_modal_top, vis, g_modal_n_opts);
}

static void render_menu(void)
{
    int i, back_idx;
    const struct nm_cat_def *cur_cat = &g_nm_cats[g_cat];
    const char *hint_str = "方向键/触屏操作 · 确认修改 · 右键★收藏 · Fn切原厂";
    uint16_t hint_col = COL_TEXT_DIM;
    unsigned now = a7r4_now_ms();
    const uint16_t *prev_fb;

    if (!g_canvas_buf[0] || !g_canvas_buf[1])
        return;

    /* Draw completely into the INACTIVE RAM buffer so fb_ioctl_hook never stalls */
    back_idx = g_canvas_idx ^ 1;
    g_draw_fb = g_canvas_buf[back_idx];

    fb_fill(COL_BG);

    /* 1. Top Header Bar (46px) */
    fb_rect(0, 0, (int)A7R4_FB_W, L_TOP_H, COL_TOPBAR);
    fb_rect(0, 0, (int)A7R4_FB_W, 4, cur_cat->accent);
    fb_rect(0, L_TOP_H - 1, (int)A7R4_FB_W, 1, COL_BORDER);
    draw_text_fit(12, 4, L_TOP_H - 4, 426, COL_WHITE, cur_cat->title);

    /* Top-right quick buttons: [Fn原厂] and [✕退出] */
    fb_rrect(432, 8, 102, 32, COL_STOCK_BTN);
    fb_frame(432, 8, 102, 32, 1, COL_BORDER_LT);
    draw_text_centered_fit(432, 8, 102, 32, COL_JUMP_FG, "Fn原厂");

    fb_rrect(542, 8, 90, 32, COL_EXIT_BTN);
    fb_frame(542, 8, 90, 32, 1, COL_BORDER_LT);
    draw_text_centered_fit(542, 8, 90, 32, COL_TEXT, "✕ 退出");

    /* 2. Left Vertical Color-Coded Category Rail (118px) */
    fb_rect(0, L_TOP_H, L_RAIL_W, L_BOT_Y - L_TOP_H, COL_RAIL_BG);
    fb_rect(L_RAIL_W - 1, L_TOP_H, 1, L_BOT_Y - L_TOP_H, COL_BORDER);

    for (i = 0; i < 7; i++) {
        int ry = L_RAIL_Y0 + i * L_RAIL_PITCH;
        int is_cur = (i == g_cat);
        int is_foc = (is_cur && g_focus == 0);
        uint16_t bg = is_foc ? COL_SEL_BG : (is_cur ? COL_SEL_MID : COL_RAIL_BG);
        fb_rrect(4, ry, L_RAIL_W - 9, L_RAIL_H, bg);
        fb_rect(5, ry + 5, 5, L_RAIL_H - 10, g_nm_cats[i].accent);
        if (is_foc)
            fb_frame(4, ry, L_RAIL_W - 9, L_RAIL_H, 2, COL_ORANGE);
        else if (is_cur)
            fb_frame(4, ry, L_RAIL_W - 9, L_RAIL_H, 1, g_nm_cats[i].accent);
        draw_text_fit(15, ry, L_RAIL_H, L_RAIL_W - 6,
                      is_cur ? COL_WHITE : COL_TEXT_DIM, g_nm_cats[i].name);
    }

    /* Bottom-left Stock Menu button */
    fb_rrect(5, 389, L_RAIL_W - 11, 42, COL_STOCK_BTN);
    fb_frame(5, 389, L_RAIL_W - 11, 42, 1, COL_JUMP_FG);
    draw_text_centered_fit(5, 389, L_RAIL_W - 11, 42, COL_JUMP_FG, "原厂菜单");

    /* 3. Content Area */
    if (g_cat == 0) {
        int sub = g_sub[0];
        char fav_hdr[32];
        unsigned fp;

        fb_rrect(124, 50, 250, 38, (sub == 0) ? (g_focus == 1 ? COL_SEL_BG : COL_SEL_MID) : COL_CARD_BG);
        fb_frame(124, 50, 250, 38, (sub == 0 && g_focus == 1) ? 2 : 1,
                 (sub == 0) ? COL_ORANGE : COL_BORDER);
        if (sub == 0) fb_rect(126, 85, 246, 3, COL_ORANGE);
        draw_text_centered_fit(124, 50, 250, 36, (sub == 0) ? COL_WHITE : COL_TEXT_DIM, "状态总览");

        fp = nm_cstr_append(fav_hdr, 0u, (unsigned)sizeof(fav_hdr), "★ 我的收藏 (");
        fp = nm_uint_append(fav_hdr, fp, (unsigned)sizeof(fav_hdr), g_fav_cnt);
        nm_cstr_append(fav_hdr, fp, (unsigned)sizeof(fav_hdr), ")");

        fb_rrect(382, 50, 250, 38, (sub == 1) ? (g_focus == 1 ? COL_SEL_BG : COL_SEL_MID) : COL_CARD_BG);
        fb_frame(382, 50, 250, 38, (sub == 1 && g_focus == 1) ? 2 : 1,
                 (sub == 1) ? COL_ORANGE : COL_BORDER);
        if (sub == 1) fb_rect(384, 85, 246, 3, COL_ORANGE);
        draw_text_centered_fit(382, 50, 250, 36, (sub == 1) ? COL_WHITE : COL_TEXT_DIM, fav_hdr);

        if (sub == 0) {
            /* 2x5 Live Status Cards */
            for (i = 0; i < 10; i++) {
                int col = i & 1;
                int row = i >> 1;
                int cx = col ? L_DASH_X1 : L_DASH_X0;
                int cy = L_DASH_Y0 + row * L_DASH_PITCH;
                int idx = find_item_idx_by_id(g_nm_dash_ids[i]);
                int is_sel = (g_focus == 2 && g_dash_sel == i);
                if (idx < 0) continue;
                {
                    const struct nm_item_def *it = &g_nm_items[idx];
                    int gray = item_is_grayout(idx);
                    int bin_st = item_binary_toggle_state(idx);
                    char vbuf[36];
                    item_cur_label(idx, vbuf, (unsigned)sizeof(vbuf));
                    fb_rrect(cx, cy, L_DASH_W, L_DASH_H, is_sel ? COL_SEL_BG : COL_CARD_BG);
                    fb_rect(cx + 2, cy + 6, 5, L_DASH_H - 12, g_nm_cats[it->cat].accent);
                    if (is_sel) {
                        fb_frame(cx, cy, L_DASH_W, L_DASH_H, 2, COL_ORANGE);
                        hint_str = gray ? "当前拍摄模式不可更改此项（灰显）" : it->hint;
                        hint_col = gray ? COL_ORANGE_HI : COL_TEXT;
                    } else {
                        fb_frame(cx, cy, L_DASH_W, L_DASH_H, 1, COL_BORDER);
                    }
                    draw_text_sz(18, cx + 14, cy + 6, cx + L_DASH_W - 8, COL_TEXT_DIM, it->name);
                    if (bin_st >= 0) {
                        draw_toggle_pill(cx + L_DASH_W - 82, cy + 26, bin_st, gray);
                        draw_text_sz(22, cx + 14, cy + 31, cx + L_DASH_W - 88,
                                     gray ? COL_TEXT_GRAY : (bin_st ? COL_ORANGE_HI : COL_TEXT_DIM),
                                     bin_st ? "已开启" : "已关闭");
                    } else {
                        int lut_on = (it->kind == NM_KIND_CSTYLE_LUT) &&
                                     a7r4_lut_is_ready() && a7r4_lut_get_selected() > 0;
                        if (it->kind == NM_KIND_NATIVE_READ_JUMP) {
                            unsigned p = 0u;
                            while (vbuf[p] && p + 5u < sizeof(vbuf)) p++;
                            nm_cstr_append(vbuf, p, (unsigned)sizeof(vbuf), " ▶");
                        } else if (lut_on) {
                            char lbuf[40];
                            unsigned p = nm_cstr_append(lbuf, 0u, (unsigned)sizeof(lbuf), "LUT·");
                            nm_cstr_append(lbuf, p, (unsigned)sizeof(lbuf), vbuf);
                            nm_cstr_append(vbuf, 0u, (unsigned)sizeof(vbuf), lbuf);
                        }
                        draw_text_fit(cx + 14, cy + 28, 30, cx + L_DASH_W - 8,
                                      gray ? COL_TEXT_GRAY :
                                      (lut_on ? COL_LUT_FG :
                                       (it->kind == NM_KIND_NATIVE_READ_JUMP ? COL_JUMP_FG :
                                        (is_sel ? COL_ORANGE_HI : COL_WHITE))),
                                      vbuf);
                    }
                }
            }
        } else {
            /* Favorites List (5 large rows) */
            if (g_fav_cnt == 0u) {
                draw_text_centered_sz(18, 124, 210, 508, 40, COL_TEXT_DIM,
                                      "暂无收藏：在各分类点行尾 ☆ 或按右键加入");
            } else {
                for (i = 0; i < L_FAV_VIS; i++) {
                    int fi = g_item_top + i;
                    int idx, is_sel;
                    if (fi >= (int)g_fav_cnt) break;
                    idx = find_item_idx_by_id(g_favs[fi]);
                    if (idx < 0) continue;
                    is_sel = (g_focus == 2 && g_item_sel == fi);
                    draw_item_row(L_FAV_X0, L_FAV_Y0 + i * L_FAV_PITCH, 504, L_FAV_H, idx, is_sel, 1);
                    if (is_sel) {
                        int gr = item_is_grayout(idx);
                        hint_str = gr ? "当前拍摄模式不可更改此项（灰显）" : g_nm_items[idx].hint;
                        hint_col = gr ? COL_ORANGE_HI : COL_TEXT;
                    }
                }
                draw_scrollbar(632, L_FAV_Y0, L_FAV_VIS * L_FAV_PITCH - 6, g_item_top, L_FAV_VIS, (int)g_fav_cnt);
            }
        }
    } else {
        /* 3-Column Layout: Middle Sub-Category Rail (134px) + Right Item List (388px) */
        uint16_t list_idxs[32];
        unsigned list_cnt = collect_cat_sub_items(g_cat, g_sub[g_cat], list_idxs, 32u);

        fb_rect(L_MID_X0, L_TOP_H, L_MID_W, L_BOT_Y - L_TOP_H, COL_MID_BG);
        fb_rect(L_MID_X0 + L_MID_W - 1, L_TOP_H, 1, L_BOT_Y - L_TOP_H, COL_BORDER);

        for (i = 0; i < (int)cur_cat->n_subs; i++) {
            int sy = L_MID_Y0 + i * L_MID_PITCH;
            int is_cur = (i == g_sub[g_cat]);
            int is_foc = (is_cur && g_focus == 1);
            uint16_t bg = is_foc ? COL_SEL_BG : (is_cur ? COL_SEL_MID : COL_MID_BG);
            fb_rrect(L_MID_X0 + 4, sy, L_MID_W - 9, L_MID_H, bg);
            if (is_cur)
                fb_rect(L_MID_X0 + 5, sy + 8, 4, L_MID_H - 16, cur_cat->accent);
            if (is_foc)
                fb_frame(L_MID_X0 + 4, sy, L_MID_W - 9, L_MID_H, 2, COL_ORANGE);
            else if (is_cur)
                fb_frame(L_MID_X0 + 4, sy, L_MID_W - 9, L_MID_H, 1, COL_BORDER_LT);
            draw_text_fit(L_MID_X0 + 13, sy, L_MID_H, L_MID_X0 + L_MID_W - 8,
                          is_cur ? COL_WHITE : COL_TEXT_DIM, cur_cat->subs[i]);
        }

        /* Right Item List (6 large rows) */
        for (i = 0; i < L_LIST_VIS; i++) {
            int li = g_item_top + i;
            int idx, is_sel;
            if (li >= (int)list_cnt) break;
            idx = (int)list_idxs[li];
            is_sel = (g_focus == 2 && g_item_sel == li);
            draw_item_row(L_LIST_X0 + 6, L_LIST_Y0 + i * L_LIST_PITCH, 370, L_LIST_H, idx, is_sel, 0);
            if (is_sel) {
                int gr = item_is_grayout(idx);
                hint_str = gr ? "当前拍摄模式不可更改此项（灰显）" : g_nm_items[idx].hint;
                hint_col = gr ? COL_ORANGE_HI : COL_TEXT;
            }
        }
        draw_scrollbar(632, L_LIST_Y0, L_LIST_VIS * L_LIST_PITCH - 6, g_item_top, L_LIST_VIS, (int)list_cnt);
    }

    /* 4. Bottom Hint / Toast Bar (44px, 18px Medium font) */
    fb_rect(0, L_BOT_Y, (int)A7R4_FB_W, (int)A7R4_FB_H - L_BOT_Y, COL_TOPBAR);
    fb_rect(0, L_BOT_Y, (int)A7R4_FB_W, 1, COL_BORDER);
    if (g_toast[0] != '\0' && (int)(g_toast_until_ms - now) > 0) {
        fb_rrect(10, L_BOT_Y + 6, 620, 32, COL_TOAST_BG);
        draw_text_centered_sz(18, 10, L_BOT_Y + 6, 620, 32, COL_WHITE, g_toast);
    } else {
        draw_text_sz(18, 12, L_BOT_Y + 13, 628, hint_col, hint_str);
    }

    /* 5. Optional Inline Picker Modal */
    if (g_modal_open)
        render_modal();

    /* Present via lock-free diff-blit (or full blit on open / forced refresh) */
    prev_fb = (g_has_prev_frame && !g_force_full_blit) ? g_canvas_buf[g_canvas_idx] : NULL;
    g_force_full_blit = 0;
    a7r4_fb_menu_present(g_draw_fb, prev_fb);
    g_canvas_idx = back_idx;
    g_has_prev_frame = 1;
}

/* ---- Open / Close & External Dismiss ---- */
static volatile unsigned g_nm_ext_code;
static void newmenu_ext_dismiss_cb(unsigned code, unsigned status)
{
    (void)status;
    if (g_nm_open || g_nm_arm_open) {
        g_nm_ext_code = code;
        g_nm_open = 0;
        g_nm_arm_open = 0;
        g_nm_ext_dismissed = 1;
        a7r4_dsb();
        a7r4_fb_menu_hide();
    }
}

static void newmenu_hide_and_unlock(int passthrough_ms)
{
    g_modal_open = 0;
    g_tch_active = 0;
    g_nm_open = 0;
    g_nm_arm_open = 0;
    g_has_prev_frame = 0;
    if (passthrough_ms > 0)
        g_nm_passthrough_until_ms = a7r4_now_ms() + (unsigned)passthrough_ms;
    a7r4_dsb();
    a7r4_input_set_ext_dismiss_cb(NULL);
    a7r4_input_set_swallow(0, 0);
    a7r4_input_flush();
    a7r4_fb_menu_hide();
    a7r4_log_str("A7R4_NEWMENU_CLOSE\n");
}

static void request_exit_to_liveview(void)
{
    newmenu_hide_and_unlock(1000);
    g_pending_exit_vsm = 1;
}

static void request_open_stock_menu(void)
{
    newmenu_hide_and_unlock(1500);
    g_pending_stock_open = 1;
}

static void request_native_jump(int cat, int page, int row, int enter_sub)
{
    newmenu_hide_and_unlock(2000);
    g_pending_jump = 1;
    g_jump_cat = cat;
    g_jump_page = page;
    g_jump_row = row;
    g_jump_enter = enter_sub;
}

/* ---- Item Activation & Option Selection ---- */
static void apply_item_option(int item_idx, int opt_i)
{
    const struct nm_item_def *it = &g_nm_items[item_idx];
    int val = item_opt_val(item_idx, opt_i);
    if (it->kind == NM_KIND_CSTYLE_LUT) {
        char msg[64];
        unsigned p;
        if (val >= 1000) {
            int lut_i = val - 1000;
            if (!a7r4_lut_is_ready())
                (void)lut_ensure_ready_with_scan(0);
            a7r4_lut_select(lut_i);
            p = nm_cstr_append(msg, 0u, (unsigned)sizeof(msg), "已启用 LUT: ");
            nm_cstr_append(msg, p, (unsigned)sizeof(msg), a7r4_lut_get_name(lut_i));
            show_toast(msg, 1600u);
            g_dirty = 1;
        } else {
            int had_lut = (a7r4_lut_is_ready() && a7r4_lut_get_selected() > 0);
            int rc;
            if (had_lut)
                a7r4_lut_select(0);
            rc = rpc_set_native(item_idx, val);
            if (rc == 0) {
                show_toast(had_lut ? "已关闭 LUT（当前模式原厂创意风格锁定）"
                                   : "当前模式无法更改原厂创意风格（如已开PP）", 2000u);
            } else if (had_lut) {
                show_toast("已关闭 LUT，切回原厂创意风格", 1400u);
            }
            g_dirty = 1;
        }
        return;
    }
    if (it->kind == NM_KIND_NATIVE_ENUM) {
        int rc = rpc_set_native(item_idx, val);
        if (rc == 0) {
            /* Sony rejected direct 1-int setValue (complex sub-menu item):
             * seamlessly jump straight to Sony's exact native subpage! */
            if (it->j_cat >= 1u && it->j_cat <= 7u) {
                request_native_jump((int)it->j_cat, (int)it->j_page, (int)it->j_row, 1);
            } else {
                show_toast("当前拍摄模式下无法修改该选项", 1600u);
            }
        }
    } else if (it->kind == NM_KIND_ADDON_ENUM) {
        addon_set_val(it->proc_id, val);
        g_dirty = 1;
    }
}

static void execute_addon_action(int ad_id)
{
    char msg[72];
    unsigned p;
    switch (ad_id) {
    case NM_AD_LUT_RESCAN: {
        int cnt = lut_ensure_ready_with_scan(1);
        int packs = a7r4_lut_pack_count();
        if (cnt < 0) {
            show_toast("LUT 引擎未就绪，请检查日志", 2000u);
        } else if (cnt > 0) {
            p = nm_cstr_append(msg, 0u, (unsigned)sizeof(msg), "SD 卡 LUT 扫描完成：");
            p = nm_uint_append(msg, p, (unsigned)sizeof(msg), (unsigned)packs);
            p = nm_cstr_append(msg, p, (unsigned)sizeof(msg), " 个包，当前 ");
            p = nm_uint_append(msg, p, (unsigned)sizeof(msg), (unsigned)cnt);
            nm_cstr_append(msg, p, (unsigned)sizeof(msg), " 个风格");
            show_toast(msg, 2400u);
        } else {
            show_toast("未在 SD 卡 /LUT 或 /ZVC 发现 .zplook/.bin 包", 2400u);
        }
        g_dirty = 1;
        break;
    }
    case NM_AD_AI_RESCAN: {
        int cnt = a7r4_ai_rescan_sd_sync();
        p = nm_cstr_append(msg, 0u, (unsigned)sizeof(msg), "SD 卡 AI 模型扫描完成：发现 ");
        p = nm_uint_append(msg, p, (unsigned)sizeof(msg), (unsigned)(cnt > 0 ? cnt : 0));
        nm_cstr_append(msg, p, (unsigned)sizeof(msg), " 个模型");
        show_toast(msg, 2200u);
        break;
    }
    case NM_AD_SFX_PREVIEW:
        a7r4_shutter_sfx_preview();
        show_toast("正在试听当前快门音效...", 1200u);
        break;
    case NM_AD_SFX_RESCAN: {
        int cnt = a7r4_shutter_sfx_rescan_sd_sync();
        p = nm_cstr_append(msg, 0u, (unsigned)sizeof(msg), "SD 卡音效扫描完成：发现 ");
        p = nm_uint_append(msg, p, (unsigned)sizeof(msg), (unsigned)(cnt > 0 ? cnt : 0));
        nm_cstr_append(msg, p, (unsigned)sizeof(msg), " 个 WAV");
        show_toast(msg, 2200u);
        break;
    }
    case NM_AD_FB_START:
        if (a7r4_fbr_is_running()) {
            a7r4_fbr_stop();
            show_toast("已停止焦点包围", 1500u);
        } else {
            newmenu_hide_and_unlock(1200);
            g_pending_bracket_start = 1;
        }
        break;
    case NM_AD_AFT_START:
        if (a7r4_aft_is_running()) {
            a7r4_aft_stop();
            show_toast("已停止对焦定时拍", 1500u);
        } else {
            newmenu_hide_and_unlock(1200);
            g_pending_bracket_start = 2;
        }
        break;
    case NM_AD_HDR_START:
        if (a7r4_hdr_is_running()) {
            a7r4_hdr_stop();
            show_toast("已停止 HDR 包围", 1500u);
        } else {
            newmenu_hide_and_unlock(1200);
            g_pending_bracket_start = 3;
        }
        break;
    case NM_AD_OPEN_STOCK:
        request_open_stock_menu();
        break;
    case NM_AD_RESET_ALL:
        a7r4_input_set_ev_dial_shield(0);
        a7r4_dual_hud_set_enabled(0);
        a7r4_pb_focus_set_mode(0);
        a7r4_menu_touch_set_enabled(1);
        a7r4_frame_mask_set_ratio(0);
        a7r4_frame_mask_set_style(0);
        a7r4_shutter_sfx_reset();
        a7r4_lut_reset();
        a7r4_fbr_reset();
        a7r4_aft_reset();
        a7r4_hdr_reset();
        a7r4_ai_reset();
        show_toast("已将拓展功能恢复为默认设置", 2000u);
        break;
    default:
        break;
    }
}

static void activate_item(int item_idx)
{
    const struct nm_item_def *it;
    int n_opts, valid = 0, cur_val, i;
    if (item_idx < 0 || item_idx >= (int)NM_ITEM_COUNT)
        return;
    it = &g_nm_items[item_idx];

    if (it->kind == NM_KIND_NATIVE_JUMP || it->kind == NM_KIND_NATIVE_READ_JUMP) {
        request_native_jump((int)it->j_cat, (int)it->j_page, (int)it->j_row, (int)it->j_enter);
        return;
    }
    if (it->kind == NM_KIND_ADDON_ACTION) {
        execute_addon_action(it->proc_id);
        return;
    }
    if (item_is_grayout(item_idx)) {
        show_toast("当前拍摄模式下不可更改此项", 1500u);
        return;
    }

    if (it->kind == NM_KIND_CSTYLE_LUT) {
        int prev_ready = a7r4_lut_is_ready();
        int n_luts = lut_ensure_ready_with_scan(0);
        if (!prev_ready && n_luts > 0) {
            char lmsg[64];
            unsigned lp = nm_cstr_append(lmsg, 0u, (unsigned)sizeof(lmsg), "已加载 SD 卡 ");
            lp = nm_uint_append(lmsg, lp, (unsigned)sizeof(lmsg), (unsigned)n_luts);
            nm_cstr_append(lmsg, lp, (unsigned)sizeof(lmsg), " 个 LUT（前拨轮可翻页）");
            show_toast(lmsg, 2200u);
        }
    }
    if (it->kind == NM_KIND_ADDON_ENUM &&
        (it->proc_id == NM_AD_LUT_SELECT || it->proc_id == NM_AD_LUT_PACK)) {
        int n_luts = lut_ensure_ready_with_scan(0);
        if (n_luts <= 0)
            show_toast("未在 SD 卡 /LUT 或 /ZVC 发现 .zplook/.bin 包", 2200u);
    }
    if (it->kind == NM_KIND_ADDON_ENUM && it->proc_id == NM_AD_SFX_SEL && a7r4_shutter_sfx_sd_count() == 0)
        (void)a7r4_shutter_sfx_rescan_sd_sync();
    if (it->kind == NM_KIND_ADDON_ENUM && it->proc_id == NM_AD_AI_MODEL && a7r4_ai_sd_model_count() == 0)
        (void)a7r4_ai_rescan_sd_sync();

    n_opts = item_opt_count(item_idx);
    if (n_opts <= 0)
        return;

    cur_val = item_get_cur_val(item_idx, &valid);

    /* Instant 1-tap toggle for 2-option switches (keep dynamic pack/LUT/SFX/model pickers in modal) */
    if (n_opts == 2 && valid &&
        !(it->kind == NM_KIND_ADDON_ENUM &&
          (it->proc_id == NM_AD_LUT_SELECT || it->proc_id == NM_AD_LUT_PACK ||
           it->proc_id == NM_AD_SFX_SEL || it->proc_id == NM_AD_AI_MODEL))) {
        int next_i = (cur_val == item_opt_val(item_idx, 0)) ? 1 : 0;
        apply_item_option(item_idx, next_i);
        return;
    }

    g_modal_item_idx = item_idx;
    g_modal_n_opts = n_opts;
    g_modal_cur_val = cur_val;
    g_modal_sel = 0;
    for (i = 0; i < n_opts; i++) {
        if (item_opt_val(item_idx, i) == cur_val) {
            g_modal_sel = i;
            break;
        }
    }
    g_modal_top = (g_modal_sel >= 3) ? (g_modal_sel - 2) : 0;
    if (g_modal_top + L_MODAL_VIS > n_opts)
        g_modal_top = (n_opts > L_MODAL_VIS) ? (n_opts - L_MODAL_VIS) : 0;
    g_modal_open = 1;
    g_dirty = 1;
}

static void clamp_item_scroll(int cnt, int vis)
{
    if (cnt <= 0) {
        g_item_sel = 0;
        g_item_top = 0;
        return;
    }
    if (g_item_sel < 0) g_item_sel = 0;
    if (g_item_sel >= cnt) g_item_sel = cnt - 1;
    if (g_item_sel < g_item_top) g_item_top = g_item_sel;
    if (g_item_sel >= g_item_top + vis) g_item_top = g_item_sel - vis + 1;
    if (g_item_top < 0) g_item_top = 0;
    if (cnt > vis && g_item_top > cnt - vis) g_item_top = cnt - vis;
    if (cnt <= vis) g_item_top = 0;
}

static int current_right_item_count(void)
{
    uint16_t tmp[32];
    if (g_cat == 0)
        return (g_sub[0] == 1) ? (int)g_fav_cnt : 10;
    return (int)collect_cat_sub_items(g_cat, g_sub[g_cat], tmp, 32u);
}

static int current_selected_item_idx(void)
{
    uint16_t tmp[32];
    if (g_cat == 0) {
        if (g_sub[0] == 0)
            return find_item_idx_by_id(g_nm_dash_ids[g_dash_sel]);
        if (g_item_sel >= 0 && g_item_sel < (int)g_fav_cnt)
            return find_item_idx_by_id(g_favs[g_item_sel]);
        return -1;
    }
    {
        unsigned n = collect_cat_sub_items(g_cat, g_sub[g_cat], tmp, 32u);
        if (g_item_sel >= 0 && g_item_sel < (int)n)
            return (int)tmp[g_item_sel];
    }
    return -1;
}

static void modal_step(int delta)
{
    if (g_modal_n_opts <= 0)
        return;
    if (delta == 1) {
        g_modal_sel = (g_modal_sel + 1 < g_modal_n_opts) ? (g_modal_sel + 1) : 0;
    } else if (delta == -1) {
        g_modal_sel = (g_modal_sel > 0) ? (g_modal_sel - 1) : (g_modal_n_opts - 1);
    } else {
        int ns = g_modal_sel + delta;
        if (ns < 0) ns = 0;
        if (ns >= g_modal_n_opts) ns = g_modal_n_opts - 1;
        g_modal_sel = ns;
    }
    if (g_modal_sel < g_modal_top) g_modal_top = g_modal_sel;
    if (g_modal_sel >= g_modal_top + L_MODAL_VIS) g_modal_top = g_modal_sel - (L_MODAL_VIS - 1);
    if (g_modal_top < 0) g_modal_top = 0;
    if (g_modal_n_opts > L_MODAL_VIS && g_modal_top > g_modal_n_opts - L_MODAL_VIS)
        g_modal_top = g_modal_n_opts - L_MODAL_VIS;
    g_dirty = 1;
}

/* ---- Physical Key Navigation ---- */
static void handle_key(unsigned code)
{
    if (g_modal_open) {
        if (code == A7R4_KEY_UP) {
            modal_step(-1);
        } else if (code == A7R4_KEY_DOWN) {
            modal_step(1);
        } else if (code == A7R4_KEY_RIGHT && g_modal_n_opts > L_MODAL_VIS) {
            modal_step(L_MODAL_VIS);
        } else if (code == A7R4_KEY_ENTER) {
            int idx = g_modal_item_idx;
            int sel = g_modal_sel;
            g_modal_open = 0;
            apply_item_option(idx, sel);
            g_dirty = 1;
        } else if (code == A7R4_KEY_MENU || code == A7R4_KEY_LEFT) {
            g_modal_open = 0;
            g_dirty = 1;
        }
        return;
    }

    if (code == A7R4_KEY_MENU) {
        if (g_focus == 2) {
            g_focus = (g_cat == 0) ? 0 : 1;
            g_dirty = 1;
        } else if (g_focus == 1) {
            g_focus = 0;
            g_dirty = 1;
        } else {
            request_exit_to_liveview();
        }
        return;
    }

    if (g_focus == 0) {
        if (code == A7R4_KEY_UP) {
            g_cat = (g_cat > 0) ? (g_cat - 1) : 6;
            g_item_sel = 0; g_item_top = 0;
            g_need_refresh = 1; g_dirty = 1;
        } else if (code == A7R4_KEY_DOWN) {
            g_cat = (g_cat < 6) ? (g_cat + 1) : 0;
            g_item_sel = 0; g_item_top = 0;
            g_need_refresh = 1; g_dirty = 1;
        } else if (code == A7R4_KEY_RIGHT || code == A7R4_KEY_ENTER) {
            g_focus = (g_cat == 0) ? 2 : 1;
            if (g_cat == 0 && g_sub[0] == 1 && g_fav_cnt == 0u)
                g_focus = 1;
            g_dirty = 1;
        }
        return;
    }

    if (g_cat == 0) {
        if (g_focus == 1) {
            if (code == A7R4_KEY_LEFT) {
                if (g_sub[0] == 1) { g_sub[0] = 0; g_need_refresh = 1; g_dirty = 1; }
                else { g_focus = 0; g_dirty = 1; }
            } else if (code == A7R4_KEY_RIGHT) {
                if (g_sub[0] == 0) { g_sub[0] = 1; g_item_sel = 0; g_item_top = 0; g_need_refresh = 1; g_dirty = 1; }
            } else if (code == A7R4_KEY_DOWN || code == A7R4_KEY_ENTER) {
                if (g_sub[0] == 0 || g_fav_cnt > 0u) {
                    g_focus = 2;
                    g_dirty = 1;
                }
            }
        } else if (g_sub[0] == 0) {
            if (code == A7R4_KEY_UP) {
                if (g_dash_sel >= 2) g_dash_sel -= 2;
                else g_focus = 1;
                g_dirty = 1;
            } else if (code == A7R4_KEY_DOWN) {
                if (g_dash_sel + 2 < 10) g_dash_sel += 2;
                g_dirty = 1;
            } else if (code == A7R4_KEY_LEFT) {
                if ((g_dash_sel & 1) == 1) g_dash_sel--;
                else g_focus = 0;
                g_dirty = 1;
            } else if (code == A7R4_KEY_RIGHT) {
                if ((g_dash_sel & 1) == 0 && g_dash_sel + 1 < 10) g_dash_sel++;
                g_dirty = 1;
            } else if (code == A7R4_KEY_ENTER) {
                activate_item(current_selected_item_idx());
            }
        } else {
            int cnt = (int)g_fav_cnt;
            if (code == A7R4_KEY_UP) {
                if (g_item_sel > 0) { g_item_sel--; clamp_item_scroll(cnt, L_FAV_VIS); }
                else g_focus = 1;
                g_dirty = 1;
            } else if (code == A7R4_KEY_DOWN) {
                if (g_item_sel + 1 < cnt) { g_item_sel++; clamp_item_scroll(cnt, L_FAV_VIS); }
                g_dirty = 1;
            } else if (code == A7R4_KEY_LEFT) {
                g_focus = 0;
                g_dirty = 1;
            } else if (code == A7R4_KEY_RIGHT) {
                int idx = current_selected_item_idx();
                if (idx >= 0) {
                    fav_toggle(g_nm_items[idx].id);
                    clamp_item_scroll((int)g_fav_cnt, L_FAV_VIS);
                    if (g_fav_cnt == 0u) g_focus = 1;
                }
            } else if (code == A7R4_KEY_ENTER) {
                activate_item(current_selected_item_idx());
            }
        }
        return;
    }

    if (g_focus == 1) {
        int nsubs = (int)g_nm_cats[g_cat].n_subs;
        if (code == A7R4_KEY_UP) {
            g_sub[g_cat] = (g_sub[g_cat] > 0) ? (g_sub[g_cat] - 1) : (nsubs - 1);
            g_item_sel = 0; g_item_top = 0;
            g_need_refresh = 1; g_dirty = 1;
        } else if (code == A7R4_KEY_DOWN) {
            g_sub[g_cat] = (g_sub[g_cat] + 1 < nsubs) ? (g_sub[g_cat] + 1) : 0;
            g_item_sel = 0; g_item_top = 0;
            g_need_refresh = 1; g_dirty = 1;
        } else if (code == A7R4_KEY_LEFT) {
            g_focus = 0;
            g_dirty = 1;
        } else if (code == A7R4_KEY_RIGHT || code == A7R4_KEY_ENTER) {
            g_focus = 2;
            clamp_item_scroll(current_right_item_count(), L_LIST_VIS);
            g_dirty = 1;
        }
        return;
    }

    if (g_focus == 2) {
        int cnt = current_right_item_count();
        if (code == A7R4_KEY_UP) {
            if (g_item_sel > 0) g_item_sel--;
            else g_item_sel = (cnt > 0) ? (cnt - 1) : 0;
            clamp_item_scroll(cnt, L_LIST_VIS);
            g_dirty = 1;
        } else if (code == A7R4_KEY_DOWN) {
            if (g_item_sel + 1 < cnt) g_item_sel++;
            else g_item_sel = 0;
            clamp_item_scroll(cnt, L_LIST_VIS);
            g_dirty = 1;
        } else if (code == A7R4_KEY_LEFT) {
            g_focus = 1;
            g_dirty = 1;
        } else if (code == A7R4_KEY_RIGHT) {
            int idx = current_selected_item_idx();
            if (idx >= 0)
                fav_toggle(g_nm_items[idx].id);
        } else if (code == A7R4_KEY_ENTER) {
            activate_item(current_selected_item_idx());
        }
    }
}

/* ---- Rotary Dial & Control Wheel Navigation ---- */
static void handle_dial(unsigned code, unsigned w1, unsigned w2, unsigned w3)
{
    static unsigned dial_log_cnt = 0u;
    int dir = 0;
    int32_t s2 = (int32_t)w2;
    int32_t s1 = (int32_t)w1;

    if (s2 == 0 && s1 == 0)
        return;

    if (dial_log_cnt < 12u) {
        dial_log_cnt++;
        a7r4_log_hex("A7R4_NM_DIAL_C=", (unsigned long)code);
        a7r4_log_hex("A7R4_NM_DIAL_W2=", (unsigned long)w2);
        (void)w3;
    }

    /* Verified on A7R4 v1.20:
     *   0x10000016 (Control Wheel): +0x18 CW, -0x18 (0xffffffe8) CCW
     *   0x10000017 (Rear Dial):     +0x1e CW, -0x1e (0xffffffe2) CCW
     *   0x10000013 (Front Dial):    signed delta (+/-0x438 etc.) */
    if (s2 > 0)
        dir = 1;
    else if (s2 < 0)
        dir = -1;
    else if (s1 > 0)
        dir = 1;
    else if (s1 < 0)
        dir = -1;
    if (dir == 0)
        return;

    /* Inside modal popup: Front Dial page-jumps long lists (e.g. 64 LUTs), Rear/Wheel steps 1-by-1 */
    if (g_modal_open) {
        if ((code == A7R4_KEY_DIAL_FRONT || code == A7R4_KEY_DIAL1) && g_modal_n_opts > L_MODAL_VIS)
            modal_step(dir > 0 ? L_MODAL_VIS : -L_MODAL_VIS);
        else
            modal_step(dir > 0 ? 1 : -1);
        return;
    }

    /* Front dial (0x10000013 / DIAL1): quick-switch the 7 top-level categories (A7R5 style) */
    if (code == A7R4_KEY_DIAL_FRONT || code == A7R4_KEY_DIAL1) {
        g_cat = (dir > 0) ? ((g_cat < 6) ? (g_cat + 1) : 0)
                          : ((g_cat > 0) ? (g_cat - 1) : 6);
        g_item_sel = 0;
        g_item_top = 0;
        g_need_refresh = 1;
        g_dirty = 1;
        return;
    }

    /* Rear dial (0x10000017) & Control wheel (0x10000016): smooth linear scrolling */
    if (g_cat == 0 && g_sub[0] == 0 && g_focus == 2) {
        if (dir > 0)
            g_dash_sel = (g_dash_sel + 1 < 10) ? (g_dash_sel + 1) : 0;
        else
            g_dash_sel = (g_dash_sel > 0) ? (g_dash_sel - 1) : 9;
        g_dirty = 1;
        return;
    }

    handle_key(dir > 0 ? A7R4_KEY_DOWN : A7R4_KEY_UP);
}

/* ---- Touch Tap & Vertical Swipe Drag ---- */
static void handle_tap(int x, int y)
{
    if (g_modal_open) {
        int vis = (g_modal_n_opts > L_MODAL_VIS) ? L_MODAL_VIS : g_modal_n_opts;
        int mw = L_MODAL_W, mh = 54 + vis * L_MODAL_PITCH + 14;
        int mx = ((int)A7R4_FB_W - mw) >> 1;
        int my = ((int)A7R4_FB_H - mh) >> 1;
        if (x < mx || x >= mx + mw || y < my || y >= my + mh ||
            (x >= mx + mw - 56 && y <= my + 50)) {
            g_modal_open = 0;
            g_dirty = 1;
            return;
        }
        if (y >= my + 56 && y < my + 56 + vis * L_MODAL_PITCH) {
            int row = nm_sdiv(y - (my + 56), L_MODAL_PITCH);
            int oi = g_modal_top + row;
            if (oi >= 0 && oi < g_modal_n_opts) {
                int idx = g_modal_item_idx;
                g_modal_open = 0;
                apply_item_option(idx, oi);
                g_dirty = 1;
            }
        }
        return;
    }

    /* 1. Top-right buttons: [Fn原厂] and [✕ 退出] */
    if (y < L_TOP_H) {
        if (x >= 430 && x <= 536) {
            request_open_stock_menu();
            return;
        }
        if (x >= 540) {
            request_exit_to_liveview();
            return;
        }
        return;
    }

    /* 2. Left Category Rail + Bottom-Left Stock Menu Button */
    if (x < L_RAIL_W && y >= L_TOP_H && y < L_BOT_Y) {
        if (y >= 386) {
            request_open_stock_menu();
            return;
        }
        if (y >= L_RAIL_Y0) {
            int ci = nm_sdiv(y - L_RAIL_Y0, L_RAIL_PITCH);
            if (ci >= 0 && ci < 7) {
                g_cat = ci;
                g_focus = (ci == 0) ? 2 : 1;
                g_item_sel = 0;
                g_item_top = 0;
                g_need_refresh = 1;
                g_dirty = 1;
            }
        }
        return;
    }

    /* 3. Cat 0: Main Dashboard & Favorites */
    if (g_cat == 0 && y >= L_TOP_H && y < L_BOT_Y) {
        if (y >= 48 && y <= 90) {
            if (x >= 120 && x < 378) {
                g_sub[0] = 0; g_focus = 2; g_need_refresh = 1; g_dirty = 1;
            } else if (x >= 378 && x <= 636) {
                g_sub[0] = 1; g_focus = 2; g_item_sel = 0; g_item_top = 0; g_need_refresh = 1; g_dirty = 1;
            }
            return;
        }
        if (g_sub[0] == 0 && y >= L_DASH_Y0 && y < L_DASH_Y0 + 5 * L_DASH_PITCH) {
            int row = nm_sdiv(y - L_DASH_Y0, L_DASH_PITCH);
            int col = (x >= L_DASH_X1 - 4) ? 1 : 0;
            int card = (row << 1) + col;
            if (card >= 0 && card < 10) {
                g_focus = 2;
                g_dash_sel = card;
                g_dirty = 1;
                activate_item(find_item_idx_by_id(g_nm_dash_ids[card]));
            }
            return;
        }
        if (g_sub[0] == 1 && y >= L_FAV_Y0 && y < L_FAV_Y0 + L_FAV_VIS * L_FAV_PITCH) {
            int row = nm_sdiv(y - L_FAV_Y0, L_FAV_PITCH);
            int fi = g_item_top + row;
            if (fi >= 0 && fi < (int)g_fav_cnt) {
                int idx = find_item_idx_by_id(g_favs[fi]);
                g_focus = 2;
                g_item_sel = fi;
                if (x >= 590) {
                    if (idx >= 0) {
                        fav_toggle(g_nm_items[idx].id);
                        clamp_item_scroll((int)g_fav_cnt, L_FAV_VIS);
                    }
                } else if (idx >= 0) {
                    activate_item(idx);
                }
                g_dirty = 1;
            }
            return;
        }
        return;
    }

    /* 4. Cat 1..6: Middle Sub-Category Rail */
    if (x >= L_MID_X0 && x < L_LIST_X0 && y >= L_MID_Y0 && y < L_BOT_Y) {
        int si = nm_sdiv(y - L_MID_Y0, L_MID_PITCH);
        if (si >= 0 && si < (int)g_nm_cats[g_cat].n_subs) {
            g_sub[g_cat] = si;
            g_focus = 2;
            g_item_sel = 0;
            g_item_top = 0;
            g_need_refresh = 1;
            g_dirty = 1;
        }
        return;
    }

    /* 5. Cat 1..6: Right Item List */
    if (x >= L_LIST_X0 && y >= L_LIST_Y0 && y < L_LIST_Y0 + L_LIST_VIS * L_LIST_PITCH) {
        uint16_t list_idxs[32];
        unsigned list_cnt = collect_cat_sub_items(g_cat, g_sub[g_cat], list_idxs, 32u);
        int row = nm_sdiv(y - L_LIST_Y0, L_LIST_PITCH);
        int li = g_item_top + row;
        if (li >= 0 && li < (int)list_cnt) {
            int idx = (int)list_idxs[li];
            g_focus = 2;
            g_item_sel = li;
            if (x >= 594) {
                fav_toggle(g_nm_items[idx].id);
            } else {
                activate_item(idx);
            }
            g_dirty = 1;
        }
    }
}

static void handle_touch_event(int x, int y, int phase)
{
    if (phase == 1) {
        g_tch_active = 1;
        g_tch_x0 = x;
        g_tch_y0 = y;
        g_tch_last_y = y;
        g_tch_dragged = 0;
        g_tch_drag_acc = 0;
    } else if (phase == 2 && g_tch_active) {
        int can_scroll = g_modal_open ||
                         (g_cat == 0 && g_sub[0] == 1 && g_tch_x0 >= L_FAV_X0) ||
                         (g_cat >= 1 && g_tch_x0 >= L_LIST_X0);
        int dx = x - g_tch_x0;
        int dy_tot = y - g_tch_y0;
        int dy = y - g_tch_last_y;
        g_tch_last_y = y;
        if (can_scroll && (dy_tot > 18 || dy_tot < -18))
            g_tch_dragged = 1;
        else if (!can_scroll && (dx > 28 || dx < -28 || dy_tot > 28 || dy_tot < -28))
            g_tch_dragged = 1;
        if (g_tch_dragged && can_scroll) {
            g_tch_drag_acc += dy;
            while (g_tch_drag_acc <= -48) {
                g_tch_drag_acc += 48;
                if (g_modal_open) {
                    if (g_modal_top + L_MODAL_VIS < g_modal_n_opts) { g_modal_top++; g_dirty = 1; }
                } else {
                    int cnt = current_right_item_count();
                    int vis = (g_cat == 0) ? L_FAV_VIS : L_LIST_VIS;
                    if (g_item_top + vis < cnt) {
                        g_item_top++;
                        if (g_item_sel < g_item_top) g_item_sel = g_item_top;
                        g_dirty = 1;
                    }
                }
            }
            while (g_tch_drag_acc >= 48) {
                g_tch_drag_acc -= 48;
                if (g_modal_open) {
                    if (g_modal_top > 0) { g_modal_top--; g_dirty = 1; }
                } else {
                    if (g_item_top > 0) {
                        int vis = (g_cat == 0) ? L_FAV_VIS : L_LIST_VIS;
                        g_item_top--;
                        if (g_item_sel >= g_item_top + vis) g_item_sel = g_item_top + vis - 1;
                        g_dirty = 1;
                    }
                }
            }
        }
    } else if (phase == 0 && g_tch_active) {
        int was_drag = g_tch_dragged;
        g_tch_active = 0;
        if (!was_drag)
            handle_tap(x, y);
    }
}

/* ---- Input-Thread Hook (QID_INPUT_MAIN) ---- */
int a7r4_newmenu_on_input_key(unsigned key_code, unsigned status)
{
    if (!g_nm_installed)
        return 0;

    if (key_code == A7R4_KEY_FN && g_nm_swallowed_fn_down) {
        if (status == 0u) {
            g_nm_swallowed_fn_down = 0;
            a7r4_dsb();
        }
        return 1;
    }

    /* While new menu is OPEN, intercept Fn to reveal Sony stock menu in 1 click */
    if (g_nm_open && key_code == A7R4_KEY_FN) {
        if (status == 1u) {
            g_nm_swallowed_fn_down = 1;
            g_nm_want_stock = 1;
            a7r4_dsb();
        }
        return 1;
    }

    /* While armed (MENU press passed through to open ViewSettingMenu cleanly),
     * let the matching MENU release pass through to im.elf too! */
    if (g_nm_arm_open && key_code == A7R4_KEY_MENU) {
        if (status == 0u) {
            g_nm_arm_released = 1;
            a7r4_dsb();
        }
        return 0;
    }

    /* While closed & enabled, observe physical MENU press and let im.elf enter
     * ViewSettingMenu underneath (kills AF hardware box & live-view 60fps spam!) */
    if (!g_nm_open && !g_nm_arm_open && g_nm_enabled &&
        key_code == A7R4_KEY_MENU && status == 1u) {
        unsigned now = a7r4_now_ms();
        if ((int)(g_nm_passthrough_until_ms - now) > 0)
            return 0;
        if (a7r4_menu_touch_menu_open() || a7r4_menu_touch_wb_active() ||
            a7r4_pb_focus_in_enlarge() ||
            a7r4_fbr_is_running() || a7r4_aft_is_running() || a7r4_hdr_is_running())
            return 0;
        g_nm_arm_released = 0;
        g_nm_arm_t0 = now;
        a7r4_dsb();
        g_nm_arm_open = 1;
        a7r4_dsb();
        return 0; /* Pass MENU press to im.elf so ViewSettingMenu opens cleanly! */
    }
    return 0;
}

/* ---- Periodic Worker Tick (~15ms on a7r4_worker) ---- */
static void exit_vsm_sync(void)
{
    unsigned waited = 0u;
    if (!a7r4_menu_touch_menu_open())
        return;
    a7r4_nanosleep_ms(30u);
    a7r4_input_send_key_click(A7R4_KEY_MENU, 30u);
    while (a7r4_menu_touch_menu_open() && waited < 450u) {
        a7r4_nanosleep_ms(20u);
        waited += 20u;
    }
}

void a7r4_newmenu_tick(void)
{
    unsigned now;
    if (!g_nm_installed)
        return;

    /* Deferred clean exit from Sony ViewSettingMenu back to Live View */
    if (g_pending_exit_vsm) {
        g_pending_exit_vsm = 0;
        exit_vsm_sync();
        return;
    }

    /* Deferred bracketing start (exit ViewSettingMenu first so Live View is active) */
    if (g_pending_bracket_start) {
        int kind = g_pending_bracket_start;
        g_pending_bracket_start = 0;
        exit_vsm_sync();
        a7r4_nanosleep_ms(60u);
        if (kind == 1) a7r4_fbr_start();
        else if (kind == 2) a7r4_aft_start();
        else if (kind == 3) a7r4_hdr_start();
        return;
    }

    /* Deferred 1-click reveal of Sony's stock menu */
    if (g_pending_stock_open) {
        g_pending_stock_open = 0;
        a7r4_nanosleep_ms(35u);
        if (a7r4_menu_touch_menu_open()) {
            /* ViewSettingMenu is already open underneath: nudge DOWN+UP to force full GPU redraw */
            a7r4_input_send_key_click(A7R4_KEY_DOWN, 20u);
            a7r4_nanosleep_ms(50u);
            a7r4_input_send_key_click(A7R4_KEY_UP, 20u);
        } else {
            a7r4_input_send_key_click(A7R4_KEY_MENU, 35u);
        }
        return;
    }

    /* Deferred 1-click jump into Sony's exact native subpage */
    if (g_pending_jump) {
        int c = g_jump_cat, p = g_jump_page, r = g_jump_row, e = g_jump_enter;
        g_pending_jump = 0;
        a7r4_nanosleep_ms(35u);
        (void)a7r4_menu_touch_jump_native(c, p, r, e);
        return;
    }

    /* Handle synchronous external dismiss (half-shutter, playback, mode dial) */
    if (g_nm_ext_dismissed) {
        g_nm_ext_dismissed = 0;
        g_modal_open = 0;
        g_tch_active = 0;
        g_has_prev_frame = 0;
        g_vsm_seen_open = 0;
        a7r4_input_set_ext_dismiss_cb(NULL);
        a7r4_input_flush();
        a7r4_log_hex("A7R4_NEWMENU_EXT_DISMISS=", (unsigned long)g_nm_ext_code);
    }

    /* Handle Fn -> stock menu request */
    if (g_nm_want_stock) {
        g_nm_want_stock = 0;
        if (g_nm_open)
            request_open_stock_menu();
        return;
    }

    /* Armed open: cover screen immediately while ViewSettingMenu opens underneath */
    if (g_nm_arm_open && !g_nm_open) {
        now = a7r4_now_ms();
        if (!a7r4_fb_menu_is_active()) {
            g_modal_open = 0;
            g_tch_active = 0;
            g_toast[0] = '\0';
            g_toast_until_ms = 0u;
            g_vsm_seen_open = 0;
            g_has_prev_frame = 0;
            g_force_full_blit = 1;
            rpc_refresh_visible();
            render_menu();
        }
        if (g_nm_arm_released || (unsigned)(now - g_nm_arm_t0) >= 350u) {
            g_nm_arm_open = 0;
            g_nm_open = 1;
            a7r4_dsb();
            a7r4_input_flush();
            a7r4_input_set_ext_dismiss_cb(newmenu_ext_dismiss_cb);
            a7r4_input_set_swallow(1, 1);
            g_need_refresh = 1;
            g_dirty = 1;
            a7r4_log_str("A7R4_NEWMENU_OPEN\n");
        }
        return;
    }

    if (!g_nm_open)
        return;

    /* Sync with Sony ViewSettingMenu lifecycle underneath */
    if (!g_vsm_seen_open) {
        if (a7r4_menu_touch_menu_open()) {
            g_vsm_seen_open = 1;
            g_force_full_blit = 1;
            g_need_refresh = 1;
            g_dirty = 1;
            a7r4_log_str("A7R4_NEWMENU_VSM_SYNC\n");
        }
    } else if (!a7r4_menu_touch_menu_open()) {
        /* ViewSettingMenu closed externally (e.g., power/USB/caution) -> hide cleanly */
        g_vsm_seen_open = 0;
        newmenu_hide_and_unlock(300);
        return;
    }

    /* Drain physical navigation keys + rotary dials */
    {
        struct a7r4_key_ev kev;
        while (g_nm_open && a7r4_input_poll_key(&kev)) {
            if ((kev.code >= A7R4_KEY_DIAL_MIN && kev.code <= A7R4_KEY_DIAL_MAX) ||
                (kev.code >= A7R4_KEY_DIAL1 && kev.code <= A7R4_KEY_DIAL4)) {
                handle_dial(kev.code, kev.w1, kev.status, kev.w3);
            } else if (kev.code >= 0x0500ff02u && kev.code <= 0x0500ff07u) {
                /* Multi-selector joystick: swallowed cleanly so it never kicks to stock menu */
            } else if (kev.code >= 0x70beu && kev.code <= 0x70c0u) {
                /* Alternate dial/wheel hardware events: swallowed cleanly */
            } else if (kev.status == 1u) {
                handle_key(kev.code);
            }
        }
    }

    /* Drain touch events (tap + swipe) */
    {
        int tx = 0, ty = 0, tph = 0;
        while (g_nm_open && a7r4_input_poll_touch_ext(&tx, &ty, &tph))
            handle_touch_event(tx, ty, tph);
    }

    if (!g_nm_open)
        return;

    /* EVF / LCD eye-sensor switch: never dismiss; force clean full restamp */
    {
        unsigned dcode = 0u, dstat = 0u;
        if (a7r4_input_take_disp_switch(&dcode, &dstat)) {
            g_force_full_blit = 1;
            g_dirty = 1;
        }
    }

    now = a7r4_now_ms();
    if (g_toast[0] != '\0' && (int)(g_toast_until_ms - now) <= 0) {
        g_toast[0] = '\0';
        g_dirty = 1;
    }

    /* Refresh visible native values via QID_INPUT_MAIN RPC:
     *  - immediately on category/subpage switch (g_need_refresh)
     *  - 380ms after a native SET so Sony's async Model commit & grayouts sync
     *  - otherwise quietly every 3000ms (only redraws if a value actually changed!) */
    if (g_delayed_refresh_ms != 0u && (int)(g_delayed_refresh_ms - now) <= 0) {
        g_delayed_refresh_ms = 0u;
        g_need_refresh = 1;
    }
    if (g_need_refresh || (unsigned)(now - g_last_refresh_ms) >= 3000u) {
        g_need_refresh = 0;
        rpc_refresh_visible();
    }

    if (g_dirty) {
        g_dirty = 0;
        render_menu();
    }
}

/* ---- Lifecycle & Public Controls ---- */
int a7r4_newmenu_install(void)
{
    void *p0, *p1;
    if (g_nm_installed)
        return 0;
    if (a7r4_file_exists(NM_OFF_FLAG_PATH)) {
        a7r4_log_str("A7R4_NEWMENU_SKIP_OFF_FLAG\n");
        return 0;
    }
    p0 = a7r4_mmap2(NULL, A7R4_FB_BYTES, A7R4_PROT_READ | A7R4_PROT_WRITE,
                    NM_MAP_PRIV_ANON, -1, 0UL);
    p1 = a7r4_mmap2(NULL, A7R4_FB_BYTES, A7R4_PROT_READ | A7R4_PROT_WRITE,
                    NM_MAP_PRIV_ANON, -1, 0UL);
    if (!p0 || (unsigned long)(uintptr_t)p0 >= 0xfffff000UL ||
        !p1 || (unsigned long)(uintptr_t)p1 >= 0xfffff000UL) {
        if (p0 && (unsigned long)(uintptr_t)p0 < 0xfffff000UL)
            (void)a7r4_munmap(p0, A7R4_FB_BYTES);
        if (p1 && (unsigned long)(uintptr_t)p1 < 0xfffff000UL)
            (void)a7r4_munmap(p1, A7R4_FB_BYTES);
        a7r4_log_str("A7R4_NEWMENU_MMAP_FAIL\n");
        return -1;
    }
    g_canvas_buf[0] = (uint16_t *)p0;
    g_canvas_buf[1] = (uint16_t *)p1;
    g_draw_fb = g_canvas_buf[0];
    g_canvas_idx = 0;
    g_has_prev_frame = 0;
    g_force_full_blit = 1;

    (void)a7r4_fb_init();
    (void)a7r4_fb_install_ioctl_hook();

    fav_load_file();
    g_cat = 0;
    g_focus = 2;
    g_dash_sel = 0;
    g_item_sel = 0;
    g_item_top = 0;
    g_nm_enabled = 1;
    g_nm_open = 0;
    g_nm_arm_open = 0;
    g_nm_installed = 1;
    a7r4_dsb();

    a7r4_log_hex("A7R4_NEWMENU_FAVS=", (unsigned long)g_fav_cnt);
    a7r4_log_hex("A7R4_NEWMENU_ITEMS=", (unsigned long)NM_ITEM_COUNT);
    return 0;
}

void a7r4_newmenu_remove(void)
{
    if (!g_nm_installed)
        return;
    if (g_nm_open || g_nm_arm_open)
        newmenu_hide_and_unlock(0);
    g_nm_installed = 0;
    g_nm_enabled = 0;
    a7r4_dsb();
    a7r4_nanosleep_ms(20u);
    if (g_canvas_buf[0]) {
        (void)a7r4_munmap(g_canvas_buf[0], A7R4_FB_BYTES);
        g_canvas_buf[0] = NULL;
    }
    if (g_canvas_buf[1]) {
        (void)a7r4_munmap(g_canvas_buf[1], A7R4_FB_BYTES);
        g_canvas_buf[1] = NULL;
    }
    g_draw_fb = NULL;
    a7r4_log_str("A7R4_NEWMENU_REMOVED\n");
}

void a7r4_newmenu_set_enabled(int enable)
{
    g_nm_enabled = enable ? 1 : 0;
    a7r4_dsb();
}

int a7r4_newmenu_get_enabled(void)
{
    return g_nm_enabled ? 1 : 0;
}

int a7r4_newmenu_is_open(void)
{
    return (g_nm_open || g_nm_arm_open) ? 1 : 0;
}
