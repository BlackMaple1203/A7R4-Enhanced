#ifndef A7R4_NEWMENU_DATA_H
#define A7R4_NEWMENU_DATA_H

#include <stdint.h>

/* Item kinds */
#define NM_KIND_NATIVE_ENUM      0u /* Live read/write via CmnViewProcessDataMgr (proc_id) */
#define NM_KIND_NATIVE_JUMP      1u /* 1-click jump to Sony native (cat, page, row, enter) */
#define NM_KIND_ADDON_ENUM       2u /* Addon setting (enum/toggle, handled in a7r4_newmenu.c) */
#define NM_KIND_ADDON_ACTION     3u /* Addon one-shot action (preview/rescan/start/stock/reset) */
#define NM_KIND_NATIVE_READ_JUMP 4u /* Live read via proc_id, click jumps to native sub-selector */
#define NM_KIND_CSTYLE_LUT       5u /* Unified Sony Creative Style (0x002a) + SD Card LUTs */

/* Addon item IDs (stored in proc_id for NM_KIND_ADDON_*) */
enum nm_addon_id {
    NM_AD_AI_MODE = 1,
    NM_AD_AI_CLS,
    NM_AD_AI_SENS,
    NM_AD_AI_MODEL,
    NM_AD_AI_RESCAN,
    NM_AD_SFX_MODE,
    NM_AD_SFX_VOL,
    NM_AD_SFX_SEL,
    NM_AD_SFX_PREVIEW,
    NM_AD_SFX_RESCAN,
    NM_AD_MASK_RATIO,
    NM_AD_MASK_STYLE,
    NM_AD_DUAL_HUD,
    NM_AD_PB_FOCUS,
    NM_AD_MENU_TOUCH,
    NM_AD_EV_SHIELD,
    NM_AD_FB_COUNT,
    NM_AD_FB_STEP,
    NM_AD_FB_DIR,
    NM_AD_FB_START,
    NM_AD_AFT_MODE,
    NM_AD_AFT_DELAY,
    NM_AD_AFT_INTV,
    NM_AD_AFT_SMODE,
    NM_AD_AFT_SVAL,
    NM_AD_AFT_START,
    NM_AD_HDR_METHOD,
    NM_AD_HDR_COUNT,
    NM_AD_HDR_STEP,
    NM_AD_HDR_ORDER,
    NM_AD_HDR_DELAY,
    NM_AD_HDR_START,
    NM_AD_NEWMENU_EN,
    NM_AD_OPEN_STOCK,
    NM_AD_RESET_ALL,
    NM_AD_LUT_ENABLE,
    NM_AD_LUT_SELECT,
    NM_AD_LUT_PACK,
    NM_AD_LUT_STRENGTH,
    NM_AD_LUT_CONTRAST,
    NM_AD_LUT_SAT,
    NM_AD_LUT_HIGHLIGHTS,
    NM_AD_LUT_SHADOWS,
    NM_AD_LUT_FADE,
    NM_AD_LUT_MODE,
    NM_AD_LUT_RESCAN,
};

struct nm_opt {
    int16_t     val;
    const char *label;
};

struct nm_item_def {
    uint16_t             id;       /* Stable ID for Favorites persistence (1..999) */
    uint8_t              cat;      /* 1..6 (0 is Main Dashboard + Favorites) */
    uint8_t              sub;      /* Sub-category index within cat */
    uint8_t              kind;     /* NM_KIND_* */
    uint8_t              n_opts;   /* Static option count (0 for dynamic addon or jump) */
    int16_t              proc_id;  /* Sony proc_id (native) or nm_addon_id (addon) */
    uint8_t              j_cat;    /* Native jump tab (1..7) */
    uint8_t              j_page;   /* Native jump page (1..N) */
    uint8_t              j_row;    /* Native jump row (0..6) */
    uint8_t              j_enter;  /* 1 = also press ENTER to open subpage */
    const char          *name;     /* Plain-Chinese item title */
    const char          *hint;     /* Bottom 1-line plain explanation */
    const struct nm_opt *opts;     /* Static options array */
};

struct nm_cat_def {
    const char *name;
    const char *title;
    uint16_t    accent; /* RGBA4444 accent stripe color */
    uint8_t     n_subs;
    const char *subs[6];
};

/* Helper macro for RGBA4444 colors */
#define NM_C(r, g, b, a) ((uint16_t)((((r)&0xfu)<<12)|(((g)&0xfu)<<8)|(((b)&0xfu)<<4)|((a)&0xfu)))

static const struct nm_cat_def g_nm_cats[7] = {
    { "主菜单",   "主菜单 · 状态总览与收藏",   NM_C(15, 7, 0, 15),  2, { "状态总览", "我的收藏" } },
    { "拍摄",     "拍摄 · 画质 / 驱动 / 快门", NM_C(14, 3, 3, 15),  5, { "画质与文件", "驱动与连拍", "快门与防抖", "闪光与变焦", "视频常用" } },
    { "曝光色彩", "曝光色彩 · ISO / 色彩 / LUT", NM_C(11, 4, 14, 15), 4, { "ISO与曝光", "测光与动态", "白平衡色彩", "机内LUT调色" } },
    { "对焦",     "对焦 · AF / 眼部 / 峰值",   NM_C(2, 9, 15, 15),  3, { "AF模式区域", "人脸与眼部", "手动与峰值" } },
    { "回放网络", "回放网络 · 相册 / 蓝牙 / WiFi", NM_C(2, 11, 6, 15), 2, { "照片回放", "蓝牙与无线" } },
    { "机身设置", "机身设置 · 双卡 / 屏幕 / 按键", NM_C(14, 11, 1, 15), 4, { "双卡与存储", "屏幕取景器", "触控与按键", "电源与系统" } },
    { "拓展功能", "拓展功能 · AI / 音效 / 包围", NM_C(0, 12, 13, 15), 5, { "AI智能追焦", "快门音效", "取景与辅助", "包围与定时", "菜单与复位" } },
};

/* ---- Verified ILCE-7RM4 FW 1.20 native option tables (from live memory dump) ---- */
static const struct nm_opt O_ONOFF_01[]    = { {0,"开"}, {1,"关"} };
static const struct nm_opt O_OFFON_01[]    = { {0,"关"}, {1,"开"} };
static const struct nm_opt O_ALLOW_01[]    = { {0,"允许"}, {1,"禁止"} };
static const struct nm_opt O_AUTO_OFF[]    = { {0,"自动"}, {1,"关"} };
static const struct nm_opt O_FILEFMT[]     = { {0,"RAW"}, {1,"RAW+JPG"}, {2,"JPEG"} };
static const struct nm_opt O_RAWTYPE[]     = { {0,"已压缩"}, {1,"未压缩"} };
static const struct nm_opt O_JPGQUAL[]     = { {0,"超精细"}, {1,"精细"}, {2,"标准"} };
static const struct nm_opt O_ASPECT[]      = { {0,"3:2"}, {2,"4:3"}, {1,"16:9"}, {3,"1:1"} };
static const struct nm_opt O_APSC[]        = { {0,"开"}, {1,"自动"}, {2,"关"} };
static const struct nm_opt O_HIGHNR[]      = { {1,"标准"}, {2,"低"}, {3,"关"} };
static const struct nm_opt O_CSPACE[]      = { {0,"sRGB"}, {1,"AdobeRGB"} };
static const struct nm_opt O_PXSHIFT[]     = { {0,"关"}, {2,"拍摄4张"}, {11,"拍摄16张"} };
static const struct nm_opt O_BRKORD[]      = { {0,"0→-→+"}, {1,"-→0→+"} };
static const struct nm_opt O_SSADJ[]       = { {0,"自动"}, {1,"手动"} };
static const struct nm_opt O_EXPCMPSET[]   = { {0,"环境+闪光"}, {1,"仅环境光"} };
static const struct nm_opt O_ZOOMSET[]     = { {0,"仅光学"}, {2,"清晰缩放"}, {3,"数字变焦"} };
static const struct nm_opt O_ZOOMROT[]     = { {0,"左W右T"}, {1,"右W左T"} };
static const struct nm_opt O_MOVFMT[]      = { {5,"XAVC S 4K"}, {4,"XAVC S HD"}, {0,"AVCHD"} };
static const struct nm_opt O_AFSPD[]       = { {0,"高速"}, {1,"标准"}, {2,"低速"} };
static const struct nm_opt O_MOVAFTRK[]    = { {0,"响应"}, {2,"标准"} };
static const struct nm_opt O_ISOMINSS[]    = {
    {0,"更快"}, {1,"高速"}, {2,"标准"}, {3,"低速"}, {4,"更慢"},
    {11,"1/1000"}, {12,"1/500"}, {13,"1/250"}, {14,"1/125"}, {15,"1/60"}, {16,"1/30"}
};
static const struct nm_opt O_EXPSTEP[]     = { {1,"0.3 EV"}, {0,"0.5 EV"} };
static const struct nm_opt O_AELSHUT[]     = { {2,"自动"}, {0,"开"}, {1,"关"} };
static const struct nm_opt O_RSTEV[]       = { {0,"保持"}, {1,"重置"} };
static const struct nm_opt O_METER[]       = { {2,"多重"}, {1,"中心"}, {5,"点测光"}, {8,"全屏平均"}, {9,"强光"} };
static const struct nm_opt O_SPOTPT[]      = { {0,"中央"}, {1,"对焦点联动"} };
static const struct nm_opt O_ZEBRALVL[]    = {
    {0,"70"}, {1,"75"}, {2,"80"}, {3,"85"}, {4,"90"}, {5,"95"}, {6,"100"}, {7,"100+"}
};
static const struct nm_opt O_WB[]          = {
    {0,"自动"}, {1,"自动:环境"}, {2,"自动:白"}, {3,"日光"},
    {4,"阴影"}, {5,"阴天"}, {6,"白炽灯"}, {11,"闪光灯"}
};
static const struct nm_opt O_AWBPRIO[]     = { {0,"标准"}, {1,"氛围优先"}, {2,"白色优先"} };
static const struct nm_opt O_SHAWB[]       = { {0,"半按锁定"}, {1,"连拍锁定"}, {2,"关"} };
static const struct nm_opt O_CSTYLE[]      = {
    {0,"标准"}, {1,"生动"}, {2,"中性"}, {3,"清澈"}, {4,"深色"}, {5,"轻淡"},
    {6,"肖像"}, {7,"风景"}, {8,"黄昏"}, {9,"夜景"}, {10,"红叶"}, {11,"黑白"}
};
static const struct nm_opt O_PICEFF[]      = {
    {0,"关"}, {1,"玩具相机"}, {7,"流行色彩"}, {11,"复古照片"}, {12,"柔光亮调"}, {18,"强反差黑白"}
};
static const struct nm_opt O_PP[]          = {
    {10,"关"}, {0,"PP1"}, {1,"PP2"}, {2,"PP3"}, {3,"PP4"}, {4,"PP5"},
    {5,"PP6"}, {6,"PP7"}, {7,"PP8"}, {8,"PP9"}, {9,"PP10"}
};
static const struct nm_opt O_GAMMA[]       = {
    {0,"关"}, {1,"自动"}, {2,"SLog2→709"}, {3,"SLog3→709"}, {4,"HLG 2020"}, {5,"HLG 709"}
};
static const struct nm_opt O_AFMODE[]      = { {0,"单次AF"}, {1,"自动AF"}, {2,"连续AF"}, {4,"DMF"}, {6,"手动MF"} };
static const struct nm_opt O_AFAREA[]      = { {0,"广域"}, {7,"区"}, {1,"中间"}, {2,"自由点"}, {6,"扩展自由点"}, {8,"跟踪"} };
static const struct nm_opt O_AFPRIO[]      = { {0,"合焦优先"}, {1,"快门优先"}, {2,"均衡"} };
static const struct nm_opt O_SWVHAF[]      = { {0,"关"}, {2,"仅AF点"}, {1,"点+区域"} };
static const struct nm_opt O_CIRCPT[]      = { {0,"不循环"}, {1,"循环"} };
static const struct nm_opt O_APDRVAF[]     = { {1,"对焦优先"}, {0,"标准"}, {2,"静音优先"} };
static const struct nm_opt O_SUBJ[]        = { {0,"人眼"}, {1,"动物眼"} };
static const struct nm_opt O_EYESEL[]      = { {0,"自动"}, {1,"右眼"}, {2,"左眼"} };
static const struct nm_opt O_AFTRKSENS[]   = { {0,"5(响应)"}, {1,"4"}, {2,"3(标准)"}, {3,"2"}, {4,"1(锁定)"} };
static const struct nm_opt O_FRMCOL[]      = { {0,"白色"}, {1,"红色"} };
static const struct nm_opt O_PKLVL[]       = { {0,"高"}, {1,"中"}, {2,"低"} };
static const struct nm_opt O_PKCOL[]       = { {0,"红"}, {1,"黄"}, {2,"蓝"}, {3,"白"} };
static const struct nm_opt O_MAGTIME[]     = { {0,"2秒"}, {1,"5秒"}, {2,"无限制"} };
static const struct nm_opt O_INITMAG[]     = { {0,"x1.0"}, {16,"x3.9"}, {13,"x5.9"} };
static const struct nm_opt O_DISPROT[]     = { {0,"自动"}, {1,"手动"}, {2,"关"} };
static const struct nm_opt O_ENLMAG[]      = { {0,"标准倍率"}, {1,"上次倍率"} };
static const struct nm_opt O_ENLPOS[]      = { {0,"对焦位置"}, {1,"画面中央"} };
static const struct nm_opt O_DELCNF[]      = { {0,"默认删除"}, {1,"默认取消"} };
static const struct nm_opt O_SLOT[]        = { {0,"插槽1"}, {1,"插槽2"} };
static const struct nm_opt O_RECMODE[]     = {
    {0,"标准(单卡)"}, {1,"双卡同录照片"}, {2,"双卡同录视频"},
    {3,"全部双卡同录"}, {4,"RAW/JPG分存"}, {5,"JPG/RAW分存"}
};
static const struct nm_opt O_FINDMON[]     = { {0,"自动感应"}, {5,"仅取景器"}, {6,"仅屏幕"} };
static const struct nm_opt O_EVFRATE[]     = { {4,"标准60Hz"}, {5,"高120Hz"} };
static const struct nm_opt O_LVVIEW[]      = { {0,"设置效果开"}, {1,"设置效果关"} };
static const struct nm_opt O_GRID[]        = { {0,"九宫格"}, {1,"方形网格"}, {2,"对角+方形"}, {3,"关"} };
static const struct nm_opt O_AUTOREV[]     = { {3,"关"}, {2,"2秒"}, {1,"5秒"}, {0,"10秒"} };
static const struct nm_opt O_DISPQUAL[]    = { {0,"高画质"}, {1,"标准省电"} };
static const struct nm_opt O_TOUCHOP[]     = { {0,"开"}, {2,"关"} };
static const struct nm_opt O_TPAD[]        = { {0,"屏+触摸板"}, {1,"仅触摸屏"}, {2,"仅触摸板"} };
static const struct nm_opt O_TFUNC[]       = { {1,"触碰对焦"}, {2,"触碰跟踪"} };
static const struct nm_opt O_DIALSET[]     = { {0,"前Tv后Av"}, {1,"前Av后Tv"} };
static const struct nm_opt O_DIALROT[]     = { {0,"标准"}, {1,"反转"} };
static const struct nm_opt O_AUDIOSIG[]    = { {0,"开"}, {4,"关"} };
static const struct nm_opt O_PWRSAVE[]     = { {5,"10秒"}, {3,"1分钟"}, {2,"2分钟"}, {1,"5分钟"}, {0,"30分钟"} };
static const struct nm_opt O_HIGHTEMP[]    = { {0,"标准"}, {1,"高(耐热)"} };
static const struct nm_opt O_USBCNN[]      = { {0,"自动"}, {1,"大容量存储"}, {2,"MTP"} };

#define NOPTS(arr) ((uint8_t)(sizeof(arr) / sizeof((arr)[0])))

/* ---- Complete A7R5-style Curated Menu Catalog ---- */
static const struct nm_item_def g_nm_items[] = {
    /* ===== Cat 1: 拍摄 · Sub 0 画质与文件 ===== */
    { 101, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_FILEFMT), 0x0203, 1,1,0,0, "照片文件格式",   "选择保存 RAW、JPEG 或同时保存（原名：文件格式）", O_FILEFMT },
    { 102, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_RAWTYPE), 0x01dc, 1,1,1,0, "RAW 压缩方式",   "未压缩画质极限但体积大，已压缩连拍更快（原名：RAW文件类型）", O_RAWTYPE },
    { 103, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_JPGQUAL), 0x0204, 1,1,2,0, "JPEG 压缩画质",  "控制直出 JPEG 照片的压缩率与清晰度（原名：JPEG影像质量）", O_JPGQUAL },
    { 104, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ASPECT),  0x0003, 1,1,4,0, "照片画幅比例",   "设置相机记录照片的长宽比例（原名：纵横比）", O_ASPECT },
    { 105, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_APSC),    0x0066, 1,1,5,0, "APS-C 裁切模式", "开启后 1.5x 裁切约 2600 万像素（原名：APS-C/Super 35mm）", O_APSC },
    { 106, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x002c, 1,2,0,0, "长曝光降噪",     "快门超过 1 秒时拍暗帧降热噪，关闭可免等待（原名：长时曝光降噪）", O_ONOFF_01 },
    { 107, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_HIGHNR),  0x002d, 1,2,1,0, "高感光度降噪",   "高 ISO 直出 JPEG 的降噪强度（原名：高ISO降噪）", O_HIGHNR },
    { 108, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_CSPACE),  0x003d, 1,2,2,0, "色彩空间",       "日常发图选 sRGB，专业印刷后期选 AdobeRGB", O_CSPACE },
    { 109, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AUTO_OFF),0x0068, 1,2,3,1, "镜头暗角补偿",   "自动校正镜头四周暗角（原名：阴影补偿）", O_AUTO_OFF },
    { 110, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AUTO_OFF),0x0069, 1,2,3,1, "镜头色差补偿",   "自动减轻高反差边缘紫边（原名：色差补偿）", O_AUTO_OFF },
    { 111, 1, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AUTO_OFF),0x006a, 1,2,3,1, "镜头畸变补偿",   "自动校正桶形或枕形畸变（原名：失真补偿）", O_AUTO_OFF },

    /* ===== Cat 1: 拍摄 · Sub 1 驱动与连拍 ===== */
    { 121, 1, 1, NM_KIND_NATIVE_JUMP, 0,                0x0009, 1,3,0,1, "单拍/连拍/定时", "打开原厂驱动模式选择单张、连拍、自拍或包围（原名：拍摄模式）", 0 },
    { 122, 1, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_PXSHIFT), 0x023a, 1,3,3,0, "摇摇乐超高像素", "三脚架多帧位移合成超高解析度照片（原名：像素转换多重拍摄）", O_PXSHIFT },
    { 123, 1, 1, NM_KIND_NATIVE_JUMP, 0,                0x0240, 1,3,2,1, "原厂间隔延时拍", "打开索尼原厂间隔拍摄设置页（原名：间隔拍摄功能）", 0 },
    { 124, 1, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_BRKORD),  0x01a2, 1,3,1,1, "原厂包围顺序",   "设置原厂阶段曝光的拍摄明暗顺序（原名：阶段曝光顺序）", O_BRKORD },
    { 125, 1, 1, NM_KIND_NATIVE_JUMP, 0,                0x0132, 1,3,4,1, "调出自定义档位", "调出保存的 1/2/3 档拍摄参数（原名：调出）", 0 },
    { 126, 1, 1, NM_KIND_NATIVE_JUMP, 0,                0x0044, 1,3,5,1, "保存当前参数档", "将当前相机参数存到模式转盘 1/2/3（原名：存储）", 0 },

    /* ===== Cat 1: 拍摄 · Sub 2 快门与防抖 ===== */
    { 131, 1, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x003a, 2,5,0,0, "电子静音快门",   "全电子无声无震动快门，适合会议与抓拍（原名：静音拍摄）", O_ONOFF_01 },
    { 132, 1, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0060, 2,5,1,0, "电子前帘快门",   "减少机震与时滞；高速大光圈虚化切边时可关", O_ONOFF_01 },
    { 133, 1, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0138, 2,5,4,0, "机身五轴防抖",   "开启机身防抖手持更稳，上三脚架建议关闭（原名：SteadyShot）", O_ONOFF_01 },
    { 134, 1, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_SSADJ),   0x018f, 2,5,5,1, "防抖焦距识别",   "转接手动老镜头时可改手动输入焦距（原名：SteadyShot调整）", O_SSADJ },
    { 135, 1, 2, NM_KIND_NATIVE_JUMP, 0,                0x018d, 2,5,5,1, "手动防抖焦距值", "进入原厂页选择手动镜头的焦距（原名：SteadyShot设置）", 0 },
    { 136, 1, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_OFFON_01),0x01cb, 1,15,0,0,"防日光灯闪烁",   "自动躲避荧光灯频闪导致的明暗条纹（原名：防闪烁拍摄）", O_OFFON_01 },
    { 137, 1, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ALLOW_01),0x005a, 2,5,2,0, "无镜头允许拍照", "转接无电子触点手动镜头时必须设为允许（原名：无镜头时释放快门）", O_ALLOW_01 },
    { 138, 1, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ALLOW_01),0x005b, 2,5,3,0, "无卡禁止按快门", "设为禁止可防止忘记插卡白拍一整天（原名：无存储卡时释放快门）", O_ALLOW_01 },

    /* ===== Cat 1: 拍摄 · Sub 3 闪光与变焦 ===== */
    { 141, 1, 3, NM_KIND_NATIVE_JUMP, 0,                0x000b, 1,11,0,1,"闪光灯模式",     "进入原厂页选择强制闪光、低速同步或后帘同步", 0 },
    { 142, 1, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_EXPCMPSET),0x0063,1,11,2,0,"闪光曝光补偿范围","决定曝光补偿是否同时影响闪光灯出力（原名：曝光补偿设置）", O_EXPCMPSET },
    { 143, 1, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0010, 1,11,4,0,"减轻红眼闪光",   "闪光前预闪减轻人像红眼现象", O_ONOFF_01 },
    { 144, 1, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_ZOOMSET), 0x0140, 2,6,1,0, "清晰影像缩放",   "允许超分辨率无损感数码变焦（原名：变焦设置）", O_ZOOMSET },
    { 145, 1, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_ZOOMROT), 0x018a, 2,6,2,0, "变焦环旋转方向", "切换电动变焦环广角/长焦旋转方向", O_ZOOMROT },

    /* ===== Cat 1: 拍摄 · Sub 4 视频常用 ===== */
    { 151, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_MOVFMT),  0x0007, 2,1,2,0, "视频编码格式",   "选择 XAVC S 4K、高清 HD 或 AVCHD（原名：动态影像文件格式）", O_MOVFMT },
    { 152, 1, 4, NM_KIND_NATIVE_JUMP, 0,                0x0008, 2,1,3,1, "视频帧率与码率", "进入原厂页选择 24p/30p/60p/120p 与码率（原名：记录设置）", 0 },
    { 153, 1, 4, NM_KIND_NATIVE_JUMP, 0,                0x01bf, 2,1,4,1, "升格慢动作 S&Q", "进入原厂页设置慢动作与快动作帧率（原名：慢和快设置）", 0 },
    { 154, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_AFSPD),   0x0150, 2,2,0,0, "视频对焦速度",   "控制录视频时焦点切换的快慢柔和度（原名：AF驱动速度）", O_AFSPD },
    { 155, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_MOVAFTRK),0x0018, 2,2,1,0, "视频追焦灵敏度", "标准更抗遮挡，响应切焦点更快（原名：AF跟踪灵敏度）", O_MOVAFTRK },
    { 156, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x003e, 2,2,2,0, "暗光自动降快门", "暗光录视频自动放慢快门提亮画面（原名：自动低速快门）", O_ONOFF_01 },
    { 157, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x003f, 2,2,4,0, "视频录音开关",   "关闭后仅录制无声视频（原名：录音）", O_ONOFF_01 },
    { 158, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0042, 2,3,2,0, "视频抗风噪",     "降低户外风吹机内麦克风的呼呼声（原名：减少风噪声）", O_ONOFF_01 },
    { 159, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0046, 2,3,0,0, "录音音量条显示", "取景时实时显示左右声道音量表（原名：音频等级显示）", O_ONOFF_01 },
    { 160, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x01ef, 2,4,0,0, "快门键录视频",   "在视频模式下直接按快门键开始/停止录像", O_ONOFF_01 },
    { 161, 1, 4, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x01ff, 2,1,5,0, "Proxy 代理录制", "同时生成小体积剪辑代理视频文件", O_ONOFF_01 },

    /* ===== Cat 2: 曝光色彩 · Sub 0 ISO与曝光 ===== */
    { 201, 2, 0, NM_KIND_NATIVE_JUMP, 0,                0x01aa, 1,9,2,1, "ISO 感光度与上下限","进入原厂 ISO 页设置感光度与 AUTO ISO 范围限制", 0 },
    { 202, 2, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ISOMINSS),0x01a4, 1,9,2,1, "AUTO ISO 最慢快门","自动 ISO 触发提速的底线快门，拍人/扫街极实用", O_ISOMINSS },
    { 203, 2, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_EXPSTEP), 0x0064, 1,10,0,0,"曝光调节步长",   "每拧一格光圈/快门/EV 的变化量（原名：曝光步级）", O_EXPSTEP },
    { 204, 2, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AELSHUT), 0x005e, 1,10,1,0,"半按快门锁曝光", "单次对焦半按快门时是否同时锁定曝光（原名：快门AEL）", O_AELSHUT },
    { 205, 2, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_RSTEV),   0x0142, 1,9,1,0, "关机重置EV补偿", "电源关闭后是否保持软 EV 补偿值（原名：重置EV补偿）", O_RSTEV },

    /* ===== Cat 2: 曝光色彩 · Sub 1 测光与动态 ===== */
    { 211, 2, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_METER),   0x0026, 1,9,3,0, "测光模式",       "多重适合日常，强光重点保护高光不过曝（原名：测光模式）", O_METER },
    { 212, 2, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0226, 1,9,4,0, "测光人脸亮度优先","多重测光时优先保证人脸曝光准确（原名：多重测光时人脸优先）", O_ONOFF_01 },
    { 213, 2, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_SPOTPT),  0x0027, 1,9,5,0, "点测光跟随对焦点","让点测光位置跟着自由点移动，逆光抓拍超好用", O_SPOTPT },
    { 214, 2, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_OFFON_01),0x0029, 1,12,2,0,"暗部动态优化 DRO","自动提亮直出照片暗部细节（原名：DRO）", O_OFFON_01 },
    { 215, 2, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x021f, 2,7,3,1, "过曝斑马线提示", "高光接近死白区域显示斜纹警告（原名：斑马线显示）", O_ONOFF_01 },
    { 216, 2, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ZEBRALVL),0x021e, 2,7,3,1, "斑马线亮度阈值", "超过设定亮度百分比即显示斑马纹（原名：斑马线水平）", O_ZEBRALVL },

    /* ===== Cat 2: 曝光色彩 · Sub 2 白平衡色彩 ===== */
    { 221, 2, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_WB),      0x0028, 1,12,0,0,"白平衡模式",     "快速切换自动、日光、阴影、阴天等色温预设", O_WB },
    { 222, 2, 2, NM_KIND_NATIVE_JUMP, 0,                0x0028, 1,12,0,1,"自定义色温与偏移","打开原厂完整白平衡页调 K 值与红绿/蓝黄偏移", 0 },
    { 223, 2, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_AWBPRIO), 0x01b4, 1,12,1,0,"自动白平衡倾向", "氛围保留暖光气氛，白色优先还原纯白（原名：AWB优先级设置）", O_AWBPRIO },
    { 224, 2, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_SHAWB),   0x0033, 1,13,0,0,"连拍锁定白平衡", "防止连拍多张照片出现前后偏色（原名：快门AWB锁定）", O_SHAWB },
    { 225, 2, 2, NM_KIND_CSTYLE_LUT,  NOPTS(O_CSTYLE), 0x002a, 1,12,3,0,"创意风格 / LUT", "合并索尼原厂创意风格与 SD 卡 LUT 预设，一键实时直出调色", O_CSTYLE },
    { 226, 2, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_PICEFF),  0x002b, 1,12,4,0,"艺术滤镜效果",   "仅 JPEG 模式可用的创意滤镜（原名：照片效果）", O_PICEFF },
    { 227, 2, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_PP),      0x0153, 1,12,5,0,"Log / PP 配置",  "视频 S-Log / HLG 色彩曲线，拍照片建议关闭（原名：图片配置文件）", O_PP },
    { 228, 2, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_GAMMA),   0x01b3, 5,1,3,0, "Log 屏幕还原辅助","拍 S-Log/HLG 时在屏幕模拟正常对比度预览（原名：伽玛显示辅助）", O_GAMMA },

    /* ===== Cat 2: 曝光色彩 · Sub 3 机内LUT调色 ===== */
    { 231, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_SELECT,     7,3,0,0, "选择机内 LUT",    "从当前 SD 卡 LUT 包选择实时直出风格（自动按需启用 LUT 引擎）", 0 },
    { 232, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_PACK,       7,3,4,0, "切换 SD 卡 LUT 包","在 SD 卡 /LUT 或 /ZVC 下的多个 .zplook/.bin 包间切换", 0 },
    { 233, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_STRENGTH,   7,3,1,0, "LUT 效果强度",    "调节 LUT 套用强度（10% - 200%，默认 100%）", 0 },
    { 234, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_CONTRAST,   7,3,2,0, "LUT 对比度",      "微调 LUT 画面反差（-6 至 +6）", 0 },
    { 235, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_SAT,        7,3,3,0, "LUT 饱和度",      "微调 LUT 色彩浓郁度（-6 至 +6）", 0 },
    { 236, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_HIGHLIGHTS, 7,4,1,0, "LUT 高光调整",    "压低或提亮画面高光过渡（-6 至 +6）", 0 },
    { 237, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_SHADOWS,    7,4,2,0, "LUT 阴影调整",    "提亮或压暗暗部阴影层次（-6 至 +6）", 0 },
    { 238, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_FADE,       7,4,0,0, "LUT 胶片褪色",    "抬升暗部黑位营造复古胶片灰调氛围（0 - 9）", 0 },
    { 239, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_MODE,       7,4,3,0, "LUT 工作模式",    "经典/相对适配常规直出，PP叠加/PP日志适配 S-Log 视频", 0 },
    { 240, 2, 3, NM_KIND_ADDON_ACTION,0, NM_AD_LUT_RESCAN,     7,3,5,0, "刷新 SD 卡 LUT",  "重新扫描卡 1 / 卡 2 的 /LUT 与 /ZVC 目录加载新 LUT 包", 0 },
    { 241, 2, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_LUT_ENABLE,     7,4,4,0, "LUT 内核引擎开关","关闭立即停用 LUT 还原原厂色彩；点选 LUT 时会自动开启", 0 },

    /* ===== Cat 3: 对焦 · Sub 0 AF模式区域 ===== */
    { 301, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AFMODE),  0x0012, 1,5,0,0, "对焦模式",       "静物用单次AF，运动/人像用连续AF（原名：对焦模式）", O_AFMODE },
    { 302, 3, 0, NM_KIND_NATIVE_READ_JUMP, NOPTS(O_AFAREA), 0x011d, 1,5,3,1, "对焦区域", "实时显示当前区域；点击直达原厂对焦区域页（含S/M/L与跟踪）", O_AFAREA },
    { 303, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AFPRIO),  0x01a5, 1,5,1,0, "单次AF快门策略", "合焦优先防跑焦，快门优先不卡快门（原名：AF-S优先级设置）", O_AFPRIO },
    { 304, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AFPRIO),  0x01a6, 1,5,2,0, "连续AF快门策略", "连拍时优先保证对焦准还是快门快（原名：AF-C优先级设置）", O_AFPRIO },
    { 305, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_SWVHAF),  0x0199, 1,6,0,0, "横竖拍记忆对焦点","横拍和竖拍各自记住独立的对焦点位置（原名：换垂直和水平AF区）", O_SWVHAF },
    { 306, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_CIRCPT),  0x0055, 1,8,2,0, "对焦点跨边循环", "摇杆移到屏幕最左再按左可直接绕到最右（原名：对焦点的循环）", O_CIRCPT },
    { 307, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x005d, 1,6,5,0, "半按快门触发AF", "后键对焦玩家可关闭此项，改用 AF-ON 键对焦", O_ONOFF_01 },
    { 308, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_APDRVAF), 0x0272, 1,6,4,0, "AF 光圈驱动偏好", "静音优先减少光圈叶片咔嗒声，对焦优先更快", O_APDRVAF },
    { 309, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_AUTO_OFF),0x0015, 1,6,1,0, "暗光AF辅助灯",   "暗处发射橘红辅助光；抓拍防打扰建议关闭（原名：AF辅助照明）", O_AUTO_OFF },
    { 310, 3, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0120, 1,7,0,0, "预先自动对焦",   "不按快门也持续预对焦，关闭更省电（原名：预先AF）", O_ONOFF_01 },

    /* ===== Cat 3: 对焦 · Sub 1 人脸与眼部 ===== */
    { 321, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0229, 1,6,2,1, "AF 人脸/眼部优先","自动优先锁定画面中人物或动物眼睛（原名：AF时人脸/眼睛优先）", O_ONOFF_01 },
    { 322, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_SUBJ),    0x0224, 1,6,2,1, "眼部识别主体",   "切换识别人眼或猫狗等动物眼睛（原名：拍摄主体检测）", O_SUBJ },
    { 323, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_EYESEL),  0x0269, 1,6,2,1, "优先左眼/右眼",  "指定人像优先对焦左眼、右眼或自动选近眼（原名：右眼/左眼选择）", O_EYESEL },
    { 324, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0227, 1,6,2,1, "显示人脸/眼部框", "取景画面是否画出白/绿人脸眼部检测框", O_ONOFF_01 },
    { 325, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0225, 1,6,2,1, "显示动物眼睛框", "动物眼部对焦时是否显示识别框", O_ONOFF_01 },
    { 326, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_AFTRKSENS),0x0017,1,6,3,0, "追焦抗遮挡灵敏度","1 锁定最抗前景遮挡，5 响应切换目标最快（原名：AF跟踪灵敏度）", O_AFTRKSENS },
    { 327, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_FRMCOL),  0x0056, 1,7,4,0, "对焦框颜色",     "亮背景选红色更醒目，常规选白色（原名：对焦边框颜色）", O_FRMCOL },
    { 328, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0151, 1,8,0,0, "显示连续AF绿点", "AF-C 追焦时实时显示活跃对焦点阵", O_ONOFF_01 },
    { 329, 3, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x011f, 1,8,1,0, "显示相位对焦区", "画面中画出相位对焦覆盖范围虚线框", O_ONOFF_01 },

    /* ===== Cat 3: 对焦 · Sub 2 手动与峰值 ===== */
    { 331, 3, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0222, 1,14,5,1,"手动对焦峰值开关","合焦边缘彩色描边提示，手动镜头必备（原名：峰值显示）", O_ONOFF_01 },
    { 332, 3, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_PKLVL),   0x004a, 1,14,5,1,"峰值高亮灵敏度", "控制合焦描边的范围宽窄（原名：峰值水平）", O_PKLVL },
    { 333, 3, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_PKCOL),   0x004b, 1,14,5,1,"峰值高亮颜色",   "选择红、黄、蓝、白最显眼的描边色（原名：峰值色彩）", O_PKCOL },
    { 334, 3, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0110, 1,14,4,0,"拧环自动放大画面","MF/DMF 拧动对焦环时自动放大检焦（原名：MF帮助）", O_ONOFF_01 },
    { 335, 3, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_MAGTIME), 0x00ef, 1,14,1,0,"对焦放大持续时间","放大后自动退出的等待时间（原名：对焦放大时间）", O_MAGTIME },
    { 336, 3, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_INITMAG), 0x01c8, 1,14,2,0,"首次放大倍率",   "按放大对焦键第一下的放大倍数（原名：初始对焦放大倍率）", O_INITMAG },
    { 337, 3, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x01ba, 1,14,3,0,"放大检焦允许AF", "在放大检焦画面中依然允许半按快门自动对焦", O_ONOFF_01 },

    /* ===== Cat 4: 回放网络 · Sub 0 照片回放 ===== */
    { 401, 4, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_DISPROT), 0x009f, 4,4,0,0, "竖拍照片自动旋转","控制回看竖构图照片时是否旋转满屏（原名：显示旋转）", O_DISPROT },
    { 402, 4, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x01fe, 4,3,5,0, "连拍照片折叠分组","把同一组高速连拍合为一组方便翻看（原名：以组显示）", O_ONOFF_01 },
    { 403, 4, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ENLMAG),  0x01c1, 4,2,3,0, "回看放大初始倍率","点放大键默认标准倍率还是记住上次倍率", O_ENLMAG },
    { 404, 4, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ENLPOS),  0x01c7, 4,2,4,0, "回看放大对焦位置","按放大键直接跳到合焦位置查片是否跑焦，强烈推荐！", O_ENLPOS },
    { 405, 4, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_DELCNF),  0x00b3, 5,1,5,0, "删片弹窗默认项", "设为默认取消更防误删，默认删除删废片更快", O_DELCNF },
    { 406, 4, 0, NM_KIND_NATIVE_JUMP, 0,                0x00a7, 4,3,2,1, "切换回放卡槽",   "在卡槽 1 和卡槽 2 之间切换回看的照片（原名：选择播放媒体）", 0 },
    { 407, 4, 0, NM_KIND_NATIVE_JUMP, 0,                0x009c, 4,1,2,1, "批量删除照片",   "打开原厂删除向导（按日期/多选删除）", 0 },
    { 408, 4, 0, NM_KIND_NATIVE_JUMP, 0,                0x00a5, 4,1,0,1, "保护重要照片",   "打开原厂保护向导防止误删照片", 0 },

    /* ===== Cat 4: 回放网络 · Sub 1 蓝牙与无线 ===== */
    { 411, 4, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x01de, 3,2,2,1, "蓝牙功能(自启开关)","保持开启支持免电脑开机自启；关闭则冷启还原原厂", O_ONOFF_01 },
    { 412, 4, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0115, 3,2,0,0, "飞行模式",       "一键关闭蓝牙和 Wi-Fi，同样作为自启物理急停开关", O_ONOFF_01 },
    { 413, 4, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x01eb, 3,2,4,0, "蓝牙无线遥控器", "配合索尼蓝牙手柄或遥控器使用（原名：Bluetooth遥控）", O_ONOFF_01 },
    { 414, 4, 1, NM_KIND_NATIVE_JUMP, 0,                0x01dd, 3,2,2,1, "蓝牙配对与地址", "进入原厂蓝牙配对页连接手机或遥控器", 0 },
    { 415, 4, 1, NM_KIND_NATIVE_JUMP, 0,                0x0200, 3,1,0,1, "无线传图到手机", "进入原厂手机传图功能（原名：发送到智能手机功能）", 0 },
    { 416, 4, 1, NM_KIND_NATIVE_JUMP, 0,                0x01e1, 3,1,4,1, "手机遥控取景",   "进入原厂手机遥控拍摄设置（原名：使用智能手机控制）", 0 },
    { 417, 4, 1, NM_KIND_NATIVE_JUMP, 0,                0x01e8, 3,2,1,1, "Wi-Fi 热点设置", "进入原厂 Wi-Fi 连接与重置设置页", 0 },

    /* ===== Cat 5: 机身设置 · Sub 0 双卡与存储 ===== */
    { 501, 5, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_SLOT),    0x00d0, 5,5,5,1, "优先存储卡槽",   "设置照片默认写入卡槽 1 还是卡槽 2（原名：优先摄像媒体）", O_SLOT },
    { 502, 5, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_RECMODE), 0x00d2, 5,5,5,1, "双卡备份/分存",  "单卡标准、双卡同时备份或 RAW/JPG 分卡保存（原名：记录模式）", O_RECMODE },
    { 503, 5, 0, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x0207, 5,5,5,1, "卡满自动切副卡", "主卡写满后无缝续拍到另一张卡（原名：自动切换摄像媒体）", O_ONOFF_01 },
    { 504, 5, 0, NM_KIND_NATIVE_JUMP, 0,                0x00c9, 5,5,4,1, "格式化存储卡",   "注意：格式化会清除该卡全部照片及 A7R4_SD 目录！", 0 },
    { 505, 5, 0, NM_KIND_NATIVE_JUMP, 0,                0x00da, 5,6,3,1, "查看双卡剩余量", "查看卡槽 1/2 剩余可拍张数与录像时长（原名：显示媒体信息）", 0 },
    { 506, 5, 0, NM_KIND_NATIVE_JUMP, 0,                0x00d9, 5,6,2,1, "修复影像数据库", "拔插电脑报错时修复 SD 卡数据库索引", 0 },

    /* ===== Cat 5: 机身设置 · Sub 1 屏幕取景器 ===== */
    { 511, 5, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_FINDMON), 0x0059, 2,7,1,0, "取景器/屏幕切换","自动眼感应切换，或强制仅取景器/仅背屏（原名：FINDER/MONITOR）", O_FINDMON },
    { 512, 5, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_EVFRATE), 0x01b9, 2,7,2,0, "取景器刷新率",   "高刷新 120Hz 追焦更跟手，标准更省电", O_EVFRATE },
    { 513, 5, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_LVVIEW),  0x004c, 2,8,0,0, "曝光效果实时预览","常规选开所见即所得；棚拍引闪黑屏时请选关（原名：实时取景显示）", O_LVVIEW },
    { 514, 5, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_GRID),    0x0045, 2,7,4,0, "构图参考网格线", "叠加九宫格、方形或对角构图辅助线（原名：网格线）", O_GRID },
    { 515, 5, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_AUTOREV), 0x0047, 2,8,2,0, "拍后自动回看",   "拍完瞬间在屏幕预览照片的时长（原名：自动检视）", O_AUTOREV },
    { 516, 5, 1, NM_KIND_NATIVE_ENUM, NOPTS(O_DISPQUAL),0x00f1, 5,2,0,0, "取景显示精细度", "高画质更锐利清晰，标准模式更省电（原名：显示质量）", O_DISPQUAL },
    { 517, 5, 1, NM_KIND_NATIVE_JUMP, 0,                0x00a9, 5,1,0,1, "调节背屏亮度",   "进入原厂页调整背屏亮度或开启晴朗天气模式", 0 },
    { 518, 5, 1, NM_KIND_NATIVE_JUMP, 0,                0x00aa, 5,1,1,1, "调节取景器亮度", "进入原厂页调整 EVF 亮度与色温", 0 },

    /* ===== Cat 5: 机身设置 · Sub 2 触控与按键 ===== */
    { 521, 5, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_TOUCHOP), 0x011b, 5,2,5,0, "原厂触摸屏开关", "总开关关闭后将停用取景触控（原名：触摸操作）", O_TOUCHOP },
    { 522, 5, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_TPAD),    0x022b, 5,3,0,0, "触摸屏/EVF触摸板","控制用 EVF 时手指能否在黑屏上划动对焦点", O_TPAD },
    { 523, 5, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_TFUNC),   0x011a, 2,10,3,0,"点屏对焦或追踪", "点屏幕固定对焦还是直接锁定目标实时跟踪", O_TFUNC },
    { 524, 5, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_DIALSET), 0x0096, 2,9,5,0, "前后转盘光圈快门","切换 M 档前/后转盘分别控制快门还是光圈（原名：转盘设置）", O_DIALSET },
    { 525, 5, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_DIALROT), 0x01cd, 2,10,0,0,"转盘旋转方向",   "可反转光圈快门拨轮增减方向（原名：Av/Tv旋转）", O_DIALROT },
    { 526, 5, 2, NM_KIND_NATIVE_ENUM, NOPTS(O_AUDIOSIG),0x00ae, 2,11,0,0,"机身合焦提示音", "关闭后取消对焦滴滴声与定时滴答声（原名：音频信号）", O_AUDIOSIG },
    { 527, 5, 2, NM_KIND_NATIVE_JUMP, 0,                0x0231, 2,9,0,1, "自定义按键(照片)","打开原厂自定义键配置页分配 C1-C4 等按键", 0 },
    { 528, 5, 2, NM_KIND_NATIVE_JUMP, 0,                0x024e, 2,9,3,1, "配置 Fn 快捷菜单","打开原厂页定制 Fn 键弹出的 12 宫格快捷项", 0 },

    /* ===== Cat 5: 机身设置 · Sub 3 电源与系统 ===== */
    { 531, 5, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_PWRSAVE), 0x00b7, 5,2,1,0, "自动省电休眠时间","无操作多久后自动黑屏休眠省电（原名：自动关机开始时间）", O_PWRSAVE },
    { 532, 5, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_HIGHTEMP),0x01fb, 5,2,2,0, "高温耐受阈值",   "选高可大幅延缓 4K 录像或烈日拍摄过热关机", O_HIGHTEMP },
    { 533, 5, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_USBCNN),  0x00be, 5,4,1,0, "USB 连接模式",   "连接本工具箱需设为大容量存储（原名：USB连接）", O_USBCNN },
    { 534, 5, 3, NM_KIND_NATIVE_ENUM, NOPTS(O_ONOFF_01),0x00c2, 5,4,3,0, "USB 边充边拍供电","插充电宝或电脑 USB 时给相机供电（原名：USB电源供给）", O_ONOFF_01 },
    { 535, 5, 3, NM_KIND_NATIVE_JUMP, 0,                0x00b9, 5,2,4,1, "传感器超声除尘", "震动传感器抖落灰尘，之后可取下镜头吹气清理（原名：清洁模式）", 0 },
    { 536, 5, 3, NM_KIND_NATIVE_JUMP, 0,                0x00c7, 5,4,5,1, "日期与时间设置", "进入原厂页校准相机日期与时钟", 0 },
    { 537, 5, 3, NM_KIND_NATIVE_JUMP, 0,                0x00dc, 5,6,4,1, "机身与镜头版本", "查看机身固件（v1.20）与当前镜头固件版本", 0 },
    { 538, 5, 3, NM_KIND_NATIVE_JUMP, 0,                0x00e3, 5,7,1,1, "恢复相机出厂设置","进入原厂重置页面（不影响 SD 卡照片）", 0 },

    /* ===== Cat 6: 拓展功能 · Sub 0 AI智能追焦 ===== */
    { 601, 6, 0, NM_KIND_ADDON_ENUM,  0, NM_AD_AI_MODE,    7,8,0,0, "AI 目标识别模式", "机内纯内存 INT8 AI 识别（鸟/车/飞机），可联动原生追焦", 0 },
    { 602, 6, 0, NM_KIND_ADDON_ENUM,  0, NM_AD_AI_CLS,     7,8,1,0, "AI 识别目标类别", "选择检测全部类别或锁定单一目标（鸟类/汽车/飞机）", 0 },
    { 603, 6, 0, NM_KIND_ADDON_ENUM,  0, NM_AD_AI_SENS,    7,8,2,0, "AI 检测灵敏度",   "严格减少误报，灵敏提升远距离小目标识别率", 0 },
    { 604, 6, 0, NM_KIND_ADDON_ENUM,  0, NM_AD_AI_MODEL,   7,8,3,0, "选择 AI 模型",    "使用内置模型或 SD 卡 /AI_MODELS/*.a7ai 自训练模型", 0 },
    { 605, 6, 0, NM_KIND_ADDON_ACTION,0, NM_AD_AI_RESCAN,  7,8,4,0, "刷新 SD 卡 AI 模型","重新扫描卡1/卡2 /AI_MODELS/ 目录下的模型文件", 0 },

    /* ===== Cat 6: 拓展功能 · Sub 1 快门音效 ===== */
    { 611, 6, 1, NM_KIND_ADDON_ENUM,  0, NM_AD_SFX_MODE,   7,1,4,0, "自定义快门音效", "静音电子快门也能发声！可选机械/电子/均启用", 0 },
    { 612, 6, 1, NM_KIND_ADDON_ENUM,  0, NM_AD_SFX_VOL,    7,1,5,0, "快门音效音量",   "调节机身扬声器播放自定义快门音的响度", 0 },
    { 613, 6, 1, NM_KIND_ADDON_ENUM,  0, NM_AD_SFX_SEL,    7,2,0,0, "选择快门音效",   "选择内置或 SD 卡 /SHUTTER_SFX/ 中的 WAV 音效", 0 },
    { 614, 6, 1, NM_KIND_ADDON_ACTION,0, NM_AD_SFX_PREVIEW,7,2,1,0, "试听当前快门音", "立即通过机身扬声器试听当前选中的快门音效", 0 },
    { 615, 6, 1, NM_KIND_ADDON_ACTION,0, NM_AD_SFX_RESCAN, 7,2,2,0, "刷新 SD 卡音效", "重新扫描卡1/卡2 /SHUTTER_SFX/ 下的 WAV 文件", 0 },

    /* ===== Cat 6: 拓展功能 · Sub 2 取景与辅助 ===== */
    { 621, 6, 2, NM_KIND_ADDON_ENUM,  0, NM_AD_MASK_RATIO, 7,2,3,0, "取景画幅遮罩",   "实时取景叠加 4:3、1:1 或 2.35:1 电影构图遮罩", 0 },
    { 622, 6, 2, NM_KIND_ADDON_ENUM,  0, NM_AD_MASK_STYLE, 7,2,4,0, "画幅遮罩样式",   "切换半透明暗边、纯黑遮罩或仅显示构图框线", 0 },
    { 623, 6, 2, NM_KIND_ADDON_ENUM,  0, NM_AD_DUAL_HUD,   7,1,1,0, "水平仪直方图同显","在电子水平仪视图中同步叠加实时曝光直方图", 0 },
    { 624, 6, 2, NM_KIND_ADDON_ENUM,  0, NM_AD_PB_FOCUS,   7,1,2,0, "回放显示对焦点", "回看照片时在画面上叠加标注拍摄时的合焦位置", 0 },
    { 625, 6, 2, NM_KIND_ADDON_ENUM,  0, NM_AD_MENU_TOUCH, 7,1,3,0, "原厂菜单触控手势","在索尼原厂菜单与相册中启用点选、滑页与双指缩放", 0 },
    { 626, 6, 2, NM_KIND_ADDON_ENUM,  0, NM_AD_EV_SHIELD,  7,1,0,0, "屏蔽物理EV拨盘", "锁定物理曝光补偿拨盘为 0，防误碰或配合 HDR 包围", 0 },

    /* ===== Cat 6: 拓展功能 · Sub 3 包围与定时 ===== */
    { 631, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_FB_COUNT,   7,5,0,0, "焦点包围张数",   "微距/风光景深合成自动推进拍摄的张数（3-30张）", 0 },
    { 632, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_FB_STEP,    7,5,1,0, "焦点包围步长",   "每张之间的对焦推进幅度（小/中/大）", 0 },
    { 633, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_FB_DIR,     7,5,2,0, "焦点包围方向",   "从近向远推进或从远向近推进", 0 },
    { 634, 6, 3, NM_KIND_ADDON_ACTION,0, NM_AD_FB_START,   7,5,3,0, "开始/停止焦点包围","自动退回取景并开始焦点包围拍摄（按 MENU 可急停）", 0 },
    { 635, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_AFT_MODE,   7,6,0,0, "对焦定时模式",   "间隔自动对焦单拍或持续连拍模式", 0 },
    { 636, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_AFT_DELAY,  7,6,1,0, "对焦定时延迟",   "开拍前倒计时延迟秒数", 0 },
    { 637, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_AFT_INTV,   7,6,2,0, "对焦定时单拍间隔","每次自动对焦拍摄之间的间隔秒数", 0 },
    { 638, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_AFT_SMODE,  7,6,3,0, "对焦定时停止条件","按拍满张数、按总时长或手动急停", 0 },
    { 639, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_AFT_SVAL,   7,6,4,0, "对焦定时停止值", "设定张数上限或持续时长", 0 },
    { 640, 6, 3, NM_KIND_ADDON_ACTION,0, NM_AD_AFT_START,  7,6,5,0, "开始/停止对焦定时","退回取景并启动对焦定时拍（按 MENU 可急停）", 0 },
    { 641, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_HDR_METHOD, 7,7,0,0, "HDR 调光方式",   "EV 补偿适合 A/S/P 档；M 档快门步进突破 ±5EV", 0 },
    { 642, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_HDR_COUNT,  7,7,1,0, "HDR 包围张数",   "多帧明暗合成张数（3 / 5 / 7 / 9 张）", 0 },
    { 643, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_HDR_STEP,   7,7,2,0, "HDR 曝光步长",   "相邻两张之间的 EV 间隔（0.3 - 3.0 EV）", 0 },
    { 644, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_HDR_ORDER,  7,7,3,0, "HDR 拍摄顺序",   "暗→中→亮递增，或先基准帧再暗部亮部", 0 },
    { 645, 6, 3, NM_KIND_ADDON_ENUM,  0, NM_AD_HDR_DELAY,  7,7,4,0, "HDR 开拍延迟",   "退出菜单后等待防机震秒数再自动开拍", 0 },
    { 646, 6, 3, NM_KIND_ADDON_ACTION,0, NM_AD_HDR_START,  7,7,5,0, "开始/停止HDR包围","自动退回取景并开始 HDR 多帧包围拍摄", 0 },

    /* ===== Cat 6: 拓展功能 · Sub 4 菜单与复位 ===== */
    { 651, 6, 4, NM_KIND_ADDON_ENUM,  0, NM_AD_NEWMENU_EN, 0,0,0,0, "接管 MENU 新菜单","关闭后按 MENU 直接进原厂菜单（重启后恢复开启）", 0 },
    { 652, 6, 4, NM_KIND_ADDON_ACTION,0, NM_AD_OPEN_STOCK, 0,0,0,0, "切换到索尼原厂菜单","立即关闭新界面并打开索尼原厂菜单（含完整 Tab 7）", 0 },
    { 653, 6, 4, NM_KIND_ADDON_ACTION,0, NM_AD_RESET_ALL,  7,2,5,0, "恢复拓展默认设置","将快门音效、画幅遮罩、AI、手势等重置为默认状态", 0 },
};

#define NM_ITEM_COUNT ((unsigned)(sizeof(g_nm_items) / sizeof(g_nm_items[0])))

/* Default 10 Status Overview Cards on Main Dashboard (Cat 0, Sub 0) */
static const uint16_t g_nm_dash_ids[10] = {
    101, /* 照片文件格式 */
    301, /* 对焦模式 */
    131, /* 电子静音快门 */
    302, /* 对焦区域 */
    133, /* 机身五轴防抖 */
    321, /* AF 人脸/眼部优先 */
    211, /* 测光模式 */
    225, /* 直出色彩风格 */
    601, /* AI 目标识别模式 */
    501, /* 优先存储卡槽 */
};

/* Default initial Favorites (if /tmp/a7r4_menu.cfg does not exist yet) */
static const uint16_t g_nm_default_favs[] = {
    131, /* 电子静音快门 */
    101, /* 照片文件格式 */
    321, /* AF 人脸/眼部优先 */
    322, /* 眼部识别主体 */
    504, /* 格式化存储卡 */
    514, /* 构图参考网格线 */
    601, /* AI 目标识别模式 */
    611, /* 自定义快门音效 */
};

#endif /* A7R4_NEWMENU_DATA_H */
