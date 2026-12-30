# A7R4 扩展菜单（Sony ILCE-7RM4 · FW 1.20）

给 Sony A7R4 增加第 7 个原生菜单标签页「拓展菜单」的开源 addon：5 页菜单与多项增强功能，包含 LUT 实时预览、快门音效、焦点包围、HDR 包围、机内自训练 AI 识别等。

支持两种使用方式：

- **推荐 · 免电脑冷启自启**：相机内一次性安装触发库 + SD 卡放 `A7R4_SD/`，以后开机自动出现 Tab 7，更新功能只需重做 SD 卡。
- **传统 · USB 纯 RAM 注入**：Mac 一条命令通过 USB Service Mode 把 addon 注入相机内存，不写 Flash，拔电即消失。

> 仅适用于 **ILCE-7RM4 / 固件 1.20**。本项目为逆向工程/研究用途，与 Sony 官方无关。

---

## 一、快速开始（推荐：SD 卡冷启自启）

### 准备依赖（只需一次）

- macOS：`brew install libusb && python3 -m pip install --user pyusb pycryptodome keystone-engine`
- 仓库已自带全部预编译产物，**不需要自己编译**。
- 相机 `MENU → 设置 → USB 连接` 设为 **大容量存储 (Mass Storage)**，用数据线连 Mac。

### 一条命令完成安装

```bash
# 把 "<SD卡挂载路径>" 换成你的 SD 卡挂载目录（SD 卡插在 Mac 上）
./setup.sh "<SD卡挂载路径>"
```

`setup.sh` 等价于依次执行：

```bash
./install_preload.sh            # ① 把触发库/桥接程序/加载器写入相机 /tmp 并启用 /etc/ld.so.preload
./make_sd_card.sh "<SD卡挂载路径>" # ② 在 SD 卡生成 A7R4_SD/{addon.so, manifest.txt} 和 AI_MODELS/*.a7ai 并校验
```

### 冷启验收

1. 拔 USB，把 SD 卡插回相机 1 号卡槽。
2. 确认机内 **蓝牙已开 / 飞行模式关**。
3. 拔电池 3 秒后装回，冷开机。
4. 等约 25 秒按 `MENU`，菜单最后出现 **Tab 7「拓展菜单」**。

### 日常管理

```bash
# 查看全链路状态与日志（/etc/ld.so.preload、三个二进制、bsa_server、preload/inj/sd_loader/addon 日志）
python3 toolkit/tools/preload_mgr.py status

# 制作 / 更新 SD 卡（升级 addon 只需重跑这一条，不用再动相机 Flash）
./make_sd_card.sh "<SD卡挂载路径>"

# SD 卡软急停 / 恢复（下次开机 100% 原厂）
./make_sd_card.sh --off "<SD卡挂载路径>"
./make_sd_card.sh --on  "<SD卡挂载路径>"

# 彻底卸载，恢复出厂
./uninstall_preload.sh

# 只做纯 RAM 测试（不写 Flash）
python3 toolkit/tools/preload_mgr.py test-inj
```

### 工作流程（冷启自启）

```
相机开机（蓝牙开）
  └─ bsa_server 启动
       └─ /etc/ld.so.preload → /tmp/a7r4_preload.so  （只对 bsa_server 生效）
            └─ double-fork + execve → /tmp/a7r4_inj /tmp/a7r4_sd_loader.so
                 └─ ptrace 注入 im.elf，远程 dlopen /tmp/a7r4_sd_loader.so
                      └─ 读取 SD 卡 A7R4_SD/manifest.txt + addon.so（FNV-1a-32 校验）
                           └─ dlopen addon.so → 安装 Tab 7「拓展菜单」
```

停止条件：拔 SD 卡 / `A7R4_SD/OFF` 软急停 / 关闭蓝牙（`bsa_server` 不启动，零触发）/ 卸载。

---

## 二、传统方式：USB 纯 RAM 注入（不写相机 Flash）

相机同样设为大容量存储并连 Mac：

```bash
./a7r4.sh push        # 注入最新 addon 到相机 /tmp_bt 并 dlopen，打印日志（会弹管理员密码）
./a7r4.sh log "关键词" # 只看相机里的 addon 日志
./a7r4.sh crash       # 注入并把终端原始输出录到 crash_capture.txt（抓崩溃现场）
./a7r4.sh probe       # 只读探测相机，抓 /lib 到 toolkit/firmware/a7r4/lib/
./a7r4.sh remote smoke # 远程按键自检
```

> 脚本优先使用仓库内 `python/bin/python3`（便携环境，可选、不入库），否则回退系统 `python3`。
> 依赖：`pyusb`、`pycryptodome`、`keystone-engine` 与 `libusb`。

---

## 三、功能清单（相机内 Tab 7「拓展菜单」，共 5 页）

### 第 1 页 · 增强开关
| 菜单项 | 功能 |
|---|---|
| 屏蔽曝光补偿波轮 | 把机身物理曝光补偿拨盘的输入固定为 0，防止误触 |
| 水平仪与直方图同显 | 电子水平仪模式下同步叠加显示实时直方图 |
| 相册显示焦点位置 | 回放照片时在画面上叠加标注对焦点（小 / 大两种样式） |
| 菜单触摸控制 | 菜单触屏操作、左右滑动翻页、回放双指缩放 |
| 快门自定义音效 | 关闭 / 机械快门启用 / 电子快门启用 / 均启用 |
| 快门音效音量 | 低 / 中 / 高 |

### 第 2 页 · 快门音效 + 画幅遮罩
| 菜单项 | 功能 |
|---|---|
| 选择快门音效 | 从内置音效或 SD 卡 `/SHUTTER_SFX/` 目录的 PCM WAV 里选 |
| 试听当前快门音效 | 通过机身扬声器立即试听 |
| 刷新SD卡音效列表 | 重新扫描卡 1 / 卡 2 的 `/SHUTTER_SFX/` |
| 实时取景画幅遮罩 | 4:3 / 1:1 / 2.35:1 构图遮罩 |
| 遮罩显示样式 | 半透明 / 纯黑 / 仅框线 |
| 恢复全部默认设置 | 所有开关与音效选项恢复默认 |

### 第 3 页 · LUT（一）
| 菜单项 | 功能 |
|---|---|
| 选择 LUT | `.zplook` / `.bin` LUT（0 = 关闭），最多 65 条 |
| LUT 强度 | 10%–200% |
| LUT 对比度 | −6 … +6（两档步进） |
| LUT 饱和度 | −6 … +6（两档步进） |
| 选择 LUT 包 | SD 卡 `/LUT` 或 `/ZVC` 下的 LUT 包（最多 16 包） |
| 刷新SD卡 LUT 列表 | 重新扫描卡 1 / 卡 2 的 `.zplook` / `.bin` |

### 第 4 页 · LUT（二）
| 菜单项 | 功能 |
|---|---|
| LUT 褪色 | 提升暗部黑位 0 … 9 |
| LUT 高光 | −6 … +6（两档步进） |
| LUT 阴影 | −6 … +6（两档步进） |
| LUT 工作模式 | 经典 / 相对 / PP 叠加 / PP 日志 |
| LUT 内核模块 | 关闭 / 打开（默认关闭）切换是否加载 `fl4.ko` |

> LUT 实时预览由 addon 内嵌的 `a7r4_fl4.ko` 内核模块实现（构建进 `addon.so`，无需 SD 卡；也支持从 SD 卡 `A7R4EXT\FL4.KO` 回退加载）。
>
> ⚠️ **v16 起 LUT 默认不加载**（实测 `fl4.ko` 内核模块会导致相机不扣电池时关机再开机偶发自动重启）。需要 LUT 时在 `/tmp_bt/a7r4_opts` 里加 `lut=1`；不写则跳过，日志出现 `A7R4_LUT_SKIP=1`。

### 第 5 页 · 焦点包围（实机验证）
| 菜单项 | 功能 |
|---|---|
| 焦点包围张数 | 3 – 30 张 |
| 焦点包围步长 | 小 / 中 / 大（内部对焦量值 2 / 3 / 5） |
| 焦点包围方向 | 近→远 / 远→近 |
| 开始焦点包围 | 二级确认「立即开始 / 取消」；按 MENU 回拍摄界面，5 秒后自动开拍 |
| 停止焦点包围 | 随时中止，并自动释放仍按住的快门键 |

实现原理：自动注入 S1/S2 触发拍照 → 每张拍完后调用 viewUnified2 的 `setFocusWaterHousing(arg0, arg1)`（模型命令 `0xb/0x19`，arg1: 0=近 1=远）步进镜头对焦 → 等 0.6s 稳定后拍下一张。需相机在 **MF** 模式。

### 其它功能
- **新版 A7R5 风格 3 列深色界面 + 状态仪表盘**（`addon/src/modules/a7r4_newmenu.c`，已编译进 `addon_a7r4_stage2.so`）
- **机内自训练 INT8 AI 识别模型**：最新 v3 飞机专精模型（`v31_air_gm_144_s8`，96 KB）已内置进 addon，无需拷卡即可用；`setup.sh` / `make_sd_card.sh` 会自动把 `toolkit/build/sd_ai_models/` 下 8 个扩展 `.a7ai` 模型复制到 SD 卡根目录 `/AI_MODELS/`，可在 Tab 7 菜单里切换（飞机/飞鸟/鸟车飞机/萌宠/赛车/运动/打鸟等）
  - 仓库共收录 **36 个 `.a7ai` 模型**：8 个 SD 卡扩展模型 + 5 个 v2 归档 + 9 个 v3 模型 + 13 个早期实验模型 + 1 个早期 `bird_car_plane.a7ai`（另含训练脚本与实验数据）
- HDR 包围、AF 定时器等模块

---

## 四、目录结构

```
A7R4-Enhanced/
├── setup.sh                   一键：安装相机自启 + 制作 SD 卡
├── install_preload.sh         安装开机自启触发到相机（写入 /tmp 3 个文件 + /etc/ld.so.preload）
├── uninstall_preload.sh       一键彻底卸载，恢复出厂
├── make_sd_card.sh            制作 / 校验 / 软急停 SD 卡
├── a7r4.sh                    电脑 USB 纯 RAM 注入入口（push/crash/log/probe/remote）
├── addon/
│   ├── src/
│   │   ├── entries/           addon 入口 + 方案 2 组件：
│   │   │                      a7r4_stage2.c / a7r4_preload.c / a7r4_inj.c / a7r4_sd_loader.c
│   │   ├── core/  modules/    Tab 7、LUT、快门音效、焦点包围、AI 等模块源码
│   │   └── kmod/              a7r4_fl4 内核模块源码
│   ├── tools/                 build_addon.py / build_kmod.py / gen_menu_font.py / patch_consts.py
│   └── build/                 构建产物与精简固件桩 fw_stubs/
├── toolkit/
│   ├── build/                 预编译产物：addon_a7r4_stage2.so、a7r4_preload.so、
│   │                          a7r4_inj、a7r4_sd_loader.so、a7r4_fl4.ko、AI 模型等
│   ├── profiles/              机型偏移配置（a7r4_v120.json）
│   ├── tools/                 preload_mgr.py（自启安装/状态/测试/卸载）、
│   │                          make_sd_card.py、quick_push.py、inject_sd_loader.py 等
│   └── vendor/                第三方最小子集：pmca（MIT）、ram_loader
├── docs/                      逆向笔记、AI 部署指南、焦点包围记录
├── promo_screenshots/         实机截图
├── LICENSE                    MIT
└── README.md
```

---

## 五、从源码重新构建

### 1. addon（Stage 2）

需要先自行获取 A7R4 v1.20 固件并解包（固件版权归 Sony，本仓库不包含），得到 `lib/` 目录：

```bash
export A7R4_FW_LIB=/path/to/nflasha15_unpacked/lib
python3 addon/tools/build_addon.py --stage 2
# 产物：addon/build/addon_a7r4_stage2.so（复制到 toolkit/build/ 即成发布载荷）
```

需要 `zig` / `ziglang` 交叉编译。内核模块见 `addon/tools/build_kmod.py`。

### 2. SD 加载器 / 预加载触发库 / 机内桥接程序

```bash
# 需要 python3 + ziglang
python3 toolkit/tools/preload_mgr.py build-all   # 生成 a7r4_sd_loader.so 与 a7r4_preload.so

# 生成静态 ARM32 的 a7r4_inj
python3 -m ziglang cc --target=arm-linux-gnueabi \
  -static -O2 -g0 -nostdlib -ffreestanding -fno-builtin \
  -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables \
  -Wall -Wextra -Werror -e _start \
  -o toolkit/build/a7r4_inj addon/src/entries/a7r4_inj.c
```

---

## 六、焦点包围步长说明

`步长` 档位到内部量值的映射（`addon/src/modules/a7r4_focus_bracket.c` 的 `fbr_abs_step`）：

| 档位 | 内部量值 |
|---|---|
| 小 | 2 |
| 中 | 3 |
| 大 | 5 |

该量值直接作为 `setFocusWaterHousing(arg0, arg1)` 的 `arg0`；`arg1 = 0` 为近、`1` 为远。不同镜头/焦距下等效跨度不同，按需选档。

---

## 七、常见问题

| 现象 | 处理 |
|---|---|
| 冷启后没有 Tab 7 | 确认蓝牙开、飞行模式关；插好 SD 卡且卡内有 `A7R4_SD/manifest.txt` 与 `addon.so`；运行 `preload_mgr.py status` 看 `sd_loader.log` / `a7r4_inj.log` |
| 找不到 Sony 设备 | 确认 USB 线支持数据传输，相机 USB 模式为 **大容量存储 (Mass Storage)** |
| `No backend available` | macOS 执行 `brew install libusb`；Windows 装 `libusb-package` 并用 Zadig 换 WinUSB 驱动 |
| 缺少 keystone / pyusb | `python3 -m pip install pyusb pycryptodome keystone-engine` |
| 想彻底恢复原厂 | 运行 `./uninstall_preload.sh`，并删除 SD 卡 `A7R4_SD/` 目录 |

Windows 部署步骤见 [`docs/AI部署-Windows与Mac.md`](docs/AI部署-Windows与Mac.md)，也可把 [`docs/AI部署提示词.md`](docs/AI部署提示词.md) 整段复制给 AI 助手代劳。

---

## 八、免责声明与致谢

- 本项目为逆向工程/研究用途，与 Sony 官方无关；固件及相关商标版权归 Sony 所有。
- 修改相机运行内存存在风险（偶发崩溃/重启等），使用后果自负；请先备份相机设置与存储卡。
- 仅适用于 ILCE-7RM4 固件 1.20，其他固件/机型地址不同，切勿直接套用。

致谢：
- [Kailujiang/A7R4-Addon](https://github.com/Kailujiang/A7R4-Addon) — 项目原始仓库与前期工作
- [ma1co/Sony-PMCA-RE](https://github.com/ma1co/Sony-PMCA-RE) — USB Service Mode 协议（MIT）
- PCIEARIA/A6400-Extra-Menu、gitchw/A7R4A-Extra-Menu — 参考
