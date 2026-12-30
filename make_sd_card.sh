#!/bin/bash
# A7R4 一键制作自启 SD 卡目录脚本（生成 <SD根目录>/A7R4_SD/addon.so + manifest.txt，
# 并把扩展 AI 模型复制到 <SD根目录>/AI_MODELS/，最后做 FNV 校验）
# 用法：
#   ./make_sd_card.sh <SD卡挂载路径>
#   ./make_sd_card.sh "<SD卡挂载路径>" <addon.so路径>
#   ./make_sd_card.sh --verify <SD卡挂载路径>
#   ./make_sd_card.sh --off <SD卡挂载路径>     # 写入 A7R4_SD/OFF 软急停开关
#   ./make_sd_card.sh --on  <SD卡挂载路径>     # 移除 A7R4_SD/OFF 恢复启用
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$(command -v python3 || true)"
if [ -z "$PY" ]; then
  echo "[!] 找不到 python3" >&2
  exit 1
fi

DEFAULT_PAYLOAD="$DIR/toolkit/build/addon_a7r4_stage2.so"
SCRIPT="$DIR/toolkit/tools/make_sd_card.py"

if [ $# -lt 1 ]; then
  echo "用法:"
  echo "  $0 <SD卡挂载路径> [addon.so路径，默认 toolkit/build/addon_a7r4_stage2.so]"
  echo "  $0 --verify <SD卡挂载路径>"
  echo "  $0 --off <SD卡挂载路径>   (写入 A7R4_SD/OFF 软急停)"
  echo "  $0 --on  <SD卡挂载路径>   (删除 A7R4_SD/OFF 恢复自启)"
  exit 1
fi

case "$1" in
  --verify)
    [ $# -ge 2 ] || { echo "[!] 缺少 SD 卡挂载路径" >&2; exit 1; }
    exec "$PY" "$SCRIPT" --out "$2" --verify
    ;;
  --off)
    [ $# -ge 2 ] || { echo "[!] 缺少 SD 卡挂载路径" >&2; exit 1; }
    mkdir -p "$2/A7R4_SD"
    : > "$2/A7R4_SD/OFF"
    sync
    echo "[+] 已写入软急停开关: $2/A7R4_SD/OFF（下次开机将保持 100% 原厂）"
    exit 0
    ;;
  --on)
    [ $# -ge 2 ] || { echo "[!] 缺少 SD 卡挂载路径" >&2; exit 1; }
    rm -f "$2/A7R4_SD/OFF"
    sync
    echo "[+] 已移除软急停开关: $2/A7R4_SD/OFF"
    exit 0
    ;;
esac

SD_ROOT="$1"
PAYLOAD="${2:-$DEFAULT_PAYLOAD}"

if [ ! -d "$SD_ROOT" ]; then
  echo "[!] SD 卡目录不存在: $SD_ROOT" >&2
  exit 1
fi
if [ ! -f "$PAYLOAD" ]; then
  echo "[!] 找不到载荷文件: $PAYLOAD" >&2
  exit 1
fi

# 制卡前复检载荷不包含会触发 glibc 2.11.2 ld.so 崩溃的 DT_RELCOUNT / DT_RELACOUNT
"$PY" - "$PAYLOAD" "$DIR/toolkit/tools" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import preload_mgr
p = Path(sys.argv[1])
info = preload_mgr._parse_elf32(p)
if 0x6FFFFFFA in info["dyn_tags"] or 0x6FFFFFF9 in info["dyn_tags"]:
    print(f"[!] 拒绝制卡: {p} 仍含 DT_RELCOUNT/DT_RELACOUNT，会导致相机 ld.so 崩溃！", file=sys.stderr)
    sys.exit(2)
print(f"[+] ELF pre-check OK: {p.name} ({p.stat().st_size} bytes, no DT_RELCOUNT)")
PY

"$PY" "$SCRIPT" --out "$SD_ROOT" --payload "$PAYLOAD" --max-payload 2097152
"$PY" "$SCRIPT" --out "$SD_ROOT" --verify
rm -f "$SD_ROOT/A7R4_SD/OFF"

# 把扩展 AI 识别模型复制到 SD 卡根目录 /AI_MODELS/（相机菜单里可选；内置默认模型已编译进 addon）
AI_SRC="$DIR/toolkit/build/sd_ai_models"
if [ -d "$AI_SRC" ]; then
  mkdir -p "$SD_ROOT/AI_MODELS"
  cp -f "$AI_SRC"/*.a7ai "$SD_ROOT/AI_MODELS/"
  if [ -f "$AI_SRC/README_v3.txt" ]; then
    cp -f "$AI_SRC/README_v3.txt" "$SD_ROOT/AI_MODELS/"
  fi
  AI_CNT="$(ls "$AI_SRC"/*.a7ai | wc -l | tr -d ' ')"
  echo "[+] 已复制 ${AI_CNT} 个 AI 模型到 $SD_ROOT/AI_MODELS/"
fi
sync
echo "[+] 制卡与校验全部完成！"
