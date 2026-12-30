#!/bin/bash
# A7R4 一键部署脚本：
#   1) 把开机自启触发安装进相机（/tmp/a7r4_* + /etc/ld.so.preload）
#   2) 在指定 SD 卡根目录生成 A7R4_SD/{addon.so, manifest.txt}
# 用法：./setup.sh "<SD卡挂载路径>"
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
SD_ROOT="${1:-}"

if [ -z "$SD_ROOT" ]; then
  echo "用法: $0 <SD卡挂载路径>" >&2
  echo "例如: $0 \"<SD卡挂载路径>\"" >&2
  exit 1
fi

# ① 安装相机侧触发（相机需已开机并连 USB，处于大容量存储模式）
"$DIR/install_preload.sh"

# ② 制作 SD 卡自启目录
"$DIR/make_sd_card.sh" "$SD_ROOT"

echo
echo "[+] 全部完成！接下来："
echo "    1. 拔掉 USB，把 SD 卡插回相机"
echo "    2. 确认蓝牙已开 / 飞行模式关"
echo "    3. 拔电池 3 秒后装回冷开机，约 25 秒后按 MENU 查看 Tab 7「拓展菜单」"
