#!/bin/bash
# A7R4 Step 2 一键安装免电脑开机自启方案（bsa_server 蓝牙触发 + SD 卡 FNV-1a-32 校验）
# 仅写入 /dev/nflasha10 的 4 个文件：
#   /etc/ld.so.preload
#   /tmp/a7r4_preload.so      (~4 KB，零依赖 bsa_server 专用触发库)
#   /tmp/a7r4_inj             (用户自行编译的静态 ARM32 桥接程序，放在 toolkit/build/a7r4_inj)
#   /tmp/a7r4_sd_loader.so    (~19 KB，SD 卡 FAT32/exFAT 读取与校验加载器)
# 不修改 /、/usr、/system、/setting 或 NVRAM；任意自检失败自动回滚。
# 卸载请运行：sudo ./uninstall_preload.sh
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

if [ "$(id -u)" -ne 0 ] && [ -z "${A7R4_ELEV:-}" ]; then
  export A7R4_ELEV=1
  if [ -t 0 ]; then
    exec sudo -E /bin/bash "$0" "$@"
  else
    exec osascript \
      -e 'with timeout of 300 seconds' \
      -e "do shell script \"/bin/bash '$DIR/install_preload.sh'\" with administrator privileges" \
      -e 'end timeout'
  fi
fi

# 优先使用仓库内便携 Python（可选），否则使用系统 python3
if [ -x "$DIR/python/bin/python3" ]; then
  PY="$DIR/python/bin/python3"
else
  PY="$(command -v python3 || true)"
fi

if [ -z "$PY" ]; then
  echo "[!] 找不到可用的 python3" >&2
  exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
exec "$PY" "$DIR/toolkit/tools/preload_mgr.py" install "$@"
