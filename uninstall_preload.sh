#!/bin/bash
# A7R4 /etc/ld.so.preload 一键彻底卸载还原脚本（出厂状态）
# 删除 /etc/ld.so.preload 与 /tmp/a7r4_preload.so（以及 /tmp_bt 临时探针日志）并 sync。
# 用法：sudo ./uninstall_preload.sh   （直接运行也会自动申请管理员权限）
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

if [ "$(id -u)" -ne 0 ] && [ -z "${A7R4_ELEV:-}" ]; then
  export A7R4_ELEV=1
  if [ -t 0 ]; then
    exec sudo -E /bin/bash "$0" "$@"
  else
    exec osascript \
      -e 'with timeout of 300 seconds' \
      -e "do shell script \"/bin/bash '$DIR/uninstall_preload.sh'\" with administrator privileges" \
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
exec "$PY" "$DIR/toolkit/tools/preload_mgr.py" uninstall
