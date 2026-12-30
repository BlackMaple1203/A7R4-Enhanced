#!/usr/bin/env python3
"""preload_mgr.py — Ultra-safe Step 0/1/2 manager for A7R4 /etc/ld.so.preload auto-boot.

Subcommands:
  build-probe   Step 0/1: Cross-compile & strictly validate a7r4_preload_probe.so
  build-all     Step 2: Cross-compile & validate a7r4_sd_loader.so + a7r4_preload.so
  dry-run       Step 0: Pure-RAM test of probe in /tmp_bt (ZERO writes to Flash!)
  preflight     Read-only check of /proc/mounts, /etc, /tmp, and startBTCore.sh
  install-probe Step 1: Install log-only probe to /tmp/a7r4_preload.so + /etc/ld.so.preload
  test-inj      Pure-RAM test: upload toolkit/build/a7r4_inj + a7r4_sd_loader.so to /tmp_bt and run
  install       Step 2: Install bsa_server-triggered SD auto-boot with auto-rollback
  status        Read-only check of Flash files, /tmp_bt, bsa_server, preload/sd_loader/addon logs
  uninstall     Immediately remove all /etc/ld.so.preload & /tmp/a7r4_* files (factory clean)
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent.parent
PROBE_SRC = REPO / "addon" / "src" / "entries" / "a7r4_preload_probe.c"
PROBE_OUT = REPO / "toolkit" / "build" / "a7r4_preload_probe.so"
PRELOAD_SRC = REPO / "addon" / "src" / "entries" / "a7r4_preload.c"
PRELOAD_OUT = REPO / "toolkit" / "build" / "a7r4_preload.so"
SD_LOADER_SRC = REPO / "addon" / "src" / "entries" / "a7r4_sd_loader.c"
SD_LOADER_OUT = REPO / "toolkit" / "build" / "a7r4_sd_loader.so"
INJ_OUT = REPO / "toolkit" / "build" / "a7r4_inj"
FW_STUBS = REPO / "addon" / "build" / "fw_stubs"

if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _find_zig_py() -> str:
    """Return a python executable that has ziglang installed."""
    import shutil
    cands = [sys.executable]
    for name in ("python3", "python"):
        w = shutil.which(name)
        if w:
            cands.append(w)
    cands.append("python3")
    seen = set()
    for cand in cands:
        if cand in seen:
            continue
        seen.add(cand)
        r = subprocess.run([cand, "-c", "import ziglang"], capture_output=True)
        if r.returncode == 0:
            return cand
    raise RuntimeError("Cannot find a Python interpreter with `ziglang` installed")


def _parse_elf32(path: Path) -> dict:
    raw = path.read_bytes()
    if raw[:4] != b"\x7fELF" or raw[4] != 1 or raw[5] != 1:
        raise RuntimeError("Not ELF32 little-endian")
    e_type, e_machine, _, _, _, e_shoff, _, _, _, _, e_shentsize, e_shnum, e_shstrndx = (
        struct.unpack_from("<HHIIIIIHHHHHH", raw, 16)
    )
    shstr_off = struct.unpack_from("<I", raw, e_shoff + e_shstrndx * e_shentsize + 16)[0]
    secs = {}
    for i in range(e_shnum):
        b = e_shoff + i * e_shentsize
        sh_name, sh_type, _, _, sh_off, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIIIIIIIII", raw, b)
        end = raw.index(b"\0", shstr_off + sh_name)
        secs[raw[shstr_off + sh_name:end].decode("ascii", "replace")] = (sh_type, sh_off, sh_size, sh_link, sh_entsize)

    def rstr(soff: int, idx: int) -> str:
        end = raw.index(b"\0", soff + idx)
        return raw[soff + idx:end].decode("utf-8", "replace")

    needed, dyn_tags = [], set()
    if ".dynamic" in secs and ".dynstr" in secs:
        _, doff, dsz, _, _ = secs[".dynamic"]
        _, dsoff, _, _, _ = secs[".dynstr"]
        for off in range(doff, doff + dsz, 8):
            tag, val = struct.unpack_from("<iI", raw, off)
            if tag == 0:
                break
            dyn_tags.add(tag)
            if tag == 1:
                needed.append(rstr(dsoff, val))

    und = []
    if ".dynsym" in secs and ".dynstr" in secs:
        _, soff, ssz, _, esz = secs[".dynsym"]
        _, dsoff, _, _, _ = secs[".dynstr"]
        for off in range(soff, soff + ssz, esz or 16):
            st_name, _, _, st_info, _, st_shndx = struct.unpack_from("<IIIBBH", raw, off)
            if st_name == 0:
                continue
            if st_shndx == 0:
                und.append(rstr(dsoff, st_name))
    return {"e_type": e_type, "e_machine": e_machine, "needed": needed, "dyn_tags": dyn_tags, "und": und, "secs": secs}


def strip_relcount(path: Path) -> bool:
    info = _parse_elf32(path)
    if ".dynamic" not in info["secs"]:
        return False
    raw = path.read_bytes()
    _, off, size, _, _ = info["secs"][".dynamic"]
    n = size // 8
    entries = [raw[off + 8 * i: off + 8 * i + 8] for i in range(n)]
    tags = [struct.unpack("<i", e[:4])[0] for e in entries]
    if 0x6FFFFFFA not in tags and 0x6FFFFFF9 not in tags:
        return False
    kept = [e for t, e in zip(tags, entries) if t not in (0x6FFFFFFA, 0x6FFFFFF9)]
    while len(kept) < n:
        kept.append(b"\x00" * 8)
    path.write_bytes(raw[:off] + b"".join(kept) + raw[off + 8 * n:])
    return True


def strict_validate_zero_dep(path: Path) -> None:
    sz = path.stat().st_size
    if sz == 0 or sz > 32768:
        raise RuntimeError(f"Unexpected preload library size: {sz}")
    info = _parse_elf32(path)
    if info["e_machine"] != 40:
        raise RuntimeError(f"Not ARM32: e_machine={info['e_machine']}")
    if info["e_type"] != 3:
        raise RuntimeError(f"Not ET_DYN: e_type={info['e_type']}")
    if 0x6FFFFFFA in info["dyn_tags"] or 0x6FFFFFF9 in info["dyn_tags"]:
        raise RuntimeError("Forbidden DT_RELCOUNT / DT_RELACOUNT still present!")
    if info["needed"]:
        raise RuntimeError(f"Preload .so must have ZERO DT_NEEDED, got: {info['needed']}")
    if info["und"]:
        raise RuntimeError(f"Preload .so must have ZERO undefined symbols, got: {info['und']}")
    print(f"[+] STRICT ELF VALIDATION PASSED: {path.name} ({sz} bytes, 0 DT_NEEDED, 0 UND, no DT_RELCOUNT)")


def strict_validate_sd_loader(path: Path) -> None:
    sz = path.stat().st_size
    if sz == 0 or sz > 131072:
        raise RuntimeError(f"Unexpected sd_loader size: {sz}")
    info = _parse_elf32(path)
    if info["e_machine"] != 40 or info["e_type"] != 3:
        raise RuntimeError(f"Not ARM32 ET_DYN: type={info['e_type']} machine={info['e_machine']}")
    if 0x6FFFFFFA in info["dyn_tags"] or 0x6FFFFFF9 in info["dyn_tags"]:
        raise RuntimeError("Forbidden DT_RELCOUNT / DT_RELACOUNT still present in sd_loader!")
    if info["needed"] != ["libpthread.so.0"]:
        raise RuntimeError(f"Unexpected DT_NEEDED in sd_loader: {info['needed']}")
    if info["und"] != ["pthread_create"]:
        raise RuntimeError(f"Unexpected UND symbols in sd_loader: {info['und']}")
    print(f"[+] SD LOADER ELF VALIDATION PASSED: {path.name} ({sz} bytes, DT_NEEDED=libpthread.so.0, UND=pthread_create, no DT_RELCOUNT)")


def strict_validate_helper_elf(path: Path) -> None:
    sz = path.stat().st_size
    if sz < 512 or sz > 262144:
        raise RuntimeError(f"Unexpected helper binary size: {sz}")
    info = _parse_elf32(path)
    if info["e_machine"] != 40 or info["e_type"] not in (2, 3):
        raise RuntimeError(f"Helper is not ARM32 ELF executable: type={info['e_type']} machine={info['e_machine']}")
    if 0x6FFFFFFA in info["dyn_tags"] or 0x6FFFFFF9 in info["dyn_tags"]:
        raise RuntimeError("Forbidden DT_RELCOUNT / DT_RELACOUNT present in helper binary!")
    kind = "static" if not info["needed"] else f"dynamic({info['needed']})"
    print(f"[+] HELPER ELF VALIDATION PASSED: {path.name} ({sz} bytes, ARM32 {kind})")


def _compile_shared(src: Path, out: Path, extra_link: list[str]) -> int:
    zig_py = _find_zig_py()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        zig_py, "-m", "ziglang", "cc",
        "--target=arm-linux-gnueabi",
        "-shared", "-fPIC", "-O2", "-g0",
        "-nostdlib", "-ffreestanding", "-fno-builtin",
        "-fno-exceptions", "-fno-unwind-tables", "-fno-asynchronous-unwind-tables",
        "-fvisibility=hidden",
        "-Wall", "-Wextra", "-Werror",
        "-Wl,-z,now", "-Wl,-Bsymbolic", "-Wl,--strip-debug",
        *extra_link,
        "-o", str(out), str(src),
    ]
    print("[*] " + " ".join(cmd))
    r = subprocess.run(cmd, text=True)
    if r.returncode != 0:
        return r.returncode
    if strip_relcount(out):
        print(f"[*] Stripped DT_RELCOUNT/DT_RELACOUNT from {out.name}")
    return 0


def cmd_build_probe() -> int:
    rc = _compile_shared(PROBE_SRC, PROBE_OUT, [])
    if rc != 0:
        return rc
    strict_validate_zero_dep(PROBE_OUT)
    return 0


def cmd_build_all() -> int:
    rc = _compile_shared(
        SD_LOADER_SRC,
        SD_LOADER_OUT,
        [f"-L{FW_STUBS}", "-Wl,--no-as-needed", "-l:libpthread-2.11.2.so"],
    )
    if rc != 0:
        return rc
    strict_validate_sd_loader(SD_LOADER_OUT)

    rc = _compile_shared(PRELOAD_SRC, PRELOAD_OUT, [])
    if rc != 0:
        return rc
    strict_validate_zero_dep(PRELOAD_OUT)
    return 0


def cmd_dry_run() -> int:
    import camera_link as cl
    so_bytes = PROBE_OUT.read_bytes()
    strict_validate_zero_dep(PROBE_OUT)
    ctx, dev, backend, sh, model = cl.open_service_session(force=True)
    try:
        cl.check_tmpbt_space(sh, len(so_bytes) + 65536)
        sh("rm -f /tmp_bt/preload_probe.log /tmp_bt/preload_test_target /tmp_bt/a7r4_preload_probe.so")
        cl.upload_tmpbt(backend, sh, "/tmp_bt/a7r4_preload_probe.so", so_bytes, executable=True)
        print("[*] Uploaded /tmp_bt/a7r4_preload_probe.so (pure RAM only)")

        out1 = sh("LD_PRELOAD=/tmp_bt/a7r4_preload_probe.so /bin/busybox echo NON_TARGET_OK 2>&1; echo RC=$?")
        print("[1] Non-target busybox:", repr(out1.strip()))
        if "NON_TARGET_OK" not in out1 or "RC=0" not in out1 or "ERROR" in out1.upper() or "cannot" in out1.lower():
            raise RuntimeError(f"Step-0 test 1 failed: {out1!r}")

        out2 = sh("LD_PRELOAD=/tmp_bt/a7r4_preload_probe.so /bin/sh -c 'echo SH_OK' 2>&1; echo RC=$?")
        print("[2] Non-target /bin/sh:", repr(out2.strip()))
        if "SH_OK" not in out2 or "RC=0" not in out2 or "ERROR" in out2.upper():
            raise RuntimeError(f"Step-0 test 2 failed: {out2!r}")

        log_mid = sh("cat /tmp_bt/preload_probe.log 2>/dev/null || echo EMPTY").strip()
        print("[3] Log after non-targets (must be EMPTY):", repr(log_mid))
        if log_mid != "EMPTY":
            raise RuntimeError(f"Probe unexpectedly triggered on non-target: {log_mid!r}")

        out3 = sh(
            "LD_PRELOAD=/tmp_bt/a7r4_preload_probe.so /bin/busybox echo preload_test_target TARGET_OK 2>&1; "
            "echo RC=$?"
        )
        print("[4] Target dummy binary:", repr(out3.strip()))
        if "TARGET_OK" not in out3 or "RC=0" not in out3:
            raise RuntimeError(f"Step-0 test 4 failed: {out3!r}")

        log_hit = sh("cat /tmp_bt/preload_probe.log 2>/dev/null || echo EMPTY").strip()
        print("[5] Log after target hit:", repr(log_hit))
        if "PRELOAD_PROBE_HIT tag=ram_test" not in log_hit:
            raise RuntimeError(f"Probe did not log hit: {log_hit!r}")

        sh("rm -f /tmp_bt/preload_probe.log /tmp_bt/a7r4_preload_probe.so")
        print("[+] STEP 0 PURE-RAM DRY RUN 100% PASSED (zero Flash writes!)")
        return 0
    finally:
        ctx.__exit__(None, None, None)


def cmd_preflight() -> int:
    """Read-only inspection of /etc, /tmp, /dev/nflasha10, and Bluetooth boot script."""
    import camera_link as cl
    if PRELOAD_OUT.is_file():
        strict_validate_zero_dep(PRELOAD_OUT)
    if SD_LOADER_OUT.is_file():
        strict_validate_sd_loader(SD_LOADER_OUT)
    ctx, dev, backend, sh, model = cl.open_service_session(force=True)
    try:
        print("=== /proc/mounts (root / usr / etc / tmp / tmp_bt / nflasha10) ===")
        print(sh("/bin/busybox grep -E ' (/|/usr|/etc|/tmp|/tmp_bt) |nflasha10' /proc/mounts || cat /proc/mounts").strip())
        print("=== ls -la /etc ===")
        print(sh("ls -la /etc 2>&1 || true").strip())
        print("=== existing /etc/ld.so.preload ===")
        print(sh("if [ -e /etc/ld.so.preload ]; then ls -la /etc/ld.so.preload && cat /etc/ld.so.preload; else echo '(does not exist)'; fi").strip())
        print("=== /usr/bin/startBTCore.sh ===")
        print(sh("cat /usr/bin/startBTCore.sh 2>/dev/null || echo '(not readable)'").strip())
        print("=== bsa_s_pid & running bsa process ===")
        print(sh("cat /tmp_bt/bsa_s_pid 2>/dev/null || echo '(no bsa_s_pid)'; ps | /bin/busybox grep '[b]sa_server' || echo '(not running)'").strip())
        return 0
    finally:
        ctx.__exit__(None, None, None)


def cmd_install_probe(force: bool = False) -> int:
    import camera_link as cl
    so_bytes = PROBE_OUT.read_bytes()
    strict_validate_zero_dep(PROBE_OUT)
    want_md5 = hashlib.md5(so_bytes).hexdigest()
    ctx, dev, backend, sh, model = cl.open_service_session(force=True)
    try:
        cl.check_tmpbt_space(sh, len(so_bytes) + 65536)
        existing = sh("if [ -f /etc/ld.so.preload ]; then cat /etc/ld.so.preload; fi").strip()
        if existing and existing != "/tmp/a7r4_preload.so" and not force:
            raise RuntimeError(
                f"Existing /etc/ld.so.preload contains unexpected content: {existing!r} (refusing to overwrite without --force)"
            )

        cl.upload_tmpbt(backend, sh, "/tmp_bt/a7r4_preload_probe.so", so_bytes, executable=True)
        sh("cp /tmp_bt/a7r4_preload_probe.so /tmp/a7r4_preload.so && (chmod 755 /tmp/a7r4_preload.so 2>/dev/null || true) && sync")
        ls_out = sh("ls -la /tmp/a7r4_preload.so")
        print("[1] Staged on nflasha10:", ls_out.strip())

        md5_out = sh("/bin/busybox md5sum /tmp/a7r4_preload.so").strip()
        print("[2] nflasha10 MD5:", md5_out)
        if not md5_out.startswith(want_md5 + " ") or f" {len(so_bytes)} " not in ls_out:
            sh("rm -f /tmp/a7r4_preload.so && sync")
            raise RuntimeError(
                f"Integrity mismatch on /tmp/a7r4_preload.so: md5={md5_out!r} want={want_md5}, ls={ls_out!r}"
            )

        out_tmp = sh("LD_PRELOAD=/tmp/a7r4_preload.so /bin/busybox echo TMP_VFAT_EXEC_OK 2>&1; echo RC=$?")
        print("[3] Direct LD_PRELOAD from /tmp (vfat):", repr(out_tmp.strip()))
        if "TMP_VFAT_EXEC_OK" not in out_tmp or "RC=0" not in out_tmp or "ERROR" in out_tmp.upper() or "cannot" in out_tmp.lower():
            sh("rm -f /tmp/a7r4_preload.so && sync")
            raise RuntimeError(f"Cannot load .so from /tmp vfat! Auto-cleaned. Output: {out_tmp!r}")

        sh("rm -f /tmp_bt/preload_probe.log /tmp_bt/a7r4_preload_probe.so")
        sh("echo '/tmp/a7r4_preload.so' > /etc/ld.so.preload && sync")
        out_live = sh("/bin/busybox echo GLOBAL_PRELOAD_OK 2>&1; echo RC=$?")
        out_sh = sh("/bin/sh -c 'echo SH_GLOBAL_OK' 2>&1; echo RC=$?")
        print("[4] Live global /etc/ld.so.preload check:", repr(out_live.strip()), "| /bin/sh:", repr(out_sh.strip()))
        if (
            "GLOBAL_PRELOAD_OK" not in out_live or "RC=0" not in out_live
            or "ERROR" in out_live.upper() or "cannot" in out_live.lower()
            or "SH_GLOBAL_OK" not in out_sh or "RC=0" not in out_sh
            or "ERROR" in out_sh.upper() or "cannot" in out_sh.lower()
        ):
            sh("rm -f /etc/ld.so.preload /tmp/a7r4_preload.so && sync && sync")
            raise RuntimeError(f"Global preload check failed — AUTO-REVERTED cleanly! Output: {out_live!r} / {out_sh!r}")

        out_hit = sh("/bin/busybox echo preload_test_target AUTO_HIT_OK 2>&1; echo RC=$?")
        log_hit = sh("cat /tmp_bt/preload_probe.log 2>/dev/null || echo EMPTY").strip()
        print("[5] Global auto-hit test:", repr(out_hit.strip()), "log:", repr(log_hit))
        if "PRELOAD_PROBE_HIT tag=ram_test" not in log_hit:
            sh("rm -f /etc/ld.so.preload /tmp/a7r4_preload.so && sync && sync")
            raise RuntimeError("Global /etc/ld.so.preload did not trigger — AUTO-REVERTED!")

        sh("rm -f /tmp_bt/preload_probe.log && sync && sync")
        print("[+] STEP 1 DUMMY PROBE INSTALLED & LIVE-VERIFIED!")
        return 0
    finally:
        ctx.__exit__(None, None, None)


def cmd_test_inj() -> int:
    """Pure-RAM test for user-built toolkit/build/a7r4_inj + a7r4_sd_loader.so (ZERO Flash writes)."""
    import camera_link as cl
    if not INJ_OUT.is_file():
        raise RuntimeError(f"找不到 {INJ_OUT}，请先自行编译静态 ARM32 ELF 到该路径")
    if not SD_LOADER_OUT.is_file():
        raise RuntimeError(f"找不到 {SD_LOADER_OUT}，请先运行 build-all")
    strict_validate_helper_elf(INJ_OUT)
    strict_validate_sd_loader(SD_LOADER_OUT)
    ctx, dev, backend, sh, model = cl.open_service_session(force=True)
    try:
        cl.check_tmpbt_space(sh, 1024 * 1024)
        sh("rm -f /tmp_bt/a7r4_inj /tmp_bt/a7r4_sd_loader.so /tmp_bt/a7r4_inj.log /tmp_bt/sd_loader.log")
        cl.upload_tmpbt(backend, sh, "/tmp_bt/a7r4_inj", INJ_OUT.read_bytes(), executable=True)
        cl.upload_tmpbt(backend, sh, "/tmp_bt/a7r4_sd_loader.so", SD_LOADER_OUT.read_bytes(), executable=True)
        out = sh("/tmp_bt/a7r4_inj /tmp_bt/a7r4_sd_loader.so 2>&1; echo INJ_RC=$?", timeout=30)
        print("[*] /tmp_bt/a7r4_inj output:", repr(out.strip()))
        print("=== /tmp_bt/a7r4_inj.log ===")
        print(sh("cat /tmp_bt/a7r4_inj.log 2>/dev/null || echo '(no log)'").strip())
        print("=== /tmp_bt/sd_loader.log ===")
        print(sh("cat /tmp_bt/sd_loader.log 2>/dev/null || echo '(no log)'").strip())
        print("=== /tmp_bt/a7r4_addon.log (summary) ===")
        print(sh("/bin/busybox grep -E 'A7R4_ADDON_ALIVE|A7R4_SELFTEST|A7R4_TAB7|A7R4_LOOP_ENTER' /tmp_bt/a7r4_addon.log 2>/dev/null || echo '(no addon log)'").strip())
        sh("rm -f /tmp_bt/a7r4_inj /tmp_bt/a7r4_sd_loader.so")
        return 0 if "INJ_RC=0" in out else 1
    finally:
        ctx.__exit__(None, None, None)


def cmd_install_prod(force: bool = False) -> int:
    """Step 2: Install bsa_server-triggered SD auto-boot onto /dev/nflasha10."""
    import camera_link as cl
    if not PRELOAD_OUT.is_file() or not SD_LOADER_OUT.is_file():
        raise RuntimeError("Missing build artifacts — run `preload_mgr.py build-all` first!")
    if not INJ_OUT.is_file():
        raise RuntimeError(
            f"Missing on-camera bridge binary: {INJ_OUT}\n"
            "请先把自行编译好的静态 ARM32 ELF 放到 toolkit/build/a7r4_inj 后再执行安装。"
        )

    strict_validate_zero_dep(PRELOAD_OUT)
    strict_validate_sd_loader(SD_LOADER_OUT)
    strict_validate_helper_elf(INJ_OUT)
    pl_bytes = PRELOAD_OUT.read_bytes()
    sd_bytes = SD_LOADER_OUT.read_bytes()
    inj_bytes = INJ_OUT.read_bytes()
    pl_md5 = hashlib.md5(pl_bytes).hexdigest()
    sd_md5 = hashlib.md5(sd_bytes).hexdigest()
    inj_md5 = hashlib.md5(inj_bytes).hexdigest()

    ctx, dev, backend, sh, model = cl.open_service_session(force=True)
    try:
        cl.check_tmpbt_space(sh, len(pl_bytes) + len(sd_bytes) + len(inj_bytes) + 65536)

        existing = sh("if [ -f /etc/ld.so.preload ]; then cat /etc/ld.so.preload; fi").strip()
        if existing and existing != "/tmp/a7r4_preload.so" and not force:
            raise RuntimeError(
                f"Existing /etc/ld.so.preload has unexpected content: {existing!r} (use --force to override)"
            )

        # 1. Stage via /tmp_bt, copy all 3 binaries to /tmp (nflasha10 vfat), verify exact MD5
        cl.upload_tmpbt(backend, sh, "/tmp_bt/stage_sd_loader.so", sd_bytes, executable=True)
        cl.upload_tmpbt(backend, sh, "/tmp_bt/stage_preload.so", pl_bytes, executable=True)
        cl.upload_tmpbt(backend, sh, "/tmp_bt/stage_inj", inj_bytes, executable=True)
        sh(
            "cp /tmp_bt/stage_sd_loader.so /tmp/a7r4_sd_loader.so && "
            "cp /tmp_bt/stage_preload.so /tmp/a7r4_preload.so && "
            "cp /tmp_bt/stage_inj /tmp/a7r4_inj && "
            "(chmod 755 /tmp/a7r4_sd_loader.so /tmp/a7r4_preload.so /tmp/a7r4_inj 2>/dev/null || true) && sync"
        )
        sh("rm -f /tmp_bt/stage_sd_loader.so /tmp_bt/stage_preload.so /tmp_bt/stage_inj")

        sd_chk = sh("/bin/busybox md5sum /tmp/a7r4_sd_loader.so").strip()
        pl_chk = sh("/bin/busybox md5sum /tmp/a7r4_preload.so").strip()
        inj_chk = sh("/bin/busybox md5sum /tmp/a7r4_inj").strip()
        print(f"[1] /tmp/a7r4_sd_loader.so: {sd_chk}")
        print(f"[2] /tmp/a7r4_preload.so  : {pl_chk}")
        print(f"[3] /tmp/a7r4_inj         : {inj_chk}")
        if (
            not sd_chk.startswith(sd_md5 + " ")
            or not pl_chk.startswith(pl_md5 + " ")
            or not inj_chk.startswith(inj_md5 + " ")
        ):
            sh("rm -f /tmp/a7r4_sd_loader.so /tmp/a7r4_preload.so /tmp/a7r4_inj && sync")
            raise RuntimeError("MD5 verification failed on /dev/nflasha10! Auto-cleaned.")

        # 2. Test LD_PRELOAD directly from /tmp (vfat) BEFORE writing /etc/ld.so.preload
        t1 = sh("LD_PRELOAD=/tmp/a7r4_preload.so /bin/busybox echo VFAT_BB_OK 2>&1; echo RC=$?")
        t2 = sh("LD_PRELOAD=/tmp/a7r4_preload.so /bin/sh -c 'echo VFAT_SH_OK' 2>&1; echo RC=$?")
        print("[4] Direct vfat LD_PRELOAD check:", repr(t1.strip()), "|", repr(t2.strip()))
        if (
            "VFAT_BB_OK" not in t1 or "RC=0" not in t1 or "ERROR" in t1.upper() or "cannot" in t1.lower()
            or "VFAT_SH_OK" not in t2 or "RC=0" not in t2 or "ERROR" in t2.upper() or "cannot" in t2.lower()
        ):
            sh("rm -f /tmp/a7r4_sd_loader.so /tmp/a7r4_preload.so /tmp/a7r4_inj && sync")
            raise RuntimeError(f"Direct vfat LD_PRELOAD failed! Auto-cleaned: {t1!r} / {t2!r}")

        # 3. Enable /etc/ld.so.preload and IMMEDIATELY verify global dynamic linking
        sh("rm -f /tmp_bt/a7r4_preload.log /tmp_bt/preload_done /tmp_bt/a7r4_bt_ready /tmp_bt/preload_probe.log")
        sh("echo '/tmp/a7r4_preload.so' > /etc/ld.so.preload && sync")

        g1 = sh("/bin/busybox echo GLOBAL_BB_OK 2>&1; echo RC=$?")
        g2 = sh("/bin/sh -c 'echo GLOBAL_SH_OK' 2>&1; echo RC=$?")
        print("[5] Live global /etc/ld.so.preload check:", repr(g1.strip()), "|", repr(g2.strip()))
        if (
            "GLOBAL_BB_OK" not in g1 or "RC=0" not in g1 or "ERROR" in g1.upper() or "cannot" in g1.lower()
            or "GLOBAL_SH_OK" not in g2 or "RC=0" not in g2 or "ERROR" in g2.upper() or "cannot" in g2.lower()
        ):
            sh("rm -f /etc/ld.so.preload /tmp/a7r4_preload.so /tmp/a7r4_sd_loader.so /tmp/a7r4_inj && sync && sync")
            raise RuntimeError(f"Global preload check failed — AUTO-REVERTED cleanly! {g1!r} / {g2!r}")

        sh("sync && sync")
        print("[+] STEP 2 AUTO-BOOT INSTALLED & LIVE-VERIFIED!")
        print("    /etc/ld.so.preload     -> /tmp/a7r4_preload.so")
        print(f"    /tmp/a7r4_preload.so   -> {len(pl_bytes)} B (md5={pl_md5})")
        print(f"    /tmp/a7r4_inj          -> {len(inj_bytes)} B (md5={inj_md5})")
        print(f"    /tmp/a7r4_sd_loader.so -> {len(sd_bytes)} B (md5={sd_md5})")
        return 0
    finally:
        ctx.__exit__(None, None, None)


def cmd_status() -> int:
    import camera_link as cl
    ctx, dev, backend, sh, model = cl.open_service_session(force=True)
    try:
        print("=== /etc/ld.so.preload ===")
        print(sh("cat /etc/ld.so.preload 2>/dev/null || echo '(not installed)'").strip())
        print("=== /tmp/a7r4_* on nflasha10 ===")
        print(sh("ls -la /tmp/a7r4_* 2>/dev/null && /bin/busybox md5sum /tmp/a7r4_* 2>/dev/null || echo '(none)'").strip())
        print("=== /tmp_bt mount & files ===")
        print(sh("/bin/busybox grep ' /tmp_bt ' /proc/mounts 2>/dev/null || echo '(tmp_bt not mounted)'").strip())
        print(sh("ls -la /tmp_bt/preload_done /tmp_bt/a7r4_addon_sd.so 2>/dev/null || echo '(preload_done / addon_sd not present)'").strip())
        print("=== bsa_server status ===")
        print(sh("cat /tmp_bt/bsa_s_pid 2>/dev/null || echo '(no /tmp_bt/bsa_s_pid - Bluetooth off?)'").strip())
        print(sh("ps | /bin/busybox grep '[b]sa_server' || echo '(bsa_server process not running)'").strip())
        print("=== /tmp_bt/a7r4_preload.log ===")
        print(sh("cat /tmp_bt/a7r4_preload.log 2>/dev/null || echo '(no log)'").strip())
        print("=== /tmp_bt/a7r4_inj.log ===")
        print(sh("cat /tmp_bt/a7r4_inj.log 2>/dev/null || echo '(no log)'").strip())
        print("=== /tmp_bt/sd_loader.log ===")
        print(sh("cat /tmp_bt/sd_loader.log 2>/dev/null || echo '(no log)'").strip())
        print("=== /tmp_bt/a7r4_addon.log (summary) ===")
        print(sh("/bin/busybox grep -E 'A7R4_ADDON_ALIVE|A7R4_SELFTEST|A7R4_CHK_BAD|A7R4_TAB7|A7R4_AI_RC|A7R4_SFX_INSTALL|A7R4_LOOP_ENTER' /tmp_bt/a7r4_addon.log 2>/dev/null || echo '(no addon log)'").strip())
        return 0
    finally:
        ctx.__exit__(None, None, None)


def cmd_uninstall() -> int:
    import camera_link as cl
    ctx, dev, backend, sh, model = cl.open_service_session(force=True)
    try:
        sh(
            "rm -f /etc/ld.so.preload /tmp/a7r4_preload.so /tmp/a7r4_sd_loader.so /tmp/a7r4_inj "
            "/tmp_bt/preload_probe.log /tmp_bt/preload_done /tmp_bt/a7r4_preload_probe.so "
            "/tmp_bt/a7r4_bt_ready /tmp_bt/a7r4_preload.log /tmp_bt/a7r4_inj.log /tmp_bt/sd_loader.log "
            "&& sync && sync"
        )
        remain = sh(
            "if [ -e /etc/ld.so.preload ] || [ -e /tmp/a7r4_preload.so ] || "
            "[ -e /tmp/a7r4_sd_loader.so ] || [ -e /tmp/a7r4_inj ]; "
            "then echo STILL_EXISTS; else echo FACTORY_CLEAN; fi"
        ).strip()
        exec_chk = sh("/bin/busybox echo UNINSTALL_EXEC_OK 2>&1; echo RC=$?").strip()
        print("[*] Remaining check:", remain)
        print("[*] Dynamic exec check:", repr(exec_chk))
        if "FACTORY_CLEAN" not in remain:
            raise RuntimeError(f"Uninstall incomplete! Remaining files detected: {remain!r}")
        if "UNINSTALL_EXEC_OK" not in exec_chk or "RC=0" not in exec_chk:
            raise RuntimeError(f"Post-uninstall exec check unexpected: {exec_chk!r}")
        print("[+] Uninstalled cleanly — all /etc/ld.so.preload and /tmp/a7r4_* files removed (factory state restored).")
        return 0
    finally:
        ctx.__exit__(None, None, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action",
        choices=["build-probe", "build-all", "dry-run", "preflight", "install-probe", "test-inj", "install", "status", "uninstall"],
    )
    ap.add_argument("--force", action="store_true", help="Allow overwriting existing /etc/ld.so.preload")
    args = ap.parse_args()
    if args.action == "build-probe":
        return cmd_build_probe()
    if args.action == "build-all":
        return cmd_build_all()
    if args.action == "dry-run":
        return cmd_dry_run()
    if args.action == "preflight":
        return cmd_preflight()
    if args.action == "install-probe":
        return cmd_install_probe(force=args.force)
    if args.action == "test-inj":
        return cmd_test_inj()
    if args.action == "install":
        return cmd_install_prod(force=args.force)
    if args.action == "status":
        return cmd_status()
    return cmd_uninstall()


if __name__ == "__main__":
    raise SystemExit(main())
