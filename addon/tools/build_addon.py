#!/usr/bin/env python3
"""Build A7R4 (ILCE-7RM4 FW1.20) addon with ziglang cc; post-fix .dynamic."""
from __future__ import annotations
import argparse, os, shutil, struct, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
BUILD = ROOT / "build"
DEFAULT_FW_CANDIDATES = (
    ROOT.parent / "toolkit" / "firmware" / "a7r4" / "lib",
)
REQUIRED_FW_LIBS = ("libc-2.11.2.so", "libdl-2.11.2.so", "libpthread-2.11.2.so")
COMMON_SRCS = [
    SRC / "core" / "a7r4_sys.c",
    SRC / "core" / "a7r4_input.c",
    SRC / "modules" / "a7r4_shutter_sfx.c",
]
SRCS_BY_STAGE = {
    1: COMMON_SRCS + [SRC / "entries" / "a7r4_stage1.c"],
    2: COMMON_SRCS + [SRC / "modules" / "a7r4_native_tab7.c",
                      SRC / "modules" / "a7r4_frame_mask.c",
                      SRC / "modules" / "a7r4_gesture.c",
                      SRC / "modules" / "a7r4_menu_touch.c",
                      SRC / "modules" / "a7r4_dual_hud.c",
                      SRC / "modules" / "a7r4_pbctx.c",
                      SRC / "modules" / "a7r4_fb.c",
                      SRC / "modules" / "a7r4_pb_focus.c",
                      SRC / "modules" / "a7r4_lut.c",
                      SRC / "modules" / "a7r4_focus_bracket.c",
                      SRC / "modules" / "a7r4_af_timer.c",
                      SRC / "modules" / "a7r4_hdr_bracket.c",
                      SRC / "modules" / "a7r4_tiny_ai.c",
                      SRC / "modules" / "a7r4_newmenu.c",
                      SRC / "modules" / "a7r4_kmod.c",
                      SRC / "entries" / "a7r4_stage2.c"],
}


def find_zig_cc() -> list[str]:
    if shutil.which("zig"):
        return ["zig", "cc"]
    return [sys.executable, "-m", "ziglang", "cc"]


def resolve_fw_dir(cc: list[str]) -> tuple[Path, bool]:
    """Return (fw_lib_dir, is_real_fw). Falls back to minimal ABI stubs when firmware libs are absent."""
    env_fw = os.environ.get("A7R4_FW_LIB")
    if env_fw:
        p = Path(env_fw).expanduser()
        if all((p / lib).is_file() for lib in REQUIRED_FW_LIBS):
            return p, True
    for cand in DEFAULT_FW_CANDIDATES:
        if all((cand / lib).is_file() for lib in REQUIRED_FW_LIBS):
            return cand, True

    stub_dir = BUILD / "fw_stubs"
    stub_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("libc-2.11.2.so", "libc.so.6", "void _a7r4_libc_stub(void) {}\n", None),
        ("libdl-2.11.2.so", "libdl.so.2", "void _a7r4_libdl_stub(void) {}\n", None),
        ("libpthread-2.11.2.so", "libpthread.so.0",
         "int pthread_create(void *t, const void *a, void *(*f)(void *), void *g) { (void)t;(void)a;(void)f;(void)g; return 0; }\n",
         "GLIBC_2.4 { global: pthread_create; local: *; };\n"),
    ]
    for fname, soname, c_src, ver_script in specs:
        out_so = stub_dir / fname
        if out_so.is_file():
            continue
        c_file = stub_dir / f"{fname}.c"
        c_file.write_text(c_src, encoding="utf-8")
        cmd = [*cc, "--target=arm-linux-gnueabi", "-shared", "-fPIC", "-nostdlib",
               f"-Wl,-soname,{soname}", "-o", str(out_so), str(c_file)]
        if ver_script:
            v_file = stub_dir / f"{fname}.map"
            v_file.write_text(ver_script, encoding="utf-8")
            cmd.append(f"-Wl,--version-script={v_file}")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise RuntimeError(f"failed to build ABI stub {fname}")
    print(f"[*] using generated glibc-2.11 ABI stubs in {stub_dir}")
    return stub_dir, False


def _parse_elf32(path: Path) -> dict:
    raw = path.read_bytes()
    if raw[:4] != b"\x7fELF" or raw[4] != 1 or raw[5] != 1:
        raise ValueError("not ELF32 LE")
    e_type, e_machine, _, _, _, e_shoff, e_flags, _, _, _, e_shentsize, e_shnum, e_shstrndx = (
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

    und, defs = [], set()
    if ".dynsym" in secs and ".dynstr" in secs:
        _, soff, ssz, _, esz = secs[".dynsym"]
        _, dsoff, _, _, _ = secs[".dynstr"]
        for off in range(soff, soff + ssz, esz or 16):
            st_name, _, _, st_info, _, st_shndx = struct.unpack_from("<IIIBBH", raw, off)
            if st_name == 0:
                continue
            nm = rstr(dsoff, st_name)
            bind = {0: "LOCAL", 1: "GLOBAL", 2: "WEAK"}.get(st_info >> 4, str(st_info >> 4))
            if st_shndx == 0:
                und.append((bind, nm))
            else:
                defs.add(nm)
    return {
        "e_type": e_type, "e_machine": e_machine, "e_flags": e_flags,
        "needed": needed, "dyn_tags": dyn_tags, "und": und, "defs": defs,
    }


def strip_relcount(path: Path) -> bool:
    raw = path.read_bytes()
    e_shoff = struct.unpack_from("<I", raw, 32)[0]
    e_shentsize = struct.unpack_from("<H", raw, 46)[0]
    e_shnum = struct.unpack_from("<H", raw, 48)[0]
    e_shstrndx = struct.unpack_from("<H", raw, 50)[0]
    stro = struct.unpack_from("<I", raw, e_shoff + e_shstrndx * e_shentsize + 16)[0]
    off = size = None
    for i in range(e_shnum):
        b = e_shoff + i * e_shentsize
        nm = struct.unpack_from("<I", raw, b)[0]
        end = raw.index(b"\0", stro + nm)
        if raw[stro + nm:end] == b".dynamic":
            off, size = struct.unpack_from("<II", raw, b + 16)
            break
    if off is None:
        return False
    n = size // 8
    ent = [raw[off + 8 * i: off + 8 * i + 8] for i in range(n)]
    tags = [struct.unpack_from("<i", e, 0)[0] for e in ent]
    rel = (0x6ffffffa, 0x6ffffff9)
    if not any(t in rel for t in tags):
        return False
    kept = [e for t, e in zip(tags, ent) if t not in rel]
    kept += [b"\0" * 8] * (n - len(kept))
    path.write_bytes(raw[:off] + b"".join(kept) + raw[off + 8 * n:])
    return True


def validate(path: Path, fw_dir: Path, stage: int) -> int:
    info = _parse_elf32(path)
    errs = []
    if info["e_machine"] != 40:
        errs.append(f"not ARM (e_machine={info['e_machine']})")
    if info["e_type"] != 3:
        errs.append(f"not ET_DYN (e_type={info['e_type']})")
    print("[*] DT_NEEDED:")
    for n in info["needed"]:
        print("   ", n)
    if "libc.so.6" not in info["needed"] or "libpthread.so.0" not in info["needed"]:
        errs.append("missing libc.so.6 / libpthread.so.0 in DT_NEEDED")
    if 0x6ffffffa in info["dyn_tags"] or 0x6ffffff9 in info["dyn_tags"]:
        errs.append("DT_RELCOUNT/DT_RELACOUNT still present")
    allowed = {"pthread_create"}
    for lib in REQUIRED_FW_LIBS:
        p = fw_dir / lib
        if p.is_file():
            allowed |= _parse_elf32(p)["defs"]
    print(f"[*] undefined symbols ({len(info['und'])}):")
    for bind, name in info["und"]:
        opt_weak = (stage == 1 and bind == "WEAK" and name.startswith("a7r4_"))
        ok = (name in allowed) or opt_weak
        tag = "WEAK-OPT" if opt_weak else ("OK" if ok else "MISSING")
        print(f"    {bind:<6} {name:<28} [{tag}]")
        if not ok:
            errs.append(f"unresolved symbol {name}")
    if errs:
        for e in errs:
            print("[!]", e, file=sys.stderr)
        return 3
    print("[+] ELF validation passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=(1, 2))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = BUILD / f"addon_a7r4_stage{a.stage}.so"
    SRCS = SRCS_BY_STAGE[a.stage]
    BUILD.mkdir(parents=True, exist_ok=True)
    cc = find_zig_cc()
    fw_dir, _ = resolve_fw_dir(cc)
    cmd = [*cc, "--target=arm-linux-gnueabi", "-shared", "-fPIC", "-O2", "-g0", "-nostdlib", "-ffreestanding",
           "-fno-builtin", "-fno-exceptions", "-fno-unwind-tables", "-fno-asynchronous-unwind-tables",
           "-fvisibility=hidden", f"-I{SRC/'core'}", f"-I{SRC/'modules'}",
           "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
           "-Wl,-z,now", "-Wl,-Bsymbolic", "-Wl,--strip-debug",
           f"-L{fw_dir}", "-Wl,--no-as-needed", "-l:libc-2.11.2.so", "-l:libdl-2.11.2.so", "-l:libpthread-2.11.2.so",
           "-o", str(a.out), *[str(s) for s in SRCS]]
    extra = os.environ.get("A7R4_EXTRA_CFLAGS", "").split()
    if extra:
        cmd = cmd[:len(cc) + 1] + extra + cmd[len(cc) + 1:]
    print("[*] " + " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        return r.returncode
    print(f"[+] Built {a.out} ({a.out.stat().st_size} bytes)")
    if strip_relcount(a.out):
        print("[*] stripped DT_RELCOUNT/DT_RELACOUNT from .dynamic")
    return validate(a.out, fw_dir, a.stage)

if __name__ == "__main__":
    raise SystemExit(main())
