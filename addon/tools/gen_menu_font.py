#!/usr/bin/env python3
"""gen_menu_font.py — Generate dual-size crisp 2-bit anti-aliased Chinese + ASCII
glyph atlases (22px Semibold primary + 18px Medium secondary/hint) for A7R4's
640x480 RGBA4444 A7R5-style menu UI.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_H = ROOT / "src" / "modules" / "a7r4_menu_font.h"
SCAN_FILES = [
    ROOT / "src" / "modules" / "a7r4_newmenu_data.h",
    ROOT / "src" / "modules" / "a7r4_newmenu.c",
    ROOT / "src" / "modules" / "a7r4_lut.c",
    ROOT / "src" / "modules" / "a7r4_tiny_ai.c",
    ROOT / "src" / "modules" / "a7r4_focus_bracket.c",
    ROOT / "src" / "modules" / "a7r4_af_timer.c",
    ROOT / "src" / "modules" / "a7r4_hdr_bracket.c",
    ROOT / "src" / "modules" / "a7r4_shutter_sfx.c",
]

# Full GB2312 Level-1 (3,755 most common Simplified Chinese chars) so virtually
# any Chinese LUT / pack / file name on SD card renders crisply with zero '?'.
def gb2312_level1_chars() -> str:
    out = []
    for b1 in range(0xB0, 0xD8):
        b2_end = 0xFA if b1 == 0xD7 else 0xFF
        for b2 in range(0xA1, b2_end):
            try:
                out.append(bytes([b1, b2]).decode("gb2312"))
            except UnicodeDecodeError:
                pass
    return "".join(out)

EXTRA_CHARS = (
    "".join(chr(c) for c in range(0x20, 0x7F))
    + "★☆✓✕▶◀▲▼●○•·→←↑↓±×÷…—–“”‘’（）：；，。？！、｜「」【】℃％＋－"
    + gb2312_level1_chars()
    + "膠經復電鮮質藍風綠紅黑黃白暖冷調色鏡影光暗濃淡純雅柔銳細膩溫厚簡夢櫻森海城夜街紀實徠哈蘇柯達"
    + "主菜单拍摄曝光色彩对焦回放网络机身设置拓展功能我的收藏状态总览原厂返回退出确定取消关闭打开"
)


def _font_candidates(names: tuple[str, ...]):
    """Portable font discovery: A7R4_FONT_FILES env (os.pathsep separated) or ./fonts/."""
    env = os.environ.get("A7R4_FONT_FILES", "")
    for item in env.split(os.pathsep):
        p = Path(item).expanduser()
        if item and p.is_file():
            yield p
    for name in names:
        for base in (Path("fonts"), Path("assets/fonts")):
            p = base / name
            if p.is_file():
                yield p


def find_pingfang(weight: str) -> tuple[str, int]:
    try:
        import CoreText  # type: ignore
        fd = CoreText.CTFontDescriptorCreateWithNameAndSize(f"PingFangSC-{weight}", 22.0)
        url = CoreText.CTFontDescriptorCopyAttribute(fd, CoreText.kCTFontURLAttribute)
        if url:
            p = Path(url.path())
            if p.is_file():
                for idx in range(24):
                    try:
                        f = ImageFont.truetype(str(p), 22, index=idx)
                        nm = " ".join(f.getname())
                        if "PingFang SC" in nm and weight in nm:
                            return str(p), idx
                    except Exception:
                        break
                for idx in range(24):
                    try:
                        f = ImageFont.truetype(str(p), 22, index=idx)
                        nm = " ".join(f.getname())
                        if "PingFang SC" in nm:
                            return str(p), idx
                    except Exception:
                        break
    except Exception:
        pass
    for cand in _font_candidates((
        "STHeiti Medium.ttc",
        "Hiragino Sans GB.ttc",
        "Arial Unicode.ttf",
    )):
        return str(cand), 0
    raise RuntimeError(
        "No suitable Chinese TTF/TTC font found. Put fonts in ./fonts or set A7R4_FONT_FILES."
    )


def collect_codepoints() -> list[int]:
    cps = set(ord(ch) for ch in EXTRA_CHARS)
    str_re = re.compile(r'"((?:[^"\\]|\\.)*)"')
    for path in SCAN_FILES:
        if not path.is_file():
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for m in str_re.finditer(txt):
            for ch in m.group(1):
                oc = ord(ch)
                if 0x20 <= oc <= 0xFFFF:
                    cps.add(oc)
    return sorted(cps)


def render_vector_symbol(ch: str, cell_px: int) -> Image.Image | None:
    """Crisp 4x-supersampled geometric UI symbols."""
    s = cell_px * 4
    img = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(img)
    p = lambda f: int(round(f * s))
    lw = max(5, p(0.115))
    if ch == "✓":
        d.line([(p(0.18), p(0.54)), (p(0.41), p(0.76)), (p(0.83), p(0.24))], fill=255, width=lw, joint="curve")
        return img
    if ch == "✕":
        d.line([(p(0.22), p(0.22)), (p(0.78), p(0.78))], fill=255, width=lw)
        d.line([(p(0.78), p(0.22)), (p(0.22), p(0.78))], fill=255, width=lw)
        return img
    if ch == "▶":
        d.polygon([(p(0.28), p(0.20)), (p(0.76), p(0.50)), (p(0.28), p(0.80))], fill=255)
        return img
    if ch == "◀":
        d.polygon([(p(0.72), p(0.20)), (p(0.24), p(0.50)), (p(0.72), p(0.80))], fill=255)
        return img
    if ch == "▲":
        d.polygon([(p(0.50), p(0.24)), (p(0.80), p(0.74)), (p(0.20), p(0.74))], fill=255)
        return img
    if ch == "▼":
        d.polygon([(p(0.20), p(0.26)), (p(0.80), p(0.26)), (p(0.50), p(0.76))], fill=255)
        return img
    if ch == "●":
        d.ellipse([(p(0.26), p(0.26)), (p(0.74), p(0.74))], fill=255)
        return img
    if ch == "○":
        d.ellipse([(p(0.26), p(0.26)), (p(0.74), p(0.74))], outline=255, width=max(4, p(0.095)))
        return img
    if ch == "•":
        d.ellipse([(p(0.36), p(0.36)), (p(0.64), p(0.64))], fill=255)
        return img
    return None


def build_font_table(cps: list[int], h: int, weight: str) -> tuple[list[tuple[int, int, int, int]], bytearray]:
    font_path, font_idx = find_pingfang(weight)
    scale = 4
    pt = int(round(h * scale * 0.90))
    print(f"[*] Font {h}px ({weight}): {font_path} (index={font_idx}, ss={pt}px)")
    fonts = [ImageFont.truetype(font_path, pt, index=font_idx)]
    for fb_cand in _font_candidates((
        "Apple Symbols.ttf",
        "Arial Unicode.ttf",
        "STHeiti Medium.ttc",
    )):
        try:
            fonts.append(ImageFont.truetype(str(fb_cand), pt))
        except Exception:
            pass

    ascii_w = int(round(h * 0.58))
    entries = []
    blob = bytearray()
    empty = []

    for cp in cps:
        ch = chr(cp)
        is_ascii = 0x20 <= cp <= 0x7E
        if ch == " ":
            adv = max(5, h // 3)
            stride = (adv + 3) // 4
            entries.append((cp, adv, adv, len(blob)))
            blob.extend(b"\x00" * (h * stride))
            continue

        if is_ascii:
            f0 = fonts[0]
            bb0 = f0.getbbox(ch)
            gw0 = (bb0[2] - bb0[0]) if bb0 else int(ascii_w * scale)
            adv_raw = int(round(f0.getlength(ch) / scale))
            w = max(ascii_w, min(h, int((gw0 + scale - 1) // scale) + 2))
            adv = max(6, min(w, adv_raw + (1 if ch in "WMmw%@" else 0)))
        else:
            w = h
            adv = h

        cw, ch_h = w * scale, h * scale
        vec = render_vector_symbol(ch, h)
        if vec is not None:
            img = vec
            adv = int(round(h * 0.85)) if ch in "▶◀" else h
        else:
            img = Image.new("L", (cw, ch_h), 0)
            for f in fonts:
                cand = Image.new("L", (cw, ch_h), 0)
                draw = ImageDraw.Draw(cand)
                bbox = draw.textbbox((0, 0), ch, font=f)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                if is_ascii:
                    hb = draw.textbbox((0, 0), "H", font=f)
                    base_y = (ch_h - (hb[3] - hb[1])) // 2 - hb[1] + 2
                    ox = max(0, (cw - tw) // 2 - bbox[0])
                    draw.text((ox, base_y), ch, fill=255, font=f)
                    adv = max(6, min(w + 1, int(round(f.getlength(ch) / scale)) + (1 if ch in "WMmw%@" else 0)))
                else:
                    ox = (cw - tw) // 2 - bbox[0]
                    oy = (ch_h - th) // 2 - bbox[1]
                    draw.text((ox, oy), ch, fill=255, font=f)
                    adv = h
                if cand.getbbox() is not None:
                    img = cand
                    break

        small = img.resize((w, h), Image.Resampling.LANCZOS)
        px = small.load()
        stride = (w + 3) // 4
        out = bytearray(h * stride)
        for y in range(h):
            for x in range(w):
                v = px[x, y]
                if v >= 175:
                    q = 3
                elif v >= 98:
                    q = 2
                elif v >= 42:
                    q = 1
                else:
                    q = 0
                if q:
                    out[y * stride + (x >> 2)] |= q << ((x & 3) * 2)
        if not any(out):
            empty.append((cp, ch))
        off = len(blob)
        blob.extend(out)
        entries.append((cp, w, adv, off))

    if empty:
        print(f"[!] Warning ({h}px): {len(empty)} empty glyphs: " + ", ".join(f"U+{c:04X}" for c, _ in empty[:16]))
    return entries, blob


def emit_table(lines: list[str], tag: str, h: int, entries: list[tuple[int, int, int, int]], blob: bytearray) -> None:
    lines.append(f"#define NM_FONT{tag}_H     {h}u")
    lines.append(f"#define NM_FONT{tag}_COUNT {len(entries)}u")
    lines.append("")
    lines.append(f"static const struct nm_glyph g_nm_glyphs{tag}[{len(entries)}] = {{")
    for cp, w, adv, off in entries:
        lines.append(f"    {{ 0x{cp:04x}u, {w}u, {adv}u, {off}u }},")
    lines.append("};")
    lines.append("")
    lines.append(f"static const uint8_t g_nm_font{tag}_bits[{len(blob)}] = {{")
    for i in range(0, len(blob), 16):
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in blob[i:i + 16]) + ",")
    lines.append("};")
    lines.append("")


def main() -> int:
    cps = collect_codepoints()
    e22, b22 = build_font_table(cps, 22, "Semibold")
    e18, b18 = build_font_table(cps, 18, "Medium")

    lines = [
        "/* Auto-generated by addon/tools/gen_menu_font.py — DO NOT EDIT. */",
        "#ifndef A7R4_MENU_FONT_H",
        "#define A7R4_MENU_FONT_H",
        "#include <stdint.h>",
        "",
        "struct nm_glyph {",
        "    uint16_t cp;",
        "    uint8_t  w;",
        "    uint8_t  adv;",
        "    uint32_t off;",
        "};",
        "",
    ]
    emit_table(lines, "22", 22, e22, b22)
    emit_table(lines, "18", 18, e18, b18)
    lines.append("#endif /* A7R4_MENU_FONT_H */")
    OUT_H.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[+] Generated {OUT_H}: {len(cps)} glyphs x2 sizes, 22px={len(b22)}B + 18px={len(b18)}B = {len(b22)+len(b18)}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
