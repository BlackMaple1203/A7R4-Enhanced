#!/usr/bin/env python3
"""Download & prepare FGVC-Aircraft (10,000 real boxed aircraft photos, copyright bar stripped,
resized to max 640px) + optional VOC aeroplane -> a7r4_ai_train/data/extra_aircraft.json."""
from __future__ import annotations

import json
import os
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

DATA_DIR = Path(os.environ.get("A7R4_AI_DATA", "a7r4_ai_train/data"))
OUT_IMG_DIR = DATA_DIR / "fgvc_aircraft_640"
OUT_JSON = DATA_DIR / "extra_aircraft.json"
ARCHIVE = DATA_DIR / "fgvc-aircraft-2013b.tar.gz"
URLS = [
    "https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz",
    "https://hf-mirror.com/datasets/Multimodal-Fatima/FGVC_Aircraft_train/resolve/main/fgvc-aircraft-2013b.tar.gz",
]


def download_fgvc() -> Path | None:
    if ARCHIVE.is_file() and ARCHIVE.stat().st_size > 2_000_000_000:
        print(f"[*] Using cached {ARCHIVE} ({ARCHIVE.stat().st_size / 1e9:.2f} GB)", flush=True)
        return ARCHIVE
    for url in URLS:
        print(f"[*] Downloading {url} ...", flush=True)
        rc = os.system(f"curl -fL --connect-timeout 15 --max-time 600 -o '{ARCHIVE}.part' '{url}'")
        if rc == 0 and Path(f"{ARCHIVE}.part").stat().st_size > 2_000_000_000:
            Path(f"{ARCHIVE}.part").rename(ARCHIVE)
            return ARCHIVE
        Path(f"{ARCHIVE}.part").unlink(missing_ok=True)
    return None


def main() -> int:
    if OUT_JSON.is_file() and OUT_IMG_DIR.is_dir():
        recs = json.loads(OUT_JSON.read_text())
        if len(recs) >= 8000:
            print(f"[+] Already prepared {len(recs)} extra aircraft images in {OUT_JSON}", flush=True)
            return 0

    extract_root = DATA_DIR / "fgvc-aircraft-2013b"
    if not (extract_root / "data" / "images_box.txt").is_file():
        arc = download_fgvc()
        if not arc:
            print("[!] Could not download FGVC-Aircraft; writing empty extra_aircraft.json", flush=True)
            OUT_JSON.write_text("[]")
            return 0
        print(f"[*] Extracting {arc} ...", flush=True)
        with tarfile.open(arc, "r:gz") as tf:
            tf.extractall(DATA_DIR)

    box_file = extract_root / "data" / "images_box.txt"
    img_root = extract_root / "data" / "images"
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    for line in box_file.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        img_id, x1, y1, x2, y2 = parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        src = img_root / f"{img_id}.jpg"
        if src.is_file():
            tasks.append((img_id, src, x1, y1, x2, y2))

    print(f"[*] Converting {len(tasks)} FGVC-Aircraft images (strip 20px copyright bar, resize <=640px)...", flush=True)

    def proc_one(item):
        img_id, src, x1, y1, x2, y2 = item
        dst = OUT_IMG_DIR / f"{img_id}.jpg"
        try:
            with Image.open(src) as im:
                im = im.convert("RGB")
                W, H = im.size
                # FGVC-Aircraft puts a 20px copyright banner at the bottom
                H_clean = max(64, H - 20)
                im = im.crop((0, 0, W, H_clean))
                nx1 = max(0.0, min(1.0, x1 / float(W)))
                ny1 = max(0.0, min(1.0, y1 / float(H_clean)))
                nx2 = max(0.0, min(1.0, x2 / float(W)))
                ny2 = max(0.0, min(1.0, min(y2, H_clean) / float(H_clean)))
                if (nx2 - nx1) < 0.05 or (ny2 - ny1) < 0.05:
                    return None
                if max(W, H_clean) > 640:
                    scale = 640.0 / max(W, H_clean)
                    im = im.resize((int(round(W * scale)), int(round(H_clean * scale))), Image.BILINEAR)
                if not dst.is_file():
                    im.save(dst, "JPEG", quality=90)
            return {"img": str(dst), "boxes": [[round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4), 1]]}
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        res = [r for r in ex.map(proc_one, tasks) if r is not None]

    OUT_JSON.write_text(json.dumps(res))
    # Clean raw multi-GB archive/unpacked dir once compact 640px JPEGs are verified
    if len(res) >= 9000:
        os.system(f"rm -rf '{extract_root}' '{ARCHIVE}'")
    print(f"[+] Prepared {len(res)} clean FGVC-Aircraft images -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
