#!/usr/bin/env python3
"""
train_a7r4_ai.py — Train & export INT8 FOMO Tiny-CNN models (.a7ai) for Sony A7R4 pure-RAM AI AF.

Architecture:
  Input:  80 x 56 x 3 (BT.601 full-range YUV int8 = val - 128, zero color conversion on camera!)
  Output: 10 x 7 x num_classes spatial heatmap (class 0 = background, 1..C-1 = target classes)
  Size:   ~13 KB INT8 weights (~1.38 MMACs, ~15-30 FPS on A7R4 Cortex-A5 with ARMv7 SMLAD)

Modes:
  1. Pascal VOC 2007/2012 (default built-in Bird / Car / Airplane detector):
       python3 train_a7r4_ai.py --voc /path/to/VOCdevkit/VOC2007 \
           --out-a7ai bird_car_plane.a7ai \
           --out-header ../../addon/src/modules/a7r4_tiny_ai_builtin.h
  2. Custom folder training (train your own objects and drop .a7ai into SD:/AI_MODELS/):
       Folder layout A (classification crops auto-composited onto backgrounds):
         my_data/bg/*.jpg, my_data/my_obj1/*.jpg, my_data/my_obj2/*.jpg
       Folder layout B (YOLO format):
         my_data/classes.txt (1 class per line, excluding bg),
         my_data/images/*.jpg, my_data/labels/*.txt
       python3 train_a7r4_ai.py --folder /path/to/my_data --name "MyDetector" --out-a7ai my_model.a7ai
"""
from __future__ import annotations

import argparse
import math
import os
import random
import struct
import time
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

A7AI_MAGIC = 0x49413741  # "A7AI"
A7AI_VERSION = 1
A7AI_MAX_CLASSES = 8
OP_CONV3X3 = 1
OP_DW3X3 = 2
OP_PW1X1 = 3

IN_W, IN_H = 80, 56
GRID_W, GRID_H = IN_W // 8, IN_H // 8  # 10 x 7


def rgb_to_yuv_int8(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert HxWx3 uint8 RGB to HxWx3 int8 BT.601 full-range (val - 128), matching A7R4 UYVY."""
    r = rgb_u8[:, :, 0].astype(np.float32)
    g = rgb_u8[:, :, 1].astype(np.float32)
    b = rgb_u8[:, :, 2].astype(np.float32)
    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0.0, 255.0)
    u = np.clip(-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0, 0.0, 255.0)
    v = np.clip(0.5 * r - 0.418688 * g - 0.081312 * b + 128.0, 0.0, 255.0)
    yuv = np.stack([y, u, v], axis=2)
    q = np.clip(np.round(yuv) - 128.0, -128.0, 127.0).astype(np.int8)
    return q


def ste_relu6_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    y = F.relu6(x)
    if not qat:
        return y
    scale = 6.0 / 127.0
    yq = torch.round(y / scale).clamp(0.0, 127.0) * scale
    return y + (yq - y).detach()


def ste_linear_head_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    if not qat:
        return x
    scale = 1.0 / 16.0
    xq = torch.round(x / scale).clamp(-127.0, 127.0) * scale
    return x + (xq - x).detach()


def ste_weight_q(w: torch.Tensor, qat: bool) -> torch.Tensor:
    if not qat:
        return w
    # Per-output-channel symmetric INT8 fake quantization matching quantize_layer()
    dims = tuple(range(1, w.ndim))
    wmax = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-6)
    ws = wmax / 127.0
    wq = torch.round(w / ws).clamp(-127.0, 127.0) * ws
    return w + (wq - w).detach()


class ConvBNReLU6(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel: int, stride: int, groups: int = 1):
        super().__init__()
        pad = 1 if kernel == 3 else 0
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride=stride, padding=pad, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.stride = stride
        self.groups = groups
        self.kernel = kernel
        self.pad = pad

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        if not qat:
            return F.relu6(self.bn(self.conv(x)))
        # Folded Conv+BN fake weight quantization so QAT matches exported INT8 weights closely
        if self.training:
            y_pre = self.conv(x)
            _ = self.bn(y_pre)  # update running_mean / running_var
        inv_std = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        w_fold = self.conv.weight * inv_std.view(-1, 1, 1, 1)
        b_fold = self.bn.bias - self.bn.running_mean * inv_std
        w_q = ste_weight_q(w_fold, True)
        y = F.conv2d(x, w_q, b_fold, stride=self.stride, padding=self.pad, groups=self.groups)
        return ste_relu6_q(y, True)


class A7R4FomoNet(nn.Module):
    """Compact 10-op FOMO detector (~13 KB INT8 weights, 1.38 MMACs)."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.l0 = ConvBNReLU6(3, 16, kernel=3, stride=2, groups=1)
        self.l1_dw = ConvBNReLU6(16, 16, kernel=3, stride=2, groups=16)
        self.l1_pw = ConvBNReLU6(16, 32, kernel=1, stride=1, groups=1)
        self.l2_dw = ConvBNReLU6(32, 32, kernel=3, stride=2, groups=32)
        self.l2_pw = ConvBNReLU6(32, 48, kernel=1, stride=1, groups=1)
        self.l3_dw = ConvBNReLU6(48, 48, kernel=3, stride=1, groups=48)
        self.l3_pw = ConvBNReLU6(48, 64, kernel=1, stride=1, groups=1)
        self.l4_dw = ConvBNReLU6(64, 64, kernel=3, stride=1, groups=64)
        self.l4_pw = ConvBNReLU6(64, 64, kernel=1, stride=1, groups=1)
        self.head = nn.Conv2d(64, num_classes, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        x = self.l0(x, qat)
        x = self.l1_pw(self.l1_dw(x, qat), qat)
        x = self.l2_pw(self.l2_dw(x, qat), qat)
        x = self.l3_pw(self.l3_dw(x, qat), qat)
        x = self.l4_pw(self.l4_dw(x, qat), qat)
        if qat:
            wh_q = ste_weight_q(self.head.weight, True)
            x = F.conv2d(x, wh_q, self.head.bias, stride=1, padding=0)
        else:
            x = self.head(x)
        x = ste_linear_head_q(x, qat)
        return x


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    inv_std = gamma / np.sqrt(var + bn.eps)
    w_fold = w * inv_std.reshape((-1, 1, 1, 1))
    b_fold = beta - mean * inv_std
    return w_fold, b_fold


def quantize_layer(
    op: int,
    stride: int,
    relu: int,
    w_fold: np.ndarray,
    b_fold: np.ndarray,
    in_scale: float,
    out_scale: float,
) -> dict:
    """Per-output-channel symmetric INT8 quantization with >>24 fixed multiplier."""
    out_c = w_fold.shape[0]
    w_q = np.zeros_like(w_fold, dtype=np.int8)
    b_q = np.zeros(out_c, dtype=np.int32)
    m_q = np.zeros(out_c, dtype=np.int32)
    for oc in range(out_c):
        wmax = float(np.max(np.abs(w_fold[oc])))
        ws = max(wmax / 127.0, 1e-7)
        w_q[oc] = np.clip(np.round(w_fold[oc] / ws), -127, 127).astype(np.int8)
        eff = (in_scale * ws) / out_scale
        m_val = int(round(eff * (1 << 24)))
        if m_val > 0x7fffffff:
            m_val = 0x7fffffff
        m_q[oc] = m_val
        b_val = int(round(b_fold[oc] / (in_scale * ws)))
        b_q[oc] = int(np.clip(b_val, -0x7fffffff, 0x7fffffff))

    # Reorder weight layout for blazing-fast NHWC execution on ARM Cortex-A5:
    # - CONV3X3: [out_c, 3, 3, in_c]
    # - DW3X3:   [out_c, 9] (spatial 3x3 per channel)
    # - PW1X1:   [out_c, in_c]
    if op == OP_CONV3X3:
        in_c = w_q.shape[1]
        w_packed = np.ascontiguousarray(np.transpose(w_q, (0, 2, 3, 1)))
    elif op == OP_DW3X3:
        in_c = out_c
        w_packed = np.ascontiguousarray(w_q.reshape(out_c, 9))
    elif op == OP_PW1X1:
        in_c = w_q.shape[1]
        w_packed = np.ascontiguousarray(w_q.reshape(out_c, in_c))
    else:
        raise ValueError(f"unknown op {op}")

    return {
        "op": op,
        "stride": stride,
        "relu": relu,
        "in_c": in_c,
        "out_c": out_c,
        "w": w_packed,
        "b": b_q,
        "m": m_q,
    }


def export_model_layers(model: A7R4FomoNet) -> list[dict]:
    model.eval()
    s_in = 1.0 / 128.0
    s_act = 6.0 / 127.0
    s_head = 1.0 / 16.0

    spec = [
        (OP_CONV3X3, 2, 1, model.l0, s_in, s_act),
        (OP_DW3X3,   2, 1, model.l1_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, model.l1_pw, s_act, s_act),
        (OP_DW3X3,   2, 1, model.l2_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, model.l2_pw, s_act, s_act),
        (OP_DW3X3,   1, 1, model.l3_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, model.l3_pw, s_act, s_act),
        (OP_DW3X3,   1, 1, model.l4_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, model.l4_pw, s_act, s_act),
    ]
    layers = []
    for op, stride, relu, mod, sin, sout in spec:
        wf, bf = fold_conv_bn(mod.conv, mod.bn)
        layers.append(quantize_layer(op, stride, relu, wf, bf, sin, sout))

    wh = model.head.weight.detach().cpu().numpy().astype(np.float64)
    bh = model.head.bias.detach().cpu().numpy().astype(np.float64)
    layers.append(quantize_layer(OP_PW1X1, 1, 0, wh, bh, s_act, s_head))
    return layers


def pack_a7ai(layers: list[dict], model_name: str, class_names: list[str]) -> bytes:
    assert len(class_names) <= A7AI_MAX_CLASSES
    payload = bytearray()
    descs = []

    def align4():
        while len(payload) & 3:
            payload.append(0)

    for ly in layers:
        align4()
        w_off = len(payload)
        payload.extend(ly["w"].tobytes())
        align4()
        b_off = len(payload)
        payload.extend(ly["b"].astype("<i4").tobytes())
        align4()
        m_off = len(payload)
        payload.extend(ly["m"].astype("<i4").tobytes())
        descs.append(
            struct.pack(
                "<BBBBHHIII",
                ly["op"],
                ly["stride"],
                ly["relu"],
                0,
                ly["in_c"],
                ly["out_c"],
                w_off,
                b_off,
                m_off,
            )
        )

    body = b"".join(descs) + bytes(payload)
    crc = zlib.crc32(body) & 0xffffffff

    name_b = model_name.encode("utf-8")[:23].ljust(24, b"\0")
    cls_b = bytearray()
    for i in range(A7AI_MAX_CLASSES):
        s = class_names[i] if i < len(class_names) else ""
        cls_b.extend(s.encode("utf-8")[:15].ljust(16, b"\0"))

    hdr_sz = 176
    total_bytes = hdr_sz + len(body)
    hdr = struct.pack(
        "<IIIIHHBBBB24s128s",
        A7AI_MAGIC,
        A7AI_VERSION,
        total_bytes,
        crc,
        IN_W,
        IN_H,
        3,
        len(class_names),
        len(layers),
        1,  # flags: bit0 = YUV
        name_b,
        bytes(cls_b),
    )
    assert len(hdr) == hdr_sz
    return hdr + body


def run_int8_sim(layers: list[dict], x_nhwc_i8: np.ndarray) -> np.ndarray:
    """Bit-exact integer simulation matching C camera engine (returns HxWxC int8 logits)."""
    cur = x_nhwc_i8.astype(np.int32)
    for ly in layers:
        h, w, ic = cur.shape
        op, st, relu, oc = ly["op"], ly["stride"], ly["relu"], ly["out_c"]
        oh = (h + st - 1) // st
        ow = (w + st - 1) // st
        b = ly["b"].astype(np.int64)
        m = ly["m"].astype(np.int64)
        if op == OP_CONV3X3:
            padded = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="constant")
            wt = ly["w"].astype(np.int32)  # [oc, 3, 3, ic]
            out = np.zeros((oh, ow, oc), dtype=np.int64) + b
            for ky in range(3):
                for kx in range(3):
                    patch = padded[ky:ky + oh * st:st, kx:kx + ow * st:st, :]  # [oh, ow, ic]
                    out += np.tensordot(patch, wt[:, ky, kx, :], axes=([2], [1]))
        elif op == OP_DW3X3:
            padded = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="constant")
            wt = ly["w"].astype(np.int32).reshape(oc, 3, 3)
            out = np.zeros((oh, ow, oc), dtype=np.int64) + b
            for ky in range(3):
                for kx in range(3):
                    patch = padded[ky:ky + oh * st:st, kx:kx + ow * st:st, :]
                    out += patch * wt[:, ky, kx]
        elif op == OP_PW1X1:
            wt = ly["w"].astype(np.int32)  # [oc, ic]
            out = np.tensordot(cur, wt, axes=([2], [1])).astype(np.int64) + b
        else:
            raise ValueError(op)

        prod = out * m
        q = (prod + (1 << 23)) >> 24
        if relu:
            q = np.clip(q, 0, 127)
        else:
            q = np.clip(q, -127, 127)
        cur = q.astype(np.int32)
    return cur.astype(np.int8)


def write_c_header(a7ai_bytes: bytes, out_header: Path) -> None:
    lines = [
        "#ifndef A7R4_TINY_AI_BUILTIN_H",
        "#define A7R4_TINY_AI_BUILTIN_H",
        "#include <stdint.h>",
        f"#define A7R4_TINY_AI_BUILTIN_SIZE {len(a7ai_bytes)}u",
        "static const uint8_t g_a7r4_tiny_ai_builtin[A7R4_TINY_AI_BUILTIN_SIZE] __attribute__((aligned(4))) = {",
    ]
    for i in range(0, len(a7ai_bytes), 16):
        chunk = a7ai_bytes[i:i + 16]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    lines.append("#endif /* A7R4_TINY_AI_BUILTIN_H */")
    out_header.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =========================================================================
# Dataset: Pascal VOC (Bird / Car / Aeroplane) + Copy-Paste Augmentation
# =========================================================================

VOC_TARGET_MAP = {
    "bird": 1,
    "car": 2,
    "aeroplane": 3,
}


def load_voc_samples(voc_dir: Path, train_ratio: float = 0.85) -> tuple[list[dict], list[dict]]:
    ann_dir = voc_dir / "Annotations"
    img_dir = voc_dir / "JPEGImages"

    all_recs = []
    for xml_p in sorted(ann_dir.glob("*.xml")):
        stem = xml_p.stem
        img_p = img_dir / f"{stem}.jpg"
        if not img_p.is_file():
            continue
        root = ET.parse(xml_p).getroot()
        sz = root.find("size")
        w = int(sz.find("width").text)
        h = int(sz.find("height").text)
        boxes = []
        for obj in root.findall("object"):
            name = obj.find("name").text.strip().lower()
            diff = obj.find("difficult")
            if diff is not None and int(diff.text) == 1:
                continue
            if name not in VOC_TARGET_MAP:
                continue
            bb = obj.find("bndbox")
            x1 = max(0.0, float(bb.find("xmin").text)) / w
            y1 = max(0.0, float(bb.find("ymin").text)) / h
            x2 = min(float(w), float(bb.find("xmax").text)) / w
            y2 = min(float(h), float(bb.find("ymax").text)) / h
            if (x2 - x1) < 0.04 or (y2 - y1) < 0.04:
                continue
            boxes.append((x1, y1, x2, y2, VOC_TARGET_MAP[name]))
        all_recs.append({"img": img_p, "boxes": boxes})

    # Deterministic stratified split across {bg, bird, car, aeroplane}
    buckets: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
    for r in all_recs:
        if not r["boxes"]:
            buckets[0].append(r)
        else:
            # Assign to rarest target class present in image
            cs = [b[4] for b in r["boxes"]]
            key = 3 if 3 in cs else (1 if 1 in cs else 2)
            buckets[key].append(r)
    rng = random.Random(42)
    train_list, val_list = [], []
    for k in sorted(buckets):
        items = buckets[k]
        rng.shuffle(items)
        n_tr = int(len(items) * train_ratio)
        train_list.extend(items[:n_tr])
        val_list.extend(items[n_tr:])
    rng.shuffle(train_list)
    rng.shuffle(val_list)
    return train_list, val_list


def boxes_to_fomo_grid(boxes: list[tuple[float, float, float, float, int]]) -> np.ndarray:
    """Build GRID_H x GRID_W integer class map (0 = background, 1..C-1 = target).
    Smaller objects get priority over huge overlapping boxes so centroids stay sharp.
    """
    grid = np.zeros((GRID_H, GRID_W), dtype=np.int64)
    # Sort largest area first so smaller foreground targets overwrite cleanly
    sorted_b = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    for x1, y1, x2, y2, cls in sorted_b:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = x2 - x1
        bh = y2 - y1
        # Mark inner 65% of box (clamped to at least the center cell)
        ix1 = cx - 0.32 * bw
        ix2 = cx + 0.32 * bw
        iy1 = cy - 0.32 * bh
        iy2 = cy + 0.32 * bh
        marked = False
        for gy in range(GRID_H):
            gy_c = (gy + 0.5) / GRID_H
            if gy_c < iy1 or gy_c > iy2:
                continue
            for gx in range(GRID_W):
                gx_c = (gx + 0.5) / GRID_W
                if gx_c < ix1 or gx_c > ix2:
                    continue
                grid[gy, gx] = cls
                marked = True
        if not marked:
            gx = min(GRID_W - 1, max(0, int(cx * GRID_W)))
            gy = min(GRID_H - 1, max(0, int(cy * GRID_H)))
            grid[gy, gx] = cls
    return grid


class FastYuvFomoPool:
    """Pre-caches all samples in RAM as (3, 56, 80) int8 YUV tensors for 20x faster CPU training."""

    def __init__(
        self,
        samples: list[dict],
        is_train: bool,
        crop_bank: list[tuple[Image.Image, int]] | None = None,
    ):
        self.samples = samples
        self.is_train = is_train
        n = len(samples)
        # Pre-compute 80x56 int8 YUV tensors + base 10x7 grids once at startup (~13 KB/img -> ~55 MB total)
        imgs = np.empty((n, 3, IN_H, IN_W), dtype=np.int8)
        grids = np.empty((n, GRID_H, GRID_W), dtype=np.int64)
        for i, s in enumerate(samples):
            im = Image.open(s["img"]).convert("RGB").resize((IN_W, IN_H), Image.BILINEAR)
            yuv = rgb_to_yuv_int8(np.array(im, dtype=np.uint8))  # HxWx3
            imgs[i] = np.transpose(yuv, (2, 0, 1))
            grids[i] = boxes_to_fomo_grid(s["boxes"])
        self.imgs = torch.from_numpy(imgs)    # (N, 3, 56, 80) int8
        self.grids = torch.from_numpy(grids)  # (N, 7, 10) int64

        self.pos_idx = [i for i, s in enumerate(samples) if s["boxes"]]
        self.neg_idx = [i for i, s in enumerate(samples) if not s["boxes"]]
        self.cls_pos: dict[int, list[int]] = {}
        for i, s in enumerate(samples):
            for b in s["boxes"]:
                self.cls_pos.setdefault(b[4], []).append(i)
        self.cls_keys = sorted(self.cls_pos.keys())

        # Pre-convert crop bank into (3, ch, cw) int8 YUV tensors at varied camera scales
        self.cls_crops: dict[int, list[tuple[torch.Tensor, int]]] = {}
        for crop_im, cls in (crop_bank or []):
            cw_o, ch_o = crop_im.size
            ar = cw_o / max(1, ch_o)
            for scale_h in (0.28, 0.45):
                th = max(10, int(round(scale_h * IN_H)))
                tw = max(10, min(int(0.70 * IN_W), int(round(th * ar))))
                rsz = crop_im.resize((tw, th), Image.BILINEAR)
                yuv = rgb_to_yuv_int8(np.array(rsz, dtype=np.uint8))
                t = torch.from_numpy(np.transpose(yuv, (2, 0, 1)).copy())
                self.cls_crops.setdefault(cls, []).append((t, cls))
        self.crop_keys = sorted(self.cls_crops.keys())

    def __len__(self) -> int:
        return len(self.samples)

    def val_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.imgs.to(torch.float32) / 128.0, self.grids

    def sample_train_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idxs = []
        paste_flags = []
        for _ in range(batch_size):
            r = random.random()
            if r < 0.44 and self.cls_keys:
                ck = random.choice(self.cls_keys)
                idxs.append(random.choice(self.cls_pos[ck]))
                paste_flags.append(False)
            elif r < 0.86 and self.neg_idx:
                idxs.append(random.choice(self.neg_idx))
                paste_flags.append(False)
            else:
                idxs.append(random.choice(self.neg_idx if self.neg_idx else self.pos_idx))
                paste_flags.append(len(self.crop_keys) > 0)

        idx_t = torch.tensor(idxs, dtype=torch.long)
        x = self.imgs[idx_t].to(torch.float32) / 128.0  # (B, 3, H, W)
        y = self.grids[idx_t].clone()                   # (B, GH, GW)

        # Vectorized copy-paste on selected negative backgrounds
        for bi, do_p in enumerate(paste_flags):
            if not do_p:
                continue
            ck = random.choice(self.crop_keys)
            ct_i8, cls = random.choice(self.cls_crops[ck])
            ct = ct_i8.to(torch.float32) / 128.0
            if random.random() < 0.5:
                ct = torch.flip(ct, dims=[2])
            _, ch, cw = ct.shape
            py = random.randint(0, max(0, IN_H - ch))
            px = random.randint(0, max(0, IN_W - cw))
            # Soft 2-px border feather blend
            x[bi, :, py:py + ch, px:px + cw] = ct
            bx1, by1 = px / IN_W, py / IN_H
            bx2, by2 = (px + cw) / IN_W, (py + ch) / IN_H
            g = boxes_to_fomo_grid([(bx1, by1, bx2, by2, cls)])
            fg_m = torch.from_numpy(g > 0)
            y[bi][fg_m] = cls

        # Vectorized random horizontal flip (50% of batch)
        hflip = torch.rand(batch_size) < 0.5
        if hflip.any():
            x[hflip] = torch.flip(x[hflip], dims=[3])
            y[hflip] = torch.flip(y[hflip], dims=[2])

        # Vectorized random scale/shift zoom (up to 1.3x zoom, preserving grid alignment!)
        if random.random() < 0.75:
            sc = torch.empty(batch_size).uniform_(0.76, 1.0)
            tx = torch.empty(batch_size).uniform_(-1.0, 1.0) * (1.0 - sc)
            ty = torch.empty(batch_size).uniform_(-1.0, 1.0) * (1.0 - sc)
            theta = torch.zeros(batch_size, 2, 3, dtype=torch.float32)
            theta[:, 0, 0] = sc
            theta[:, 1, 1] = sc
            theta[:, 0, 2] = tx
            theta[:, 1, 2] = ty
            grid_x = F.affine_grid(theta, x.size(), align_corners=False)
            x = F.grid_sample(x, grid_x, mode="bilinear", padding_mode="border", align_corners=False)
            grid_y = F.affine_grid(theta, (batch_size, 1, GRID_H, GRID_W), align_corners=False)
            y = F.grid_sample(
                y.unsqueeze(1).to(torch.float32), grid_y,
                mode="nearest", padding_mode="zeros", align_corners=False
            ).squeeze(1).to(torch.int64)

        # Vectorized YUV camera photometric jitter (exposure, contrast, saturation, white balance)
        scale_y = torch.empty(batch_size, 1, 1).uniform_(0.72, 1.32)
        shift_y = torch.empty(batch_size, 1, 1).uniform_(-0.22, 0.22)
        scale_uv = torch.empty(batch_size, 2, 1, 1).uniform_(0.65, 1.35)
        shift_uv = torch.empty(batch_size, 2, 1, 1).uniform_(-0.07, 0.07)
        x[:, 0] = x[:, 0] * scale_y + shift_y
        x[:, 1:] = x[:, 1:] * scale_uv + shift_uv
        # Simulate sensor noise + INT8 input quantization
        x = x + torch.randn_like(x) * 0.015
        x = torch.clamp(torch.round(x * 128.0), -128.0, 127.0) / 128.0
        return x, y


def build_voc_crop_bank(samples: list[dict], max_per_cls: int = 350) -> list[tuple[Image.Image, int]]:
    counts = {1: 0, 2: 0, 3: 0}
    bank: list[tuple[Image.Image, int]] = []
    for s in samples:
        if not s["boxes"]:
            continue
        im = None
        for x1, y1, x2, y2, cls in s["boxes"]:
            if counts[cls] >= max_per_cls:
                continue
            if (x2 - x1) < 0.12 or (y2 - y1) < 0.12:
                continue
            if im is None:
                im = Image.open(s["img"]).convert("RGB")
            W, H = im.size
            crop = im.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))
            crop.thumbnail((128, 128), Image.BILINEAR)
            bank.append((crop, cls))
            counts[cls] += 1
    print(f"[*] VOC crop bank: {counts} (total {len(bank)})")
    return bank


def load_folder_dataset(folder: Path) -> tuple[list[dict], list[dict], list[str], list[tuple[Image.Image, int]]]:
    """Support user custom folders (bg/ + class1/ + class2/ ... OR YOLO images/+labels/+classes.txt)."""
    if (folder / "classes.txt").is_file() and (folder / "images").is_dir():
        cls_names = ["背景"] + [l.strip() for l in (folder / "classes.txt").read_text().splitlines() if l.strip()]
        samples = []
        for img_p in sorted((folder / "images").iterdir()):
            if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lbl_p = folder / "labels" / f"{img_p.stem}.txt"
            boxes = []
            if lbl_p.is_file():
                for line in lbl_p.read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 5:
                        c = int(parts[0]) + 1
                        cx, cy, bw, bh = map(float, parts[1:5])
                        boxes.append((max(0.0, cx - bw / 2), max(0.0, cy - bh / 2),
                                      min(1.0, cx + bw / 2), min(1.0, cy + bh / 2), c))
            samples.append({"img": img_p, "boxes": boxes})
        random.shuffle(samples)
        n_val = max(1, len(samples) // 5)
        return samples[n_val:], samples[:n_val], cls_names, []

    # Classification crop folder layout: bg/ + class dirs
    subdirs = [d for d in sorted(folder.iterdir()) if d.is_dir()]
    bg_dir = next((d for d in subdirs if d.name.lower() in ("bg", "background", "neg")), None)
    fg_dirs = [d for d in subdirs if d != bg_dir]
    if not fg_dirs:
        raise RuntimeError(f"No class subdirectories found in {folder}")
    cls_names = ["背景"] + [d.name for d in fg_dirs[:A7AI_MAX_CLASSES - 1]]
    bgs = []
    if bg_dir:
        for p in sorted(bg_dir.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                bgs.append({"img": p, "boxes": []})
    crop_bank = []
    for ci, d in enumerate(fg_dirs[:A7AI_MAX_CLASSES - 1], start=1):
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                im = Image.open(p).convert("RGB")
                im.thumbnail((128, 128), Image.BILINEAR)
                crop_bank.append((im, ci))
                if not bgs:
                    # Fallback if user didn't provide bg/: treat full frame as centered object
                    bgs.append({"img": p, "boxes": [(0.15, 0.15, 0.85, 0.85, ci)]})
    random.shuffle(bgs)
    n_val = max(1, len(bgs) // 5)
    return bgs[n_val:], bgs[:n_val], cls_names, crop_bank


def focal_ce_loss(logits: torch.Tensor, target: torch.Tensor, fg_weight: float = 2.0, gamma: float = 1.5) -> torch.Tensor:
    """Focal CE + OHEM top-4 hardest background cells per image to crush false positives."""
    num_c = logits.shape[1]
    w = torch.ones(num_c, device=logits.device)
    w[1:] = fg_weight
    ce_raw = F.cross_entropy(logits, target, reduction="none")  # B x H x W
    ce_w = F.cross_entropy(logits, target, weight=w, reduction="none")
    pt = torch.exp(-ce_raw)
    base_loss = (((1.0 - pt) ** gamma) * ce_w).mean()

    # Gentle OHEM: suppress only the top-2 hardest background spikes per image
    bg_mask = (target == 0).to(ce_raw.dtype)
    bg_loss = (ce_raw * bg_mask).view(logits.shape[0], -1)
    topk_bg, _ = torch.topk(bg_loss, k=2, dim=1)
    ohem_loss = topk_bg.mean()
    return base_loss + 0.08 * ohem_loss


@torch.no_grad()
def evaluate_fp32(model: A7R4FomoNet, vx: torch.Tensor, vy: torch.Tensor, device: torch.device, qat: bool = False) -> dict:
    model.eval()
    tp = np.zeros(model.num_classes, dtype=np.int64)
    fp = np.zeros(model.num_classes, dtype=np.int64)
    fn = np.zeros(model.num_classes, dtype=np.int64)
    img_tp, img_fp, img_fn = 0, 0, 0
    cls_hit = np.zeros(model.num_classes, dtype=np.int64)
    cls_tot = np.zeros(model.num_classes, dtype=np.int64)
    bs = 128
    for i0 in range(0, vx.shape[0], bs):
        x = vx[i0:i0 + bs].to(device)
        y = vy[i0:i0 + bs]
        logits = model(x, qat=qat).cpu()
        probs = F.softmax(logits, dim=1)  # B x C x H x W
        pred = probs.argmax(dim=1)
        for c in range(1, model.num_classes):
            p_c = (pred == c) & (probs[:, c] >= 0.55)
            t_c = (y == c)
            tp[c] += int((p_c & t_c).sum())
            fp[c] += int((p_c & ~t_c).sum())
            fn[c] += int((~p_c & t_c).sum())
        fg_probs = probs[:, 1:, :, :]
        max_fg = fg_probs.amax(dim=(1, 2, 3))
        max_cls = fg_probs.amax(dim=(2, 3)).argmax(dim=1) + 1
        for bi in range(x.shape[0]):
            gt_classes = set(int(v) for v in y[bi].unique() if int(v) > 0)
            det = float(max_fg[bi]) >= 0.58
            if gt_classes:
                for gc in gt_classes:
                    cls_tot[gc] += 1
                if det and int(max_cls[bi]) in gt_classes:
                    img_tp += 1
                    cls_hit[int(max_cls[bi])] += 1
                else:
                    img_fn += 1
            else:
                if det:
                    img_fp += 1
    cell_f1s = []
    cls_rec = []
    for c in range(1, model.num_classes):
        denom = 2 * tp[c] + fp[c] + fn[c]
        cell_f1s.append((2.0 * tp[c] / denom) if denom > 0 else 0.0)
        cls_rec.append(cls_hit[c] / max(1, cls_tot[c]))
    img_prec = img_tp / max(1, img_tp + img_fp)
    img_rec = img_tp / max(1, img_tp + img_fn)
    img_f1 = 2 * img_prec * img_rec / max(1e-6, img_prec + img_rec)
    return {
        "cell_f1": cell_f1s,
        "cls_rec": cls_rec,
        "img_prec": img_prec,
        "img_rec": img_rec,
        "img_f1": img_f1,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", type=Path, default=None, help="Path to VOCdevkit/VOC2007")
    ap.add_argument("--folder", type=Path, default=None, help="Path to custom folder dataset")
    ap.add_argument("--name", type=str, default="鸟/车/飞机检测", help="Model display name (<=23 UTF-8 bytes)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--steps-per-epoch", type=int, default=75)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--fg-weight", type=float, default=4.8)
    ap.add_argument("--test-lv", type=Path, default=None, help="Optional A7R4 320x213 UYVY frame .bin to check FP=0")
    ap.add_argument("--out-a7ai", type=Path, required=True)
    ap.add_argument("--out-header", type=Path, default=None)
    args = ap.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        torch.set_num_threads(2)
    else:
        device = torch.device("cpu")
        # Single-thread avoids OpenMP barrier thrashing on tiny 80x56 depthwise convs (5x faster on ARM64)
        torch.set_num_threads(1)
    print(f"[*] Training device: {device}", flush=True)

    if args.voc:
        class_names = ["背景", "鸟类", "汽车", "飞机"]
        tr_s, va_s = load_voc_samples(args.voc)
        print(f"[*] Loaded VOC: train={len(tr_s)} (pos={sum(bool(s['boxes']) for s in tr_s)}), "
              f"val={len(va_s)} (pos={sum(bool(s['boxes']) for s in va_s)})", flush=True)
        crop_bank = build_voc_crop_bank(tr_s)
    elif args.folder:
        tr_s, va_s, class_names, crop_bank = load_folder_dataset(args.folder)
        print(f"[*] Loaded folder: classes={class_names}, train={len(tr_s)}, val={len(va_s)}, crops={len(crop_bank)}", flush=True)
    else:
        raise SystemExit("Specify --voc or --folder")

    t_cache = time.time()
    tr_pool = FastYuvFomoPool(tr_s, is_train=True, crop_bank=crop_bank)
    va_pool = FastYuvFomoPool(va_s, is_train=False)
    vx, vy = va_pool.val_tensors()
    print(f"[*] Pre-cached {len(tr_pool)} train + {len(va_pool)} val YUV tensors in {time.time()-t_cache:.1f}s", flush=True)

    model = A7R4FomoNet(num_classes=len(class_names)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * args.steps_per_epoch, pct_start=0.12
    )

    best_f1 = -1.0
    best_state = None
    qat_start = max(1, int(args.epochs * 0.72))
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        qat = ep >= qat_start
        model.train()
        tot_loss = 0.0
        for _ in range(args.steps_per_epoch):
            x, y = tr_pool.sample_train_batch(args.batch)
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            logits = model(x, qat=qat)
            loss = focal_ce_loss(logits, y, fg_weight=args.fg_weight, gamma=1.2)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
        if ep == 1 or ep % 5 == 0 or ep >= qat_start:
            m = evaluate_fp32(model, vx, vy, device, qat=qat)
            rec_s = " ".join(f"{class_names[i+1]}:{v:.2f}" for i, v in enumerate(m["cls_rec"]))
            print(f"[ep {ep:02d}/{args.epochs} {'QAT' if qat else 'FP '}] loss={tot_loss/args.steps_per_epoch:.4f} "
                  f"img_P={m['img_prec']:.2f} R={m['img_rec']:.2f} F1={m['img_f1']:.3f} | clsR({rec_s}) "
                  f"({time.time()-t0:.1f}s)", flush=True)
            if qat and m["img_f1"] >= best_f1:
                best_f1 = m["img_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif not qat and best_state is None:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.cpu()
    if best_state is not None:
        model.load_state_dict(best_state)

    # Export INT8 layers and verify bit-exact INT8 simulation on full validation set!
    layers = export_model_layers(model)
    a7ai_bytes = pack_a7ai(layers, args.name, class_names)
    args.out_a7ai.parent.mkdir(parents=True, exist_ok=True)
    args.out_a7ai.write_bytes(a7ai_bytes)
    print(f"[+] Exported {args.out_a7ai} ({len(a7ai_bytes)} bytes, {len(layers)} layers)")

    # Bit-exact INT8 verification on FULL validation set across all 3 camera sensitivity thresholds
    n_chk = len(va_pool)
    max_diff = 0.0
    stats = {th: [0, 0, 0] for th in (0.45, 0.58, 0.72)}
    cls_hits = {c: [0, 0] for c in range(1, len(class_names))}
    for i in range(n_chk):
        x = vx[i]
        y = vy[i]
        with torch.no_grad():
            fp_out = model(x.unsqueeze(0), qat=True)[0].permute(1, 2, 0).numpy()
        x_i8 = va_pool.imgs[i].permute(1, 2, 0).numpy()
        i8_out = run_int8_sim(layers, x_i8).astype(np.float32) / 16.0
        max_diff = max(max_diff, float(np.abs(fp_out - i8_out).max()))
        ex = np.exp(i8_out - i8_out.max(axis=2, keepdims=True))
        pr = ex / ex.sum(axis=2, keepdims=True)
        fg = pr[:, :, 1:]
        mval = float(fg.max())
        mcls = int(np.unravel_index(np.argmax(fg), fg.shape)[2]) + 1
        gts = set(int(v) for v in y.unique() if int(v) > 0)
        for gc in gts:
            cls_hits[gc][1] += 1
        if gts and mval >= 0.58 and mcls in gts:
            cls_hits[mcls][0] += 1
        for th in stats:
            if gts:
                if mval >= th and mcls in gts:
                    stats[th][0] += 1
                else:
                    stats[th][2] += 1
            elif mval >= th:
                stats[th][1] += 1
    print(f"[+] Bit-exact INT8 check (ALL {n_chk} val scenes): max_logit_diff={max_diff:.3f}")
    for th, (tp, fp, fn) in stats.items():
        ip = tp / max(1, tp + fp)
        ir = tp / max(1, tp + fn)
        print(f"    thresh={int(round(th*100))}%: P={ip:.2f} R={ir:.2f} F1={2*ip*ir/max(1e-6,ip+ir):.3f} (TP={tp} FP={fp} FN={fn})")
    cls_str = " ".join(f"{class_names[c]}:{cls_hits[c][0]}/{cls_hits[c][1]}" for c in sorted(cls_hits))
    print(f"    INT8 @58% per-class recall: {cls_str}")

    if args.test_lv and args.test_lv.is_file():
        raw_lv = args.test_lv.read_bytes()
        l1 = raw_lv[0x96000:0x96000 + 320 * 213 * 2] if len(raw_lv) >= 0x96000 + 136320 else raw_lv
        y_lut = [int(i * 213 / 56) for i in range(56)]
        lv_i8 = np.zeros((56, 80, 3), dtype=np.int8)
        for oy in range(56):
            row = l1[y_lut[oy] * 640:(y_lut[oy] + 1) * 640]
            for ox in range(80):
                u, y0, v, y1 = row[ox * 8:ox * 8 + 4]
                lv_i8[oy, ox, 0] = np.int8(((y0 + y1) >> 1) - 128)
                lv_i8[oy, ox, 1] = np.int8(u - 128)
                lv_i8[oy, ox, 2] = np.int8(v - 128)
        lv_logits = run_int8_sim(layers, lv_i8).astype(np.float32) / 16.0
        ex = np.exp(lv_logits - lv_logits.max(axis=2, keepdims=True))
        pr = ex / ex.sum(axis=2, keepdims=True)
        fg_max = float(pr[:, :, 1:].max())
        fg_cls = int(np.unravel_index(np.argmax(pr[:, :, 1:]), pr[:, :, 1:].shape)[2]) + 1
        print(f"[+] Real A7R4 live-view frame test: max_fg_prob={fg_max:.3f} (top_cls={class_names[fg_cls]})")

    if args.out_header:
        write_c_header(a7ai_bytes, args.out_header)
        print(f"[+] Wrote C header {args.out_header}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
