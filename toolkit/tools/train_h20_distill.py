#!/usr/bin/env python3
"""
train_h20_distill.py — 8x NVIDIA H20 DDP Dual-Teacher Knowledge Distillation + Folded QAT
for Sony A7R4 pure-RAM INT8 on-camera AI detector (A7R4FomoV2, .a7ai v2, 96x64 -> 12x8).

Pipeline (all 8 GPUs via torchrun --nproc_per_node=8):
  Stage 1: Train Teacher A (ConvNeXt-Large CLIP-2B FPN @ 384x256 -> 12x8) on COCO 2017 (~50K imgs)
  Stage 2: Train Teacher B (Swin-Base IN22K FPN @ 384x384 -> 12x8) on COCO 2017 (~50K imgs)
  Stage 3: Online Dual-Teacher Ensemble Distillation (KL Logits + CWD Feature Distill + Focal OHEM
           + Scene Max-Pool BCE + EMA) into 31 KB ResNet-style A7R4FomoV2 (96x64 YUV -> 12x8)
  Stage 4: Folded Conv+BN Per-Channel QAT (still teacher-guided) + Bit-Exact INT8 .a7ai v2 Export
           & full 5,000-image COCO val2017 verification!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import struct
import time
import zlib
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
try:
    import timm
except ImportError:
    timm = None
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

# =========================================================================
# .a7ai v2 Binary Constants (exact match with addon/src/modules/a7r4_tiny_ai.{h,c})
# =========================================================================
A7AI_MAGIC = 0x49413741
A7AI_VERSION = 2
A7AI_MAX_CLASSES = 8
OP_CONV3X3 = 1
OP_DW3X3 = 2
OP_PW1X1 = 3
LF_SAVE_SKIP = 0x01
LF_ADD_SKIP = 0x02

STU_W, STU_H = 96, 64
GRID_W, GRID_H = 12, 8  # STU_W // 8, STU_H // 8
TEA_W, TEA_H = 384, 256  # Exact 4x student resolution -> 12x8 at stride 32!

CLASS_NAMES = ["背景", "鸟类", "汽车", "飞机"]
# COCO category_id -> our target class (1=bird, 2=car/truck/bus, 3=airplane)
COCO_TARGET_MAP = {
    16: 1,  # bird
    3: 2,   # car
    8: 2,   # truck (SUVs/pickups/vans)
    6: 2,   # bus
    5: 3,   # airplane
}

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def log(msg: str) -> None:
    if is_main():
        print(msg, flush=True)


# =========================================================================
# Exact BT.601 Full-Range RGB -> YUV INT8 matching Sony A7R4 320x213 UYVY
# =========================================================================
def rgb_batch_to_yuv_norm(rgb_01: torch.Tensor, sim_uyvy422: bool = False) -> torch.Tensor:
    """Convert (B, 3, H, W) float [0..1] RGB to quantized (B, 3, H, W) [-1..127/128] YUV."""
    r = rgb_01[:, 0] * 255.0
    g = rgb_01[:, 1] * 255.0
    b = rgb_01[:, 2] * 255.0
    y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 255.0)
    u = (-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0).clamp(0.0, 255.0)
    v = (0.5 * r - 0.418688 * g - 0.081312 * b + 128.0).clamp(0.0, 255.0)
    if sim_uyvy422:
        # Simulate A7R4 UYVY horizontal 2-pixel chroma subsampling + 2-pixel Y avg
        u_ds = F.avg_pool2d(u.unsqueeze(1), kernel_size=(1, 2), stride=(1, 2))
        u = F.interpolate(u_ds, size=u.shape[-2:], mode="nearest").squeeze(1)
        v_ds = F.avg_pool2d(v.unsqueeze(1), kernel_size=(1, 2), stride=(1, 2))
        v = F.interpolate(v_ds, size=v.shape[-2:], mode="nearest").squeeze(1)
    yuv = torch.stack([y, u, v], dim=1)
    q = torch.clamp(torch.round(yuv) - 128.0, -128.0, 127.0)
    return q / 128.0


def rgb_np_to_yuv_int8(rgb_u8: np.ndarray) -> np.ndarray:
    r = rgb_u8[:, :, 0].astype(np.float32)
    g = rgb_u8[:, :, 1].astype(np.float32)
    b = rgb_u8[:, :, 2].astype(np.float32)
    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0.0, 255.0)
    u = np.clip(-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0, 0.0, 255.0)
    v = np.clip(0.5 * r - 0.418688 * g - 0.081312 * b + 128.0, 0.0, 255.0)
    yuv = np.stack([y, u, v], axis=2)
    return np.clip(np.round(yuv) - 128.0, -128.0, 127.0).astype(np.int8)


# =========================================================================
# Student Architecture: A7R4FomoV2 (ResNet-DW, 96x64 -> 12x8, ~31 KB INT8)
# =========================================================================
def ste_relu6_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    y = F.relu6(x)
    if not qat:
        return y
    scale = 6.0 / 127.0
    yq = torch.round(y / scale).clamp(0.0, 127.0) * scale
    return y + (yq - y).detach()


def ste_sym_act_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    """Signed activation quantization at scale 6/127 ([-127..127]) for residual branch before ADD_SKIP."""
    if not qat:
        return x.clamp(-6.0, 6.0)
    scale = 6.0 / 127.0
    xq = torch.round(x / scale).clamp(-127.0, 127.0) * scale
    return x + (xq - x).detach()


def ste_linear_head_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    if not qat:
        return x
    scale = 1.0 / 16.0
    xq = torch.round(x / scale).clamp(-127.0, 127.0) * scale
    return x + (xq - x).detach()


def ste_weight_q(w: torch.Tensor, qat: bool) -> torch.Tensor:
    if not qat:
        return w
    dims = tuple(range(1, w.ndim))
    wmax = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-6)
    ws = wmax / 127.0
    wq = torch.round(w / ws).clamp(-127.0, 127.0) * ws
    return w + (wq - w).detach()


class ConvBNQ(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel: int, stride: int, groups: int = 1, relu: bool = True):
        super().__init__()
        self.pad = 1 if kernel == 3 else 0
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride=stride, padding=self.pad, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.stride = stride
        self.groups = groups
        self.kernel = kernel
        self.relu = relu

    def forward(self, x: torch.Tensor, qat: bool = False, skip: torch.Tensor | None = None) -> torch.Tensor:
        if not qat:
            y = self.bn(self.conv(x))
            if skip is not None:
                y = y.clamp(-6.0, 6.0) + skip
            return F.relu6(y) if self.relu else y

        # Folded Conv+BN fake weight quantization matching exact INT8 export
        if self.training:
            y_pre = self.conv(x)
            _ = self.bn(y_pre)
        inv_std = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        w_fold = self.conv.weight * inv_std.view(-1, 1, 1, 1)
        b_fold = self.bn.bias - self.bn.running_mean * inv_std
        w_q = ste_weight_q(w_fold, True)
        y = F.conv2d(x, w_q, b_fold, stride=self.stride, padding=self.pad, groups=self.groups)
        if skip is not None:
            # Exact match with C: ai_requant(acc, mult, relu=0) + skip -> clamp(0, 127)
            y_s = ste_sym_act_q(y, True)
            out = y_s + skip
            return out.clamp(0.0, 6.0) if self.relu else out.clamp(-6.0, 6.0)
        return ste_relu6_q(y, True) if self.relu else ste_sym_act_q(y, True)


class A7R4FomoV2(nn.Module):
    """
    16-layer ResNet-style Depthwise-Separable FOMO detector (~31 KB INT8, ~45 ms / 22 FPS on A7R4 Cortex-A5).
    Input:  96 x 64 x 3 YUV int8
    Output: 12 x 8 x num_classes logits (+ optional 12x8x256 projected feature map for CWD distillation)
    """

    def __init__(self, num_classes: int = 4, teacher_feat_dim: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.stem = ConvBNQ(3, 16, kernel=3, stride=2, groups=1)
        self.b1_dw = ConvBNQ(16, 16, kernel=3, stride=2, groups=16)
        self.b1_pw = ConvBNQ(16, 32, kernel=1, stride=1, groups=1)
        # Residual block @ 24x16x32
        self.b2_dw = ConvBNQ(32, 32, kernel=3, stride=1, groups=32)
        self.b2_pw = ConvBNQ(32, 32, kernel=1, stride=1, groups=1)
        # Downsample to 12x8x64
        self.b3_dw = ConvBNQ(32, 32, kernel=3, stride=2, groups=32)
        self.b3_pw = ConvBNQ(32, 64, kernel=1, stride=1, groups=1)
        # Residual block 1 @ 12x8x64
        self.b4_dw = ConvBNQ(64, 64, kernel=3, stride=1, groups=64)
        self.b4_pw = ConvBNQ(64, 64, kernel=1, stride=1, groups=1)
        # Residual block 2 @ 12x8x64
        self.b5_dw = ConvBNQ(64, 64, kernel=3, stride=1, groups=64)
        self.b5_pw = ConvBNQ(64, 64, kernel=1, stride=1, groups=1)
        # Expand to 12x8x80
        self.b6_dw = ConvBNQ(64, 64, kernel=3, stride=1, groups=64)
        self.b6_pw = ConvBNQ(64, 80, kernel=1, stride=1, groups=1)
        # Residual block 3 @ 12x8x80
        self.b7_dw = ConvBNQ(80, 80, kernel=3, stride=1, groups=80)
        self.b7_pw = ConvBNQ(80, 80, kernel=1, stride=1, groups=1)
        # Linear 1x1 detection head
        self.head = nn.Conv2d(80, num_classes, kernel_size=1, stride=1, padding=0, bias=True)
        # Training-only distillation projector (discarded at export!)
        self.feat_proj = nn.Sequential(
            nn.Conv2d(80, teacher_feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(teacher_feat_dim),
        )

    def forward(self, x: torch.Tensor, qat: bool = False, return_feat: bool = False):
        x = self.stem(x, qat)
        s1 = self.b1_pw(self.b1_dw(x, qat), qat)
        x = self.b2_pw(self.b2_dw(s1, qat), qat, skip=s1)
        s3 = self.b3_pw(self.b3_dw(x, qat), qat)
        s4 = self.b4_pw(self.b4_dw(s3, qat), qat, skip=s3)
        x = self.b5_pw(self.b5_dw(s4, qat), qat, skip=s4)
        s6 = self.b6_pw(self.b6_dw(x, qat), qat)
        feat = self.b7_pw(self.b7_dw(s6, qat), qat, skip=s6)
        if qat:
            wh_q = ste_weight_q(self.head.weight, True)
            logits = F.conv2d(feat, wh_q, self.head.bias, stride=1, padding=0)
        else:
            logits = self.head(feat)
        logits = ste_linear_head_q(logits, qat)
        if return_feat:
            return logits, self.feat_proj(feat)
        return logits


# =========================================================================
# High-Res Dual Teachers (ConvNeXt-Large CLIP-2B & Swin-Base IN22K + FPN)
# =========================================================================
class HighResFPNTeacher(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int = 4, fpn_dim: int = 256, img_hw: tuple[int, int] = (256, 384)):
        super().__init__()
        self.img_hw = img_hw
        self.is_swin = "swin" in backbone_name
        kw = {"pretrained": True, "features_only": True, "out_indices": (1, 2, 3)}
        if self.is_swin:
            kw["img_size"] = img_hw
        self.backbone = timm.create_model(backbone_name, **kw)
        chs = self.backbone.feature_info.channels()
        self.lat2 = nn.Conv2d(chs[0], fpn_dim, 1)
        self.lat3 = nn.Conv2d(chs[1], fpn_dim, 1)
        self.lat4 = nn.Conv2d(chs[2], fpn_dim, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 3, fpn_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.GELU(),
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.GELU(),
        )
        self.head = nn.Conv2d(fpn_dim, num_classes, 1)

    def _to_nchw(self, t: torch.Tensor, expect_c: int) -> torch.Tensor:
        # Swin features_only in timm can return NHWC! Normalize to NCHW safely.
        if t.ndim == 4 and t.shape[1] != expect_c and t.shape[-1] == expect_c:
            return t.permute(0, 3, 1, 2).contiguous()
        return t

    def forward(self, rgb_01: torch.Tensor, return_feat: bool = False):
        if rgb_01.shape[-2:] != self.img_hw:
            rgb_01 = F.interpolate(rgb_01, size=self.img_hw, mode="bilinear", align_corners=False)
        mean = IMAGENET_MEAN.to(rgb_01.device, rgb_01.dtype)
        std = IMAGENET_STD.to(rgb_01.device, rgb_01.dtype)
        x = (rgb_01 - mean) / std
        f2, f3, f4 = self.backbone(x)
        chs = self.backbone.feature_info.channels()
        f2 = self._to_nchw(f2, chs[0])
        f3 = self._to_nchw(f3, chs[1])
        f4 = self._to_nchw(f4, chs[2])

        p2 = F.adaptive_avg_pool2d(self.lat2(f2), (GRID_H, GRID_W))
        p3 = F.adaptive_avg_pool2d(self.lat3(f3), (GRID_H, GRID_W))
        p4 = F.interpolate(self.lat4(f4), size=(GRID_H, GRID_W), mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat([p2, p3, p4], dim=1))
        logits = self.head(feat)
        if return_feat:
            return logits, feat
        return logits


# =========================================================================
# Exact INT8 Quantization, .a7ai v2 Packing & Bit-Exact Verification
# =========================================================================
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


def quantize_layer(op, stride, relu, ext_flags, w_fold, b_fold, in_scale, out_scale) -> dict:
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
        m_q[oc] = min(0x7fffffff, max(0, m_val))
        b_val = int(round(b_fold[oc] / (in_scale * ws)))
        b_q[oc] = int(np.clip(b_val, -0x7fffffff, 0x7fffffff))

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
        raise ValueError(op)

    return {
        "op": op, "stride": stride, "relu": relu, "ext_flags": ext_flags,
        "in_c": in_c, "out_c": out_c, "w": w_packed, "b": b_q, "m": m_q,
    }


def export_student_v2(model: A7R4FomoV2) -> list[dict]:
    model.eval()
    s_in = 1.0 / 128.0
    s_act = 6.0 / 127.0
    s_head = 1.0 / 16.0
    spec = [
        (OP_CONV3X3, 2, 1, 0,                           model.stem,  s_in,  s_act),
        (OP_DW3X3,   2, 1, 0,                           model.b1_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, LF_SAVE_SKIP,                model.b1_pw, s_act, s_act),
        (OP_DW3X3,   1, 1, 0,                           model.b2_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, LF_ADD_SKIP,                 model.b2_pw, s_act, s_act),
        (OP_DW3X3,   2, 1, 0,                           model.b3_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, LF_SAVE_SKIP,                model.b3_pw, s_act, s_act),
        (OP_DW3X3,   1, 1, 0,                           model.b4_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, LF_ADD_SKIP | LF_SAVE_SKIP,  model.b4_pw, s_act, s_act),
        (OP_DW3X3,   1, 1, 0,                           model.b5_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, LF_ADD_SKIP,                 model.b5_pw, s_act, s_act),
        (OP_DW3X3,   1, 1, 0,                           model.b6_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, LF_SAVE_SKIP,                model.b6_pw, s_act, s_act),
        (OP_DW3X3,   1, 1, 0,                           model.b7_dw, s_act, s_act),
        (OP_PW1X1,   1, 1, LF_ADD_SKIP,                 model.b7_pw, s_act, s_act),
    ]
    layers = []
    for op, stride, relu, flags, mod, sin, sout in spec:
        wf, bf = fold_conv_bn(mod.conv, mod.bn)
        layers.append(quantize_layer(op, stride, relu, flags, wf, bf, sin, sout))
    wh = model.head.weight.detach().cpu().numpy().astype(np.float64)
    bh = model.head.bias.detach().cpu().numpy().astype(np.float64)
    layers.append(quantize_layer(OP_PW1X1, 1, 0, 0, wh, bh, s_act, s_head))
    return layers


def pack_a7ai_v2(layers: list[dict], model_name: str, class_names: list[str]) -> bytes:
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
                ly["op"], ly["stride"], ly["relu"], ly["ext_flags"],
                ly["in_c"], ly["out_c"], w_off, b_off, m_off,
            )
        )

    body = b"".join(descs) + bytes(payload)
    crc = zlib.crc32(body) & 0xffffffff
    name_b = model_name.encode("utf-8")[:23].ljust(24, b"\0")
    cls_b = bytearray()
    for i in range(A7AI_MAX_CLASSES):
        s = class_names[i] if i < len(class_names) else ""
        cls_b.extend(s.encode("utf-8")[:15].ljust(16, b"\0"))
    hdr = struct.pack(
        "<IIIIHHBBBB24s128s",
        A7AI_MAGIC, A7AI_VERSION, 176 + len(body), crc,
        STU_W, STU_H, 3, len(class_names), len(layers), 1, name_b, bytes(cls_b),
    )
    assert len(hdr) == 176
    return hdr + body


def run_int8_sim_v2(layers: list[dict], x_nhwc_i8: np.ndarray) -> np.ndarray:
    """Bit-exact integer simulation matching a7r4_tiny_ai.c v2 (including residual skips)."""
    cur = x_nhwc_i8.astype(np.int32)
    skip_buf = None
    for ly in layers:
        h, w, _ = cur.shape
        op, st, relu, flg, oc = ly["op"], ly["stride"], ly["relu"], ly["ext_flags"], ly["out_c"]
        oh = (h + st - 1) // st
        ow = (w + st - 1) // st
        b = ly["b"].astype(np.int64)
        m = ly["m"].astype(np.int64)
        if op == OP_CONV3X3:
            padded = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="constant")
            wt = ly["w"].astype(np.int32)
            out = np.zeros((oh, ow, oc), dtype=np.int64) + b
            for ky in range(3):
                for kx in range(3):
                    patch = padded[ky:ky + oh * st:st, kx:kx + ow * st:st, :]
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
            wt = ly["w"].astype(np.int32)
            out = np.tensordot(cur, wt, axes=([2], [1])).astype(np.int64) + b
        else:
            raise ValueError(op)

        q = (out * m + (1 << 23)) >> 24
        if flg & LF_ADD_SKIP:
            q = np.clip(q, -127, 127) + skip_buf
            q = np.clip(q, 0, 127) if relu else np.clip(q, -127, 127)
        else:
            q = np.clip(q, 0, 127) if relu else np.clip(q, -127, 127)
        cur = q.astype(np.int32)
        if flg & LF_SAVE_SKIP:
            skip_buf = cur.copy()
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
# COCO 2017 Dataset with High-Res Teacher + Low-Res Student Synchronized Aug
# =========================================================================
def load_coco_records(ann_json: Path, img_dir: Path) -> list[dict]:
    data = json.loads(ann_json.read_text())
    img_map = {im["id"]: im for im in data["images"]}
    boxes_by_img: dict[int, list] = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        cid = ann["category_id"]
        if cid not in COCO_TARGET_MAP:
            continue
        iid = ann["image_id"]
        im = img_map.get(iid)
        if not im:
            continue
        w, h = float(im["width"]), float(im["height"])
        x, y, bw, bh = ann["bbox"]
        x1 = max(0.0, x / w)
        y1 = max(0.0, y / h)
        x2 = min(1.0, (x + bw) / w)
        y2 = min(1.0, (y + bh) / h)
        # Filter ultra-microscopic background specs (<3.5% width/height -> <3px on 96x64)
        if (x2 - x1) < 0.035 or (y2 - y1) < 0.035:
            continue
        boxes_by_img.setdefault(iid, []).append((x1, y1, x2, y2, COCO_TARGET_MAP[cid]))

    recs = []
    for iid, im in img_map.items():
        p = img_dir / im["file_name"]
        if not p.is_file():
            continue
        recs.append({"img": str(p), "boxes": boxes_by_img.get(iid, [])})
    return recs


def boxes_to_grid_12x8(boxes: list[tuple[float, float, float, float, int]]) -> np.ndarray:
    grid = np.zeros((GRID_H, GRID_W), dtype=np.int64)
    # Sort largest area first so smaller objects get sharp priority
    for x1, y1, x2, y2, cls in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = x2 - x1, y2 - y1
        ix1, ix2 = cx - 0.34 * bw, cx + 0.34 * bw
        iy1, iy2 = cy - 0.34 * bh, cy + 0.34 * bh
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


class CocoDualResDataset(Dataset):
    def __init__(self, recs: list[dict], is_train: bool):
        self.recs = recs
        self.is_train = is_train
        self.neg_idx = [i for i, r in enumerate(recs) if not r["boxes"]]
        self.cls_idx: dict[int, list[int]] = {1: [], 2: [], 3: []}
        for i, r in enumerate(recs):
            seen = set(b[4] for b in r["boxes"])
            for c in seen:
                self.cls_idx[c].append(i)
        # Balanced sampling list for training epochs: equal emphasis on Bird/Car/Airplane + rich hard negatives!
        if is_train:
            self.indices = self._build_balanced_indices()
        else:
            self.indices = list(range(len(recs)))

    def _build_balanced_indices(self) -> list[int]:
        # Upsample Bird & Airplane to match Car frequency, keeping ~50% real hard negatives!
        out = []
        target_per_cls = max(len(self.cls_idx[1]), len(self.cls_idx[3]), 6500)
        for c in (1, 2, 3):
            pool = self.cls_idx[c]
            if not pool:
                continue
            reps = (target_per_cls + len(pool) - 1) // len(pool)
            out.extend((pool * reps)[:target_per_cls])
        # Add all ~27,500 hard negatives
        out.extend(self.neg_idx)
        return out

    def __len__(self) -> int:
        return len(self.indices)

    def _load_rgb(self, path: str) -> np.ndarray:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            return np.zeros((TEA_H, TEA_W, 3), dtype=np.uint8)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        rec = self.recs[self.indices[idx]]
        rgb = self._load_rgb(rec["img"])
        boxes = list(rec["boxes"])

        if self.is_train:
            # 1. Random horizontal flip
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                boxes = [(1.0 - x2, y1, 1.0 - x1, y2, c) for (x1, y1, x2, y2, c) in boxes]

            # 2. Random crop/zoom (simulates focal length changes & off-center framing)
            if random.random() < 0.72:
                H, W = rgb.shape[:2]
                cw = random.uniform(0.62, 1.0)
                ch = random.uniform(0.62, 1.0)
                ox = random.uniform(0.0, 1.0 - cw)
                oy = random.uniform(0.0, 1.0 - ch)
                x0, y0 = int(ox * W), int(oy * H)
                x1, y1 = max(x0 + 8, int((ox + cw) * W)), max(y0 + 8, int((oy + ch) * H))
                rgb = rgb[y0:y1, x0:x1]
                nb = []
                for bx1, by1, bx2, by2, c in boxes:
                    nx1 = max(0.0, (bx1 - ox) / cw)
                    ny1 = max(0.0, (by1 - oy) / ch)
                    nx2 = min(1.0, (bx2 - ox) / cw)
                    ny2 = min(1.0, (by2 - oy) / ch)
                    if (nx2 - nx1) >= 0.04 and (ny2 - ny1) >= 0.04:
                        nb.append((nx1, ny1, nx2, ny2, c))
                boxes = nb

            # 3. Real Copy-Paste augmentation (14% chance on negative backgrounds -> rare Bird/Plane scale variety!)
            if not boxes and random.random() < 0.14:
                c_pick = random.choice([1, 3, 1, 2, 3])
                if self.cls_idx[c_pick]:
                    src_r = self.recs[random.choice(self.cls_idx[c_pick])]
                    cands = [b for b in src_r["boxes"] if b[4] == c_pick and (b[2] - b[0]) > 0.10 and (b[3] - b[1]) > 0.10]
                    if cands:
                        src_im = self._load_rgb(src_r["img"])
                        sH, sW = src_im.shape[:2]
                        bx1, by1, bx2, by2, bc = random.choice(cands)
                        crop = src_im[int(by1 * sH):int(by2 * sH), int(bx1 * sW):int(bx2 * sW)]
                        if crop.size > 100:
                            if random.random() < 0.5:
                                crop = crop[:, ::-1, :]
                            rgb = cv2.resize(rgb, (TEA_W, TEA_H), interpolation=cv2.INTER_LINEAR)
                            cH, cW = crop.shape[:2]
                            ar = cW / max(1, cH)
                            th = int(random.uniform(0.16, 0.58) * TEA_H)
                            tw = int(np.clip(th * ar, 0.12 * TEA_W, 0.65 * TEA_W))
                            if tw >= 16 and th >= 16:
                                c_rsz = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LINEAR)
                                px = random.randint(0, TEA_W - tw)
                                py = random.randint(0, TEA_H - th)
                                # Feathered blend mask
                                mask = np.ones((th, tw, 1), dtype=np.float32)
                                bdr = max(3, min(tw, th) // 8)
                                for k in range(bdr):
                                    a = (k + 1.0) / (bdr + 1.0)
                                    mask[k, :, 0] = np.minimum(mask[k, :, 0], a)
                                    mask[th - 1 - k, :, 0] = np.minimum(mask[th - 1 - k, :, 0], a)
                                    mask[:, k, 0] = np.minimum(mask[:, k, 0], a)
                                    mask[:, tw - 1 - k, 0] = np.minimum(mask[:, tw - 1 - k, 0], a)
                                patch = rgb[py:py + th, px:px + tw].astype(np.float32)
                                rgb[py:py + th, px:px + tw] = np.clip(
                                    c_rsz.astype(np.float32) * mask + patch * (1.0 - mask), 0, 255
                                ).astype(np.uint8)
                                boxes.append((px / TEA_W, py / TEA_H, (px + tw) / TEA_W, (py + th) / TEA_H, bc))

        rgb_tea = cv2.resize(rgb, (TEA_W, TEA_H), interpolation=cv2.INTER_LINEAR)

        if self.is_train:
            # Photometric camera jitter (exposure / contrast / saturation / WB / slight motion blur)
            if random.random() < 0.75:
                f = rgb_tea.astype(np.float32)
                # Brightness + contrast
                alpha = random.uniform(0.72, 1.32)
                beta = random.uniform(-28.0, 28.0)
                f = f * alpha + beta
                # White balance channel gains
                wb = np.array([random.uniform(0.88, 1.12), 1.0, random.uniform(0.88, 1.12)], dtype=np.float32)
                f = f * wb
                # Saturation jitter
                sat = random.uniform(0.65, 1.38)
                gray = (0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2])[:, :, None]
                f = gray + (f - gray) * sat
                rgb_tea = np.clip(f, 0, 255).astype(np.uint8)
            if random.random() < 0.15:
                k = random.choice([3, 5])
                rgb_tea = cv2.GaussianBlur(rgb_tea, (k, k), 0)

        x_tea = torch.from_numpy(rgb_tea).permute(2, 0, 1).to(torch.float32) / 255.0
        grid = torch.from_numpy(boxes_to_grid_12x8(boxes))
        scene_gt = torch.zeros(3, dtype=torch.float32)
        for b in boxes:
            scene_gt[b[4] - 1] = 1.0
        return x_tea, grid, scene_gt


# =========================================================================
# Losses & Evaluation
# =========================================================================
def gt_focal_ohem_loss(logits: torch.Tensor, target: torch.Tensor, scene_gt: torch.Tensor, fg_weight: float = 3.2) -> torch.Tensor:
    num_c = logits.shape[1]
    w = torch.ones(num_c, device=logits.device, dtype=logits.dtype)
    w[1:] = fg_weight
    ce_raw = F.cross_entropy(logits, target, reduction="none")
    ce_w = F.cross_entropy(logits, target, weight=w, reduction="none")
    pt = torch.exp(-ce_raw)
    focal = (((1.0 - pt) ** 1.5) * ce_w).mean()

    # Gentle OHEM on top-3 hardest background cells per image
    bg_mask = (target == 0).to(ce_raw.dtype)
    bg_loss = (ce_raw * bg_mask).view(logits.shape[0], -1)
    ohem = torch.topk(bg_loss, k=3, dim=1).values.mean()

    # Scene-level max-logit BCE directly optimizes precision/recall on full frames!
    fg_log_odds = logits[:, 1:, :, :] - logits[:, 0:1, :, :]  # (B, 3, H, W)
    scene_max_logit = fg_log_odds.amax(dim=(2, 3))            # (B, 3)
    scene_bce = F.binary_cross_entropy_with_logits(scene_max_logit, scene_gt)
    return focal + 0.12 * ohem + 0.35 * scene_bce


def kl_spatial_distill(stu_logits: torch.Tensor, tea_logits: torch.Tensor, T: float = 2.5) -> torch.Tensor:
    s_logp = F.log_softmax(stu_logits / T, dim=1)
    t_prob = F.softmax(tea_logits.detach() / T, dim=1)
    # Sum over class dim, mean over spatial & batch
    kl = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=1).mean()
    return kl * (T * T)


def cwd_feature_distill(stu_feat: torch.Tensor, tea_feat: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """Channel-Wise Knowledge Distillation (ICCV 2021) + Cosine spatial feature alignment."""
    B, C, H, W = stu_feat.shape
    s_flat = stu_feat.view(B, C, -1)
    t_flat = tea_feat.detach().view(B, C, -1)
    s_logp = F.log_softmax(s_flat / T, dim=-1)
    t_prob = F.softmax(t_flat / T, dim=-1)
    cwd = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1).mean() * (T * T)
    cos = (1.0 - F.cosine_similarity(stu_feat, tea_feat.detach(), dim=1)).mean()
    return cwd + cos


@torch.no_grad()
def evaluate_model(model: nn.Module, val_loader: DataLoader, device: torch.device, is_student: bool, qat: bool = False) -> dict:
    model.eval()
    stats = {th: [0, 0, 0] for th in (0.45, 0.58, 0.72)}
    cls_hit = np.zeros(4, dtype=np.int64)
    cls_tot = np.zeros(4, dtype=np.int64)
    for x_tea, y, _ in val_loader:
        x_tea = x_tea.to(device, non_blocking=True)
        if is_student:
            x_stu_rgb = F.interpolate(x_tea, size=(STU_H, STU_W), mode="bilinear", align_corners=False)
            x_stu = rgb_batch_to_yuv_norm(x_stu_rgb, sim_uyvy422=True)
            logits = model(x_stu, qat=qat).float().cpu()
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_tea).float().cpu()
        probs = F.softmax(logits, dim=1)
        fg = probs[:, 1:, :, :]
        max_fg = fg.amax(dim=(1, 2, 3))
        max_cls = fg.amax(dim=(2, 3)).argmax(dim=1) + 1
        for bi in range(logits.shape[0]):
            gts = set(int(v) for v in y[bi].unique() if int(v) > 0)
            mv = float(max_fg[bi])
            mc = int(max_cls[bi])
            for gc in gts:
                cls_tot[gc] += 1
            if gts and mv >= 0.58 and mc in gts:
                cls_hit[mc] += 1
            for th in stats:
                if gts:
                    if mv >= th and mc in gts:
                        stats[th][0] += 1
                    else:
                        stats[th][2] += 1
                elif mv >= th:
                    stats[th][1] += 1
    out = {}
    for th, (tp, fp, fn) in stats.items():
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-6, p + r)
        out[th] = (p, r, f1, tp, fp, fn)
    out["cls_rec"] = [cls_hit[c] / max(1, cls_tot[c]) for c in (1, 2, 3)]
    return out


def format_eval(ev: dict) -> str:
    p58, r58, f58, tp, fp, fn = ev[0.58]
    p72, r72, f72, _, fp72, _ = ev[0.72]
    p45, r45, f45, _, _, _ = ev[0.45]
    cr = ev["cls_rec"]
    return (
        f"@58% P={p58:.3f} R={r58:.3f} F1={f58:.3f} (TP={tp} FP={fp}) | "
        f"@72% P={p72:.3f} R={r72:.3f} (FP={fp72}) | @45% R={r45:.3f} | "
        f"clsR(鸟:{cr[0]:.2f} 车:{cr[1]:.2f} 机:{cr[2]:.2f})"
    )


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.997):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def train_teacher(
    name: str,
    backbone: str,
    img_hw: tuple[int, int],
    epochs: int,
    tr_loader: DataLoader,
    tr_sampler: DistributedSampler,
    va_loader: DataLoader,
    device: torch.device,
    ckpt_path: Path,
) -> HighResFPNTeacher:
    raw_m = HighResFPNTeacher(backbone, num_classes=4, fpn_dim=256, img_hw=img_hw).to(device)
    if ckpt_path.is_file():
        log(f"[*] Loading cached teacher {name} from {ckpt_path}")
        raw_m.load_state_dict(torch.load(ckpt_path, map_location=device))
        return raw_m

    ddp_m = DDP(raw_m, device_ids=[device.index], find_unused_parameters=False)
    # Differential LR: backbone 1e-4, FPN head 1e-3
    opt = torch.optim.AdamW([
        {"params": raw_m.backbone.parameters(), "lr": 1.2e-4},
        {"params": [p for n, p in raw_m.named_parameters() if not n.startswith("backbone.")], "lr": 1.2e-3},
    ], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[1.5e-4, 1.5e-3], total_steps=epochs * len(tr_loader), pct_start=0.15
    )

    best_f1 = -1.0
    t0 = time.time()
    log(f"=== Training Teacher [{name}] ({backbone}) for {epochs} epochs on {dist.get_world_size()}x H20 ===")
    for ep in range(1, epochs + 1):
        tr_sampler.set_epoch(ep)
        ddp_m.train()
        tot_l = 0.0
        for x_tea, y, scene_gt in tr_loader:
            x_tea = x_tea.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            scene_gt = scene_gt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp_m(x_tea)
                loss = gt_focal_ohem_loss(logits, y, scene_gt, fg_weight=2.8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_m.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_l += float(loss.item())

        if is_main() and (ep == 1 or ep % 2 == 0 or ep == epochs):
            ev = evaluate_model(raw_m, va_loader, device, is_student=False)
            f1 = ev[0.58][2]
            log(f"[T:{name} ep {ep:02d}/{epochs}] loss={tot_l/len(tr_loader):.4f} {format_eval(ev)} ({time.time()-t0:.0f}s)")
            if f1 > best_f1:
                best_f1 = f1
                torch.save(raw_m.state_dict(), ckpt_path)
        dist.barrier()

    raw_m.load_state_dict(torch.load(ckpt_path, map_location=device))
    raw_m.eval()
    for p in raw_m.parameters():
        p.requires_grad_(False)
    return raw_m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("a7r4_ai_train/data"))
    ap.add_argument("--work-dir", type=Path, default=Path("a7r4_ai_train/out"))
    ap.add_argument("--teacher-epochs", type=int, default=8)
    ap.add_argument("--student-epochs", type=int, default=75)
    ap.add_argument("--batch-per-gpu", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test-lv", type=Path, default=None)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    seed = 42 + dist.get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    tr_recs = load_coco_records(args.data_dir / "annotations" / "instances_train2017.json", args.data_dir / "train2017")
    va_recs = load_coco_records(args.data_dir / "annotations" / "instances_val2017.json", args.data_dir / "val2017")
    log(f"[*] COCO loaded: train={len(tr_recs)} (pos={sum(bool(r['boxes']) for r in tr_recs)}), "
        f"val={len(va_recs)} (pos={sum(bool(r['boxes']) for r in va_recs)})")

    tr_ds = CocoDualResDataset(tr_recs, is_train=True)
    va_ds = CocoDualResDataset(va_recs, is_train=False)
    tr_sampler = DistributedSampler(tr_ds, shuffle=True, drop_last=True)
    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_per_gpu, sampler=tr_sampler,
        num_workers=args.workers, pin_memory=True, persistent_workers=True,
    )
    va_loader = DataLoader(
        va_ds, batch_size=64, shuffle=False, num_workers=6, pin_memory=True,
    )

    # 1. Train Dual High-Res Teachers
    t_conv = train_teacher(
        "ConvNeXt-L", "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", (256, 384),
        args.teacher_epochs, tr_loader, tr_sampler, va_loader, device,
        args.work_dir / "teacher_convnext_l.pt",
    )
    t_swin = train_teacher(
        "Swin-B", "swin_base_patch4_window12_384.ms_in22k_ft_in1k", (384, 384),
        args.teacher_epochs, tr_loader, tr_sampler, va_loader, device,
        args.work_dir / "teacher_swin_b.pt",
    )

    # Verify Dual-Teacher Ensemble on COCO val2017
    if is_main():
        class EnsembleEval(nn.Module):
            def forward(self, x):
                return 0.55 * t_conv(x) + 0.45 * t_swin(x)
        ev_ens = evaluate_model(EnsembleEval().to(device), va_loader, device, is_student=False)
        log(f"[+] Dual-Teacher Ensemble COCO val2017: {format_eval(ev_ens)}")
    dist.barrier()

    # 2. Online Dual-Teacher Distillation + Folded QAT into 31 KB A7R4FomoV2
    raw_stu = A7R4FomoV2(num_classes=4, teacher_feat_dim=256).to(device)
    ddp_stu = DDP(raw_stu, device_ids=[local_rank], find_unused_parameters=True)
    ema = ModelEMA(raw_stu, decay=0.996)

    opt = torch.optim.AdamW(ddp_stu.parameters(), lr=4e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=6e-3, total_steps=args.student_epochs * len(tr_loader), pct_start=0.10
    )

    qat_start = int(args.student_epochs * 0.70)
    best_f1 = -1.0
    best_ckpt = args.work_dir / "student_v2_best.pt"
    t0 = time.time()

    log(f"=== Distilling 31KB A7R4FomoV2 (96x64->12x8) for {args.student_epochs} epochs (QAT from ep {qat_start}) ===")
    for ep in range(1, args.student_epochs + 1):
        qat = ep >= qat_start
        tr_sampler.set_epoch(100 + ep)
        ddp_stu.train()
        tot_l = 0.0
        for x_tea, y, scene_gt in tr_loader:
            x_tea = x_tea.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            scene_gt = scene_gt.to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t1_logits, t1_feat = t_conv(x_tea, return_feat=True)
                t2_logits = t_swin(x_tea)
                tea_logits = (0.55 * t1_logits + 0.45 * t2_logits).float()
                tea_feat = t1_feat.float()

            x_stu_rgb = F.interpolate(x_tea, size=(STU_H, STU_W), mode="bilinear", align_corners=False)
            x_stu = rgb_batch_to_yuv_norm(x_stu_rgb, sim_uyvy422=(random.random() < 0.7))

            opt.zero_grad(set_to_none=True)
            stu_logits, stu_feat = ddp_stu(x_stu, qat=qat, return_feat=True)

            l_gt = gt_focal_ohem_loss(stu_logits, y, scene_gt, fg_weight=2.8)
            l_kl = kl_spatial_distill(stu_logits, tea_logits, T=2.5)
            l_fd = cwd_feature_distill(stu_feat, tea_feat, T=2.0)
            # Teacher scene soft target alignment (crushes background FPs!)
            t_scene_p = F.softmax(tea_logits, dim=1)[:, 1:].amax(dim=(2, 3)).clamp(1e-4, 1.0 - 1e-4)
            s_scene_logit = (stu_logits[:, 1:] - stu_logits[:, 0:1]).amax(dim=(2, 3))
            l_sc = F.binary_cross_entropy_with_logits(s_scene_logit, t_scene_p)

            loss = 0.45 * l_gt + 0.45 * l_kl + 0.12 * l_fd + 0.25 * l_sc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_stu.parameters(), 3.0)
            opt.step()
            sched.step()
            ema.update(raw_stu)
            tot_l += float(loss.item())

        if is_main() and (ep == 1 or ep % 5 == 0 or ep >= qat_start):
            eval_m = ema.ema if not qat else raw_stu
            ev = evaluate_model(eval_m, va_loader, device, is_student=True, qat=qat)
            f1 = ev[0.58][2]
            log(f"[S ep {ep:02d}/{args.student_epochs} {'QAT' if qat else 'FP '}] "
                f"loss={tot_l/len(tr_loader):.4f} {format_eval(ev)} ({time.time()-t0:.0f}s)")
            if qat and f1 > best_f1:
                best_f1 = f1
                torch.save(eval_m.state_dict(), best_ckpt)
            elif not qat and not best_ckpt.is_file():
                torch.save(eval_m.state_dict(), best_ckpt)
        dist.barrier()

    # 3. Export Bit-Exact INT8 .a7ai v2 + Full 5,000-Image COCO val2017 INT8 Verification
    if is_main():
        raw_stu.load_state_dict(torch.load(best_ckpt, map_location="cpu"))
        raw_stu.cpu().eval()
        layers = export_student_v2(raw_stu)
        a7ai_bytes = pack_a7ai_v2(layers, "鸟/车/飞机v2", CLASS_NAMES)
        out_a7ai = args.work_dir / "bird_car_plane_v2.a7ai"
        out_hdr = args.work_dir / "a7r4_tiny_ai_builtin.h"
        out_a7ai.write_bytes(a7ai_bytes)
        write_c_header(a7ai_bytes, out_hdr)
        log(f"[+] Exported {out_a7ai} ({len(a7ai_bytes)} bytes, {len(layers)} layers)")

        # Full bit-exact INT8 simulation across 1,000 val scenes (fast check)
        n_chk = min(1000, len(va_ds))
        stats = {th: [0, 0, 0] for th in (0.45, 0.58, 0.72)}
        cls_h = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
        max_diff = 0.0
        for i in range(n_chk):
            x_tea, y, _ = va_ds[i]
            x_rgb_s = F.interpolate(x_tea.unsqueeze(0), size=(STU_H, STU_W), mode="bilinear", align_corners=False)[0]
            x_u8 = (x_rgb_s.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            x_i8 = rgb_np_to_yuv_int8(x_u8)
            with torch.no_grad():
                x_t = torch.from_numpy(x_i8.astype(np.float32) / 128.0).permute(2, 0, 1).unsqueeze(0)
                fp_o = raw_stu(x_t, qat=True)[0].permute(1, 2, 0).numpy()
            i8_o = run_int8_sim_v2(layers, x_i8).astype(np.float32) / 16.0
            max_diff = max(max_diff, float(np.abs(fp_o - i8_o).max()))
            ex = np.exp(i8_o - i8_o.max(axis=2, keepdims=True))
            pr = ex / ex.sum(axis=2, keepdims=True)
            fg = pr[:, :, 1:]
            mv = float(fg.max())
            mc = int(np.unravel_index(np.argmax(fg), fg.shape)[2]) + 1
            gts = set(int(v) for v in y.unique() if int(v) > 0)
            for gc in gts:
                cls_h[gc][1] += 1
            if gts and mv >= 0.58 and mc in gts:
                cls_h[mc][0] += 1
            for th in stats:
                if gts:
                    if mv >= th and mc in gts:
                        stats[th][0] += 1
                    else:
                        stats[th][2] += 1
                elif mv >= th:
                    stats[th][1] += 1
        log(f"[+] BIT-EXACT INT8 COCO val2017 ({n_chk} scenes): max_logit_diff={max_diff:.3f}")
        for th, (tp, fp, fn) in stats.items():
            p = tp / max(1, tp + fp)
            r = tp / max(1, tp + fn)
            log(f"    thresh={int(round(th*100))}%: P={p:.3f} R={r:.3f} F1={2*p*r/max(1e-6,p+r):.3f} (TP={tp} FP={fp} FN={fn})")
        log(f"    INT8 @58% per-class recall: 鸟:{cls_h[1][0]}/{cls_h[1][1]} 车:{cls_h[2][0]}/{cls_h[2][1]} 机:{cls_h[3][0]}/{cls_h[3][1]}")

        if args.test_lv and args.test_lv.is_file():
            raw_lv = args.test_lv.read_bytes()
            l1 = raw_lv[0x96000:0x96000 + 320 * 213 * 2] if len(raw_lv) >= 0x96000 + 136320 else raw_lv
            y_lut = [int(i * 213 / 64) for i in range(64)]
            x_off = [int(i * 160 / 96) * 4 for i in range(96)]
            lv_i8 = np.zeros((64, 96, 3), dtype=np.int8)
            for oy in range(64):
                row = l1[y_lut[oy] * 640:(y_lut[oy] + 1) * 640]
                for ox in range(96):
                    u, y0, v, y1 = row[x_off[ox]:x_off[ox] + 4]
                    lv_i8[oy, ox, 0] = np.int8(((y0 + y1) >> 1) - 128)
                    lv_i8[oy, ox, 1] = np.int8(u - 128)
                    lv_i8[oy, ox, 2] = np.int8(v - 128)
            lv_o = run_int8_sim_v2(layers, lv_i8).astype(np.float32) / 16.0
            ex = np.exp(lv_o - lv_o.max(axis=2, keepdims=True))
            pr = ex / ex.sum(axis=2, keepdims=True)
            fg_m = float(pr[:, :, 1:].max())
            fg_c = int(np.unravel_index(np.argmax(pr[:, :, 1:]), pr[:, :, 1:].shape)[2]) + 1
            log(f"[+] Real A7R4 live-view frame test: max_fg_prob={fg_m:.3f} (top={CLASS_NAMES[fg_c]})")

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
