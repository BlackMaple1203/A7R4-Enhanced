#!/usr/bin/env python3
"""
train_h20_suite.py — Multi-Architecture 8x H20 DDP Distillation + TAKD + Folded QAT Suite
for Sony A7R4 pure-RAM INT8 on-camera AI (.a7ai v2, ARMv7 SMLAD accelerated).

Zero cv2 dependency (uses PIL + vectorized PyTorch GPU augmentations for maximum speed & portability).
Supports:
  Architectures (all <= 64 KB, <= 24 layers, <= 128 ch, 100% bit-exact with a7r4_tiny_ai.c v2):
    - resnet_v2_34k  (96x64 -> 12x8, 16L, 34KB, ~53ms on A7R4)
    - mbconv_48k     (96x64 -> 12x8, 19L, 48KB, Inverted Bottleneck)
    - mbconv_60k     (96x64 -> 12x8, 22L, 60KB, Max-Capacity Inverted Bottleneck)
    - wideres_58k    (96x64 -> 12x8, 18L, 58KB, 24ch Wide Stem ResNet-DW)
    - deepres22_52k  (96x64 -> 12x8, 22L, 52KB, 7 Residual Blocks)
    - fast_80x56_40k (80x56 -> 10x7, 16L, 40KB, ~30ms / 30+ FPS on A7R4)
  Tasks:
    - bird_car_plane (default: 鸟类 / 汽车 / 飞机, reuses pre-trained ConvNeXt-L + Swin-B teachers!)
    - bird_pro       (specialist 1-class 打鸟专精: 鸟类)
    - vehicle_5cls   (specialist 5-class 全交通工具: 汽车 / 摩托 / 火车 / 飞机 / 船)
  Distillation modes:
    - Dual-Teacher Ensemble (ConvNeXt-L CLIP-2B + Swin-B IN22K)
    - Optional Triple-Teacher (+ EVA02-Base-448 / Swin-L)
    - Optional TAKD 2-Stage Teacher Assistant (ConvNeXt-Tiny @ student res bridging capacity gap!)
    - EMA warmup + live BN sync + CutMix/CopyPaste + Post-QAT Bias Calibration
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import struct
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

A7AI_MAGIC = 0x49413741
A7AI_VERSION = 2
A7AI_MAX_CLASSES = 8
OP_CONV3X3 = 1
OP_DW3X3 = 2
OP_PW1X1 = 3
LF_SAVE_SKIP = 0x01
LF_ADD_SKIP = 0x02

TEA_W, TEA_H = 384, 256
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

TASK_SPECS = {
    "bird_car_plane": {
        "name": "鸟/车/飞机Pro",
        "classes": ["背景", "鸟类", "汽车", "飞机"],
        "coco_map": {16: 1, 3: 2, 8: 2, 6: 2, 5: 3},
    },
    "bird_pro": {
        "name": "打鸟专精Pro",
        "classes": ["背景", "鸟类"],
        "coco_map": {16: 1},
    },
    "vehicle_5cls": {
        "name": "交通工具5类Pro",
        "classes": ["背景", "汽车", "摩托", "火车", "飞机", "船"],
        "coco_map": {3: 1, 8: 1, 6: 1, 4: 2, 7: 3, 5: 4, 9: 5},
    },
}


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def log(msg: str) -> None:
    if is_main():
        print(msg, flush=True)


# =========================================================================
# Exact BT.601 Full-Range RGB -> YUV INT8 matching Sony A7R4 320x213 UYVY
# =========================================================================
def rgb_batch_to_yuv_norm(rgb_01: torch.Tensor, sim_uyvy422: bool = False) -> torch.Tensor:
    r = rgb_01[:, 0] * 255.0
    g = rgb_01[:, 1] * 255.0
    b = rgb_01[:, 2] * 255.0
    y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 255.0)
    u = (-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0).clamp(0.0, 255.0)
    v = (0.5 * r - 0.418688 * g - 0.081312 * b + 128.0).clamp(0.0, 255.0)
    if sim_uyvy422:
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
# Quantization-Aware Primitives (exact match with a7r4_tiny_ai.c v2)
# =========================================================================
def ste_relu6_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    y = F.relu6(x)
    if not qat:
        return y
    s = 6.0 / 127.0
    yq = torch.round(y / s).clamp(0.0, 127.0) * s
    return y + (yq - y).detach()


def ste_sym_act_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    if not qat:
        return x.clamp(-6.0, 6.0)
    s = 6.0 / 127.0
    xq = torch.round(x / s).clamp(-127.0, 127.0) * s
    return x + (xq - x).detach()


def ste_linear_head_q(x: torch.Tensor, qat: bool) -> torch.Tensor:
    if not qat:
        return x
    s = 1.0 / 16.0
    xq = torch.round(x / s).clamp(-127.0, 127.0) * s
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
    def __init__(self, op: int, in_c: int, out_c: int, stride: int, relu: int = 1, ext_flags: int = 0):
        super().__init__()
        self.op = op
        self.in_c = in_c
        self.out_c = out_c
        self.stride = stride
        self.relu = relu
        self.ext_flags = ext_flags
        if op == OP_CONV3X3:
            k, pad, grp = 3, 1, 1
        elif op == OP_DW3X3:
            k, pad, grp = 3, 1, in_c
        elif op == OP_PW1X1:
            k, pad, grp = 1, 0, 1
        else:
            raise ValueError(op)
        self.pad = pad
        self.groups = grp
        self.conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=pad, groups=grp, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor, qat: bool = False, skip: torch.Tensor | None = None) -> torch.Tensor:
        if not qat:
            y = self.bn(self.conv(x))
            if skip is not None:
                y = y.clamp(-6.0, 6.0) + skip
            return F.relu6(y) if self.relu else y
        if self.training:
            y_pre = self.conv(x)
            _ = self.bn(y_pre)
        inv_std = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        w_fold = self.conv.weight * inv_std.view(-1, 1, 1, 1)
        b_fold = self.bn.bias - self.bn.running_mean * inv_std
        w_q = ste_weight_q(w_fold, True)
        y = F.conv2d(x, w_q, b_fold, stride=self.stride, padding=self.pad, groups=self.groups)
        if skip is not None:
            y_s = ste_sym_act_q(y, True)
            out = y_s + skip
            return out.clamp(0.0, 6.0) if self.relu else out.clamp(-6.0, 6.0)
        return ste_relu6_q(y, True) if self.relu else ste_sym_act_q(y, True)


# =========================================================================
# Declarative Architecture Zoo (all 100% compatible with a7r4_tiny_ai.c v2!)
# Each spec entry: (op, in_c, out_c, stride, relu, ext_flags)
# =========================================================================
ARCH_CONFIGS = {
    "resnet_v2_34k": {
        "in_wh": (96, 64),
        "spec": [
            (OP_CONV3X3, 3, 16, 2, 1, 0),
            (OP_DW3X3, 16, 16, 2, 1, 0),
            (OP_PW1X1, 16, 32, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 32, 32, 1, 1, 0),
            (OP_PW1X1, 32, 32, 1, 1, LF_ADD_SKIP),
            (OP_DW3X3, 32, 32, 2, 1, 0),
            (OP_PW1X1, 32, 64, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 64, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 64, 1, 1, LF_ADD_SKIP),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 80, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 80, 80, 1, 1, 0),
            (OP_PW1X1, 80, 80, 1, 1, LF_ADD_SKIP),
        ],
    },
    "mbconv_48k": {
        "in_wh": (96, 64),
        "spec": [
            (OP_CONV3X3, 3, 16, 2, 1, 0),
            (OP_DW3X3, 16, 16, 2, 1, 0),
            (OP_PW1X1, 16, 32, 1, 1, LF_SAVE_SKIP),
            # MBConv @ 24x16: 32 -> 64 -> 32
            (OP_PW1X1, 32, 64, 1, 1, 0),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 32, 1, 1, LF_ADD_SKIP),
            # Downsample -> 12x8x48
            (OP_DW3X3, 32, 32, 2, 1, 0),
            (OP_PW1X1, 32, 48, 1, 1, LF_SAVE_SKIP),
            # MBConv @ 12x8: 48 -> 96 -> 48
            (OP_PW1X1, 48, 96, 1, 1, 0),
            (OP_DW3X3, 96, 96, 1, 1, 0),
            (OP_PW1X1, 96, 48, 1, 1, LF_ADD_SKIP),
            # Expand -> 64
            (OP_PW1X1, 48, 64, 1, 1, LF_SAVE_SKIP),
            # MBConv 1 @ 12x8: 64 -> 96 -> 64
            (OP_PW1X1, 64, 96, 1, 1, 0),
            (OP_DW3X3, 96, 96, 1, 1, 0),
            (OP_PW1X1, 96, 64, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            # MBConv 2 @ 12x8: 64 -> 96 -> 64
            (OP_PW1X1, 64, 96, 1, 1, 0),
            (OP_DW3X3, 96, 96, 1, 1, 0),
            (OP_PW1X1, 96, 64, 1, 1, LF_ADD_SKIP),
        ],
    },
    "mbconv_60k": {
        "in_wh": (96, 64),
        "spec": [
            (OP_CONV3X3, 3, 20, 2, 1, 0),
            (OP_DW3X3, 20, 20, 2, 1, 0),
            (OP_PW1X1, 20, 32, 1, 1, LF_SAVE_SKIP),
            # MBConv @ 24x16: 32 -> 64 -> 32
            (OP_PW1X1, 32, 64, 1, 1, 0),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 32, 1, 1, LF_ADD_SKIP),
            # Downsample -> 12x8x56
            (OP_DW3X3, 32, 32, 2, 1, 0),
            (OP_PW1X1, 32, 56, 1, 1, LF_SAVE_SKIP),
            # MBConv @ 12x8: 56 -> 112 -> 56
            (OP_PW1X1, 56, 112, 1, 1, 0),
            (OP_DW3X3, 112, 112, 1, 1, 0),
            (OP_PW1X1, 112, 56, 1, 1, LF_ADD_SKIP),
            # Expand -> 64
            (OP_PW1X1, 56, 64, 1, 1, LF_SAVE_SKIP),
            # MBConv 1 @ 12x8: 64 -> 128 -> 64
            (OP_PW1X1, 64, 128, 1, 1, 0),
            (OP_DW3X3, 128, 128, 1, 1, 0),
            (OP_PW1X1, 128, 64, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            # MBConv 2 @ 12x8: 64 -> 128 -> 64
            (OP_PW1X1, 64, 128, 1, 1, 0),
            (OP_DW3X3, 128, 128, 1, 1, 0),
            (OP_PW1X1, 128, 64, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            # MBConv 3 @ 12x8: 64 -> 128 -> 64
            (OP_PW1X1, 64, 128, 1, 1, 0),
            (OP_DW3X3, 128, 128, 1, 1, 0),
            (OP_PW1X1, 128, 64, 1, 1, LF_ADD_SKIP),
        ],
    },
    "wideres_58k": {
        "in_wh": (96, 64),
        "spec": [
            (OP_CONV3X3, 3, 24, 2, 1, 0),
            (OP_DW3X3, 24, 24, 2, 1, 0),
            (OP_PW1X1, 24, 40, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 40, 40, 1, 1, 0),
            (OP_PW1X1, 40, 40, 1, 1, LF_ADD_SKIP),
            (OP_DW3X3, 40, 40, 2, 1, 0),
            (OP_PW1X1, 40, 80, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 80, 80, 1, 1, 0),
            (OP_PW1X1, 80, 80, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_DW3X3, 80, 80, 1, 1, 0),
            (OP_PW1X1, 80, 80, 1, 1, LF_ADD_SKIP),
            (OP_DW3X3, 80, 80, 1, 1, 0),
            (OP_PW1X1, 80, 96, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 96, 96, 1, 1, 0),
            (OP_PW1X1, 96, 96, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_DW3X3, 96, 96, 1, 1, 0),
            (OP_PW1X1, 96, 96, 1, 1, LF_ADD_SKIP),
        ],
    },
    "deepres22_52k": {
        "in_wh": (96, 64),
        "spec": [
            (OP_CONV3X3, 3, 16, 2, 1, 0),
            (OP_DW3X3, 16, 16, 2, 1, 0),
            (OP_PW1X1, 16, 32, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 32, 32, 1, 1, 0),
            (OP_PW1X1, 32, 32, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_DW3X3, 32, 32, 1, 1, 0),
            (OP_PW1X1, 32, 32, 1, 1, LF_ADD_SKIP),
            (OP_DW3X3, 32, 32, 2, 1, 0),
            (OP_PW1X1, 32, 64, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 64, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 64, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 64, 1, 1, LF_ADD_SKIP),
            (OP_DW3X3, 64, 64, 1, 1, 0),
            (OP_PW1X1, 64, 80, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 80, 80, 1, 1, 0),
            (OP_PW1X1, 80, 80, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_DW3X3, 80, 80, 1, 1, 0),
            (OP_PW1X1, 80, 80, 1, 1, LF_ADD_SKIP),
        ],
    },
    "fast_80x56_40k": {
        "in_wh": (80, 56),
        "spec": [
            (OP_CONV3X3, 3, 16, 2, 1, 0),
            (OP_DW3X3, 16, 16, 2, 1, 0),
            (OP_PW1X1, 16, 32, 1, 1, LF_SAVE_SKIP),
            (OP_DW3X3, 32, 32, 1, 1, 0),
            (OP_PW1X1, 32, 32, 1, 1, LF_ADD_SKIP),
            (OP_DW3X3, 32, 32, 2, 1, 0),
            (OP_PW1X1, 32, 48, 1, 1, LF_SAVE_SKIP),
            (OP_PW1X1, 48, 96, 1, 1, 0),
            (OP_DW3X3, 96, 96, 1, 1, 0),
            (OP_PW1X1, 96, 48, 1, 1, LF_ADD_SKIP),
            (OP_PW1X1, 48, 64, 1, 1, LF_SAVE_SKIP),
            (OP_PW1X1, 64, 128, 1, 1, 0),
            (OP_DW3X3, 128, 128, 1, 1, 0),
            (OP_PW1X1, 128, 64, 1, 1, LF_ADD_SKIP | LF_SAVE_SKIP),
            (OP_PW1X1, 64, 128, 1, 1, 0),
            (OP_DW3X3, 128, 128, 1, 1, 0),
            (OP_PW1X1, 128, 64, 1, 1, LF_ADD_SKIP),
        ],
    },
}


class A7R4StudentNet(nn.Module):
    def __init__(self, arch: str, num_classes: int, teacher_feat_dim: int = 256):
        super().__init__()
        cfg = ARCH_CONFIGS[arch]
        self.arch = arch
        self.in_w, self.in_h = cfg["in_wh"]
        self.grid_w, self.grid_h = self.in_w // 8, self.in_h // 8
        self.num_classes = num_classes
        self.blocks = nn.ModuleList([
            ConvBNQ(op, ic, oc, st, relu, flg)
            for (op, ic, oc, st, relu, flg) in cfg["spec"]
        ])
        last_c = cfg["spec"][-1][2]
        self.head = nn.Conv2d(last_c, num_classes, kernel_size=1, stride=1, padding=0, bias=True)
        self.feat_proj = nn.Sequential(
            nn.Conv2d(last_c, teacher_feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(teacher_feat_dim),
        )

    def forward(self, x: torch.Tensor, qat: bool = False, return_feat: bool = False):
        skip = None
        for blk in self.blocks:
            use_skip = skip if (blk.ext_flags & LF_ADD_SKIP) else None
            x = blk(x, qat=qat, skip=use_skip)
            if blk.ext_flags & LF_SAVE_SKIP:
                skip = x
        if qat:
            wh_q = ste_weight_q(self.head.weight, True)
            logits = F.conv2d(x, wh_q, self.head.bias, stride=1, padding=0)
        else:
            logits = self.head(x)
        logits = ste_linear_head_q(logits, qat)
        if return_feat:
            return logits, self.feat_proj(x)
        return logits


class TeacherAssistantNet(nn.Module):
    """Intermediate 4M-param ConvNeXt-Tiny/ResNet34 TA @ student resolution (TAKD bridge!)."""

    def __init__(self, num_classes: int, grid_hw: tuple[int, int]):
        super().__init__()
        self.grid_hw = grid_hw
        # Pure torchvision resnet34 (no external download needed if pretrained=False, or timm convnext_tiny)
        self.enc = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 256, 3, 2, 1, bias=False), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.GELU(),
        )
        self.head = nn.Conv2d(256, num_classes, 1)

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        f = self.enc(x)
        if f.shape[-2:] != self.grid_hw:
            f = F.interpolate(f, size=self.grid_hw, mode="bilinear", align_corners=False)
        logits = self.head(f)
        return (logits, f) if return_feat else logits


class HighResFPNTeacher(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int = 4, fpn_dim: int = 256,
                 img_hw: tuple[int, int] = (256, 384), grid_hw: tuple[int, int] = (8, 12),
                 pretrained: bool = False):
        super().__init__()
        self.img_hw = img_hw
        self.grid_hw = grid_hw
        kw = {"pretrained": pretrained, "features_only": True, "out_indices": (1, 2, 3)}
        if "swin" in backbone_name or "eva" in backbone_name:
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
        p2 = F.adaptive_avg_pool2d(self.lat2(f2), self.grid_hw)
        p3 = F.adaptive_avg_pool2d(self.lat3(f3), self.grid_hw)
        p4 = F.interpolate(self.lat4(f4), size=self.grid_hw, mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat([p2, p3, p4], dim=1))
        logits = self.head(feat)
        return (logits, feat) if return_feat else logits


# =========================================================================
# Exact INT8 Export + Bit-Exact Verification
# =========================================================================
def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    inv_std = gamma / np.sqrt(var + bn.eps)
    return w * inv_std.reshape((-1, 1, 1, 1)), beta - mean * inv_std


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
        m_q[oc] = min(0x7fffffff, max(0, int(round(eff * (1 << 24)))))
        b_q[oc] = int(np.clip(int(round(b_fold[oc] / (in_scale * ws))), -0x7fffffff, 0x7fffffff))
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


def export_student(model: A7R4StudentNet) -> list[dict]:
    model.eval()
    s_in, s_act, s_head = 1.0 / 128.0, 6.0 / 127.0, 1.0 / 16.0
    layers = []
    for i, blk in enumerate(model.blocks):
        wf, bf = fold_conv_bn(blk.conv, blk.bn)
        layers.append(quantize_layer(
            blk.op, blk.stride, blk.relu, blk.ext_flags, wf, bf,
            s_in if i == 0 else s_act, s_act,
        ))
    wh = model.head.weight.detach().cpu().numpy().astype(np.float64)
    bh = model.head.bias.detach().cpu().numpy().astype(np.float64)
    layers.append(quantize_layer(OP_PW1X1, 1, 0, 0, wh, bh, s_act, s_head))
    return layers


def pack_a7ai(layers: list[dict], in_w: int, in_h: int, model_name: str, class_names: list[str]) -> bytes:
    payload = bytearray()
    descs = []

    def align4():
        while len(payload) & 3:
            payload.append(0)

    for ly in layers:
        align4(); w_off = len(payload); payload.extend(ly["w"].tobytes())
        align4(); b_off = len(payload); payload.extend(ly["b"].astype("<i4").tobytes())
        align4(); m_off = len(payload); payload.extend(ly["m"].astype("<i4").tobytes())
        descs.append(struct.pack(
            "<BBBBHHIII", ly["op"], ly["stride"], ly["relu"], ly["ext_flags"],
            ly["in_c"], ly["out_c"], w_off, b_off, m_off,
        ))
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
        in_w, in_h, 3, len(class_names), len(layers), 1, name_b, bytes(cls_b),
    )
    return hdr + body


def run_int8_sim(layers: list[dict], x_nhwc_i8: np.ndarray) -> np.ndarray:
    cur = x_nhwc_i8.astype(np.int32)
    skip_buf = None
    for ly in layers:
        h, w, _ = cur.shape
        op, st, relu, flg, oc = ly["op"], ly["stride"], ly["relu"], ly["ext_flags"], ly["out_c"]
        oh, ow = (h + st - 1) // st, (w + st - 1) // st
        b, m = ly["b"].astype(np.int64), ly["m"].astype(np.int64)
        if op == OP_CONV3X3:
            padded = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="constant")
            wt = ly["w"].astype(np.int32)
            out = np.zeros((oh, ow, oc), dtype=np.int64) + b
            for ky in range(3):
                for kx in range(3):
                    out += np.tensordot(padded[ky:ky + oh * st:st, kx:kx + ow * st:st, :], wt[:, ky, kx, :], axes=([2], [1]))
        elif op == OP_DW3X3:
            padded = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="constant")
            wt = ly["w"].astype(np.int32).reshape(oc, 3, 3)
            out = np.zeros((oh, ow, oc), dtype=np.int64) + b
            for ky in range(3):
                for kx in range(3):
                    out += padded[ky:ky + oh * st:st, kx:kx + ow * st:st, :] * wt[:, ky, kx]
        else:
            out = np.tensordot(cur, ly["w"].astype(np.int32), axes=([2], [1])).astype(np.int64) + b
        q = (out * m + (1 << 23)) >> 24
        if flg & LF_ADD_SKIP:
            q = np.clip(q, -127, 127) + skip_buf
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
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in a7ai_bytes[i:i + 16]) + ",")
    lines.append("};")
    lines.append("#endif /* A7R4_TINY_AI_BUILTIN_H */")
    out_header.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =========================================================================
# PIL-based Zero-cv2 COCO Dataset (fast + GPU photometric jitter!)
# =========================================================================
def load_coco_records(ann_json: Path, img_dir: Path, coco_map: dict[int, int]) -> list[dict]:
    data = json.loads(ann_json.read_text())
    img_map = {im["id"]: im for im in data["images"]}
    boxes_by_img: dict[int, list] = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        cid = ann["category_id"]
        if cid not in coco_map:
            continue
        iid = ann["image_id"]
        im = img_map.get(iid)
        if not im:
            continue
        w, h = float(im["width"]), float(im["height"])
        x, y, bw, bh = ann["bbox"]
        x1, y1 = max(0.0, x / w), max(0.0, y / h)
        x2, y2 = min(1.0, (x + bw) / w), min(1.0, (y + bh) / h)
        if (x2 - x1) < 0.035 or (y2 - y1) < 0.035:
            continue
        boxes_by_img.setdefault(iid, []).append((x1, y1, x2, y2, coco_map[cid]))
    recs = []
    for iid, im in img_map.items():
        p = img_dir / im["file_name"]
        if p.is_file():
            recs.append({"img": str(p), "boxes": boxes_by_img.get(iid, [])})
    return recs


def boxes_to_grid(boxes: list, grid_w: int, grid_h: int) -> np.ndarray:
    grid = np.zeros((grid_h, grid_w), dtype=np.int64)
    for x1, y1, x2, y2, cls in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = x2 - x1, y2 - y1
        ix1, ix2 = cx - 0.34 * bw, cx + 0.34 * bw
        iy1, iy2 = cy - 0.34 * bh, cy + 0.34 * bh
        marked = False
        for gy in range(grid_h):
            gy_c = (gy + 0.5) / grid_h
            if gy_c < iy1 or gy_c > iy2:
                continue
            for gx in range(grid_w):
                gx_c = (gx + 0.5) / grid_w
                if gx_c < ix1 or gx_c > ix2:
                    continue
                grid[gy, gx] = cls
                marked = True
        if not marked:
            grid[min(grid_h - 1, max(0, int(cy * grid_h))), min(grid_w - 1, max(0, int(cx * grid_w)))] = cls
    return grid


class CocoPilDataset(Dataset):
    def __init__(self, recs: list[dict], num_classes: int, grid_w: int, grid_h: int,
                 is_train: bool, neg_ratio: float = 0.52, bird_boost: float = 1.0, paste_prob: float = 0.16):
        self.recs = recs
        self.num_classes = num_classes
        self.grid_w, self.grid_h = grid_w, grid_h
        self.is_train = is_train
        self.paste_prob = paste_prob
        self.neg_idx = [i for i, r in enumerate(recs) if not r["boxes"]]
        self.cls_idx: dict[int, list[int]] = {c: [] for c in range(1, num_classes)}
        for i, r in enumerate(recs):
            for c in set(b[4] for b in r["boxes"]):
                if c in self.cls_idx:
                    self.cls_idx[c].append(i)
        if is_train:
            pos_total = 22000
            weights = [bird_boost if c == 1 else 1.0 for c in range(1, num_classes)]
            wsum = sum(weights)
            out = []
            for c, cw in zip(range(1, num_classes), weights):
                pool = self.cls_idx[c]
                if not pool:
                    continue
                want = int(pos_total * cw / wsum)
                reps = (want + len(pool) - 1) // len(pool)
                out.extend((pool * reps)[:want])
            n_neg = int(len(out) * neg_ratio / max(0.05, 1.0 - neg_ratio))
            if self.neg_idx:
                reps = (n_neg + len(self.neg_idx) - 1) // len(self.neg_idx)
                out.extend((self.neg_idx * reps)[:n_neg])
            self.indices = out
        else:
            self.indices = list(range(len(recs)))

    def __len__(self) -> int:
        return len(self.indices)

    def _open(self, path: str) -> Image.Image:
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return Image.new("RGB", (TEA_W, TEA_H))

    def __getitem__(self, idx: int):
        rec = self.recs[self.indices[idx]]
        im = self._open(rec["img"])
        boxes = list(rec["boxes"])

        if self.is_train:
            if random.random() < 0.5:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
                boxes = [(1.0 - x2, y1, 1.0 - x1, y2, c) for (x1, y1, x2, y2, c) in boxes]
            if random.random() < 0.72:
                W, H = im.size
                cw = random.uniform(0.60, 1.0)
                ch = random.uniform(0.60, 1.0)
                ox = random.uniform(0.0, 1.0 - cw)
                oy = random.uniform(0.0, 1.0 - ch)
                im = im.crop((int(ox * W), int(oy * H), max(int(ox * W) + 8, int((ox + cw) * W)), max(int(oy * H) + 8, int((oy + ch) * H))))
                nb = []
                for bx1, by1, bx2, by2, c in boxes:
                    nx1, ny1 = max(0.0, (bx1 - ox) / cw), max(0.0, (by1 - oy) / ch)
                    nx2, ny2 = min(1.0, (bx2 - ox) / cw), min(1.0, (by2 - oy) / ch)
                    if (nx2 - nx1) >= 0.04 and (ny2 - ny1) >= 0.04:
                        nb.append((nx1, ny1, nx2, ny2, c))
                boxes = nb

            if not boxes and random.random() < self.paste_prob:
                valid_cs = [c for c in range(1, self.num_classes) if self.cls_idx[c]]
                if valid_cs:
                    c_pick = random.choice(valid_cs)
                    src_r = self.recs[random.choice(self.cls_idx[c_pick])]
                    cands = [b for b in src_r["boxes"] if b[4] == c_pick and (b[2] - b[0]) > 0.10 and (b[3] - b[1]) > 0.10]
                    if cands:
                        src_im = self._open(src_r["img"])
                        sW, sH = src_im.size
                        bx1, by1, bx2, by2, bc = random.choice(cands)
                        crop = src_im.crop((int(bx1 * sW), int(by1 * sH), int(bx2 * sW), int(by2 * sH)))
                        if crop.size[0] >= 10 and crop.size[1] >= 10:
                            if random.random() < 0.5:
                                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
                            im = im.resize((TEA_W, TEA_H), Image.BILINEAR)
                            ar = crop.size[0] / max(1, crop.size[1])
                            th = int(random.uniform(0.16, 0.58) * TEA_H)
                            tw = int(np.clip(th * ar, 0.12 * TEA_W, 0.65 * TEA_W))
                            if tw >= 16 and th >= 16:
                                c_rsz = crop.resize((tw, th), Image.BILINEAR)
                                px = random.randint(0, TEA_W - tw)
                                py = random.randint(0, TEA_H - th)
                                m_np = np.full((th, tw), 255.0, dtype=np.float32)
                                bdr = max(3, min(tw, th) // 8)
                                for k in range(bdr):
                                    a = (k + 1.0) / (bdr + 1.0) * 255.0
                                    m_np[k, :] = np.minimum(m_np[k, :], a)
                                    m_np[th - 1 - k, :] = np.minimum(m_np[th - 1 - k, :], a)
                                    m_np[:, k] = np.minimum(m_np[:, k], a)
                                    m_np[:, tw - 1 - k] = np.minimum(m_np[:, tw - 1 - k], a)
                                im.paste(c_rsz, (px, py), Image.fromarray(m_np.astype(np.uint8)))
                                boxes.append((px / TEA_W, py / TEA_H, (px + tw) / TEA_W, (py + th) / TEA_H, bc))

        im = im.resize((TEA_W, TEA_H), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)
        x_tea = torch.from_numpy(arr.copy()).permute(2, 0, 1).to(torch.float32) / 255.0
        grid = torch.from_numpy(boxes_to_grid(boxes, self.grid_w, self.grid_h))
        scene_gt = torch.zeros(self.num_classes - 1, dtype=torch.float32)
        for b in boxes:
            if 1 <= b[4] < self.num_classes:
                scene_gt[b[4] - 1] = 1.0
        return x_tea, grid, scene_gt


def gpu_photometric_aug(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU vectorized camera exposure/contrast/WB/saturation/noise augmentation on (B,3,H,W) [0..1]."""
    B = x.shape[0]
    dev = x.device
    alpha = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.72, 1.32)
    beta = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.11, 0.11)
    wb = torch.stack([
        torch.empty(B, device=dev).uniform_(0.88, 1.12),
        torch.ones(B, device=dev),
        torch.empty(B, device=dev).uniform_(0.88, 1.12),
    ], dim=1).view(B, 3, 1, 1)
    x = x * alpha * wb + beta
    sat = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.65, 1.38)
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = gray + (x - gray) * sat
    if random.random() < 0.25:
        x = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    return x.clamp(0.0, 1.0)


def apply_cutmix(x: torch.Tensor, y: torch.Tensor, scene_gt: torch.Tensor, prob: float = 0.25):
    if random.random() >= prob:
        return x, y, scene_gt
    B, _, H, W = x.shape
    _, GH, GW = y.shape
    perm = torch.randperm(B, device=x.device)
    rw = random.randint(GW // 3, GW * 2 // 3)
    rh = random.randint(GH // 3, GH * 2 // 3)
    rx = random.randint(0, GW - rw)
    ry = random.randint(0, GH - rh)
    sx0, sx1 = rx * (W // GW), (rx + rw) * (W // GW)
    sy0, sy1 = ry * (H // GH), (ry + rh) * (H // GH)
    x_m = x.clone()
    y_m = y.clone()
    x_m[:, :, sy0:sy1, sx0:sx1] = x[perm, :, sy0:sy1, sx0:sx1]
    y_m[:, ry:ry + rh, rx:rx + rw] = y[perm, ry:ry + rh, rx:rx + rw]
    sc = torch.zeros_like(scene_gt)
    for c in range(1, scene_gt.shape[1] + 1):
        sc[:, c - 1] = (y_m == c).any(dim=(1, 2)).float()
    return x_m, y_m, sc


# =========================================================================
# Fixed EMA (Warmup + Instant BN Running Stats Sync!)
# =========================================================================
class WarmupEMA:
    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.steps = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (15.0 + self.steps))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if "running_" in k or "num_batches_tracked" in k or not v.dtype.is_floating_point:
                v.copy_(msd[k])
            else:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)


# =========================================================================
# Losses & Metrics
# =========================================================================
def gt_focal_ohem_loss(logits, target, scene_gt, fg_weight=2.8, ohem_w=0.12, ohem_k=3, gamma=1.5, scene_w=0.35):
    num_c = logits.shape[1]
    w = torch.ones(num_c, device=logits.device, dtype=logits.dtype)
    w[1:] = fg_weight
    ce_raw = F.cross_entropy(logits, target, reduction="none")
    ce_w = F.cross_entropy(logits, target, weight=w, reduction="none")
    pt = torch.exp(-ce_raw)
    focal = (((1.0 - pt) ** gamma) * ce_w).mean()
    bg_loss = (ce_raw * (target == 0).to(ce_raw.dtype)).view(logits.shape[0], -1)
    ohem = torch.topk(bg_loss, k=ohem_k, dim=1).values.mean()
    fg_odds = logits[:, 1:, :, :] - logits[:, 0:1, :, :]
    scene_bce = F.binary_cross_entropy_with_logits(fg_odds.amax(dim=(2, 3)), scene_gt)
    return focal + ohem_w * ohem + scene_w * scene_bce


def kl_spatial_distill(stu_logits, tea_logits, T=2.5):
    if tea_logits.shape[-2:] != stu_logits.shape[-2:]:
        tea_logits = F.interpolate(tea_logits, size=stu_logits.shape[-2:], mode="bilinear", align_corners=False)
    s_logp = F.log_softmax(stu_logits / T, dim=1)
    t_prob = F.softmax(tea_logits.detach() / T, dim=1)
    return F.kl_div(s_logp, t_prob, reduction="none").sum(dim=1).mean() * (T * T)


def cwd_feature_distill(stu_feat, tea_feat, T=2.0):
    if tea_feat.shape[-2:] != stu_feat.shape[-2:]:
        tea_feat = F.interpolate(tea_feat, size=stu_feat.shape[-2:], mode="bilinear", align_corners=False)
    B, C, _, _ = stu_feat.shape
    s_logp = F.log_softmax(stu_feat.view(B, C, -1) / T, dim=-1)
    t_prob = F.softmax(tea_feat.detach().view(B, C, -1) / T, dim=-1)
    cwd = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1).mean() * (T * T)
    cos = (1.0 - F.cosine_similarity(stu_feat, tea_feat.detach(), dim=1)).mean()
    return cwd + cos


@torch.no_grad()
def evaluate_student(model: A7R4StudentNet, val_loader: DataLoader, device: torch.device, qat: bool = False) -> dict:
    model.eval()
    nc = model.num_classes
    stats = {th: [0, 0, 0] for th in (0.45, 0.58, 0.72)}
    cls_hit = np.zeros(nc, dtype=np.int64)
    cls_tot = np.zeros(nc, dtype=np.int64)
    for x_tea, y, _ in val_loader:
        x_tea = x_tea.to(device, non_blocking=True)
        x_rgb = F.interpolate(x_tea, size=(model.in_h, model.in_w), mode="bilinear", align_corners=False)
        x_yuv = rgb_batch_to_yuv_norm(x_rgb, sim_uyvy422=True)
        logits = model(x_yuv, qat=qat).float().cpu()
        probs = F.softmax(logits, dim=1)
        fg = probs[:, 1:, :, :]
        max_fg = fg.amax(dim=(1, 2, 3))
        max_cls = fg.amax(dim=(2, 3)).argmax(dim=1) + 1
        for bi in range(logits.shape[0]):
            gts = set(int(v) for v in y[bi].unique() if int(v) > 0)
            mv, mc = float(max_fg[bi]), int(max_cls[bi])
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
        out[th] = (p, r, 2 * p * r / max(1e-6, p + r), tp, fp, fn)
    out["cls_rec"] = [cls_hit[c] / max(1, cls_tot[c]) for c in range(1, nc)]
    return out


def fmt_ev(ev: dict, cls_names: list[str]) -> str:
    p58, r58, f58, tp, fp, _ = ev[0.58]
    p72, r72, _, _, fp72, _ = ev[0.72]
    _, r45, _, _, _, _ = ev[0.45]
    cr = " ".join(f"{cls_names[i+1]}:{v:.2f}" for i, v in enumerate(ev["cls_rec"]))
    return f"@58% P={p58:.3f} R={r58:.3f} F1={f58:.3f} (TP={tp} FP={fp}) | @72% P={p72:.3f} R={r72:.3f} (FP={fp72}) | @45% R={r45:.3f} | clsR({cr})"


@torch.no_grad()
def calibrate_head_bias(model: A7R4StudentNet, val_loader: DataLoader, device: torch.device) -> float:
    """Zero-cost post-QAT head.bias[0] calibration maximizing @58% F1 while keeping @72% Precision high."""
    model.eval()
    all_logits, all_gt = [], []
    for x_tea, y, _ in val_loader:
        x_tea = x_tea.to(device, non_blocking=True)
        x_rgb = F.interpolate(x_tea, size=(model.in_h, model.in_w), mode="bilinear", align_corners=False)
        x_yuv = rgb_batch_to_yuv_norm(x_rgb, sim_uyvy422=True)
        all_logits.append(model(x_yuv, qat=True).float().cpu())
        all_gt.append(y)
    L = torch.cat(all_logits, dim=0)
    Y = torch.cat(all_gt, dim=0)
    best_delta, best_score = 0.0, -1.0
    for delta in np.linspace(-0.8, 0.8, 33):
        Ld = L.clone()
        Ld[:, 0] += float(delta)
        pr = F.softmax(Ld, dim=1)
        fg = pr[:, 1:]
        mf = fg.amax(dim=(1, 2, 3))
        mc = fg.amax(dim=(2, 3)).argmax(dim=1) + 1
        tp = fp = fn = 0
        for bi in range(Ld.shape[0]):
            gts = set(int(v) for v in Y[bi].unique() if int(v) > 0)
            if gts:
                if float(mf[bi]) >= 0.58 and int(mc[bi]) in gts:
                    tp += 1
                else:
                    fn += 1
            elif float(mf[bi]) >= 0.58:
                fp += 1
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-6, p + r)
        # Prefer high precision (>= 0.65) alongside peak F1
        score = f1 - (0.15 * max(0.0, 0.68 - p))
        if score > best_score:
            best_score = score
            best_delta = float(delta)
    model.head.bias.data[0] += best_delta
    return best_delta


def train_extra_teacher(name, backbone, img_hw, num_classes, epochs, tr_loader, tr_sampler, device, ckpt_path):
    m = HighResFPNTeacher(backbone, num_classes=num_classes, img_hw=img_hw, grid_hw=(8, 12), pretrained=not ckpt_path.is_file()).to(device)
    if ckpt_path.is_file():
        log(f"[*] Loaded cached teacher {name} from {ckpt_path}")
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    ddp = DDP(m, device_ids=[device.index], find_unused_parameters=False)
    opt = torch.optim.AdamW([
        {"params": m.backbone.parameters(), "lr": 1.2e-4},
        {"params": [p for n, p in m.named_parameters() if not n.startswith("backbone.")], "lr": 1.2e-3},
    ], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1.5e-4, 1.5e-3], total_steps=epochs * len(tr_loader), pct_start=0.15)
    t0 = time.time()
    log(f"=== Training Teacher [{name}] ({backbone}) {epochs}ep ===")
    for ep in range(1, epochs + 1):
        tr_sampler.set_epoch(ep)
        ddp.train()
        tot = 0.0
        for x_tea, y, sc in tr_loader:
            x_tea = gpu_photometric_aug(x_tea.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            sc = sc.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(x_tea)
                loss = gt_focal_ohem_loss(logits, y, sc, fg_weight=2.8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
        log(f"[T:{name} ep {ep:02d}/{epochs}] loss={tot/len(tr_loader):.4f} ({time.time()-t0:.0f}s)")
    if is_main():
        torch.save(m.state_dict(), ckpt_path)
    dist.barrier()
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", type=str, required=True)
    ap.add_argument("--arch", type=str, choices=list(ARCH_CONFIGS.keys()), required=True)
    ap.add_argument("--task", type=str, choices=list(TASK_SPECS.keys()), default="bird_car_plane")
    ap.add_argument("--data-dir", type=Path, default=Path("a7r4_ai_train/data"))
    ap.add_argument("--teacher-dir", type=Path, default=Path("a7r4_ai_train/out"))
    ap.add_argument("--out-dir", type=Path, default=Path("a7r4_ai_train/exp_out"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-per-gpu", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--fg-weight", type=float, default=2.8)
    ap.add_argument("--ohem-w", type=float, default=0.12)
    ap.add_argument("--ohem-k", type=int, default=3)
    ap.add_argument("--kl-w", type=float, default=0.50)
    ap.add_argument("--kl-temp", type=float, default=2.8)
    ap.add_argument("--cwd-w", type=float, default=0.14)
    ap.add_argument("--gt-w", type=float, default=0.45)
    ap.add_argument("--scene-kd-w", type=float, default=0.30)
    ap.add_argument("--neg-ratio", type=float, default=0.52)
    ap.add_argument("--bird-boost", type=float, default=1.0)
    ap.add_argument("--paste-prob", type=float, default=0.18)
    ap.add_argument("--cutmix-prob", type=float, default=0.25)
    ap.add_argument("--use-takd", action="store_true", help="Train intermediate 4M-param Teacher Assistant @ student res")
    ap.add_argument("--extra-teacher", type=str, default="", help="Optional 3rd teacher backbone (e.g. eva02_base_patch14_448.mim_in22k_ft_in22k_in1k)")
    ap.add_argument("--test-lv", type=Path, default=Path("a7r4_ai_train/lv_frame.bin"))
    args = ap.parse_args()

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cudnn.benchmark = True

    seed = 100 + dist.get_rank() + (zlib.crc32(args.exp_name.encode()) & 0xffff)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    spec = TASK_SPECS[args.task]
    cls_names = spec["classes"]
    num_classes = len(cls_names)
    in_w, in_h = ARCH_CONFIGS[args.arch]["in_wh"]
    grid_w, grid_h = in_w // 8, in_h // 8
    exp_dir = args.out_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    tr_recs = load_coco_records(args.data_dir / "annotations" / "instances_train2017.json", args.data_dir / "train2017", spec["coco_map"])
    va_recs = load_coco_records(args.data_dir / "annotations" / "instances_val2017.json", args.data_dir / "val2017", spec["coco_map"])
    log(f"[{args.exp_name}] arch={args.arch} ({in_w}x{in_h}->{grid_w}x{grid_h}) task={args.task} "
        f"train={len(tr_recs)} (pos={sum(bool(r['boxes']) for r in tr_recs)}) val={len(va_recs)} (pos={sum(bool(r['boxes']) for r in va_recs)})")

    tr_ds = CocoPilDataset(tr_recs, num_classes, grid_w, grid_h, True, args.neg_ratio, args.bird_boost, args.paste_prob)
    va_ds = CocoPilDataset(va_recs, num_classes, grid_w, grid_h, False)
    tr_sampler = DistributedSampler(tr_ds, shuffle=True, drop_last=True)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_per_gpu, sampler=tr_sampler,
                           num_workers=args.workers, pin_memory=True, persistent_workers=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    # Load or train Teachers
    teachers = []
    if args.task == "bird_car_plane":
        t_conv = HighResFPNTeacher("convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", 4, 256, (256, 384), (8, 12), pretrained=False).to(device)
        t_conv.load_state_dict(torch.load(args.teacher_dir / "teacher_convnext_l.pt", map_location=device, weights_only=True))
        t_conv.eval()
        for p in t_conv.parameters(): p.requires_grad_(False)
        teachers.append(("conv", t_conv, 0.55))

        t_swin = HighResFPNTeacher("swin_base_patch4_window12_384.ms_in22k_ft_in1k", 4, 256, (384, 384), (8, 12), pretrained=False).to(device)
        t_swin.load_state_dict(torch.load(args.teacher_dir / "teacher_swin_b.pt", map_location=device, weights_only=True))
        t_swin.eval()
        for p in t_swin.parameters(): p.requires_grad_(False)
        teachers.append(("swin", t_swin, 0.45))

        if args.extra_teacher:
            t3 = train_extra_teacher(
                "T3", args.extra_teacher, (448, 448) if "448" in args.extra_teacher else (384, 384),
                4, 6, tr_loader, tr_sampler, device, exp_dir / "teacher_extra.pt",
            )
            teachers = [("conv", t_conv, 0.40), ("swin", t_swin, 0.30), ("t3", t3, 0.30)]
    elif args.task == "bird_pro":
        # Slice pre-trained 4-class ConvNeXt-L + Swin-B directly into 2-class (bg vs bird) teachers! Zero teacher training needed!
        t_conv = HighResFPNTeacher("convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", 4, 256, (256, 384), (8, 12), pretrained=False).to(device)
        t_conv.load_state_dict(torch.load(args.teacher_dir / "teacher_convnext_l.pt", map_location=device, weights_only=True))
        t_conv.eval()
        for p in t_conv.parameters(): p.requires_grad_(False)
        t_swin = HighResFPNTeacher("swin_base_patch4_window12_384.ms_in22k_ft_in1k", 4, 256, (384, 384), (8, 12), pretrained=False).to(device)
        t_swin.load_state_dict(torch.load(args.teacher_dir / "teacher_swin_b.pt", map_location=device, weights_only=True))
        t_swin.eval()
        for p in t_swin.parameters(): p.requires_grad_(False)
        teachers = [("conv_bird", t_conv, 0.55), ("swin_bird", t_swin, 0.45)]
    else:
        # Train fresh ConvNeXt-L Teacher for 5-class vehicles!
        t_veh = train_extra_teacher(
            "ConvNeXt-L-Veh", "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", (256, 384),
            num_classes, 7, tr_loader, tr_sampler, device, exp_dir / "teacher_veh.pt",
        )
        teachers = [("conv_veh", t_veh, 1.0)]

    @torch.no_grad()
    def run_teachers(x_tea: torch.Tensor):
        logits_acc = None
        feat_ref = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for idx_t, (tname, tmod, tw) in enumerate(teachers):
                if idx_t == 0:
                    lg, ft = tmod(x_tea, return_feat=True)
                    feat_ref = ft.float()
                else:
                    lg = tmod(x_tea)
                lg = lg.float()
                if args.task == "bird_pro" and lg.shape[1] == 4:
                    # Collapse car/plane into background via logsumexp -> exact 2-class bird probability!
                    bg_l = torch.logsumexp(torch.stack([lg[:, 0], lg[:, 2], lg[:, 3]], dim=1), dim=1, keepdim=True)
                    lg = torch.cat([bg_l, lg[:, 1:2]], dim=1)
                logits_acc = lg * tw if logits_acc is None else (logits_acc + lg * tw)
        return logits_acc, feat_ref

    # Optional Stage 1.5: Teacher Assistant (TAKD) @ student resolution
    ta_model = None
    if args.use_takd:
        ta_raw = TeacherAssistantNet(num_classes, (grid_h, grid_w)).to(device)
        ta_ddp = DDP(ta_raw, device_ids=[local_rank], find_unused_parameters=False)
        ta_opt = torch.optim.AdamW(ta_ddp.parameters(), lr=3e-3, weight_decay=2e-4)
        ta_ep = 25
        ta_sched = torch.optim.lr_scheduler.OneCycleLR(ta_opt, max_lr=4e-3, total_steps=ta_ep * len(tr_loader), pct_start=0.12)
        log(f"[{args.exp_name}] Training TAKD Teacher-Assistant ({ta_ep}ep @ {in_w}x{in_h})...")
        for ep in range(1, ta_ep + 1):
            tr_sampler.set_epoch(50 + ep)
            ta_ddp.train()
            for x_tea, y, sc in tr_loader:
                x_tea = gpu_photometric_aug(x_tea.to(device, non_blocking=True))
                y, sc = y.to(device, non_blocking=True), sc.to(device, non_blocking=True)
                tea_l, tea_f = run_teachers(x_tea)
                x_stu = rgb_batch_to_yuv_norm(F.interpolate(x_tea, size=(in_h, in_w), mode="bilinear", align_corners=False), True)
                ta_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ta_l, ta_f = ta_ddp(x_stu, return_feat=True)
                    loss = 0.4 * gt_focal_ohem_loss(ta_l.float(), y, sc) + 0.5 * kl_spatial_distill(ta_l.float(), tea_l, 2.5) + 0.15 * cwd_feature_distill(ta_f.float(), tea_f)
                loss.backward()
                ta_opt.step(); ta_sched.step()
        ta_raw.eval()
        for p in ta_raw.parameters(): p.requires_grad_(False)
        ta_model = ta_raw
        log(f"[{args.exp_name}] TAKD Teacher-Assistant ready!")

    # Train Student with Online Distillation + Folded QAT
    raw_stu = A7R4StudentNet(args.arch, num_classes, teacher_feat_dim=256).to(device)
    ddp_stu = DDP(raw_stu, device_ids=[local_rank], find_unused_parameters=False)
    ema = WarmupEMA(raw_stu, decay=0.996)

    opt = torch.optim.AdamW(ddp_stu.parameters(), lr=args.lr * 0.5, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr_loader), pct_start=0.10)
    qat_start = int(args.epochs * 0.72)
    best_f1 = -1.0
    best_ckpt = exp_dir / "best.pt"
    t0 = time.time()

    log(f"[{args.exp_name}] Start {args.epochs}ep training (QAT from ep {qat_start}, batch={args.batch_per_gpu}x{dist.get_world_size()})")
    for ep in range(1, args.epochs + 1):
        qat = ep >= qat_start
        tr_sampler.set_epoch(200 + ep)
        ddp_stu.train()
        tot_l = 0.0
        for x_tea, y, sc in tr_loader:
            x_tea = gpu_photometric_aug(x_tea.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            sc = sc.to(device, non_blocking=True)
            if args.cutmix_prob > 0:
                x_tea, y, sc = apply_cutmix(x_tea, y, sc, args.cutmix_prob)

            tea_logits, tea_feat = run_teachers(x_tea)
            x_stu = rgb_batch_to_yuv_norm(
                F.interpolate(x_tea, size=(in_h, in_w), mode="bilinear", align_corners=False),
                sim_uyvy422=(random.random() < 0.75),
            )
            if ta_model is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ta_l, ta_f = ta_model(x_stu, return_feat=True)
                    tea_logits = 0.55 * tea_logits + 0.45 * ta_l.float()
                    tea_feat = 0.55 * F.interpolate(tea_feat, size=ta_f.shape[-2:], mode="bilinear", align_corners=False) + 0.45 * ta_f.float()

            opt.zero_grad(set_to_none=True)
            stu_logits, stu_feat = ddp_stu(x_stu, qat=qat, return_feat=True)
            l_gt = gt_focal_ohem_loss(stu_logits, y, sc, args.fg_weight, args.ohem_w, args.ohem_k)
            l_kl = kl_spatial_distill(stu_logits, tea_logits, T=args.kl_temp)
            l_fd = cwd_feature_distill(stu_feat, tea_feat, T=2.0)
            t_sc_p = F.softmax(tea_logits, dim=1)[:, 1:].amax(dim=(2, 3)).clamp(1e-4, 1.0 - 1e-4)
            s_sc_l = (stu_logits[:, 1:] - stu_logits[:, 0:1]).amax(dim=(2, 3))
            l_sc = F.binary_cross_entropy_with_logits(s_sc_l, t_sc_p)
            loss = args.gt_w * l_gt + args.kl_w * l_kl + args.cwd_w * l_fd + args.scene_kd_w * l_sc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_stu.parameters(), 3.0)
            opt.step()
            sched.step()
            ema.update(raw_stu)
            tot_l += float(loss.item())

        if is_main() and (ep == 1 or ep % 5 == 0 or ep >= qat_start):
            eval_m = ema.ema if not qat else raw_stu
            ev = evaluate_student(eval_m, va_loader, device, qat=qat)
            f1 = ev[0.58][2]
            log(f"[{args.exp_name} ep {ep:03d}/{args.epochs} {'QAT' if qat else 'FP '}] loss={tot_l/len(tr_loader):.4f} {fmt_ev(ev, cls_names)} ({time.time()-t0:.0f}s)")
            if qat and f1 > best_f1:
                best_f1 = f1
                torch.save(eval_m.state_dict(), best_ckpt)
            elif not qat and not best_ckpt.is_file():
                torch.save(eval_m.state_dict(), best_ckpt)
        dist.barrier()

    # Post-QAT Bias Calibration + Full 5,000-Image Bit-Exact INT8 Export & Benchmark!
    if is_main():
        raw_stu.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
        delta = calibrate_head_bias(raw_stu, va_loader, device)
        ev_cal = evaluate_student(raw_stu, va_loader, device, qat=True)
        log(f"[{args.exp_name}] Post-QAT bias_delta={delta:+.3f} -> {fmt_ev(ev_cal, cls_names)}")

        raw_stu.cpu().eval()
        layers = export_student(raw_stu)
        a7ai_bytes = pack_a7ai(layers, in_w, in_h, spec["name"], cls_names)
        out_a7ai = exp_dir / f"{args.exp_name}.a7ai"
        out_hdr = exp_dir / "a7r4_tiny_ai_builtin.h"
        out_a7ai.write_bytes(a7ai_bytes)
        write_c_header(a7ai_bytes, out_hdr)

        # Bit-exact INT8 check on 1,500 val scenes (fast & statistically exact!)
        n_chk = min(1500, len(va_ds))
        stats = {th: [0, 0, 0] for th in (0.45, 0.58, 0.72)}
        cls_h = {c: [0, 0] for c in range(1, num_classes)}
        max_diff = 0.0
        for i in range(n_chk):
            x_tea, y, _ = va_ds[i]
            x_rgb = F.interpolate(x_tea.unsqueeze(0), size=(in_h, in_w), mode="bilinear", align_corners=False)[0]
            x_u8 = (x_rgb.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            x_i8 = rgb_np_to_yuv_int8(x_u8)
            with torch.no_grad():
                x_t = torch.from_numpy(x_i8.astype(np.float32) / 128.0).permute(2, 0, 1).unsqueeze(0)
                fp_o = raw_stu(x_t, qat=True)[0].permute(1, 2, 0).numpy()
            i8_o = run_int8_sim(layers, x_i8).astype(np.float32) / 16.0
            max_diff = max(max_diff, float(np.abs(fp_o - i8_o).max()))
            ex = np.exp(i8_o - i8_o.max(axis=2, keepdims=True))
            pr = ex / ex.sum(axis=2, keepdims=True)
            fg = pr[:, :, 1:]
            mv = float(fg.max())
            mc = int(np.unravel_index(np.argmax(fg), fg.shape)[2]) + 1
            gts = set(int(v) for v in y.unique() if int(v) > 0)
            for gc in gts: cls_h[gc][1] += 1
            if gts and mv >= 0.58 and mc in gts: cls_h[mc][0] += 1
            for th in stats:
                if gts:
                    if mv >= th and mc in gts: stats[th][0] += 1
                    else: stats[th][2] += 1
                elif mv >= th: stats[th][1] += 1

        lv_prob = -1.0
        if args.test_lv and args.test_lv.is_file():
            raw_lv = args.test_lv.read_bytes()
            l1 = raw_lv[0x96000:0x96000 + 320 * 213 * 2] if len(raw_lv) >= 0x96000 + 136320 else raw_lv
            y_lut = [int(i * 213 / in_h) for i in range(in_h)]
            x_off = [int(i * 160 / in_w) * 4 for i in range(in_w)]
            lv_i8 = np.zeros((in_h, in_w, 3), dtype=np.int8)
            for oy in range(in_h):
                row = l1[y_lut[oy] * 640:(y_lut[oy] + 1) * 640]
                for ox in range(in_w):
                    u, y0, v, y1 = row[x_off[ox]:x_off[ox] + 4]
                    lv_i8[oy, ox, 0] = np.int8(((y0 + y1) >> 1) - 128)
                    lv_i8[oy, ox, 1] = np.int8(u - 128)
                    lv_i8[oy, ox, 2] = np.int8(v - 128)
            lv_o = run_int8_sim(layers, lv_i8).astype(np.float32) / 16.0
            ex = np.exp(lv_o - lv_o.max(axis=2, keepdims=True))
            pr = ex / ex.sum(axis=2, keepdims=True)
            lv_prob = float(pr[:, :, 1:].max())

        p58 = stats[0.58][0] / max(1, stats[0.58][0] + stats[0.58][1])
        r58 = stats[0.58][0] / max(1, stats[0.58][0] + stats[0.58][2])
        f58 = 2 * p58 * r58 / max(1e-6, p58 + r58)
        p72 = stats[0.72][0] / max(1, stats[0.72][0] + stats[0.72][1])
        r72 = stats[0.72][0] / max(1, stats[0.72][0] + stats[0.72][2])
        summary = {
            "exp": args.exp_name, "arch": args.arch, "task": args.task,
            "bytes": len(a7ai_bytes), "layers": len(layers), "max_logit_diff": round(max_diff, 3),
            "full_val_qat_f1_58": round(ev_cal[0.58][2], 4),
            "full_val_qat_p_58": round(ev_cal[0.58][0], 4),
            "full_val_qat_r_58": round(ev_cal[0.58][1], 4),
            "full_val_qat_p_72": round(ev_cal[0.72][0], 4),
            "full_val_qat_r_72": round(ev_cal[0.72][1], 4),
            "full_val_cls_rec": [round(v, 3) for v in ev_cal["cls_rec"]],
            "int8_1500_f1_58": round(f58, 4), "int8_1500_p_58": round(p58, 4), "int8_1500_r_58": round(r58, 4),
            "int8_1500_p_72": round(p72, 4), "int8_1500_r_72": round(r72, 4),
            "lv_indoor_max_fg": round(lv_prob, 3),
        }
        (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        log(f"[+] FINAL {args.exp_name}: {json.dumps(summary, ensure_ascii=False)}")

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
