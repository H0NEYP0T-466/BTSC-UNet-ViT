#!/usr/bin/env python3
"""
EffNetV2S-UNet++ (scSE) segmentation network architecture diagram for BTSC-UNet-ViT.

Drawn 100% deterministically in matplotlib using figures/common/figstyle.py.
No image-generation model, no traced artwork. The only raster pixels are the
real MRI slice (brain_glioma_0035.jpg) and the real predicted binary mask overlay
produced by loading the trained EffNetV2S-UNet++ checkpoint with strict=True.

Usage:
    backend/venv/bin/python make_fig_unetpp_arch.py --check-determinism
"""

import argparse
import collections
import math
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMON = HERE.parent / "common"
sys.path.insert(0, str(COMMON))

from figstyle import FigCanvas, PAD_IN, sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

# ==========================================================================
# CONFIG — canvas in inches; 6.27 / 9.20 = 0.6815 scale at A4 \textwidth,
# so >= 9.6 pt on canvas guarantees >= 6.54 pt (>= MIN_PT 6.5) at print width.
# ==========================================================================
W_IN = 9.40
H_IN = 6.05
PAPER_WIDTH_IN = 6.27
MIN_CANVAS_PT = math.ceil((6.5 / (PAPER_WIDTH_IN / W_IN)) * 10) / 10  # 9.8 pt

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]

BACKEND = REPO / "backend"
DATASET_DIR = BACKEND / "dataset" / "Vit_Dataset"
SAMPLE_CLASS_DIR = "giloma"
SAMPLE_FRONT = "brain_glioma_0035.jpg"
CKPT_PATH = REPO / "Unet++" / "effnetv2s_unetpp_best.zip"

OUT_DIR = HERE
REAL_OUT_DIR = OUT_DIR / "real_outputs"
STEM = "unetpp_arch"


def _darken(hex_colour, factor=0.65):
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % (round(r * factor), round(g * factor), round(b * factor))


PALETTE = {
    "page_bg":      "#FFFFFF",
    "conv_fill":    "#6CACE3", "conv_edge":    "#315D93",
    "bn_fill":      "#8DC57A", "bn_edge":      _darken("#8DC57A"),
    "relu_fill":    "#F99C1E", "relu_edge":    _darken("#F99C1E"),
    "scse_fill":    "#C58FE2", "scse_edge":    _darken("#C58FE2"),
    "up_fill":      "#F8A9D0", "up_edge":      _darken("#F8A9D0"),
    "cat_fill":     "#F9EB77", "cat_edge":     _darken("#F9EB77"),
    "enc_fill":     "#DFE8F9", "enc_edge":     "#284E7A",
    "dec_fill":     "#EDF4FC", "dec_edge":     "#284E7A",
    "bneck_fill":   "#D2E3F8", "bneck_edge":   "#1862AD",
    "skip":         "#70706E",
    "connector":    "#284E7A",
    "text":         "#111111",
    "muted":        "#555555",
    "img_border":   "#111111",
    "panel_fill":   "#FFFFFF",
}


# ==========================================================================
# EXACT MODEL DEFINITION + STRICT CHECKPOINT LOAD + FORWARD HOOKS
# ==========================================================================
def build_and_inspect_model():
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SCSEModule(nn.Module):
        def __init__(self, in_channels, reduction=16):
            super().__init__()
            self.cSE = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, max(1, in_channels // reduction), 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(1, in_channels // reduction), in_channels, 1),
                nn.Sigmoid(),
            )
            self.sSE = nn.Sequential(nn.Conv2d(in_channels, 1, 1), nn.Sigmoid())

        def forward(self, x):
            return x * self.cSE(x) + x * self.sSE(x)

    class Attention(nn.Module):
        def __init__(self, in_channels):
            super().__init__()
            self.attention = SCSEModule(in_channels)

        def forward(self, x):
            return self.attention(x)

    class Conv2dReLU(nn.Sequential):
        def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
            super().__init__(
                nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

    class DecoderBlock(nn.Module):
        def __init__(self, in_ch, skip_ch, out_ch):
            super().__init__()
            self.conv1 = Conv2dReLU(in_ch + skip_ch, out_ch, 3, 1)
            self.attention1 = Attention(in_ch + skip_ch)
            self.conv2 = Conv2dReLU(out_ch, out_ch, 3, 1)
            self.attention2 = Attention(out_ch)

        def forward(self, x, skip=None):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
                x = self.attention1(x)
            x = self.conv1(x)
            x = self.conv2(x)
            return self.attention2(x)

    class EffNetV2S_UNetPP(nn.Module):
        def __init__(self):
            super().__init__()
            enc = timm.create_model(
                "tf_efficientnetv2_s.in21k_ft_in1k", features_only=True, pretrained=False
            )
            self.encoder = nn.Module()
            self.encoder.model = enc
            self.decoder = nn.Module()
            self.decoder.blocks = nn.ModuleDict({
                "x_0_0": DecoderBlock(256, 160, 256),
                "x_1_1": DecoderBlock(160, 64, 64),
                "x_0_1": DecoderBlock(256, 64 + 64, 128),
                "x_2_2": DecoderBlock(64, 48, 48),
                "x_1_2": DecoderBlock(64, 48 * 2, 48),
                "x_0_2": DecoderBlock(128, 48 * 3, 64),
                "x_3_3": DecoderBlock(48, 24, 24),
                "x_2_3": DecoderBlock(48, 24 * 2, 24),
                "x_1_3": DecoderBlock(48, 24 * 3, 24),
                "x_0_3": DecoderBlock(64, 24 * 4, 32),
                "x_0_4": DecoderBlock(32, 0, 16),
            })
            self.segmentation_head = nn.Sequential(nn.Conv2d(16, 1, 3, padding=1))

        def forward(self, x):
            f0, f1, f2, f3, f4 = self.encoder.model(x)
            b = self.decoder.blocks
            x_0_0 = b["x_0_0"](f4, f3)
            x_1_1 = b["x_1_1"](f3, f2)
            x_0_1 = b["x_0_1"](x_0_0, torch.cat([f2, x_1_1], 1))
            x_2_2 = b["x_2_2"](f2, f1)
            x_1_2 = b["x_1_2"](x_1_1, torch.cat([f1, x_2_2], 1))
            x_0_2 = b["x_0_2"](x_0_1, torch.cat([f1, x_2_2, x_1_2], 1))
            x_3_3 = b["x_3_3"](f1, f0)
            x_2_3 = b["x_2_3"](x_2_2, torch.cat([f0, x_3_3], 1))
            x_1_3 = b["x_1_3"](x_1_2, torch.cat([f0, x_3_3, x_2_3], 1))
            x_0_3 = b["x_0_3"](x_0_2, torch.cat([f0, x_3_3, x_2_3, x_1_3], 1))
            x_0_4 = b["x_0_4"](x_0_3, None)
            return self.segmentation_head(x_0_4)

    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = EffNetV2S_UNetPP()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    dec_shapes = {}
    dec_inch = {}
    hooks = []
    for k, blk in model.decoder.blocks.items():
        def make_hook(name):
            def fn(_m, inp, out):
                # inp[0] is prev lower-level feature; inp[1] (optional) is skip concat
                in_c = blk_in_c = inp[0].shape[1] + (inp[1].shape[1] if len(inp) > 1 and inp[1] is not None else 0)
                dec_inch[name] = in_c
                dec_shapes[name] = tuple(out.shape[1:])
            return fn
        hooks.append(blk.register_forward_hook(make_hook(k)))

    head_rec = {}
    def head_hook(_m, inp, out):
        head_rec["in_shape"] = tuple(inp[0].shape[1:])
        head_rec["out_shape"] = tuple(out.shape[1:])
    hooks.append(model.segmentation_head.register_forward_hook(head_hook))

    with torch.no_grad():
        feats = model.encoder.model(torch.zeros(1, 3, 256, 256))
        out = model(torch.zeros(1, 3, 256, 256))
    for h in hooks:
        h.remove()

    enc_shapes = [tuple(f.shape[1:]) for f in feats]
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    head_params = sum(p.numel() for p in model.segmentation_head.parameters())
    total_params = sum(p.numel() for p in model.parameters())

    stage_blocks = [
        len(model.encoder.model.blocks[0]),
        len(model.encoder.model.blocks[1]),
        len(model.encoder.model.blocks[2]),
        len(model.encoder.model.blocks[3]) + len(model.encoder.model.blocks[4]),
        len(model.encoder.model.blocks[5]),
    ]

    return {
        "model": model,
        "torch": torch,
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "ckpt_meta": {k: ck[k] for k in ck if k != "model_state_dict"},
        "ckpt_sha256": sha256(CKPT_PATH),
        "enc_shapes": enc_shapes,
        "stage_blocks": stage_blocks,
        "dec_inch": dec_inch,
        "dec_shapes": dec_shapes,
        "head_in_ch": model.segmentation_head[0].in_channels,
        "head_out_ch": model.segmentation_head[0].out_channels,
        "head_k": model.segmentation_head[0].kernel_size[0],
        "head_p": model.segmentation_head[0].padding[0],
        "head_out_shape": tuple(out.shape[1:]),
        "params_total": total_params,
        "params_enc": enc_params,
        "params_dec": dec_params,
        "params_head": head_params,
    }


def run_real_inference(facts):
    import cv2
    slice_path = DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_FRONT
    rgb = cv2.cvtColor(cv2.imread(str(slice_path)), cv2.COLOR_BGR2RGB)
    rgb256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = ((rgb256.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
    torch = facts["torch"]
    with torch.no_grad():
        logits = facts["model"](torch.from_numpy(x))
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    mask = prob > 0.5

    REAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REAL_OUT_DIR / "input_slice.png"), cv2.cvtColor(rgb256, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(REAL_OUT_DIR / "probability.png"), (prob * 255).astype(np.uint8))
    cv2.imwrite(str(REAL_OUT_DIR / "predicted_mask.png"), mask.astype(np.uint8) * 255)
    return {
        "slice_path": str(slice_path),
        "slice_sha256": sha256(slice_path),
        "logit_min": float(logits.min()),
        "logit_max": float(logits.max()),
        "mask_pixels": int(mask.sum()),
        "mask_pct": float(mask.mean() * 100.0),
    }, rgb256, mask


# ==========================================================================
# DIAGRAM BUILDER
# ==========================================================================
def draw_curved_skip(c, p0, p1, rad, color, lw=1.1, z=2.5):
    arr = FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=7.5,
        linewidth=lw,
        facecolor=color,
        edgecolor=color,
        shrinkA=0,
        shrinkB=0,
        zorder=z,
    )
    c.ax.add_patch(arr)
    c.report.colors_used.add(color)


def draw_strip(c, x0, x1, y, h, keys, gap=0.008):
    n = len(keys)
    w = (x1 - x0 - gap * (n - 1)) / n
    for i, k in enumerate(keys):
        sx = x0 + i * (w + gap)
        c.ax.add_patch(Rectangle(
            (sx, y - h / 2), w, h,
            facecolor=c.palette[f"{k}_fill"],
            edgecolor=c.palette[f"{k}_edge"],
            linewidth=0.35, zorder=2.6,
        ))
        c.report.colors_used.update([c.palette[f"{k}_fill"], c.palette[f"{k}_edge"]])


def build_figure(facts, inf, rgb256, mask):
    c = FigCanvas(W_IN, H_IN, PALETTE, FONT_FAMILY, PALETTE["text"], hashsalt="btsc-unetpp-arch")
    pt = MIN_CANVAS_PT  # 9.8 pt on 9.40 in canvas -> 6.54 pt at 6.27 in print width
    hdr_pt = 10.8

    # ---- grid coordinates -----------------------------------------------
    row_h = 0.58
    row_pitch = 0.88
    r0_top = 5.26

    def row_y(r):
        top = r0_top - r * row_pitch
        return top - row_h, top, top - row_h / 2

    # Columns: Input | Enc(0) | Col1 | Col2 | Col3 | Col4(x_0_3) | Xfull | Head
    in_cx = 0.40
    enc_x0, enc_x1 = 1.06, 2.40
    dec_w = 1.05
    gap_x = 0.14
    c1_x0 = enc_x1 + gap_x
    col_xs = [
        (c1_x0 + k * (dec_w + gap_x), c1_x0 + k * (dec_w + gap_x) + dec_w)
        for k in range(4)
    ]
    x04_x0 = col_xs[3][1] + gap_x
    x04_x1 = x04_x0 + 0.92
    head_x0 = x04_x1 + gap_x
    head_x1 = head_x0 + 0.86

    # ---- stage titles ---------------------------------------------------
    c.text(in_cx, 5.84, "INPUT", hdr_pt, "st-in", weight="bold")
    c.text((enc_x0 + enc_x1) / 2, 5.84, "ENCODER", hdr_pt, "st-enc", weight="bold")
    c.text((enc_x0 + enc_x1) / 2, 5.62, "EfficientNetV2-S (pre)", pt, "st-enc-sub",
           color=PALETTE["muted"], style="italic")
    c.text((col_xs[0][0] + x04_x1) / 2, 5.84, "NESTED DENSE DECODER (U-Net++ + scSE)",
           hdr_pt, "st-dec", weight="bold")
    c.text((head_x0 + head_x1) / 2, 5.84, "HEAD", hdr_pt, "st-head", weight="bold")

    # ---- input MRI stack ------------------------------------------------
    g = rgb256[:, :, 0].astype(np.float32) / 255.0
    plane = np.dstack([g, g, g])
    side = 0.52
    bx, by = in_cx - side / 2 - 0.03, r0_top - row_h + 0.03
    for dx, dy in ((0.08, 0.08), (0.04, 0.04), (0.0, 0.0)):
        c.ax.imshow(plane, extent=(bx + dx, bx + dx + side, by + dy, by + dy + side),
                    interpolation="lanczos", zorder=3, aspect="auto")
        c.ax.add_patch(Rectangle((bx + dx, by + dy), side, side, fill=False,
                                 edgecolor=PALETTE["img_border"], linewidth=0.55, zorder=4))
        c.report.colors_used.add(PALETTE["img_border"])
    c.text(in_cx, 4.44, "3×256×256", pt, "in-shape", weight="bold")
    c.text(in_cx, 4.22, "RGB + INet", pt, "in-norm", color=PALETTE["muted"])

    # Conv stem arrow from Input into Encoder Stage 0
    _, _, r0_cy = row_y(0)
    c.arrow((bx + 0.08 + side + 0.02, r0_cy), (enc_x0, r0_cy), "in->enc0",
            PALETTE["connector"], PALETTE["connector"], lw=1.1, scale=8.5,
            target=("edge_x", enc_x0, r0_top - row_h, r0_top))
    c.text((bx + 0.08 + side + enc_x0) / 2 - 0.01, r0_cy + 0.20, "s=2", pt,
           "stem-s2", color=PALETTE["muted"], style="italic")

    # ---- encoder stages 0..4 --------------------------------------------
    enc_titles = [
        f"Stem+B0 ({facts['stage_blocks'][0]}×)",
        f"B1 EdgeRes ({facts['stage_blocks'][1]}×)",
        f"B2 EdgeRes ({facts['stage_blocks'][2]}×)",
        f"B3-4 InvRes ({facts['stage_blocks'][3]}×)",
        f"B5 Stage4 ({facts['stage_blocks'][4]}×)",
    ]
    enc_cx = (enc_x0 + enc_x1) / 2
    enc_boxes = {}
    for r in range(5):
        y0, y1, cy = row_y(r)
        is_bn = (r == 4)
        fill = PALETTE["bneck_fill"] if is_bn else PALETTE["enc_fill"]
        edge = PALETTE["bneck_edge"] if is_bn else PALETTE["enc_edge"]
        c.rbox(enc_x0, y0, enc_x1, y1, fill, edge, 1.3 if is_bn else 0.9, z=2, radius=0.04)
        ch, h, w = facts["enc_shapes"][r]
        c.fit_text(enc_cx, cy + 0.13, [enc_titles[r]], f"enc{r}-t",
                   parent=(enc_x0, y0, enc_x1, y1), target=pt, min_pt=pt, weight="bold")
        c.fit_text(enc_cx, cy - 0.12, [f"{ch} × {h} × {w}"], f"enc{r}-s",
                   parent=(enc_x0, y0, enc_x1, y1), target=pt, min_pt=pt)
        draw_strip(c, enc_x0 + 0.04, enc_x1 - 0.04, cy, 0.065, ["conv", "bn", "relu"])
        enc_boxes[r] = (enc_x0, y0, enc_x1, y1, enc_cx, cy)

        if r < 4:
            ny0, ny1, _ = row_y(r + 1)
            c.arrow((enc_cx, y0), (enc_cx, ny1), f"enc{r}->enc{r+1}",
                    PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=8,
                    target=("edge_y", ny1, enc_x0, enc_x1))
            c.text(enc_cx - 0.26, (y0 + ny1) / 2, "s=2 ↓", pt, f"enc-s{r}",
                   color=PALETTE["muted"], style="italic")

    # ---- nested decoder nodes (row, col) -> smp block name ---------------
    grid_map = {
        (0, 0): "x_3_3",
        (1, 0): "x_2_2",
        (2, 0): "x_1_1",
        (3, 0): "x_0_0",
        (0, 1): "x_2_3",
        (1, 1): "x_1_2",
        (2, 1): "x_0_1",
        (0, 2): "x_1_3",
        (1, 2): "x_0_2",
        (0, 3): "x_0_3",
    }
    disp_label = {
        "x_0_0": "X3,1", "x_1_1": "X2,1", "x_2_2": "X1,1", "x_3_3": "X0,1",
        "x_0_1": "X2,2", "x_1_2": "X1,2", "x_0_2": "X1,3",
        "x_2_3": "X0,2", "x_1_3": "X0,3", "x_0_3": "X0,4",
        "x_0_4": "Xfull",
    }
    node_boxes = {}
    dec_keys_seq = ["cat", "scse", "conv", "bn", "relu", "conv", "bn", "relu", "scse"]
    for (r, col), bname in grid_map.items():
        x0, x1 = col_xs[col]
        y0, y1, cy = row_y(r)
        cx = (x0 + x1) / 2
        c.rbox(x0, y0, x1, y1, PALETTE["dec_fill"], PALETTE["dec_edge"], 0.9, z=2, radius=0.04)
        in_c = facts["dec_inch"][bname]
        out_c, h, w = facts["dec_shapes"][bname]
        c.fit_text(cx, cy + 0.13, [f"{disp_label[bname]}:{in_c}→{out_c}"],
                   f"dec-{bname}-ch", parent=(x0, y0, x1, y1), target=pt, min_pt=pt, weight="bold")
        c.fit_text(cx, cy - 0.12, [f"{out_c}×{h}×{w}"], f"dec-{bname}-s",
                   parent=(x0, y0, x1, y1), target=pt, min_pt=pt)
        draw_strip(c, x0 + 0.03, x1 - 0.03, cy, 0.065, dec_keys_seq)
        node_boxes[(r, col)] = (x0, y0, x1, y1, cx, cy)

    # ---- full-res stage x_0_4 (256x256, stride 1 recovery, no enc skip) ---
    y0_0, y1_0, cy_0 = row_y(0)
    x04_cx = (x04_x0 + x04_x1) / 2
    c.rbox(x04_x0, y0_0, x04_x1, y1_0, PALETTE["dec_fill"], PALETTE["dec_edge"],
           1.0, z=2, radius=0.04)
    in04 = facts["dec_inch"]["x_0_4"]
    oc04, h04, w04 = facts["dec_shapes"]["x_0_4"]
    c.fit_text(x04_cx, cy_0 + 0.13, [f"Xfull:{in04}→{oc04}"], "dec-x04-ch",
               parent=(x04_x0, y0_0, x04_x1, y1_0), target=pt, min_pt=pt, weight="bold")
    c.fit_text(x04_cx, cy_0 - 0.12, [f"{oc04}×{h04}×{w04}"], "dec-x04-s",
               parent=(x04_x0, y0_0, x04_x1, y1_0), target=pt, min_pt=pt)
    draw_strip(c, x04_x0 + 0.03, x04_x1 - 0.03, cy_0, 0.065,
               ["up", "conv", "bn", "relu", "conv", "bn", "relu", "scse"])

    # Arrow x_0_3 -> x_0_4 (with 2x up indicator)
    c.arrow((col_xs[3][1], cy_0), (x04_x0, cy_0), "x03->x04",
            PALETTE["up_edge"], PALETTE["up_edge"], lw=1.2, scale=8.5,
            target=("edge_x", x04_x0, y0_0, y1_0))

    # ---- horizontal adjacent + long dense skip connections --------------
    for r in range(4):
        row_nodes = [enc_boxes[r]] + [node_boxes[(r, col)] for col in range(4 - r)]
        for i in range(len(row_nodes) - 1):
            ax1, acy = row_nodes[i][2], row_nodes[i][5]
            bx0 = row_nodes[i + 1][0]
            c.arrow((ax1, acy), (bx0, acy), f"hskip-r{r}-{i}",
                    PALETTE["skip"], PALETTE["skip"], lw=1.2, scale=7.5,
                    target=("edge_x", bx0, row_nodes[i + 1][1], row_nodes[i + 1][3]))
        for i in range(len(row_nodes)):
            for j in range(i + 2, len(row_nodes)):
                px0, py1 = row_nodes[i][4] + 0.08 * (j - i - 1), row_nodes[i][3]
                px1, py1_t = row_nodes[j][4] - 0.08 * (j - i - 1), row_nodes[j][3]
                rad = -0.17 if r > 0 else -0.12
                draw_curved_skip(c, (px0, py1), (px1, py1_t), rad, PALETTE["skip"], lw=0.85)

    # ---- diagonal 2x upsample connections --------------------------------
    diag_pairs = [
        (enc_boxes[4], node_boxes[(3, 0)], "up-e4->x00"),
        (enc_boxes[3], node_boxes[(2, 0)], "up-e3->x11"),
        (enc_boxes[2], node_boxes[(1, 0)], "up-e2->x22"),
        (enc_boxes[1], node_boxes[(0, 0)], "up-e1->x33"),
        (node_boxes[(3, 0)], node_boxes[(2, 1)], "up-x00->x01"),
        (node_boxes[(2, 0)], node_boxes[(1, 1)], "up-x11->x12"),
        (node_boxes[(1, 0)], node_boxes[(0, 1)], "up-x22->x23"),
        (node_boxes[(2, 1)], node_boxes[(1, 2)], "up-x01->x02"),
        (node_boxes[(1, 1)], node_boxes[(0, 2)], "up-x12->x13"),
        (node_boxes[(1, 2)], node_boxes[(0, 3)], "up-x02->x03"),
    ]
    for src, dst, tag in diag_pairs:
        sx, sy = src[2] - 0.08, src[3]
        dx, dy = dst[0] + 0.08, dst[1]
        c.arrow((sx, sy), (dx, dy), tag, PALETTE["up_edge"], PALETTE["up_edge"],
                lw=1.15, scale=8, target=("edge_y", dy, dst[0], dst[2]))

    # ---- output head + real predicted mask overlay -----------------------
    head_cx = (head_x0 + head_x1) / 2
    c.rbox(head_x0, y0_0, head_x1, y1_0, PALETTE["conv_fill"], PALETTE["conv_edge"],
           1.0, z=2, radius=0.04)
    c.fit_text(head_cx, cy_0 + 0.16,
               [f"Conv {facts['head_in_ch']}→{facts['head_out_ch']}"],
               "head-ch", parent=(head_x0, y0_0, head_x1, y1_0),
               target=pt, min_pt=pt, weight="bold")
    c.fit_text(head_cx, cy_0,
               [f"k={facts['head_k']}, p={facts['head_p']}"],
               "head-k", parent=(head_x0, y0_0, head_x1, y1_0),
               target=pt, min_pt=pt)
    c.fit_text(head_cx, cy_0 - 0.15, ["logits"], "head-log",
               parent=(head_x0, y0_0, head_x1, y1_0),
               target=pt, min_pt=pt, style="italic", color=PALETTE["muted"])
    c.arrow((x04_x1, cy_0), (head_x0, cy_0), "x04->head",
            PALETTE["connector"], PALETTE["connector"], lw=1.15, scale=8.5,
            target=("edge_x", head_x0, y0_0, y1_0))

    # Predicted mask inset directly below Head
    ms = 0.72
    mx0, my1 = head_cx - ms / 2, y0_0 - 0.42
    my0 = my1 - ms
    ov = rgb256.astype(np.float32) / 255.0
    ov[mask] = 0.35 * ov[mask] + 0.65 * np.array([1.0, 0.12, 0.12], dtype=np.float32)
    c.ax.imshow(ov, extent=(mx0, mx0 + ms, my0, my1), interpolation="lanczos",
                zorder=3, aspect="auto")
    c.ax.add_patch(Rectangle((mx0, my0), ms, ms, fill=False,
                             edgecolor=PALETTE["img_border"], linewidth=0.6, zorder=4))
    c.report.colors_used.add(PALETTE["img_border"])
    c.arrow((head_cx, y0_0), (head_cx, my1), "head->mask",
            PALETTE["connector"], PALETTE["connector"], lw=1.1, scale=8.5,
            target=("edge_y", my1, mx0, mx0 + ms))
    c.text(head_cx, my0 - 0.16, "Predicted mask", pt, "mask-lbl", weight="bold")
    c.text(head_cx, my0 - 0.36, "sigmoid, θ = 0.5", pt, "mask-thr", color=PALETTE["muted"])
    c.text(head_cx, my0 - 0.56, "1 × 256 × 256", pt, "mask-shp", color=PALETTE["muted"])

    # ---- two crisp detail panels in lower-right U-Net++ triangle space ---
    # Panel 1: Decoder Block detail
    p1_x0, p1_x1, p1_y0, p1_y1 = 3.70, 6.22, 0.90, 2.78
    c.rbox(p1_x0, p1_y0, p1_x1, p1_y1, PALETTE["panel_fill"], PALETTE["enc_edge"],
           0.85, z=2, radius=0.04, ls=(0, (3.5, 2.2)))
    c.fit_text((p1_x0 + p1_x1) / 2, p1_y1 - 0.16, ["Decoder Fusion Node"], "p1-title",
               parent=(p1_x0, p1_y0, p1_x1, p1_y1), target=pt, min_pt=pt, weight="bold")
    c.fit_text((p1_x0 + p1_x1) / 2, p1_y1 - 0.35, ["used across Xj,i blocks"], "p1-sub",
               parent=(p1_x0, p1_y0, p1_x1, p1_y1), target=pt, min_pt=pt,
               color=PALETTE["muted"], style="italic")
    p1_rows = [
        ("up",   "2× Nearest Upsample"),
        ("cat",  "Concat (dense skips)"),
        ("scse", "scSE Attention (1)"),
        ("conv", "Conv2d 3×3 · p=1 (no bias)"),
        ("bn",   "BatchNorm2d + ReLU"),
        ("conv", "Conv2d 3×3 → BN + ReLU"),
        ("scse", "scSE Attention (2)"),
    ]
    for k, (key, lbl) in enumerate(p1_rows):
        ry = p1_y1 - 0.59 - k * 0.195
        c.rbox(p1_x0 + 0.10, ry - 0.055, p1_x0 + 0.24, ry + 0.055,
               PALETTE[f"{key}_fill"], PALETTE[f"{key}_edge"], 0.55, z=4, radius=0.015)
        c.fit_text(p1_x0 + 0.31, ry, [lbl], f"p1-r{k}",
                   parent=(p1_x0, p1_y0, p1_x1, p1_y1), target=pt, min_pt=pt, ha="left")

    # Panel 2: scSE + Parameter Breakdown
    p2_x0, p2_x1, p2_y0, p2_y1 = 6.40, 9.24, 0.90, 2.78
    c.rbox(p2_x0, p2_y0, p2_x1, p2_y1, PALETTE["panel_fill"], PALETTE["enc_edge"],
           0.85, z=2, radius=0.04, ls=(0, (3.5, 2.2)))
    p2_cx = (p2_x0 + p2_x1) / 2
    c.fit_text(p2_cx, p2_y1 - 0.16, ["scSE Attention & Params"], "p2-title",
               parent=(p2_x0, p2_y0, p2_x1, p2_y1), target=pt, min_pt=pt, weight="bold")
    scse_lines = [
        ("cSE: GAP → FC(C/16) → ReLU → FC → σ", "p2-cse"),
        ("sSE: Conv1×1(C→1) → σ (spatial)", "p2-sse"),
        ("Out: X·cSE(X) + X·sSE(X)", "p2-out"),
        ("────────────────────────", "p2-sep"),
        (f"Total: {facts['params_total']:,} params", "p2-ptot"),
        (f"Encoder (V2-S): {facts['params_enc']:,}", "p2-penc"),
        (f"UNet++ Dec (scSE): {facts['params_dec']:,}", "p2-pdec"),
        (f"Head: {facts['params_head']:,} params", "p2-ph"),
    ]
    for k, (txt, tag) in enumerate(scse_lines):
        ry = p2_y1 - 0.40 - k * 0.185
        c.fit_text(p2_x0 + 0.12, ry, [txt], tag,
                   parent=(p2_x0, p2_y0, p2_x1, p2_y1), target=pt, min_pt=pt, ha="left",
                   weight="bold" if tag == "p2-ptot" else "normal",
                   color=PALETTE["muted"] if tag == "p2-sep" else PALETTE["text"])

    # ---- bottom legend (measured spacing) -------------------------------
    legend_items = [
        ("conv", "Conv2d"), ("bn", "BatchNorm"), ("relu", "ReLU"),
        ("scse", "scSE Attn"), ("up", "2× Upsample"), ("cat", "Concat"),
    ]
    c.draw()
    sw, sh, gap_sw = 0.16, 0.12, 0.05
    widths = []
    for _, lbl in legend_items:
        t = c.ax.text(0, 0, lbl, fontsize=pt)
        widths.append(c.bbox_in(t)[2])
        t.remove()
    t1 = c.ax.text(0, 0, "Dense Skip", fontsize=pt); w_sk = c.bbox_in(t1)[2]; t1.remove()
    t2 = c.ax.text(0, 0, "2× Diag Up", fontsize=pt); w_up = c.bbox_in(t2)[2]; t2.remove()
    arr_w = 0.24
    total_w = (sum(sw + gap_sw + w for w in widths)
               + (arr_w + gap_sw + w_sk) + (arr_w + gap_sw + w_up))
    gap_item = (8.90 - total_w) / 7.0
    lx = 0.25
    ly = 0.44
    for (key, lbl), w in zip(legend_items, widths):
        c.rbox(lx, ly - sh / 2, lx + sw, ly + sh / 2,
               PALETTE[f"{key}_fill"], PALETTE[f"{key}_edge"], 0.6, z=4, radius=0.015)
        c.text(lx + sw + gap_sw, ly, lbl, pt, f"lg-{key}", ha="left")
        lx += sw + gap_sw + w + gap_item
    c.arrow((lx, ly), (lx + arr_w, ly), "lg-skip-arr", PALETTE["skip"],
            PALETTE["skip"], lw=1.4, scale=7.5)
    c.text(lx + arr_w + gap_sw, ly, "Dense Skip", pt, "lg-skip-lbl", ha="left")
    lx += arr_w + gap_sw + w_sk + gap_item
    c.arrow((lx, ly), (lx + arr_w, ly), "lg-up-arr", PALETTE["up_edge"],
            PALETTE["up_edge"], lw=1.4, scale=7.5)
    c.text(lx + arr_w + gap_sw, ly, "2× Diag Up", pt, "lg-up-lbl", ha="left")

    c.text(0.25, 0.14,
           "Backbone: timm tf_efficientnetv2_s.in21k_ft_in1k · smp.UnetPlusPlus(scSE) · "
           f"{facts['params_total']:,} params · strict=True verified",
           pt, "footnote", ha="left", style="italic", color=PALETTE["muted"])

    rep = c.run_checks(min_pt=MIN_CANVAS_PT)
    return c, rep


def save_outputs(c, out_dir):
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
        c.fig.savefig(out_dir / f"{STEM}.{ext}", format=ext, **kw)
    plt.close(c.fig)


def main():
    ap = argparse.ArgumentParser(description="Build EffNetV2S-UNet++ diagram strictly from code + checkpoint.")
    ap.add_argument("--check-determinism", action="store_true")
    args = ap.parse_args()

    print("[1/3] inspecting EffNetV2S-UNet++ with strict=True checkpoint ...")
    facts = build_and_inspect_model()
    print(f"      total params: {facts['params_total']:,} "
          f"(enc {facts['params_enc']:,}, dec {facts['params_dec']:,}, head {facts['params_head']:,})")

    print("[2/3] running real slice inference ...")
    inf, rgb256, mask = run_real_inference(facts)
    print(f"      mask: {inf['mask_pixels']} px ({inf['mask_pct']:.2f}%)")

    print("[3/3] drawing and validating diagram ...")
    c, rep = build_figure(facts, inf, rgb256, mask)
    save_outputs(c, OUT_DIR)

    det_lines = []
    if args.check_determinism:
        tmp = OUT_DIR / "_det_tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        c2, _ = build_figure(facts, inf, rgb256, mask)
        save_outputs(c2, tmp)
        all_ok = True
        for ext in ("pdf", "svg", "png"):
            h1 = sha256(OUT_DIR / f"{STEM}.{ext}")
            h2 = sha256(tmp / f"{STEM}.{ext}")
            ok = h1 == h2
            all_ok &= ok
            det_lines.append(f"  {'PASS' if ok else 'FAIL'}  {STEM}.{ext}  {h1[:16]}")
        shutil.rmtree(tmp)
        print(f"      determinism identical: {all_ok}")

    report_lines = [
        "figure_check.txt — generated by make_fig_unetpp_arch.py",
        "=" * 72,
        f"Canvas: {W_IN} x {H_IN} in (min font {MIN_CANVAS_PT} pt = {MIN_CANVAS_PT * (PAPER_WIDTH_IN / W_IN):.2f} pt at {PAPER_WIDTH_IN} in print width)",
        "",
        "AUTOMATED CHECKS:",
        *([f"  FAIL  {f}" for f in rep.failures] if rep.failures else ["  PASS  all checks"]),
        *[f"  note  {n}" for n in rep.notes],
        "",
        "MODEL & CHECKPOINT (strict=True):",
        f"  checkpoint: {CKPT_PATH} (sha256: {facts['ckpt_sha256']})",
        f"  epoch={facts['ckpt_meta'].get('epoch')}, best_dice={facts['ckpt_meta'].get('best_dice')}",
        f"  params: total={facts['params_total']:,}, enc={facts['params_enc']:,}, dec={facts['params_dec']:,}, head={facts['params_head']:,}",
        f"  encoder stages: {facts['enc_shapes']}",
        f"  decoder nodes: { {k: (facts['dec_inch'][k], facts['dec_shapes'][k]) for k in sorted(facts['dec_shapes'])} }",
        "",
        "REAL INFERENCE:",
        f"  slice: {inf['slice_path']} (sha256: {inf['slice_sha256']})",
        f"  logits=[{inf['logit_min']:.3f}, {inf['logit_max']:.3f}], mask_px={inf['mask_pixels']} ({inf['mask_pct']:.2f}%)",
        "",
        "DETERMINISM:",
        *(det_lines if det_lines else ["  skipped"]),
    ]
    (OUT_DIR / "figure_check.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines))
    return 1 if rep.failures or any("FAIL" in d for d in det_lines) else 0


if __name__ == "__main__":
    sys.exit(main())
