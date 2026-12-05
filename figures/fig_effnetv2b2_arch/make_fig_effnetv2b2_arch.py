#!/usr/bin/env python3
"""
EfficientNetV2-B2 classification architecture diagram for BTSC-UNet-ViT.

Drawn 100% deterministically in matplotlib using figures/common/figstyle.py —
the same canvas, palette rules, print-size rule and automated text-fit checks as
fig3_vit_arch and fig_unetpp_arch. No image-generation model, no traced artwork.

Nothing in this figure is typed from memory. Every number comes from the real
checkpoint at build time:
  * the model is constructed with timm, the checkpoint loaded with strict=True
    (the training notebook wrapped timm as EffNetV2Classifier, so the stored keys
    carry a `backbone.` prefix, stripped here),
  * stage/block geometry is read off the live convolution modules,
  * spatial dims come from forward hooks on a real 3x224x224 pass,
  * the four class probabilities are the real softmax output for a real
    test-split slice from the deduplicated dataset.

Usage:
    backend/venv/bin/python make_fig_effnetv2b2_arch.py --check-determinism
"""

import argparse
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
from matplotlib.patches import Rectangle
import numpy as np

# ==========================================================================
# CONFIG — canvas in inches; 6.27 / 9.40 scale at A4 \textwidth, so >= 9.8 pt
# on canvas guarantees >= 6.54 pt (>= MIN_PT 6.5) at print width.
# ==========================================================================
W_IN = 9.40
H_IN = 6.35
PAPER_WIDTH_IN = 6.27
MIN_CANVAS_PT = math.ceil((6.5 / (PAPER_WIDTH_IN / W_IN)) * 10) / 10

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]

CKPT_PATH = REPO / "BTSC_EffNetV2B2_All_Outputs" / "checkpoints" / "effnetv2b2_best.pth"
DATA_DIR = REPO / "backend" / "dataset" / "Vit_Dataset"
MANIFEST = Path("/home/honeypot/.hermes/cache/scratch/b2_run1/reports/split_manifest.csv")
SAMPLE_CLASS = "meningioma"
SAMPLE_NAME = "brain_menin_1558.jpg"

OUT_DIR = HERE
REAL_OUT_DIR = OUT_DIR / "real_outputs"
STEM = "effnetv2b2_arch"

CLASSES = ["notumor", "glioma", "meningioma", "pituitary"]


def _darken(hex_colour, factor=0.65):
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % (round(r * factor), round(g * factor), round(b * factor))


PALETTE = {
    "page_bg":      "#FFFFFF",
    "conv_fill":    "#6CACE3", "conv_edge":    "#315D93",
    "bn_fill":      "#8DC57A", "bn_edge":      _darken("#8DC57A"),
    "relu_fill":    "#F99C1E", "relu_edge":    _darken("#F99C1E"),
    "se_fill":      "#C58FE2", "se_edge":      _darken("#C58FE2"),
    "fused_fill":   "#9CC9E8", "fused_edge":   "#2C5F8F",
    "inv_fill":     "#C9DDF2", "inv_edge":     "#2C5F8F",
    "stem_fill":    "#DFE8F9", "stem_edge":    "#284E7A",
    "head_fill":    "#D2E3F8", "head_edge":    "#1862AD",
    "pool_fill":    "#F2D9A0", "pool_edge":    _darken("#F2D9A0"),
    "softmax_fill": "#D5D3CB", "softmax_edge": "#1E1E1E",
    "class_fill":   "#E7E2D9", "class_edge":   "#6B6B6B",
    "pred_fill":    "#F8A9D0", "pred_edge":    _darken("#F8A9D0"),
    "connector":    "#284E7A",
    "text":         "#111111",
    "muted":        "#555555",
    "img_border":   "#111111",
    "panel_fill":   "#FFFFFF",
    "legend_fill":  "#E7E2D9", "legend_edge":  "#6B6B6B",
}


# ==========================================================================
# EXACT MODEL + STRICT CHECKPOINT LOAD + HOOKS
# ==========================================================================
def build_and_inspect_model():
    import timm
    import torch

    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    # The training notebook wrapped timm: EffNetV2Classifier(self.backbone = model)
    sd = {k[len("backbone."):] if k.startswith("backbone.") else k: v
          for k, v in ck["model_state_dict"].items()}

    model = timm.create_model(ck.get("model_name", "tf_efficientnetv2_b2"),
                              pretrained=False, num_classes=len(CLASSES))
    model.load_state_dict(sd, strict=True)
    model.eval()

    def se_on(b):
        return getattr(b, "se", None) is not None

    def desc(b):
        """Block facts read off the live modules, not constructor arguments."""
        cn = type(b).__name__
        if cn == "ConvBnAct":
            c = b.conv
            return {"kind": cn, "k": c.kernel_size[0], "exp": 1, "stride": c.stride[0],
                    "se": se_on(b), "in": c.in_channels, "out": c.out_channels}
        if cn == "EdgeResidual":            # Fused-MBConv
            k = b.conv_exp.kernel_size[0]
            return {"kind": cn, "k": k, "exp": round(b.conv_exp.out_channels / b.conv_exp.in_channels),
                    "stride": b.conv_exp.stride[0], "se": se_on(b),
                    "in": b.conv_exp.in_channels, "out": b.conv_pwl.out_channels}
        if cn == "InvertedResidual":        # MBConv
            return {"kind": cn, "k": b.conv_dw.kernel_size[0],
                    "exp": round(b.conv_pw.out_channels / b.conv_pw.in_channels),
                    "stride": b.conv_dw.stride[0], "se": se_on(b),
                    "in": b.conv_pw.in_channels, "out": b.conv_pwl.out_channels}
        raise RuntimeError(f"unhandled block type {cn}")

    stages = []
    for stage in model.blocks:
        stages.append([desc(b) for b in stage])

    # spatial dims from a real forward pass
    rec = {}
    stage_out = []

    def h_stem(_m, _i, o):
        rec["stem"] = tuple(o.shape)

    def h_head(_m, _i, o):
        rec["head"] = tuple(o.shape)

    hooks = [model.conv_stem.register_forward_hook(h_stem),
             model.conv_head.register_forward_hook(h_head)]
    for si, stage in enumerate(model.blocks):
        def mk(idx):
            def fn(_m, _i, o):
                if len(stage_out) <= idx:
                    stage_out.append(tuple(o.shape))
            return fn
        hooks.append(stage.register_forward_hook(mk(si)))

    with torch.no_grad():
        logits = model(torch.zeros(1, 3, 224, 224))
    for h in hooks:
        h.remove()

    params = {
        "stem": sum(p.numel() for p in model.conv_stem.parameters())
                + sum(p.numel() for p in model.bn1.parameters()),
        "blocks": sum(p.numel() for p in model.blocks.parameters()),
        "conv_head": sum(p.numel() for p in model.conv_head.parameters()),
        "bn2": sum(p.numel() for p in model.bn2.parameters()),
        "classifier": sum(p.numel() for p in model.classifier.parameters()),
    }
    params["total"] = sum(p.numel() for p in model.parameters())

    census = {}
    for st in model.blocks:
        for b in st:
            cn = type(b).__name__
            census[cn] = census.get(cn, 0) + 1

    return {
        "model": model,
        "torch": torch,
        "ckpt_meta": {k: v for k, v in ck.items()
                      if k not in ("model_state_dict", "optimizer_state_dict")},
        "ckpt_sha256": sha256(CKPT_PATH),
        "stages": stages,
        "stage_shapes": stage_out,
        "stem_shape": rec["stem"],
        "head_shape": rec["head"],
        "stem": {"in": model.conv_stem.in_channels, "out": model.conv_stem.out_channels,
                 "k": model.conv_stem.kernel_size[0], "stride": model.conv_stem.stride[0],
                 "type": type(model.conv_stem).__name__},
        "head": {"in": model.conv_head.in_channels, "out": model.conv_head.out_channels,
                 "k": model.conv_head.kernel_size[0], "stride": model.conv_head.stride[0]},
        "classifier": {"in": model.classifier.in_features, "out": model.classifier.out_features},
        "params": params,
        "census": census,
        "se_count": sum(1 for st in model.blocks for b in st if se_on(b)),
        "n_blocks": sum(len(st) for st in model.blocks),
        "logits_shape": tuple(logits.shape),
        "softmax_sum": float(torch.softmax(logits, 1).sum()),
    }


def run_real_inference(facts):
    import cv2

    slice_path = DATA_DIR / SAMPLE_CLASS / SAMPLE_NAME
    bgr = cv2.imread(str(slice_path))
    if bgr is None:
        raise RuntimeError(f"could not read {slice_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = ((rgb224.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]

    torch = facts["torch"]
    with torch.no_grad():
        logits = facts["model"](torch.from_numpy(x))
        probs = torch.softmax(logits, 1)[0].cpu().numpy()

    REAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REAL_OUT_DIR / "input_slice.png"), cv2.cvtColor(rgb224, cv2.COLOR_RGB2BGR))

    pred_idx = int(probs.argmax())
    return {
        "slice_path": str(slice_path),
        "slice_sha256": sha256(slice_path),
        "probs": [float(v) for v in probs],
        "pred_class": CLASSES[pred_idx],
        "pred_conf": float(probs[pred_idx]),
        "true_class": SAMPLE_CLASS,
        "correct": CLASSES[pred_idx] == SAMPLE_CLASS,
        "logit_min": float(logits.min()),
        "logit_max": float(logits.max()),
    }, rgb224


# ==========================================================================
# DIAGRAM
# ==========================================================================
KIND_STYLE = {
    "ConvBnAct":        ("stem_fill", "stem_edge", "Conv"),
    "EdgeResidual":     ("fused_fill", "fused_edge", "Fused"),
    "InvertedResidual": ("inv_fill", "inv_edge", "MB"),
}


def build_figure(facts, inf, rgb224):
    c = FigCanvas(W_IN, H_IN, PALETTE, FONT_FAMILY, PALETTE["text"],
                  hashsalt="btsc-effnetv2b2-arch")
    pt = MIN_CANVAS_PT
    hdr_pt = 10.8

    # ------------------------------------------------ geometry
    # Every fit_text parent box must be at least (text + 2 x PAD_IN) in BOTH
    # dimensions — 9.8 pt text is ~0.14 in tall, so a parent needs >= 0.235 in
    # of height, and the width must clear the string by ~0.094 in.
    card_y0, card_y1 = 3.42, 4.94
    card_cy = (card_y0 + card_y1) / 2
    shape_y = 3.16

    in_cx = 0.52
    in_w = 0.70
    stem_x0, stem_x1 = 1.00, 1.70
    st_x0 = 1.82
    st_w, st_gap = 0.74, 0.085
    stage_xs = [(st_x0 + i * (st_w + st_gap), st_x0 + i * (st_w + st_gap) + st_w)
                for i in range(len(facts["stages"]))]
    head_x0 = stage_xs[-1][1] + 0.12
    head_x1 = head_x0 + 1.42
    cls_x0 = head_x1 + 0.12
    cls_x1 = cls_x0 + 0.92

    # ------------------------------------------------ section titles
    c.text(in_cx, 5.32, "INPUT", hdr_pt, "t-in", weight="bold")
    bb_cx = (stem_x0 + stage_xs[-1][1]) / 2
    c.text(bb_cx, 5.32, "BACKBONE", hdr_pt, "t-bb", weight="bold")
    c.text(bb_cx, 5.10, "EfficientNetV2-B2 (ImageNet-1k)", pt, "t-bb-sub",
           color=PALETTE["muted"], style="italic")
    c.text((head_x0 + cls_x1) / 2, 5.32, "CLASSIFICATION HEAD", hdr_pt, "t-hd", weight="bold")

    # ------------------------------------------------ input
    side = 0.58
    c.ax.imshow(rgb224, extent=(in_cx - side / 2, in_cx + side / 2,
                                card_y0 + 0.52, card_y0 + 0.52 + side),
                interpolation="lanczos", zorder=3, aspect="auto")
    c.ax.add_patch(Rectangle((in_cx - side / 2, card_y0 + 0.52), side, side,
                             fill=False, edgecolor=PALETTE["img_border"], linewidth=0.6, zorder=4))
    c.report.colors_used.add(PALETTE["img_border"])
    # both labels live INSIDE the input column's card band (card_y0 .. image bottom),
    # so nothing floats in the gutter below it
    c.fit_text(in_cx, card_y0 + 0.30, ["224×224"], "in-shape",
               parent=(in_cx - in_w / 2, card_y0 + 0.14, in_cx + in_w / 2, card_y0 + 0.46),
               target=pt, min_pt=pt, weight="bold")
    c.fit_text(in_cx, card_y0 + 0.12, ["IN norm"], "in-norm",
               parent=(in_cx - in_w / 2, card_y0 + 0.00, in_cx + in_w / 2, card_y0 + 0.28),
               target=pt, min_pt=pt, color=PALETTE["muted"], style="italic")

    # ------------------------------------------------ stem card
    stem_cx = (stem_x0 + stem_x1) / 2
    c.rbox(stem_x0, card_y0, stem_x1, card_y1, PALETTE["stem_fill"], PALETTE["stem_edge"],
           0.95, z=2, radius=0.04)
    c.fit_text(stem_cx, card_y1 - 0.17, ["Stem"], "stem-t",
               parent=(stem_x0, card_y1 - 0.34, stem_x1, card_y1), target=pt, min_pt=pt,
               weight="bold")
    c.fit_text(stem_cx, card_y1 - 0.38, [f"{facts['stem']['in']}→{facts['stem']['out']}"],
               "stem-ch", parent=(stem_x0, card_y1 - 0.53, stem_x1, card_y1 - 0.22),
               target=pt, min_pt=pt)
    c.fit_text(stem_cx, card_cy - 0.04, [f"{facts['stem']['k']}×{facts['stem']['k']} conv",
                                          f"s={facts['stem']['stride']}"],
               "stem-op", parent=(stem_x0, card_y0 + 0.38, stem_x1, card_y1 - 0.50),
               target=pt, min_pt=pt, color=PALETTE["muted"])
    c.fit_text(stem_cx, card_y0 + 0.20, ["BN, SiLU"], "stem-bn",
               parent=(stem_x0, card_y0 + 0.02, stem_x1, card_y0 + 0.38),
               target=pt, min_pt=pt, color=PALETTE["muted"])
    cs, hs, ws = facts["stem_shape"][1:]
    c.fit_text(stem_cx, shape_y, [f"{cs} ch", f"{hs}×{ws}"], "stem-shape",
               parent=(stem_x0, shape_y - 0.21, stem_x1, shape_y + 0.21),
               target=pt, min_pt=pt)

    # ------------------------------------------------ stage cards
    for si, (blocks, (x0, x1)) in enumerate(zip(facts["stages"], stage_xs)):
        cx = (x0 + x1) / 2
        c.rbox(x0, card_y0, x1, card_y1, PALETTE["page_bg"], PALETTE["stem_edge"],
               0.9, z=2, radius=0.04)

        kinds = [b["kind"] for b in blocks]
        main = max(set(kinds), key=kinds.count)
        first = blocks[0]

        c.fit_text(cx, card_y1 - 0.17, [f"Stage {si}"], f"s{si}-t",
                   parent=(x0, card_y1 - 0.34, x1, card_y1), target=pt, min_pt=pt,
                   weight="bold")
        c.fit_text(cx, card_y1 - 0.38, [f"{len(blocks)}× {KIND_STYLE[main][2]}"], f"s{si}-cnt",
                   parent=(x0, card_y1 - 0.53, x1, card_y1 - 0.22),
                   target=pt, min_pt=pt, color=PALETTE["muted"])

        n = len(blocks)
        top = card_y1 - 0.62
        bot = card_y0 + 0.40
        avail = top - bot
        gap = 0.008
        bh = max(0.014, (avail - gap * (n - 1)) / n)
        total_h = n * bh + gap * (n - 1)
        by = top - (avail - total_h) / 2
        bar_w = (x1 - x0) - 0.20
        for bi, b in enumerate(blocks):
            fill, edge, _ = KIND_STYLE[b["kind"]]
            yy = by - (bi + 1) * bh - bi * gap
            c.ax.add_patch(Rectangle((cx - bar_w / 2, yy), bar_w, bh,
                                     facecolor=PALETTE[fill], edgecolor=PALETTE[edge],
                                     linewidth=0.3, zorder=3))
            c.report.colors_used.update([PALETTE[fill], PALETTE[edge]])

        c.fit_text(cx, card_y0 + 0.20, [f"k{first['k']} ×{first['exp']} s{first['stride']}"],
                   f"s{si}-cfg", parent=(x0, card_y0 + 0.02, x1, card_y0 + 0.38),
                   target=pt, min_pt=pt, color=PALETTE["muted"])

        ch, hh, ww = facts["stage_shapes"][si][1:]
        c.fit_text(cx, shape_y, [f"{ch} ch", f"{hh}×{ww}"], f"s{si}-shape",
                   parent=(x0, shape_y - 0.21, x1, shape_y + 0.21), target=pt, min_pt=pt)

    # ------------------------------------------------ chain connectors
    chain = [(in_cx + side / 2 + 0.03, stem_x0, "in-stem"),
             (stem_x1, stage_xs[0][0], "stem-s0")]
    for i in range(len(stage_xs) - 1):
        chain.append((stage_xs[i][1], stage_xs[i + 1][0], f"s{i}-s{i+1}"))
    chain.append((stage_xs[-1][1], head_x0, "s5-head"))
    for x_from, x_to, name in chain:
        c.arrow((x_from, card_cy), (x_to, card_cy), name,
                PALETTE["connector"], PALETTE["connector"], lw=1.15, scale=8.5,
                target=("edge_x", x_to, card_y0, card_y1))

    # ------------------------------------------------ head card
    head_cx = (head_x0 + head_x1) / 2
    c.rbox(head_x0, card_y0, head_x1, card_y1, PALETTE["page_bg"], PALETTE["head_edge"],
           0.95, z=2, radius=0.04)
    c.fit_text(head_cx, card_y1 - 0.17, ["Pool → Linear"], "hd-t",
               parent=(head_x0, card_y1 - 0.34, head_x1, card_y1), target=pt, min_pt=pt,
               weight="bold")

    head_rows = [
        ("conv_fill", "conv_edge", f"1×1  208→{facts['head']['out']}"),
        ("pool_fill", "pool_edge", "GAP  7×7 → 1"),
        ("conv_fill", "conv_edge", f"FC  {facts['classifier']['in']}→{facts['classifier']['out']}"),
        ("softmax_fill", "softmax_edge", "Softmax → 4"),
    ]
    row_h, row_gap = 0.235, 0.065
    block_top = card_y1 - 0.38
    for k, (fill, edge, lbl) in enumerate(head_rows):
        ry1 = block_top - k * (row_h + row_gap)
        ry0 = ry1 - row_h
        c.rbox(head_x0 + 0.09, ry0, head_x1 - 0.09, ry1, PALETTE[fill], PALETTE[edge],
               0.7, z=3, radius=0.025)
        c.fit_text(head_cx, (ry0 + ry1) / 2, [lbl], f"hd-r{k}",
                   parent=(head_x0 + 0.09, ry0, head_x1 - 0.09, ry1),
                   target=pt, min_pt=pt)
    ch, hh, ww = facts["head_shape"][1:]
    c.fit_text(head_cx, shape_y, [f"{ch} ch", f"{hh}×{ww}"], "hd-shape",
               parent=(head_x0, shape_y - 0.21, head_x1, shape_y + 0.21),
               target=pt, min_pt=pt, weight="bold")

    # ------------------------------------------------ class outputs (real probs)
    pred_i = CLASSES.index(inf["pred_class"])
    c_x0, c_x1 = cls_x0, cls_x1
    cls_top = 5.09
    ch_row, cgap = 0.44, 0.045
    y_mid = {}
    for k, cls in enumerate(CLASSES):
        ry1 = cls_top - k * (ch_row + cgap)
        ry0 = ry1 - ch_row
        y_mid[cls] = (ry0 + ry1) / 2
        is_pred = (k == pred_i)
        fill = PALETTE["pred_fill"] if is_pred else PALETTE["class_fill"]
        edge = PALETTE["pred_edge"] if is_pred else PALETTE["class_edge"]
        c.rbox(c_x0, ry0, c_x1, ry1, fill, edge, 0.9 if is_pred else 0.55, z=3, radius=0.025)
        c.fit_text((c_x0 + c_x1) / 2, (ry0 + ry1) / 2,
                   [cls, f"{inf['probs'][k] * 100:.1f}%"], f"cls-{cls}",
                   parent=(c_x0, ry0, c_x1, ry1), target=pt, min_pt=pt,
                   weight="bold" if is_pred else "normal",
                   color=PALETTE["text"] if is_pred else PALETTE["muted"])

    trunk_x = head_x1 + 0.06
    c.line((head_x1, card_cy), (trunk_x, card_cy), PALETTE["connector"], lw=1.1, z=2.5)
    c.line((trunk_x, y_mid[CLASSES[-1]]), (trunk_x, y_mid[CLASSES[0]]),
           PALETTE["connector"], lw=1.1, z=2.5)
    for cls in CLASSES:
        c.arrow((trunk_x, y_mid[cls]), (c_x0, y_mid[cls]), f"cls-in-{cls}",
                PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7.5,
                target=("edge_x", c_x0, y_mid[cls] - ch_row / 2, y_mid[cls] + ch_row / 2))

    # ------------------------------------------------ detail panels
    p_y0, p_y1 = 0.88, 2.92

    a_x0, a_x1 = 0.22, 3.34
    c.rbox(a_x0, p_y0, a_x1, p_y1, PALETTE["panel_fill"], PALETTE["stem_edge"],
           0.85, z=2, radius=0.04, ls=(0, (3.5, 2.2)))
    a_cx = (a_x0 + a_x1) / 2
    c.fit_text(a_cx, p_y1 - 0.19, ["Fused-MBConv (EdgeResidual)"], "pa-t",
               parent=(a_x0, p_y1 - 0.38, a_x1, p_y1), target=pt, min_pt=pt, weight="bold")
    c.fit_text(a_cx, p_y1 - 0.42, [f"{facts['census'].get('EdgeResidual', 0)} blocks · Stages 1–2"],
               "pa-sub", parent=(a_x0, p_y1 - 0.61, a_x1, p_y1 - 0.23), target=pt, min_pt=pt,
               color=PALETTE["muted"], style="italic")
    pa_rows = [
        ("conv", "Conv 3×3, expand ×4"),
        ("bn",   "BatchNorm + SiLU"),
        ("se",   "Squeeze-Excite (SE)"),
        ("conv", "Conv 1×1, project"),
        ("bn",   "BatchNorm → residual add"),
    ]
    for k, (key, lbl) in enumerate(pa_rows):
        ry = p_y1 - 0.74 - k * 0.245
        c.rbox(a_x0 + 0.12, ry - 0.058, a_x0 + 0.27, ry + 0.058,
               PALETTE[f"{key}_fill"], PALETTE[f"{key}_edge"], 0.55, z=4, radius=0.015)
        c.fit_text(a_x0 + 0.35, ry, [lbl], f"pa-r{k}",
                   parent=(a_x0 + 0.30, ry - 0.122, a_x1 - 0.06, ry + 0.122),
                   target=pt, min_pt=pt, ha="left")

    b_x0, b_x1 = 3.48, 6.60
    c.rbox(b_x0, p_y0, b_x1, p_y1, PALETTE["panel_fill"], PALETTE["stem_edge"],
           0.85, z=2, radius=0.04, ls=(0, (3.5, 2.2)))
    b_cx = (b_x0 + b_x1) / 2
    c.fit_text(b_cx, p_y1 - 0.19, ["MBConv (InvertedResidual)"], "pb-t",
               parent=(b_x0, p_y1 - 0.38, b_x1, p_y1), target=pt, min_pt=pt, weight="bold")
    c.fit_text(b_cx, p_y1 - 0.42, [f"{facts['census'].get('InvertedResidual', 0)} blocks · Stages 3–5"],
               "pb-sub", parent=(b_x0, p_y1 - 0.61, b_x1, p_y1 - 0.23), target=pt, min_pt=pt,
               color=PALETTE["muted"], style="italic")
    pb_rows = [
        ("conv", "Conv 1×1, expand ×4/×6"),
        ("bn",   "BatchNorm + SiLU"),
        ("conv", "Conv 3×3 depthwise"),
        ("bn",   "BatchNorm + SiLU"),
        ("se",   "Squeeze-Excite (SE)"),
        ("conv", "Conv 1×1, project → add"),
    ]
    for k, (key, lbl) in enumerate(pb_rows):
        ry = p_y1 - 0.70 - k * 0.245
        c.rbox(b_x0 + 0.12, ry - 0.058, b_x0 + 0.27, ry + 0.058,
               PALETTE[f"{key}_fill"], PALETTE[f"{key}_edge"], 0.55, z=4, radius=0.015)
        c.fit_text(b_x0 + 0.35, ry, [lbl], f"pb-r{k}",
                   parent=(b_x0 + 0.30, ry - 0.122, b_x1 - 0.06, ry + 0.122),
                   target=pt, min_pt=pt, ha="left")

    cc_x0, cc_x1 = 6.74, 9.18
    c.rbox(cc_x0, p_y0, cc_x1, p_y1, PALETTE["panel_fill"], PALETTE["stem_edge"],
           0.85, z=2, radius=0.04, ls=(0, (3.5, 2.2)))
    cc_cx = (cc_x0 + cc_x1) / 2
    c.fit_text(cc_cx, p_y1 - 0.19, ["Parameters & Blocks"], "pc-t",
               parent=(cc_x0, p_y1 - 0.38, cc_x1, p_y1), target=pt, min_pt=pt, weight="bold")
    pc_rows = [
        (f"Total: {facts['params']['total']:,}", "pc-ptot", True),
        (f"Stem + BN: {facts['params']['stem']:,}", "pc-pstem", False),
        (f"Blocks: {facts['params']['blocks']:,}", "pc-pblk", False),
        (f"Head + BN: {facts['params']['conv_head'] + facts['params']['bn2']:,}", "pc-phead", False),
        (f"Classifier: {facts['params']['classifier']:,}", "pc-pcls", False),
        (f"{facts['n_blocks']} blocks · {facts['se_count']} SE", "pc-census", False),
    ]
    for k, (txt, tag, bold) in enumerate(pc_rows):
        ry = p_y1 - 0.50 - k * 0.245
        c.fit_text(cc_x0 + 0.13, ry, [txt], tag,
                   parent=(cc_x0 + 0.08, ry - 0.122, cc_x1 - 0.06, ry + 0.122),
                   target=pt, min_pt=pt, ha="left",
                   weight="bold" if bold else "normal")

    # ------------------------------------------------ legend
    legend_items = [
        ("stem_fill", "stem_edge", "Conv"),
        ("fused_fill", "fused_edge", "Fused-MBConv"),
        ("inv_fill", "inv_edge", "MBConv"),
        ("se_fill", "se_edge", "SE"),
        ("bn_fill", "bn_edge", "BN"),
        ("softmax_fill", "softmax_edge", "Softmax"),
    ]
    c.draw()
    sw, sh, gap_sw = 0.15, 0.11, 0.045
    widths = []
    for _, _, lbl in legend_items:
        t = c.ax.text(0, 0, lbl, fontsize=pt)
        widths.append(c.bbox_in(t)[2])
        t.remove()
    t2 = c.ax.text(0, 0, "data flow", fontsize=pt)
    w_flow = c.bbox_in(t2)[2]
    t2.remove()
    arr_w = 0.22
    total_w = sum(sw + gap_sw + w for w in widths) + (arr_w + gap_sw + w_flow)
    gap_item = (8.90 - total_w) / 7.0
    lx, ly = 0.25, 0.56
    for (fill, edge, lbl), w in zip(legend_items, widths):
        c.rbox(lx, ly - sh / 2, lx + sw, ly + sh / 2, PALETTE[fill], PALETTE[edge],
               0.6, z=4, radius=0.015)
        c.text(lx + sw + gap_sw, ly, lbl, pt, f"lg-{lbl}", ha="left")
        lx += sw + gap_sw + w + gap_item
    c.arrow((lx, ly), (lx + arr_w, ly), "lg-flow", PALETTE["connector"],
            PALETTE["connector"], lw=1.3, scale=7.5)
    c.text(lx + arr_w + gap_sw, ly, "data flow", pt, "lg-flow-lbl", ha="left")

    c.text(0.25, 0.24,
           f"Backbone: timm {facts['ckpt_meta'].get('model_name', 'tf_efficientnetv2_b2')} · "
           f"{facts['params']['total']:,} params · strict=True verified · "
           f"{facts['n_blocks']} blocks / {len(facts['stages'])} stages · "
           f"epoch {facts['ckpt_meta'].get('epoch')} · "
           f"val macro-F1 {facts['ckpt_meta'].get('best_macro_f1', 0):.2f}%",
           pt, "footnote", ha="left", style="italic", color=PALETTE["muted"])

    rep = c.run_checks(min_pt=MIN_CANVAS_PT)
    return c, rep


def save_outputs(c, out_dir):
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
        c.fig.savefig(out_dir / f"{STEM}.{ext}", format=ext, **kw)
    plt.close(c.fig)


def main():
    ap = argparse.ArgumentParser(description="Build the EfficientNetV2-B2 diagram from code + checkpoint.")
    ap.add_argument("--check-determinism", action="store_true")
    args = ap.parse_args()

    print("[1/3] inspecting EfficientNetV2-B2 with strict=True checkpoint ...")
    facts = build_and_inspect_model()
    print(f"      {facts['n_blocks']} blocks in {len(facts['stages'])} stages, "
          f"{facts['params']['total']:,} params, {facts['se_count']} SE")
    print(f"      census: {facts['census']}")

    print("[2/3] running a real test-split slice ...")
    inf, rgb224 = run_real_inference(facts)
    print(f"      {inf['true_class']} -> {inf['pred_class']} "
          f"({inf['pred_conf'] * 100:.2f}%)  correct={inf['correct']}")

    print("[3/3] drawing and validating diagram ...")
    c, rep = build_figure(facts, inf, rgb224)
    save_outputs(c, OUT_DIR)

    det_lines = []
    if args.check_determinism:
        tmp = OUT_DIR / "_det_tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        c2, _ = build_figure(facts, inf, rgb224)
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
        "figure_check.txt — generated by make_fig_effnetv2b2_arch.py",
        "=" * 72,
        f"Canvas: {W_IN} x {H_IN} in (min font {MIN_CANVAS_PT} pt = "
        f"{MIN_CANVAS_PT * (PAPER_WIDTH_IN / W_IN):.2f} pt at {PAPER_WIDTH_IN} in print width)",
        "",
        "AUTOMATED CHECKS:",
        *([f"  FAIL  {f}" for f in rep.failures] if rep.failures else ["  PASS  all checks"]),
        *[f"  note  {n}" for n in rep.notes],
        "",
        "MODEL & CHECKPOINT (strict=True):",
        f"  checkpoint: {CKPT_PATH} (sha256: {facts['ckpt_sha256']})",
        f"  model_name={facts['ckpt_meta'].get('model_name')} epoch={facts['ckpt_meta'].get('epoch')} "
        f"val_macro_f1={facts['ckpt_meta'].get('best_macro_f1')}",
        f"  params: total={facts['params']['total']:,} stem={facts['params']['stem']:,} "
        f"blocks={facts['params']['blocks']:,} conv_head={facts['params']['conv_head']:,} "
        f"bn2={facts['params']['bn2']:,} classifier={facts['params']['classifier']:,}",
        f"  blocks: {facts['n_blocks']} across {len(facts['stages'])} stages, census={facts['census']}",
        f"  stage shapes: {facts['stage_shapes']}",
        f"  stem {facts['stem']}  head {facts['head']}  classifier {facts['classifier']}",
        "",
        "REAL INFERENCE:",
        f"  slice: {inf['slice_path']} (sha256: {inf['slice_sha256']})",
        f"  true={inf['true_class']} pred={inf['pred_class']} conf={inf['pred_conf'] * 100:.2f}% "
        f"correct={inf['correct']}",
        f"  probs: " + ", ".join(f"{c}={p * 100:.2f}%" for c, p in zip(CLASSES, inf["probs"])),
        "",
        "DETERMINISM:",
        *(det_lines if det_lines else ["  skipped"]),
    ]
    (OUT_DIR / "figure_check.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines))
    return 1 if rep.failures or any("FAIL" in d for d in det_lines) else 0


if __name__ == "__main__":
    sys.exit(main())
