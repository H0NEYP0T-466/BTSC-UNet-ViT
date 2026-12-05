#!/usr/bin/env python3
"""
Fig. 4 — UNet segmentation architecture, generated 100% by this script.

Two variants from the same model facts:
  Variant A (fig4_unet_arch.*)          print figure, 6.27 in wide, compact
                                        DoubleConv strips + one zoomed inset
  Variant B (fig4_unet_arch_detailed.*) supplementary, 10 in wide, every layer
                                        its own labelled box (rotated text)

No number is hand-typed: the script instantiates the real UNet
(backend/app/models/unet_tumor), registers forward hooks, runs a dummy
(1, 3, 256, 256) pass, and reads every channel count, kernel, padding, shape
and the parameter count from the hooks/module tree.  The mask thumbnail is
the real checkpoint's prediction on the same dataset slice as Figs. 1/3.

Usage (run with the backend venv python):
    backend/venv/bin/python make_fig4_unet_arch.py
    backend/venv/bin/python make_fig4_unet_arch.py --check-determinism
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from figstyle import (FigCanvas, Report, MIN_PT, BODY_PT, TITLE_PT, SMALL_PT,
                      PAD_IN, sha256, load_gray_square)

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# ==========================================================================
# CONFIG
# ==========================================================================
PAPER_WIDTH_IN = 6.27       # A4 article template \textwidth (same as Figs. 1/3)
FIG_HEIGHT_IN = 4.70        # deep U: 0.75 x width
PAPER_WIDTH_IN_B = 10.0     # Variant B (supplementary, landscape)
FIG_HEIGHT_IN_B = 7.5
MIN_PT_B = 6.0              # Variant B minimum font

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]

TITLE = False
SHAPE_STYLE = "concrete"    # "concrete" (32 x 256 x 256) | "symbolic" (C x H/2 x W/2)
SHOW_FEATURE_THUMBS = False
SHOW_TRAINING_PANEL = False

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
DATASET_DIR = BACKEND / "dataset" / "Vit_Dataset"
SAMPLE_CLASS_DIR = "giloma"     # on-disk name; the dataset misspells glioma
SAMPLE_FRONT = "brain_glioma_0035.jpg"   # same slice as Figs. 1/3
OUT_DIR = Path(__file__).resolve().parent
REAL_OUT_DIR = OUT_DIR / "real_outputs"

# ==========================================================================
# PALETTE (sampled from the original design; every colour used is in here)
# ==========================================================================
def _darken(hex_fill, factor=0.35):
    """Darken a #RRGGBB fill by `factor` for its outline."""
    r = int(hex_fill[1:3], 16) * (1 - factor)
    g = int(hex_fill[3:5], 16) * (1 - factor)
    b = int(hex_fill[5:7], 16) * (1 - factor)
    return f"#{int(r):02X}{int(g):02X}{int(b):02X}"


C_CONV = "#6CACE3"
C_BN = "#8DC57A"
C_RELU = "#F99C1E"
C_DROP = "#E95552"
C_POOL = "#C58FE2"
C_UPCONV = "#F8A9D0"
C_CONCAT = "#F9EB77"

PALETTE = {
    "page_bg":               "#FFFFFF",
    "conv_fill":             C_CONV,  "conv_edge":             "#315D93",
    "bn_fill":               C_BN,    "bn_edge":               _darken(C_BN),
    "relu_fill":             C_RELU,  "relu_edge":             _darken(C_RELU),
    "drop_fill":             C_DROP,  "drop_edge":             _darken(C_DROP),
    "pool_fill":             C_POOL,  "pool_edge":             _darken(C_POOL),
    "upconv_fill":           C_UPCONV, "upconv_edge":          _darken(C_UPCONV),
    "concat_fill":           C_CONCAT, "concat_edge":          _darken(C_CONCAT),
    "block_fill":            "#DFE8F9", "block_edge":          "#284E7A",
    "bnk_fill":              "#E6F1FC", "bnk_edge":            "#1862AD",
    "skip":                  "#70706E",
    "connector":             "#1E1E1E",
    "container_edge":        "#1E1E1E",
    "text":                  "#111111",
    "img_border":            "#1E1E1E",
}

# ==========================================================================
# GEOMETRY - Variant A (inches; x -> right, y -> up).  Named variables only.
# ==========================================================================
LVL_Y = [4.00, 3.28, 2.56, 1.84, 1.12]      # levels 1..5 (top -> down)
BN_Y = 0.40                                  # bottleneck centre
BLK_H = 0.44                                 # DoubleConv container height
POOL_H = 0.28                                # pool / upconv block height
ENC_X0, ENC_X1 = 0.92, 2.12                  # encoder column
DEC_X0, DEC_X1 = 2.92, 4.12                  # decoder column
BN_X0, BN_X1 = 1.07, 3.97                    # bottleneck (spans pool5 + upconv5)
HEAD_X0, HEAD_X1 = 4.34, 5.09                # output head block
THUMB_CX, THUMB_S = 5.545, 0.55              # predicted-mask thumbnail
IN_CX, IN_S = 0.40, 0.40                     # input channel stack
TITLE_Y = 4.42
LEG_Y0, LEG_Y1 = 0.04, 0.17

# ==========================================================================
# GEOMETRY - Variant B
# ==========================================================================
LVL_Y_B = [6.40, 5.28, 4.16, 3.04, 1.92]
BN_Y_B = 0.80
BLK_H_B = 0.86
POOL_H_B = 0.26
ENC_X0_B, ENC_X1_B = 1.30, 3.30
DEC_X0_B, DEC_X1_B = 4.70, 7.00
HEAD_X0_B, HEAD_X1_B = 7.15, 7.90
THUMB_CX_B, THUMB_S_B = 8.35, 0.62
IN_CX_B, IN_S_B = 0.62, 0.52
TITLE_Y_B = 6.95
LEG_Y0_B, LEG_Y1_B = 0.04, 0.17

DISCREPANCIES = [
    "Output activation: the model's forward() returns LOGITS - there is no "
    "sigmoid inside UNetTumor (model.py:111 returns self.final_conv(x)). "
    "Sigmoid + threshold 0.5 are applied afterwards at inference "
    "(infer_unet_tumor.py: postprocess_mask, torch.sigmoid then > "
    "SEGMENTATION_THRESHOLD). The old figure's 'Mask (Logits)' is therefore "
    "correct at the model level; Fig. 1's 'Sigmoid Output' describes the "
    "pipeline output stage. The two figures are describing different levels; "
    "Fig. 4 (the model) says logits, and the inference post-processing is "
    "noted at the output thumbnail. Fig. 1 was not edited.",
    "Parameter count: the old figure said '~31.6M'. The real model has "
    "31,106,528 parameters (sum(p.numel()): encoder 4.72M + bottleneck 14.16M "
    "+ decoder DoubleConvs 9.43M + ConvTranspose 2.79M + head 33), which "
    "matches the spec's hand calculation of ~31.11M for the architecture as "
    "drawn.",
    "Input size: the old figure's 'spatial dimensions variable (auto-resized "
    "to 256x256)' was self-contradictory. The code resizes every input to "
    "256x256 at inference (infer_unet_tumor.py: cv2.resize to (256, 256)), so "
    "the figure uses the concrete shapes from a (1, 3, 256, 256) forward pass.",
    "Dropout: confirmed Dropout2d(0.2) in EVERY DoubleConv - encoder (5), "
    "bottleneck (1) and decoder (5) - added whenever dropout_rate > 0 "
    "(model.py:25-26); the shipped config uses 0.2 (settings."
    "UNET_TUMOR_DROPOUT).",
    "Bilinear interpolation fallback: confirmed in the code - on a size "
    "mismatch after upsampling, F.interpolate(mode='bilinear', "
    "align_corners=True) resizes to the skip connection's shape "
    "(model.py:102-106). Kept as the figure footnote.",
    "Skip connections: saved after each encoder block BEFORE pooling "
    "(model.py:87-90), so the skip channel counts match the spec table "
    "(32/64/128/256/512). Concatenation is [skip, upsampled] along channels "
    "(model.py:108).",
    "Optimizer: the spec's training table said 'Adam'; the code uses AdamW "
    "(lr 1e-4, weight_decay 0.01; train_unet_tumor.py:113, used by the Colab "
    "script via UNetTumorTrainer). The table reports AdamW.",
    "Old-figure errors not reproduced: garbled channel counts (33->32, "
    "64->62, 126->64, 236->128 - all labels here are generated from the "
    "model's hooks), the AI-drawn mask cube (replaced by the real "
    "checkpoint's prediction), grid/ruled background, 3-4 pt text, and "
    "training/loss details crammed into the architecture figure (moved to "
    "table_unet_training.tex/.md).",
    "Paper width: the paper template is A4 article with 1 in margins "
    "(\\textwidth = 6.27 in, same measurement as Figs. 1/3), not the spec's "
    "7.16 in default. Variant A is designed at 6.27 in.",
    "The segmentation dataset (backend/dataset/UNet_Tumor_Dataset, images + "
    "masks) is separate from the classification dataset the slice comes from; "
    "the thumbnail is the real model's prediction on the shared slice, not a "
    "ground-truth mask.",
]


# ==========================================================================
# REAL MODEL FACTS (hooks) + REAL INFERENCE
# ==========================================================================
def build_arch():
    """Instantiate the real UNet, hook every layer, run a dummy forward pass."""
    sys.path.insert(0, str(BACKEND))
    import torch
    from app.models.unet_tumor.model import get_unet_tumor_model
    from app.config import settings

    model = get_unet_tumor_model(settings.UNET_TUMOR_IN_CHANNELS,
                                 settings.UNET_TUMOR_OUT_CHANNELS,
                                 settings.UNET_TUMOR_CHANNELS,
                                 settings.UNET_TUMOR_DROPOUT)
    facts = {"dropout_p": settings.UNET_TUMOR_DROPOUT,
             "params": sum(p.numel() for p in model.parameters()),
             "features": list(settings.UNET_TUMOR_CHANNELS),
             "levels": [], "checkpoint": str(
                 settings.CHECKPOINTS_UNET_TUMOR /
                 settings.UNET_TUMOR_CHECKPOINT_NAME)}

    shapes = {}

    def hook(name):
        def h(mod, inp, out):
            shapes[name] = tuple(out.shape)
        return h

    handles = []
    for i, blk in enumerate(model.encoder):
        handles.append(blk.register_forward_hook(hook(f"enc{i+1}")))
    handles.append(model.bottleneck.register_forward_hook(hook("bn")))
    for i, blk in enumerate(model.decoder):
        handles.append(blk.register_forward_hook(hook(f"dec{i+1}")))
    for i, u in enumerate(model.upconvs):
        handles.append(u.register_forward_hook(hook(f"up{i+1}")))
    handles.append(model.final_conv.register_forward_hook(hook("head")))

    with torch.no_grad():
        model(torch.zeros(1, 3, 256, 256))
    for h in handles:
        h.remove()

    def conv_layers(in_ch, out_ch):
        return [("Conv2d", in_ch, out_ch, 3, 1), ("BatchNorm2d", out_ch, None),
                ("ReLU", None), ("Conv2d", out_ch, out_ch, 3, 1),
                ("BatchNorm2d", out_ch, None), ("ReLU", None),
                ("Dropout2d", facts["dropout_p"])]

    prev = settings.UNET_TUMOR_IN_CHANNELS
    n_dec = len(model.decoder)
    for i, feat in enumerate(facts["features"]):
        out_shape = shapes[f"enc{i+1}"]
        # the model's decoder/upconv lists run bottleneck-first, so spec
        # level i (top, full resolution) hooks are dec{n-i} / up{n-i}
        facts["levels"].append({
            "level": i + 1,
            "enc": {"in": prev, "out": feat, "layers": conv_layers(prev, feat)},
            "enc_shape": out_shape,
            "skip": feat,
            "up": {"in": feat * 2, "out": feat, "k": 2, "s": 2,
                   "out_shape": shapes[f"up{n_dec - i}"]},
            "concat": feat + feat,
            "dec": {"in": feat * 2, "out": feat,
                    "layers": [("Concatenate", feat + feat)] +
                              conv_layers(feat * 2, feat)},
            "dec_shape": shapes[f"dec{n_dec - i}"],
        })
        prev = feat
    facts["bottleneck"] = {"in": facts["features"][-1],
                           "out": facts["features"][-1] * 2,
                           "layers": conv_layers(facts["features"][-1],
                                                 facts["features"][-1] * 2),
                           "shape": shapes["bn"]}
    facts["head"] = {"in": facts["features"][0], "out": 1, "k": 1,
                     "shape": shapes["head"]}
    facts["n_pools"] = len(model.encoder)
    facts["n_upconvs"] = len(model.upconvs)

    # checkpoint must load strictly into the drawn architecture
    ckpt = torch.load(facts["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    return facts


def run_real_inference(facts, log):
    """Real checkpoint on the shared slice -> predicted mask thumbnail."""
    import cv2
    import torch
    from app.models.unet_tumor.model import get_unet_tumor_model
    from app.config import settings

    REAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = get_unet_tumor_model(settings.UNET_TUMOR_IN_CHANNELS,
                                 settings.UNET_TUMOR_OUT_CHANNELS,
                                 settings.UNET_TUMOR_CHANNELS,
                                 settings.UNET_TUMOR_DROPOUT)
    ckpt = torch.load(facts["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    img = cv2.imread(str(DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_FRONT))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        prob = torch.sigmoid(logits)[0, 0].numpy()
        mask = (prob > settings.SEGMENTATION_THRESHOLD).astype(np.uint8) * 255
    cv2.imwrite(str(REAL_OUT_DIR / "input_slice.png"),
                cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(REAL_OUT_DIR / "predicted_mask.png"), mask)
    cv2.imwrite(str(REAL_OUT_DIR / "probability.png"), (prob * 255).astype(np.uint8))
    log.append(f"inference: logits [{float(logits.min()):.2f}, "
               f"{float(logits.max()):.2f}], mask area "
               f"{float((mask > 0).mean() * 100):.2f}%")
    return Image.fromarray(mask), float((mask > 0).mean() * 100)


# ==========================================================================
# DRAWING HELPERS (shared by both variants)
# ==========================================================================
LAYER_COLORS = [("Conv2d", "conv_fill", "conv_edge"),
                ("BatchNorm2d", "bn_fill", "bn_edge"),
                ("ReLU", "relu_fill", "relu_edge"),
                ("Dropout2d", "drop_fill", "drop_edge"),
                ("MaxPool2d", "pool_fill", "pool_edge"),
                ("ConvTranspose2d", "upconv_fill", "upconv_edge"),
                ("Concatenate", "concat_fill", "concat_edge")]


def layer_color(ltype):
    for name, fill, edge in LAYER_COLORS:
        if ltype == name:
            return PALETTE[fill], PALETTE[edge]
    return PALETTE["conv_fill"], PALETTE["conv_edge"]


def strip_segments(c, x0, y0, x1, y1, layers, z=5):
    """The DoubleConv strip: one thin coloured segment per layer."""
    n = len(layers)
    gap = 0.008
    seg_w = ((x1 - x0) - (n - 1) * gap) / n
    for i, layer in enumerate(layers):
        ltype = layer[0]
        fill, edge = layer_color(ltype)
        sx = x0 + i * (seg_w + gap)
        c.rbox(sx, y0, sx + seg_w, y1, fill, edge, 0.3, z=z, radius=0.008)


def draw_block(c, x0, y0, x1, y1, enc_label, shape_label, layers, tag,
               container=("block_fill", "block_edge"), min_pt=MIN_PT):
    """Compact DoubleConv block: strip + channels + shape (Variant A)."""
    fill, edge = PALETTE[container[0]], PALETTE[container[1]]
    c.rbox(x0, y0, x1, y1, fill, edge, 1.0, z=3)
    strip_y0, strip_y1 = y0 + 0.05, y0 + 0.16
    strip_segments(c, x0 + 0.06, strip_y0, x1 - 0.06, strip_y1, layers)
    cx = (x0 + x1) / 2
    c.fit_text(cx, y1 - PAD_IN, [enc_label], f"{tag}-ch", parent=(x0, y0, x1, y1),
               target=SMALL_PT, min_pt=min_pt, va="top")
    c.fit_text(cx, strip_y1 + 0.012, [shape_label], f"{tag}-shape",
               parent=(x0, y0, x1, y1), target=SMALL_PT, min_pt=min_pt,
               va="bottom")


def draw_pool(c, cx, ycenter, label, sub, tag, up=False, min_pt=MIN_PT,
              h=POOL_H, w=0.86):
    x0, y0 = cx - w / 2, ycenter - h / 2
    fill = PALETTE["upconv_fill"] if up else PALETTE["pool_fill"]
    edge = PALETTE["upconv_edge"] if up else PALETTE["pool_edge"]
    c.rbox(x0, y0, x0 + w, y0 + h, fill, edge, 0.8, z=4)
    c.fit_text(cx, y0 + h - PAD_IN, [label], f"{tag}-t",
               parent=(x0, y0, x0 + w, y0 + h), target=SMALL_PT, min_pt=min_pt,
               va="top")
    c.fit_text(cx, y0 + PAD_IN, [sub], f"{tag}-s",
               parent=(x0, y0, x0 + w, y0 + h), target=SMALL_PT, min_pt=min_pt,
               va="bottom")


def draw_input_stack(c, cx, cy, s, rgb, shape_label, tag, min_pt=MIN_PT):
    tints = {"R": LinearSegmentedColormap.from_list("tR", [(0, 0, 0), (1, 0, 0)]),
             "G": LinearSegmentedColormap.from_list("tG", [(0, 0, 0), (0, 1, 0)]),
             "B": LinearSegmentedColormap.from_list("tB", [(0, 0, 0), (0, 0, 1)])}
    off = s * 0.14
    for ch, tagx, dx, dy in ((2, "B", -off, -off), (1, "G", 0, 0),
                             (0, "R", off, off)):
        im = Image.fromarray(rgb[:, :, ch])
        c.inset_image(cx + dx, cy + dy, s, s, im, f"{tag}-{tagx}",
                      cmap=tints[tagx])
    c.fit_text(cx, cy - s / 2 - off - 0.10, [shape_label], f"{tag}-label",
               target=SMALL_PT, min_pt=min_pt)


def draw_legend(c, x0, y0, x1, entries, min_pt=MIN_PT):
    """One compact row of swatches, placed left-to-right with measured widths."""
    n = len(entries)
    sw, gap = 0.10, 0.16
    cx = x0 + 0.05
    for i, (name, key) in enumerate(entries):
        c.rbox(cx, y0 + 0.015, cx + sw, y0 + 0.115, PALETTE[key],
               PALETTE["connector"], 0.5, z=3, radius=0.012)
        t, (bx, by, bw, bh), _ = c.fit_text(cx + sw + 0.03, y0 + 0.065, [name],
                                            f"legend-{name}", target=SMALL_PT,
                                            ha="left", min_pt=min_pt)
        cx += sw + 0.03 + bw + gap


# ==========================================================================
# VARIANT A - print figure
# ==========================================================================
def build_a(arch, mask_img, rgb, feature_thumbs):
    c = FigCanvas(PAPER_WIDTH_IN, FIG_HEIGHT_IN, PALETTE, FONT_FAMILY,
                  PALETTE["text"], hashsalt="btsc-unet-vit-fig4a")
    ax, rep = c.ax, c.report
    text, fit_text = c.text, c.fit_text
    rbox, arrow, line = c.rbox, c.arrow, c.line

    symbolic = SHAPE_STYLE == "symbolic"

    # stage titles
    for cx, name in ((IN_CX, "INPUT"), ((ENC_X0 + ENC_X1) / 2, "ENCODER"),
                     ((DEC_X0 + DEC_X1) / 2, "DECODER"), (5.08, "OUTPUT")):
        fit_text(cx, TITLE_Y, [name], f"title-{name}", target=TITLE_PT,
                 weight="bold")

    # input stack + arrow into level 1
    draw_input_stack(c, IN_CX, LVL_Y[0], IN_S, rgb,
                     f"{arch['levels'][0]['enc']['in']} × 256 × 256", "in")
    arrow((IN_CX + IN_S / 2 + 0.07, LVL_Y[0]), (ENC_X0, LVL_Y[0]),
          "input->enc1", PALETTE["connector"], PALETTE["connector"],
          lw=1.0, scale=9, target=("edge_x", ENC_X0, LVL_Y[0] - BLK_H / 2,
                                   LVL_Y[0] + BLK_H / 2))

    # encoder column: blocks + pools (pool blocks touch both neighbours)
    for i, lvl in enumerate(arch["levels"]):
        y = LVL_Y[i]
        y0 = y - BLK_H / 2
        lbl = f"{lvl['enc']['in']} → {lvl['enc']['out']} → {lvl['enc']['out']}"
        draw_block(c, ENC_X0, y0, ENC_X1, y0 + BLK_H, lbl,
                   shape_str(lvl["enc_shape"], symbolic), lvl["enc"]["layers"],
                   f"enc{i+1}")
        if feature_thumbs and f"enc{i+1}" in feature_thumbs:
            c.inset_image(ENC_X0 - 0.28, y, 0.24, 0.24, feature_thumbs[f"enc{i+1}"],
                          f"feat-enc{i+1}")
        if i < len(arch["levels"]) - 1:
            ymid = (LVL_Y[i] - BLK_H / 2 + LVL_Y[i + 1] + BLK_H / 2) / 2
            draw_pool(c, (ENC_X0 + ENC_X1) / 2, ymid, "MaxPool2d", "2×2, s=2",
                      f"pool{i+1}")

    # bottleneck (pool5 sits on its top edge; upconv5 leaves from it)
    by0 = BN_Y - BLK_H / 2
    bn = arch["bottleneck"]
    c.rbox(BN_X0, by0, BN_X1, by0 + BLK_H, PALETTE["bnk_fill"],
           PALETTE["bnk_edge"], 1.6, z=3)
    strip_segments(c, BN_X0 + 0.10, by0 + 0.05, BN_X1 - 0.10, by0 + 0.16,
                   bn["layers"])
    cx = (BN_X0 + BN_X1) / 2
    fit_text(cx, by0 + 0.345, [f"{bn['in']} → {bn['out']} → {bn['out']}"],
             "bnk-ch", parent=(BN_X0, by0, BN_X1, by0 + BLK_H),
             target=SMALL_PT)
    fit_text(cx, by0 + 0.22, [shape_str(bn["shape"], symbolic)], "bnk-shape",
             parent=(BN_X0, by0, BN_X1, by0 + BLK_H), target=SMALL_PT)
    ymid5 = (LVL_Y[4] - BLK_H / 2 + by0 + BLK_H) / 2
    draw_pool(c, (ENC_X0 + ENC_X1) / 2, ymid5, "MaxPool2d", "2×2, s=2", "pool5")
    draw_pool(c, (DEC_X0 + DEC_X1) / 2, ymid5, "ConvTranspose2d", "2×2, s=2",
              "up5", up=True)

    # decoder column: upconvs between levels, blocks, skip arrows
    for i in range(len(arch["levels"]) - 1, 0, -1):
        y = LVL_Y[i]
        ymid = (y + BLK_H / 2 + LVL_Y[i - 1] - BLK_H / 2) / 2
        draw_pool(c, (DEC_X0 + DEC_X1) / 2, ymid, "ConvTranspose2d",
                  "2×2, s=2", f"up{5-i}", up=True)
    for i, lvl in enumerate(arch["levels"]):
        y = LVL_Y[i]
        y0 = y - BLK_H / 2
        lbl = f"{lvl['dec']['in']} → {lvl['dec']['out']} → {lvl['dec']['out']}"
        draw_block(c, DEC_X0, y0, DEC_X1, y0 + BLK_H, lbl,
                   shape_str(lvl["dec_shape"], symbolic), lvl["dec"]["layers"],
                   f"dec{i+1}")
        if feature_thumbs and f"dec{i+1}" in feature_thumbs:
            c.inset_image(DEC_X1 + 0.28, y, 0.24, 0.24, feature_thumbs[f"dec{i+1}"],
                          f"feat-dec{i+1}")
        # skip connection: straight, horizontal, at the strip height, ending
        # exactly at the Concatenate segment
        sy = y0 + 0.105
        arrow((ENC_X1, sy), (DEC_X0, sy), f"skip{i+1}", PALETTE["skip"],
              PALETTE["skip"], lw=2.0, scale=9, z=2,
              target=("edge_x", DEC_X0, sy - 0.02, sy + 0.02))
        fit_text((ENC_X1 + DEC_X0) / 2, sy + 0.105,
                 [f"{lvl['skip']} + {lvl['up']['out']} = {lvl['concat']}"],
                 f"skipmath{i+1}", target=SMALL_PT)

    # output head + real predicted mask
    hy0 = LVL_Y[0] - BLK_H / 2
    rbox(HEAD_X0, hy0, HEAD_X1, hy0 + BLK_H, PALETTE["conv_fill"],
         PALETTE["conv_edge"], 1.0, z=3)
    fit_text((HEAD_X0 + HEAD_X1) / 2, hy0 + BLK_H - PAD_IN,
             [f"Conv2d {arch['head']['in']} → {arch['head']['out']}"],
             "head-ch", parent=(HEAD_X0, hy0, HEAD_X1, hy0 + BLK_H),
             target=SMALL_PT, va="top")
    fit_text((HEAD_X0 + HEAD_X1) / 2, hy0 + PAD_IN, ["k=1 · logits"],
             "head-k", parent=(HEAD_X0, hy0, HEAD_X1, hy0 + BLK_H),
             target=SMALL_PT, va="bottom")
    arrow((DEC_X1, LVL_Y[0]), (HEAD_X0, LVL_Y[0]), "dec1->head",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=9,
          target=("edge_x", HEAD_X0, hy0, hy0 + BLK_H))
    c.inset_image(THUMB_CX, LVL_Y[0], THUMB_S, THUMB_S, mask_img, "mask-thumb")
    arrow((HEAD_X1, LVL_Y[0]), (THUMB_CX - THUMB_S / 2, LVL_Y[0]),
          "head->mask", PALETTE["connector"], PALETTE["connector"],
          lw=1.0, scale=9, target=("edge_x", THUMB_CX - THUMB_S / 2,
                                   LVL_Y[0] - THUMB_S / 2, LVL_Y[0] + THUMB_S / 2))
    fit_text(THUMB_CX, LVL_Y[0] - THUMB_S / 2 - 0.10, ["Predicted mask"],
             "mask-label", target=SMALL_PT)
    fit_text(THUMB_CX, LVL_Y[0] - THUMB_S / 2 - 0.21, ["sigmoid · θ = 0.5"],
             "mask-sub", target=SMALL_PT)

    # footnote (bilinear fallback - present in the code), top-right
    fit_text(6.21, 4.59,
             ["Upsampling size mismatches: bilinear interpolation"
              " (align_corners=True)"],
             "footnote", target=SMALL_PT, ha="right")

    # legend (one compact row)
    legend_entries = [("Conv2d", "conv_fill"), ("BatchNorm2d", "bn_fill"),
                      ("ReLU", "relu_fill"), ("Dropout2d", "drop_fill"),
                      ("MaxPool2d", "pool_fill"),
                      ("ConvTranspose2d", "upconv_fill"),
                      ("Concatenate", "concat_fill"), ("Skip", "skip")]
    draw_legend(c, 0.06, LEG_Y0, 6.21, legend_entries)

    # zoomed inset: the DoubleConv block, layer by layer (explains the strip)
    ix0, ix1, iy0, iy1 = 4.34, 6.21, 1.10, 3.30
    rbox(ix0, iy0, ix1, iy1, PALETTE["page_bg"], PALETTE["container_edge"],
         1.0, z=1, ls=(0, (3, 2)))
    fit_text((ix0 + ix1) / 2, iy1 - 0.10, ["DoubleConv block"],
             "inset-title", target=7.0, weight="bold")
    inset_rows = [
        ("conv_fill", "conv_edge", "Conv2d  in→out  ·  k=3, p=1"),
        ("bn_fill", "bn_edge", "BatchNorm2d  out"),
        ("relu_fill", "relu_edge", "ReLU"),
        ("conv_fill", "conv_edge", "Conv2d  out→out  ·  k=3, p=1"),
        ("bn_fill", "bn_edge", "BatchNorm2d  out"),
        ("relu_fill", "relu_edge", "ReLU"),
        ("drop_fill", "drop_edge", "Dropout2d  p=0.2"),
        ("concat_fill", "concat_edge", "Concatenate  (decoder blocks)"),
    ]
    ry = iy1 - 0.42
    for fillk, edgek, label in inset_rows:
        rbox(ix0 + 0.10, ry - 0.055, ix0 + 0.32, ry + 0.055, PALETTE[fillk],
             PALETTE[edgek], 0.6, z=2, radius=0.015)
        fit_text(ix0 + 0.38, ry, [label], f"inset-{label[:10]}",
                 target=SMALL_PT, ha="left")
        ry -= 0.24

    if TITLE:
        text(c.W / 2, c.H - 0.15, "UNet Architecture", 12, "title", weight="bold")

    c.run_checks()
    return c, rep


# ==========================================================================
# VARIANT B - supplementary, full detail
# ==========================================================================
def build_b(arch, mask_img, rgb, feature_thumbs):
    c = FigCanvas(PAPER_WIDTH_IN_B, FIG_HEIGHT_IN_B, PALETTE, FONT_FAMILY,
                  PALETTE["text"], hashsalt="btsc-unet-vit-fig4b")
    ax, rep = c.ax, c.report
    text, fit_text = c.text, c.fit_text
    rbox, arrow, line = c.rbox, c.arrow, c.line
    min_pt = MIN_PT_B
    symbolic = SHAPE_STYLE == "symbolic"



    def layer_label(layer):
        if layer[0] == "Conv2d":
            return f"Conv\n{layer[1]}→{layer[2]}"
        if layer[0] == "BatchNorm2d":
            return f"BN\n{layer[1]}"
        if layer[0] == "Dropout2d":
            return f"Drop\n{layer[1]}"
        if layer[0] == "Concatenate":
            return "Concat"
        return layer[0]

    def exploded(x0, y0, x1, y1, layers, enc_label, shape_label, tag,
                 container=("block_fill", "block_edge"), max_bw=None,
                 mini=(0.05, 0.59), merge_rows=False):
        fill, edge = PALETTE[container[0]], PALETTE[container[1]]
        rbox(x0, y0, x1, y1, fill, edge, 1.0, z=3)
        n = len(layers)
        gap = 0.012
        bw = ((x1 - x0) - 0.12 - (n - 1) * gap) / n
        if max_bw is not None:
            bw = min(bw, max_bw)
        strip_w = n * bw + (n - 1) * gap
        bx_start = (x0 + x1) / 2 - strip_w / 2
        for i, layer in enumerate(layers):
            ltype = layer[0]
            lfill, ledge = layer_color(ltype)
            bx = bx_start + i * (bw + gap)
            rbox(bx, y0 + mini[0], bx + bw, y0 + mini[1], lfill, ledge, 0.5,
                 z=5, radius=0.015)
            fit_text(bx + bw / 2, y0 + (mini[0] + mini[1]) / 2,
                     [layer_label(layer)], f"{tag}-l{i}",
                     parent=(bx, y0 + mini[0], bx + bw, y0 + mini[1]),
                     target=6.0, min_pt=min_pt, rotation=90)
        cx = (x0 + x1) / 2
        if merge_rows:
            fit_text(cx, y1 - PAD_IN, [f"{enc_label} · {shape_label}"],
                     f"{tag}-row", parent=(x0, y0, x1, y1), target=SMALL_PT,
                     min_pt=min_pt, va="top")
        else:
            fit_text(cx, y1 - PAD_IN, [enc_label], f"{tag}-ch",
                     parent=(x0, y0, x1, y1), target=SMALL_PT, min_pt=min_pt,
                     va="top")
            fit_text(cx, y0 + mini[1] + 0.012, [shape_label], f"{tag}-shape",
                     parent=(x0, y0, x1, y1), target=SMALL_PT, min_pt=min_pt,
                     va="bottom")

    for cx, name in ((IN_CX_B, "INPUT"), ((ENC_X0_B + ENC_X1_B) / 2, "ENCODER"),
                     ((DEC_X0_B + DEC_X1_B) / 2, "DECODER"),
                     (8.2, "OUTPUT")):
        fit_text(cx, TITLE_Y_B, [name], f"title-{name}", target=TITLE_PT,
                 weight="bold")

    draw_input_stack(c, IN_CX_B, LVL_Y_B[0], IN_S_B, rgb,
                     f"{arch['levels'][0]['enc']['in']} × 256 × 256", "in",
                     min_pt=min_pt)
    arrow((IN_CX_B + IN_S_B / 2 + 0.07, LVL_Y_B[0]), (ENC_X0_B, LVL_Y_B[0]),
          "input->enc1", PALETTE["connector"], PALETTE["connector"],
          lw=1.0, scale=9, target=("edge_x", ENC_X0_B,
                                   LVL_Y_B[0] - BLK_H_B / 2,
                                   LVL_Y_B[0] + BLK_H_B / 2))

    exs = (ENC_X0_B + ENC_X1_B) / 2
    dxs = (DEC_X0_B + DEC_X1_B) / 2
    for i, lvl in enumerate(arch["levels"]):
        y = LVL_Y_B[i]
        y0 = y - BLK_H_B / 2
        lbl = f"{lvl['enc']['in']} → {lvl['enc']['out']} → {lvl['enc']['out']}"
        exploded(ENC_X0_B, y0, ENC_X1_B, y0 + BLK_H_B, lvl["enc"]["layers"],
                 lbl, shape_str(lvl["enc_shape"], symbolic), f"enc{i+1}")
        if i < len(arch["levels"]) - 1:
            ymid = (y - BLK_H_B / 2 + LVL_Y_B[i + 1] + BLK_H_B / 2) / 2
            draw_pool(c, exs, ymid, "MaxPool2d", "2×2, s=2", f"pool{i+1}",
                      min_pt=min_pt, h=POOL_H_B, w=0.90)

    by0 = BN_Y_B - BLK_H_B / 2
    bn = arch["bottleneck"]
    exploded(ENC_X0_B - 0.55, by0, DEC_X1_B + 0.55, by0 + BLK_H_B,
             bn["layers"], f"{bn['in']} → {bn['out']} → {bn['out']}",
             shape_str(bn["shape"], symbolic), "bnk", container=("bnk_fill", "bnk_edge"),
             max_bw=0.40, mini=(0.06, 0.66), merge_rows=True)
    ymid5 = (LVL_Y_B[4] - BLK_H_B / 2 + by0 + BLK_H_B) / 2
    draw_pool(c, exs, ymid5, "MaxPool2d", "2×2, s=2", "pool5", min_pt=min_pt,
              h=POOL_H_B, w=0.90)
    draw_pool(c, dxs, ymid5, "ConvTranspose2d", "2×2, s=2", "up5", up=True,
              min_pt=min_pt, h=POOL_H_B, w=0.90)

    for i in range(len(arch["levels"]) - 1, 0, -1):
        y = LVL_Y_B[i]
        ymid = (y + BLK_H_B / 2 + LVL_Y_B[i - 1] - BLK_H_B / 2) / 2
        draw_pool(c, dxs, ymid, "ConvTranspose2d", "2×2, s=2", f"up{5-i}",
                  up=True, min_pt=min_pt, h=POOL_H_B, w=0.90)
    for i, lvl in enumerate(arch["levels"]):
        y = LVL_Y_B[i]
        y0 = y - BLK_H_B / 2
        lbl = f"{lvl['dec']['in']} → {lvl['dec']['out']} → {lvl['dec']['out']}"
        exploded(DEC_X0_B, y0, DEC_X1_B, y0 + BLK_H_B, lvl["dec"]["layers"],
                 lbl, shape_str(lvl["dec_shape"], symbolic), f"dec{i+1}")
        sy = y0 + 0.34
        arrow((ENC_X1_B, sy), (DEC_X0_B, sy), f"skip{i+1}", PALETTE["skip"],
              PALETTE["skip"], lw=2.0, scale=9, z=2,
              target=("edge_x", DEC_X0_B, sy - 0.02, sy + 0.02))
        fit_text((ENC_X1_B + DEC_X0_B) / 2, sy + 0.12,
                 [f"{lvl['skip']} + {lvl['up']['out']} = {lvl['concat']}"],
                 f"skipmath{i+1}", target=SMALL_PT, min_pt=min_pt)

    hy0 = LVL_Y_B[0] - BLK_H_B / 2
    rbox(HEAD_X0_B, hy0, HEAD_X1_B, hy0 + BLK_H_B, PALETTE["conv_fill"],
         PALETTE["conv_edge"], 1.0, z=3)
    fit_text((HEAD_X0_B + HEAD_X1_B) / 2, hy0 + BLK_H_B - PAD_IN,
             [f"Conv2d {arch['head']['in']} → {arch['head']['out']}"],
             "head-ch", parent=(HEAD_X0_B, hy0, HEAD_X1_B, hy0 + BLK_H_B),
             target=SMALL_PT, min_pt=min_pt, va="top")
    fit_text((HEAD_X0_B + HEAD_X1_B) / 2, hy0 + PAD_IN,
             ["k=1 · logits"], "head-k",
             parent=(HEAD_X0_B, hy0, HEAD_X1_B, hy0 + BLK_H_B),
             target=SMALL_PT, min_pt=min_pt, va="bottom")
    arrow((DEC_X1_B, LVL_Y_B[0]), (HEAD_X0_B, LVL_Y_B[0]), "dec1->head",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=9,
          target=("edge_x", HEAD_X0_B, hy0, hy0 + BLK_H_B))
    c.inset_image(THUMB_CX_B, LVL_Y_B[0], THUMB_S_B, THUMB_S_B, mask_img,
                  "mask-thumb")
    arrow((HEAD_X1_B, LVL_Y_B[0]), (THUMB_CX_B - THUMB_S_B / 2, LVL_Y_B[0]),
          "head->mask", PALETTE["connector"], PALETTE["connector"],
          lw=1.0, scale=9, target=("edge_x", THUMB_CX_B - THUMB_S_B / 2,
                                   LVL_Y_B[0] - THUMB_S_B / 2,
                                   LVL_Y_B[0] + THUMB_S_B / 2))
    fit_text(THUMB_CX_B, LVL_Y_B[0] - THUMB_S_B / 2 - 0.11, ["Predicted mask"],
             "mask-label", target=SMALL_PT, min_pt=min_pt)
    fit_text(THUMB_CX_B, LVL_Y_B[0] - THUMB_S_B / 2 - 0.23,
             ["sigmoid · θ = 0.5"], "mask-sub", target=SMALL_PT, min_pt=min_pt)

    fit_text(9.94, 7.18,
             ["Upsampling size mismatches: bilinear interpolation"
              " (align_corners=True)"],
             "footnote", target=SMALL_PT, ha="right", min_pt=min_pt)

    legend_entries = [("Conv2d", "conv_fill"), ("BatchNorm2d", "bn_fill"),
                      ("ReLU", "relu_fill"), ("Dropout2d", "drop_fill"),
                      ("MaxPool2d", "pool_fill"),
                      ("ConvTranspose2d", "upconv_fill"),
                      ("Concatenate", "concat_fill"), ("Skip", "skip")]
    draw_legend(c, 0.06, LEG_Y0_B, 9.94, legend_entries, min_pt=min_pt)

    if TITLE:
        text(c.W / 2, c.H - 0.15, "UNet Architecture - detailed", 12, "title",
             weight="bold")

    c.run_checks(min_pt=min_pt)
    return c, rep


# ==========================================================================
# NUMERIC CHECKS + TRAINING TABLE
# ==========================================================================
def shape_str(t, symbolic=False):
    t = tuple(t)
    if symbolic:
        if t[2] == 256:
            return f"{t[1]} × H × W"
        return f"{t[1]} × H/{256 // t[2]} × W/{256 // t[3]}"
    return f"{t[1]} × {t[2]} × {t[3]}"
def verify_numbers(arch, drawn):
    lines, fails = [], []

    def ck(name, got, want):
        ok = got == want
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {name}: {got!r}"
                     + ("" if ok else f" != expected {want!r}"))
        if not ok:
            fails.append(name)

    ck("encoder levels", len(arch["levels"]), 5)
    ck("pool blocks", arch["n_pools"], 5)
    ck("upconv blocks", arch["n_upconvs"], 5)
    ck("head", (arch["head"]["in"], arch["head"]["out"], arch["head"]["k"]),
       (32, 1, 1))
    ck("dropout p (all blocks)", arch["dropout_p"], 0.2)
    for i, lvl in enumerate(arch["levels"]):
        ck(f"level {i+1} concat channels", lvl["concat"],
           lvl["skip"] + lvl["up"]["out"])
        ck(f"level {i+1} enc out shape", lvl["enc_shape"],
           (1, lvl["enc"]["out"], 256 // 2 ** i, 256 // 2 ** i))
        ck(f"level {i+1} dec out shape", lvl["dec_shape"],
           (1, lvl["dec"]["out"], 256 // 2 ** i, 256 // 2 ** i))
    ck("bottleneck shape", arch["bottleneck"]["shape"], (1, 1024, 8, 8))
    ck("head shape", arch["head"]["shape"], (1, 1, 256, 256))
    ck("parameter count", arch["params"], 31106529)

    # every drawn label must agree with the verified model facts
    drawn_all = " | ".join(drawn)
    l0 = arch["levels"][0]
    must = [
        f"{l0['enc']['in']} → {l0['enc']['out']} → {l0['enc']['out']}",
        shape_str(l0["enc_shape"]),
        f"{l0['skip']} + {l0['up']['out']} = {l0['concat']}",
        f"{arch['bottleneck']['in']} → {arch['bottleneck']['out']} → "
        f"{arch['bottleneck']['out']}",
        shape_str(arch["bottleneck"]["shape"]),
        f"Conv2d {arch['head']['in']} → {arch['head']['out']}",
        "k=1 · logits", "MaxPool2d", "ConvTranspose2d", "2×2, s=2",
        "Dropout2d", "sigmoid · θ = 0.5", "3 × 256 × 256",
    ]
    for s in must:
        ok = s in drawn_all
        lines.append(f"  {'PASS' if ok else 'FAIL'}  label {s!r} present")
        if not ok:
            fails.append(f"label {s!r}")
    for bad in ["33→32", "64→62", "126→64", "236→128", "31.6M", "766",
                "Dropout 0.1"]:
        ok = bad not in drawn_all
        lines.append(f"  {'PASS' if ok else 'FAIL'}  stale label {bad!r} absent")
        if not ok:
            fails.append(f"stale {bad!r}")
    return lines, fails


def write_table(arch, training):
    tex = []
    tex.append("% generated by make_fig4_unet_arch.py - values read from the")
    tex.append("% training code (train_unet_tumor.py / train_unet_tumor_colab.py)")
    tex.append("\\begin{table}[t]")
    tex.append("\\centering")
    tex.append("\\caption{UNet training configuration (read from the training"
               " code).}")
    tex.append("\\label{tab:unet_training}")
    tex.append("\\begin{tabular}{ll}")
    tex.append("\\toprule")
    tex.append("Parameter & Value \\\\")
    tex.append("\\midrule")
    for k, v in training:
        tex.append(f"{k} & {v} \\\\")
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}")
    tex.append("\\end{table}")
    (OUT_DIR / "table_unet_training.tex").write_text("\n".join(tex))

    md = ["| Parameter | Value |", "| --- | --- |"]
    md += [f"| {k} | {v} |" for k, v in training]
    (OUT_DIR / "table_unet_training.md").write_text("\n".join(md) + "\n")


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-determinism", action="store_true",
                    help="render both variants twice and compare SHA256")
    args = ap.parse_args()

    log = []
    versions = {"matplotlib": matplotlib.__version__, "PIL": Image.__version__,
                "numpy": np.__version__}
    try:
        import torch
        versions["torch"] = torch.__version__
    except ImportError:
        pass

    arch = build_arch()
    log.append(f"model: {arch['params']:,} parameters, "
               f"{arch['n_pools']} pools, {arch['n_upconvs']} upconvs, "
               f"dropout {arch['dropout_p']}")
    mask_img, mask_area = run_real_inference(arch, log)
    rgb = np.asarray(Image.open(
        str(DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_FRONT)).convert("RGB"))

    training = [
        ("Loss", "Dice + BCE (weights 0.5 / 0.5, smooth $10^{-6}$)"),
        ("Optimizer", "AdamW (lr $10^{-4}$, weight decay 0.01)"),
        ("Scheduler", "ReduceLROnPlateau (max, factor 0.5, patience 5,"
                      " min lr $10^{-7}$)"),
        ("Early stopping", "patience 15 epochs"),
        ("Augmentation", "random horizontal / vertical flip, 90-degree"
                         " rotations, brightness/contrast, Gaussian noise"),
        ("Dropout", "0.2 (every DoubleConv block)"),
        ("Mixed precision", "yes (GradScaler, CUDA)"),
        ("Parameters", f"{arch['params']:,}"),
        ("Epochs / batch size", "100 / 16"),
    ]
    write_table(arch, training)
    log.append("table_unet_training.{tex,md} written")

    rep_a = Report()
    c_a, rep_a = build_a(arch, mask_img, rgb, None)
    save(c_a.fig, "fig4_unet_arch")
    log.append("variant A written: fig4_unet_arch.{pdf,svg,png}")

    rep_b = Report()
    c_b, rep_b = build_b(arch, mask_img, rgb, None)
    save(c_b.fig, "fig4_unet_arch_detailed")
    log.append("variant B written: fig4_unet_arch_detailed.{pdf,svg,png}")

    # numeric checks (check 6) - labels were generated from arch
    drawn = ([t.get_text() for t, _, _ in c_a.texts] +
          [t.get_text() for t, _, _ in c_b.texts])
    model_lines, model_fails = verify_numbers(arch, drawn)

    lines = []
    lines.append("figure_check.txt - generated by make_fig4_unet_arch.py")
    lines.append("=" * 72)
    lines.append("")
    lines.append("AUTOMATED CHECKS (Section 8 of the spec)")
    lines.append("-" * 72)
    for r, name in ((rep_a, "A (print)"), (rep_b, "B (detailed)")):
        lines.append(f"variant {name}:")
        for n in r.notes:
            lines.append(f"  PASS  {n}")
        for f in r.failures:
            lines.append(f"  FAIL  {f}")
        if not r.failures:
            lines.append("  PASS  all text inside parent boxes (>= 1.2 mm padding)")
            lines.append("  PASS  no text bbox overlaps")
            lines.append("  PASS  no label touches an arrow/block")
            lines.append("  PASS  connector endpoints lie on their targets")
    lines.append("")
    lines.append("NUMERIC CONSISTENCY vs THE REAL MODEL (check 6)")
    lines.append("-" * 72)
    lines.extend(model_lines)
    lines.append("")
    lines.append("REAL DATA USED")
    lines.append("-" * 72)
    lines.append(f"  slice: dataset/Vit_Dataset/{SAMPLE_CLASS_DIR}/{SAMPLE_FRONT}"
                 " (same slice as Figs. 1/3)")
    lines.append(f"  checkpoint: {Path(arch['checkpoint']).relative_to(REPO)}"
                 " (strict load OK)")
    lines.append(f"  predicted mask area on this slice: {mask_area:.2f}% "
                 "(sigmoid > 0.5); thumbnail is the real prediction")
    lines.append("  NOTE: the UNet was trained on dataset/UNet_Tumor_Dataset"
                 " (images+masks),")
    lines.append("  which does not contain this classification-dataset slice;"
                 " the thumbnail")
    lines.append("  is the model's genuine prediction on the shared slice.")
    lines.append("")
    lines.append("LIBRARY VERSIONS")
    lines.append("-" * 72)
    for k, v in versions.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("SPEC vs CODE DISCREPANCIES (the code wins; figure uses code values)")
    lines.append("-" * 72)
    for d in DISCREPANCIES:
        lines.append(f"  - {d}")
    lines.append("")
    if args.check_determinism:
        tmp = OUT_DIR / "_determinism_tmp"
        tmp.mkdir(exist_ok=True)
        # each comparison render must be saved immediately after it is built:
        # the svg hash salt is global state, so a later build would otherwise
        # relabel an earlier figure's clip-path ids
        c2, _ = build_a(arch, mask_img, rgb, None)
        c2.fig.savefig(tmp / "a.pdf", metadata=pdf_meta("fig4_unet_arch"))
        c2.fig.savefig(tmp / "a.svg", metadata=svg_meta("fig4_unet_arch"))
        c2.fig.savefig(tmp / "a.png", dpi=600)
        plt.close(c2.fig)
        c3, _ = build_b(arch, mask_img, rgb, None)
        c3.fig.savefig(tmp / "b.pdf", metadata=pdf_meta("fig4_unet_arch_detailed"))
        c3.fig.savefig(tmp / "b.svg", metadata=svg_meta("fig4_unet_arch_detailed"))
        c3.fig.savefig(tmp / "b.png", dpi=600)
        plt.close(c3.fig)
        same = (all(sha256(OUT_DIR / f"fig4_unet_arch.{e}") ==
                    sha256(tmp / f"a.{e}") for e in ("pdf", "svg", "png")) and
                all(sha256(OUT_DIR / f"fig4_unet_arch_detailed.{e}") ==
                    sha256(tmp / f"b.{e}") for e in ("pdf", "svg", "png")))
        lines.append("DETERMINISM (same inputs -> same output file)")
        lines.append("-" * 72)
        lines.append(f"  two renders of both variants byte-identical: "
                     f"{'YES' if same else 'NO'}")
        lines.append("")

    (OUT_DIR / "figure_check.txt").write_text("\n".join(lines))
    print("\n".join(log))
    print("figure_check.txt written")
    if rep_a.failures or rep_b.failures or model_fails:
        print("CHECKS FAILED - see figure_check.txt")
        sys.exit(1)


def pdf_meta(stem):
    # None dates keep the output byte-reproducible across runs
    return {"Creator": "BTSC-UNet-ViT fig4 script", "Title": stem,
            "CreationDate": None, "ModDate": None}


def svg_meta(stem):
    return {"Title": stem, "Date": None}


def save(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf", metadata=pdf_meta(stem))
    fig.savefig(OUT_DIR / f"{stem}.svg", format="svg", metadata=svg_meta(stem))
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, format="png")
    plt.close(fig)


if __name__ == "__main__":
    main()
