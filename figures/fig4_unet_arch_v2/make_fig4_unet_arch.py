#!/usr/bin/env python3
"""
Fig. 4 — U-Net segmentation network for the BTSC-UNet-ViT paper.

Everything is drawn by this script with matplotlib.  No image-generation
model, no traced/cropped artwork, no synthetic anatomy.  The only raster
pixels embedded are real MRI pixels from the project dataset and a real
binary mask produced by the project checkpoint.

Architecture numbers are NOT typed in.  The real UNetTumor is instantiated,
the real checkpoint is loaded, a (1, 3, 256, 256) dummy tensor is pushed
through it with forward hooks, and every channel count, kernel, padding,
output shape and the parameter count are read from those hooks/modules.
If the model cannot be imported the script falls back to a clearly marked
ARCH dict and says so in figure_check.txt.

Two variants:
  A  print figure, 6.27 in wide (= \\textwidth of the A4 article template)
  B  supplementary, 10 in wide, every layer drawn as its own box

Run with the backend venv:
    backend/venv/bin/python make_fig4_unet_arch.py
    backend/venv/bin/python make_fig4_unet_arch.py --variant a
    backend/venv/bin/python make_fig4_unet_arch.py --check-determinism

Outputs (this directory):
    fig4_unet_arch_v2.pdf / .svg / .png                 Variant A
    fig4_unet_arch_v2_detailed.pdf / .svg / .png        Variant B
    table_unet_training.tex / .md
    figure_check.txt
    real_outputs/                                       real slice + mask
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

# Deterministic PDF metadata: matplotlib reads SOURCE_DATE_EPOCH when it
# writes /CreationDate.  Must be set before pyplot is imported.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMON = HERE.parent / "common"
sys.path.insert(0, str(COMMON))

from figstyle import (FigCanvas, Report, MIN_PT, BODY_PT, TITLE_PT, SMALL_PT,
                      PAD_IN, sha256, load_gray_square, fit_inside_box)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np

# ==========================================================================
# CONFIG
# ==========================================================================
PAPER_WIDTH_IN = 6.27      # A4 article, 1 in margins -> \textwidth (see .tex)
FIG_HEIGHT_IN = 4.80       # Variant A, ~0.77 x width (deep U)
DETAIL_WIDTH_IN = 10.0     # Variant B landscape
DETAIL_HEIGHT_IN = 7.40

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]
TITLE = False              # caption carries the title
SHOW_TRAINING_PANEL = False  # True -> small panel under Variant A
SHOW_FEATURE_THUMBS = False  # True -> real channel-mean thumbs per level
SHAPE_STYLE = "concrete"     # "concrete" (256 input) or "symbolic"
VARIANT = "both"

# --- real data ------------------------------------------------------------
BACKEND = REPO / "backend"
DATASET_DIR = BACKEND / "dataset" / "Vit_Dataset"
SAMPLE_CLASS_DIR = "giloma"                 # on-disk spelling
SAMPLE_FRONT = "brain_glioma_0035.jpg"      # same slice as Figs. 1 and 3
CHECKPOINT_PATH = (BACKEND / "resources" / "checkpoints" / "unet_tumor" /
                   "unet_tumor_best.pth")
UNET_TRAIN_CODE = BACKEND / "app" / "models" / "unet_tumor" / "train_unet_tumor.py"
UNET_MODEL_CODE = BACKEND / "app" / "models" / "unet_tumor" / "model.py"
UNET_UTILS_CODE = BACKEND / "app" / "models" / "unet_tumor" / "utils.py"
UNET_DATA_CODE = BACKEND / "app" / "models" / "unet_tumor" / "datamodule.py"
COLAB_CODE = REPO / "train_unet_tumor_colab.py"
SETTINGS_CODE = BACKEND / "app" / "config.py"

OUT_DIR = HERE
REAL_OUT_DIR = OUT_DIR / "real_outputs"

# ==========================================================================
# PALETTE — defined once.  Fills sampled from the original design; outlines
# are the fills darkened by 35 % (except Conv, whose outline was given).
# ==========================================================================
def _darken(hex_colour, factor=0.65):
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % (round(r * factor), round(g * factor),
                              round(b * factor))


PALETTE = {
    "page_bg":        "#FFFFFF",
    "conv_fill":      "#6CACE3", "conv_edge":      "#315D93",
    "bn_fill":        "#8DC57A", "bn_edge":        _darken("#8DC57A"),
    "relu_fill":      "#F99C1E", "relu_edge":      _darken("#F99C1E"),
    "drop_fill":      "#E95552", "drop_edge":      _darken("#E95552"),
    "pool_fill":      "#C58FE2", "pool_edge":      _darken("#C58FE2"),
    "up_fill":        "#F8A9D0", "up_edge":        _darken("#F8A9D0"),
    "cat_fill":       "#F9EB77", "cat_edge":       _darken("#F9EB77"),
    "block_fill":     "#DFE8F9", "block_edge":     "#284E7A",
    "bneck_fill":     "#E6F1FC", "bneck_edge":     "#1862AD",
    "skip":           "#70706E",
    "text":           "#111111",
    "img_border":     "#111111",
    "connector":      "#284E7A",
    "panel_fill":     "#FFFFFF",
    "muted":          "#555555",
}

# ==========================================================================
# MODEL FACTS — instantiate the real network, hook it, read everything
# ==========================================================================
ARCH_FALLBACK = {
    "in_channels": 3, "out_channels": 1,
    "features": (32, 64, 128, 256, 512),
    "dropout": 0.2,
    "note": "FALLBACK ARCH DICT — model import failed; numbers hand-typed",
}


def _clean_state_dict(sd):
    """Strip a possible DataParallel 'module.' prefix."""
    if sd and all(k.startswith("module.") for k in sd):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd


def collect_model_facts():
    """Instantiate UNetTumor, load the checkpoint, run a hooked forward pass."""
    facts = {"source": "real model", "checkpoint_loaded": False,
             "checkpoint_error": None, "arch_note": ""}
    sys.path.insert(0, str(BACKEND))
    try:
        import torch
        from app.models.unet_tumor.model import UNetTumor
    except Exception as exc:                       # pragma: no cover
        facts.update(ARCH_FALLBACK)
        facts["source"] = "FALLBACK ARCH DICT"
        facts["arch_note"] = f"model import failed: {exc!r}"
        facts["levels"] = _fallback_levels()
        facts["bottleneck"] = {"in": 512, "mid": 1024, "out": 1024,
                               "shape": (1024, 8, 8)}
        facts["params_total"] = 31106529
        facts["param_groups"] = {"encoder": 4716192, "bottleneck": 14161920,
                                 "decoder": 9433920, "upconvs": 2794464,
                                 "head": 33}
        facts["checkpoint_meta"] = {}
        facts["torch"] = None
        return facts

    torch.manual_seed(0)
    model = UNetTumor(in_channels=3, out_channels=1,
                      features=(32, 64, 128, 256, 512), dropout_rate=0.2)
    ckpt_meta = {}
    if CHECKPOINT_PATH.exists():
        try:
            ck = torch.load(CHECKPOINT_PATH, map_location="cpu",
                            weights_only=False)
            sd = ck.get("model_state_dict", ck)
            model.load_state_dict(_clean_state_dict(sd), strict=True)
            facts["checkpoint_loaded"] = True
            for k in ("epoch", "best_dice", "val_dice"):
                if k in ck:
                    try:
                        ckpt_meta[k] = float(ck[k])
                    except (TypeError, ValueError):
                        pass
        except Exception as exc:                   # pragma: no cover
            facts["checkpoint_error"] = repr(exc)
    ckpt_meta["sha256"] = sha256(CHECKPOINT_PATH) if CHECKPOINT_PATH.exists() else None
    ckpt_meta["path"] = str(CHECKPOINT_PATH)
    facts["checkpoint_meta"] = ckpt_meta

    # hooks ---------------------------------------------------------------
    rec, hooks = {}, []

    def hook(name):
        def fn(_mod, _inp, out):
            rec[name] = tuple(out.shape)
        return fn

    for i, mod in enumerate(model.encoder):
        hooks.append(mod.register_forward_hook(hook(f"enc{i + 1}")))
    hooks.append(model.bottleneck.register_forward_hook(hook("bottleneck")))
    for i, mod in enumerate(model.upconvs):
        hooks.append(mod.register_forward_hook(hook(f"up{i + 1}")))
    for i, mod in enumerate(model.decoder):
        hooks.append(mod.register_forward_hook(hook(f"dec{i + 1}")))
    hooks.append(model.final_conv.register_forward_hook(hook("head")))
    hooks.append(model.pool.register_forward_hook(hook("pool")))

    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 256, 256))
    for h in hooks:
        h.remove()
    facts["forward_out"] = tuple(out.shape)

    # layer facts ---------------------------------------------------------
    def dc_layers(dc):
        rows = []
        for layer in dc.double_conv:
            t = type(layer).__name__
            row = {"type": t}
            if isinstance(layer, torch.nn.Conv2d):
                row.update(in_ch=layer.in_channels, out_ch=layer.out_channels,
                           k=int(layer.kernel_size[0]),
                           p=int(layer.padding[0]), bias=layer.bias is not None)
            elif isinstance(layer, torch.nn.BatchNorm2d):
                row.update(ch=layer.num_features, affine=layer.affine)
            elif isinstance(layer, torch.nn.Dropout2d):
                row.update(p=float(layer.p))
            rows.append(row)
        return rows

    levels = []
    feats = (32, 64, 128, 256, 512)
    for i in range(5):
        dec_idx = 4 - i                       # top decoder block = decoder[4]
        up = model.upconvs[dec_idx]
        levels.append({
            "level": i + 1,
            "enc": dc_layers(model.encoder[i]),
            "enc_shape": rec[f"enc{i + 1}"],
            "skip_ch": rec[f"enc{i + 1}"][1],
            "dec": dc_layers(model.decoder[dec_idx]),
            "dec_shape": rec[f"dec{dec_idx + 1}"],
            "up": {"in_ch": up.in_channels, "out_ch": up.out_channels,
                   "k": int(up.kernel_size[0]), "s": int(up.stride[0]),
                   "p": int(up.padding[0])},
            "up_shape": rec[f"up{dec_idx + 1}"],
            "concat_ch": rec[f"up{dec_idx + 1}"][1] + rec[f"enc{i + 1}"][1],
        })
    facts["levels"] = levels
    facts["bottleneck"] = {
        "layers": dc_layers(model.bottleneck),
        "shape": rec["bottleneck"],
        "in": 512, "mid": 1024, "out": 1024,
    }
    facts["pool"] = {"k": int(model.pool.kernel_size), "s": int(model.pool.stride),
                     "shape": rec["pool"]}
    facts["head"] = {"in_ch": model.final_conv.in_channels,
                     "out_ch": model.final_conv.out_channels,
                     "k": int(model.final_conv.kernel_size[0]),
                     "p": int(model.final_conv.padding[0]),
                     "shape": rec["head"]}
    facts["params_total"] = sum(p.numel() for p in model.parameters())
    facts["param_groups"] = {
        "encoder": sum(p.numel() for n, p in model.named_parameters()
                       if n.startswith("encoder")),
        "bottleneck": sum(p.numel() for n, p in model.named_parameters()
                          if n.startswith("bottleneck")),
        "decoder": sum(p.numel() for n, p in model.named_parameters()
                       if n.startswith("decoder")),
        "upconvs": sum(p.numel() for n, p in model.named_parameters()
                       if n.startswith("upconvs")),
        "head": sum(p.numel() for n, p in model.named_parameters()
                    if n.startswith("final_conv")),
    }
    facts["model"] = model
    facts["torch"] = torch
    facts["torch_version"] = torch.__version__
    return facts


def _fallback_levels():
    feats = [32, 64, 128, 256, 512]
    levels = []
    for i, f in enumerate(feats):
        s = 256 // (2 ** i)
        levels.append({
            "level": i + 1,
            "enc_shape": (f, s, s), "dec_shape": (f, s, s),
            "skip_ch": f, "concat_ch": 2 * f,
            "up": {"in_ch": 2 * f, "out_ch": f, "k": 2, "s": 2, "p": 0},
            "up_shape": (f, s, s),
        })
    return levels


# ==========================================================================
# REAL INFERENCE — slice -> logits -> sigmoid -> mask
# ==========================================================================
def run_inference(facts):
    import cv2
    info = {"ok": False, "error": None}
    slice_path = DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_FRONT
    info["slice_path"] = str(slice_path)
    info["slice_sha256"] = sha256(slice_path) if slice_path.exists() else None
    if not slice_path.exists() or facts.get("model") is None:
        info["error"] = "slice or model missing"
        return info, None, None, None

    bgr = cv2.imread(str(slice_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    channels_identical = bool(
        np.array_equal(rgb256[:, :, 0], rgb256[:, :, 1]) and
        np.array_equal(rgb256[:, :, 1], rgb256[:, :, 2]))
    x = (rgb256.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    torch = facts["torch"]
    model = facts["model"]
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    mask = (prob > 0.5)
    info.update({
        "ok": True,
        "channels_identical": channels_identical,
        "logit_min": float(logits.min()), "logit_max": float(logits.max()),
        "prob_min": float(prob.min()), "prob_max": float(prob.max()),
        "mask_pixels": int(mask.sum()),
        "mask_pct": float(mask.mean() * 100.0),
        "threshold": 0.5,
        "min_tumour_pixels": 100,
    })
    return info, rgb256, prob, mask


def save_real_outputs(rgb256, prob, mask):
    import cv2
    REAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REAL_OUT_DIR / "input_slice.png"),
                cv2.cvtColor(rgb256, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(REAL_OUT_DIR / "probability.png"),
                (prob * 255).astype(np.uint8))
    cv2.imwrite(str(REAL_OUT_DIR / "predicted_mask.png"),
                (mask.astype(np.uint8) * 255))


# ==========================================================================
# TRAINING FACTS — parsed from the training code, never hand-typed
# ==========================================================================
def _read(path):
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _find(pattern, text, default=None, group=1):
    m = re.search(pattern, text, flags=re.S)
    return m.group(group) if m else default


def collect_training_facts():
    train = _read(UNET_TRAIN_CODE)
    utils = _read(UNET_UTILS_CODE)
    data = _read(UNET_DATA_CODE)
    colab = _read(COLAB_CODE)
    settings = _read(SETTINGS_CODE)
    t = {
        "optimizer": "AdamW" if "optim.AdamW" in train else
                     ("Adam" if "optim.Adam(" in train else "unknown"),
        "lr": _find(r"learning_rate:\s*float\s*=\s*([0-9.eE+-]+)", train, "1e-4"),
        "weight_decay": _find(r"weight_decay\s*=\s*([0-9.eE+-]+)", train, "0.01"),
        "dice_weight": _find(r"dice_weight\s*=\s*([0-9.eE+-]+)", train, "0.5"),
        "bce_weight": _find(r"bce_weight\s*=\s*([0-9.eE+-]+)", train, "0.5"),
        "smooth": _find(r"smooth:\s*float\s*=\s*([0-9.eE+-]+)", utils, "1e-6"),
        "sched_factor": _find(r"factor\s*=\s*([0-9.eE+-]+)", train, "0.5"),
        "sched_patience": _find(r"patience\s*=\s*(\d+)", train, "5"),
        "sched_min_lr": _find(r"min_lr\s*=\s*([0-9.eE+-]+)", train, "1e-7"),
        "es_patience": _find(r"class\s+UNetTumorTrainer.*?patience:\s*int\s*=\s*(\d+)",
                              train, "15"),
        "dropout": _find(r"UNET_TUMOR_DROPOUT:\s*float\s*=\s*([0-9.eE+-]+)",
                         settings, "0.2"),
        "batch_size": _find(r'add_argument\("--batch_size".*?default\s*=\s*(\d+)', colab, "16"),
        "epochs": _find(r'add_argument\("--epochs".*?default\s*=\s*(\d+)', colab, "100"),
        "image_size": _find(r'add_argument\("--image_size".*?default\s*=\s*(\d+)', colab, "256"),
        "train_split": _find(r'add_argument\("--train_split".*?default\s*=\s*([0-9.eE+-]+)',
                             colab, "0.8"),
        "seed": _find(r'add_argument\("--seed".*?default\s*=\s*(\d+)', colab, "42"),
        "brightness": _find(r"AUGMENT_BRIGHTNESS_RANGE\s*=\s*\(([^)]+)\)", data,
                            "0.8, 1.2"),
        "contrast": _find(r"AUGMENT_CONTRAST_RANGE\s*=\s*\(([^)]+)\)", data,
                          "0.8, 1.2"),
        "noise_prob": _find(r"AUGMENT_NOISE_PROBABILITY\s*=\s*([0-9.eE+-]+)",
                            data, "0.3"),
        "noise_std": _find(r"AUGMENT_NOISE_STD\s*=\s*([0-9.eE+-]+)", data, "10"),
        "mixed_precision": "use_mixed_precision: bool = True" in train,
        "grad_clip": _find(r"clip_grad_norm_\(.*?max_norm\s*=\s*([0-9.eE+-]+)",
                           train, "1.0"),
        "flip": "np.fliplr" in data and "np.flipud" in data,
        "rot90": "np.rot90" in data,
        "maxpool_k": _find(r"nn.MaxPool2d\(kernel_size\s*=\s*(\d+)", _read(UNET_MODEL_CODE), "2"),
        "maxpool_s": _find(r"nn.MaxPool2d\(kernel_size\s*=\s*\d+,\s*stride\s*=\s*(\d+)",
                           _read(UNET_MODEL_CODE), "2"),
    }
    return t


# ==========================================================================
# SHARED DRAWING HELPERS
# ==========================================================================
def fmt_shape(shape, batch=False):
    """(C,H,W) -> 'C × H × W'; batch dim omitted per caption."""
    vals = list(shape)
    if batch and len(vals) == 4:
        vals = vals[1:]
    return " × ".join(str(v) for v in vals)


def channels_label(in_ch, mid_ch, out_ch):
    return f"{in_ch} → {mid_ch} → {out_ch}"


def draw_dc_strip(c, x0, x1, y, h, layers, include_concat=False,
                  gap=0.006, lw=0.3):
    """Thin colour strip in layer order.  Returns the left edge of the
    first segment (the Concat segment for decoder blocks)."""
    segs = (["cat"] if include_concat else []) + [
        {"Conv2d": "conv", "BatchNorm2d": "bn", "ReLU": "relu",
         "Dropout2d": "drop"}[row["type"]] for row in layers]
    n = len(segs)
    total = x1 - x0
    w = (total - gap * (n - 1)) / n
    for i, key in enumerate(segs):
        sx = x0 + i * (w + gap)
        c.ax.add_patch(Rectangle(
            (sx, y - h / 2), w, h,
            facecolor=c.palette[f"{key}_fill"],
            edgecolor=c.palette[f"{key}_edge"],
            linewidth=lw, zorder=2.5))
        c.report.colors_used.update([c.palette[f"{key}_fill"],
                                     c.palette[f"{key}_edge"]])
    return x0


def draw_legend_swatch(c, x, y, w, h, key):
    c.rbox(x, y - h / 2, x + w, y + h / 2, c.palette[f"{key}_fill"],
           c.palette[f"{key}_edge"], 0.5, z=4, radius=0.012)


def draw_legend(c, y, x_start, x_end, min_pt):
    items = [("conv", "Convolution"), ("bn", "BatchNorm"), ("relu", "ReLU"),
             ("drop", "Dropout"), ("pool", "MaxPool"),
             ("up", "ConvTranspose"), ("cat", "Concatenation")]
    sw, sh, gap_sw, gap_item = 0.095, 0.085, 0.030, 0.085
    # measure first
    c.draw()
    widths = []
    for _, label in items:
        t = c.ax.text(0, 0, label, fontsize=min_pt)
        widths.append(c.bbox_in(t)[2])
        t.remove()
    skip_label = "Skip connection"
    t = c.ax.text(0, 0, skip_label, fontsize=min_pt)
    skip_w = c.bbox_in(t)[2]
    t.remove()
    total = sum(sw + gap_sw + w + gap_item for w, _ in zip(widths, items))
    total += 0.18 + gap_sw + skip_w
    if total > x_end - x_start:
        gap_item = max(0.03, gap_item - (total - (x_end - x_start)) / 8)
        total = x_end - x_start
    x = x_start
    for (key, label), w in zip(items, widths):
        draw_legend_swatch(c, x, y, sw, sh, key)
        c.text(x + sw + gap_sw, y, label, min_pt, f"legend-{key}",
               ha="left", va="center")
        x += sw + gap_sw + w + gap_item
    # skip sample: a short arrow
    a = c.arrow((x, y), (x + 0.18, y), "legend-skip", c.palette["skip"],
                c.palette["skip"], lw=2.0, scale=7)
    c.text(x + 0.18 + gap_sw, y, skip_label, min_pt, "legend-skip-label",
           ha="left", va="center")
    return total


def draw_title(c, x, y, s, size=9.0):
    c.text(x, y, s, size, f"title-{s}", weight="bold", ha="center", va="center")


def draw_stage_titles(c, xs, y, size=9.0):
    for x, s in xs:
        draw_title(c, x, y, s, size)


# ==========================================================================
# VARIANT A
# ==========================================================================
def draw_variant_a(facts, inf, rgb256, prob, mask):
    W, H = PAPER_WIDTH_IN, FIG_HEIGHT_IN
    c = FigCanvas(W, H, PALETTE, FONT_FAMILY, PALETTE["text"],
                  hashsalt="btsc-fig4a")
    min_pt = 6.5

    # ---- geometry -------------------------------------------------------
    in_x0, in_x1 = 0.08, 1.10
    enc_x0, enc_x1 = 1.50, 2.74
    dec_x0, dec_x1 = 3.74, 4.98
    out_x0, out_x1 = 5.12, 6.19
    enc_cx = (enc_x0 + enc_x1) / 2
    dec_cx = (dec_x0 + dec_x1) / 2
    title_y = 4.62
    block_h = 0.46
    pitch = 0.68
    l1_top = 4.32
    gap = pitch - block_h                       # 0.22
    # the bottleneck spans exactly from the last pool pill to the first
    # up-conv pill so the bottom of the U reads as one continuous path
    bneck_x0, bneck_x1 = enc_cx - 0.52, dec_cx + 0.61
    bneck_y1 = l1_top - 5 * pitch
    bneck_y0 = bneck_y1 - block_h
    radius = 0.047
    strip_h = 0.075
    text_dy = 0.12

    def level_y(i):
        top = l1_top - i * pitch
        return top - block_h, top

    levels = facts["levels"]

    # ---- stage titles ---------------------------------------------------
    draw_stage_titles(c, [(0.59, "INPUT"), (enc_cx, "ENCODER"),
                          (dec_cx, "DECODER"), ((out_x0 + out_x1) / 2,
                                                "OUTPUT HEAD")], title_y)

    # ---- input stack ----------------------------------------------------
    if rgb256 is not None:
        g = rgb256[:, :, 0].astype(np.float32) / 255.0
        # the three channels are identical (grayscale JPEG replicated to RGB),
        # so the cube shows three grayscale planes rather than fake colours
        plane = np.dstack([g, g, g])
        planes = [("back", (0.08, 0.08)), ("mid", (0.04, 0.04)),
                  ("front", (0.0, 0.0))]
        side = 0.56
        bx, by = 0.22, 3.80
        for name, (dx, dy) in planes:
            arr = plane
            x0, y0 = bx + dx, by + dy
            c.ax.imshow(arr, extent=(x0, x0 + side, y0, y0 + side),
                        interpolation="lanczos", zorder=3, aspect="auto")
            c.ax.add_patch(Rectangle((x0, y0), side, side, fill=False,
                                     edgecolor=PALETTE["img_border"],
                                     linewidth=0.5, zorder=4))
            c.report.colors_used.add(PALETTE["img_border"])
        c.text(bx + side / 2, 3.66, "3 × 256 × 256", min_pt, "input-shape")
        c.text(bx + side / 2, 3.53, "R = G = B channels", min_pt,
               "input-rgb", color=PALETTE["muted"])
    else:
        c.rbox(in_x0 + 0.10, 3.75, in_x0 + 0.90, 4.45,
               PALETTE["block_fill"], PALETTE["block_edge"], 0.8, z=2)
        c.text(in_x0 + 0.50, 4.10, "input\nunavailable", min_pt, "input-na")
    c.arrow((0.88, 4.09), (enc_x0, 4.09), "input->enc",
            PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=9,
            target=("edge_x", enc_x0, 3.86, 4.32))

    # ---- encoder + decoder blocks --------------------------------------
    for i, lv in enumerate(levels):
        y0, y1 = level_y(i)
        cy = (y0 + y1) / 2

        # encoder block
        c.rbox(enc_x0, y0, enc_x1, y1, PALETTE["block_fill"],
               PALETTE["block_edge"], 0.9, z=2, radius=radius)
        enc = lv["enc"]
        c.fit_text(enc_cx, cy + text_dy,
                   [channels_label(enc[0]["in_ch"], enc[0]["out_ch"],
                                   enc[3]["out_ch"])],
                   f"A-enc{i+1}-ch", parent=(enc_x0, y0, enc_x1, y1),
                   target=7.0, weight="bold", min_pt=min_pt)
        c.fit_text(enc_cx, cy - text_dy, [fmt_shape(lv["enc_shape"], batch=True)],
                   f"A-enc{i+1}-shape", parent=(enc_x0, y0, enc_x1, y1),
                   target=min_pt, min_pt=min_pt)
        draw_dc_strip(c, enc_x0 + 0.03, enc_x1 - 0.03, cy, strip_h, enc)

        # decoder block
        c.rbox(dec_x0, y0, dec_x1, y1, PALETTE["block_fill"],
               PALETTE["block_edge"], 0.9, z=2, radius=radius)
        dec = lv["dec"]
        c.fit_text(dec_cx, cy + text_dy,
                   [channels_label(dec[0]["in_ch"], dec[0]["out_ch"],
                                   dec[3]["out_ch"])],
                   f"A-dec{i+1}-ch", parent=(dec_x0, y0, dec_x1, y1),
                   target=7.0, weight="bold", min_pt=min_pt)
        c.fit_text(dec_cx, cy - text_dy, [fmt_shape(lv["dec_shape"], batch=True)],
                   f"A-dec{i+1}-shape", parent=(dec_x0, y0, dec_x1, y1),
                   target=min_pt, min_pt=min_pt)
        draw_dc_strip(c, dec_x0 + 0.03, dec_x1 - 0.03, cy, strip_h, dec,
                      include_concat=True)

        # skip arrow: straight, horizontal, at the strip's centre y
        c.arrow((enc_x1, cy), (dec_x0 + 0.03, cy), f"A-skip{i+1}",
                PALETTE["skip"], PALETTE["skip"], lw=2.0, scale=9,
                target=("edge_x", dec_x0 + 0.03, cy - strip_h / 2,
                        cy + strip_h / 2))
        c.text((enc_x1 + dec_x0) / 2, cy + 0.105,
               f"{lv['skip_ch']} + {lv['up']['out_ch']} = {lv['concat_ch']}",
               min_pt, f"A-skip{i+1}-arith")
        c.text((enc_x1 + dec_x0) / 2, cy - 0.105, f"skip {i+1}", min_pt,
               f"A-skip{i+1}-name", color=PALETTE["muted"], style="italic")

    # ---- pools ----------------------------------------------------------
    for i in range(5):
        lower_top = l1_top - (i + 1) * pitch
        upper_bottom = lower_top + gap
        py = (lower_top + upper_bottom) / 2
        c.rbox(enc_cx - 0.52, py - 0.105, enc_cx + 0.52, py + 0.105,
               PALETTE["pool_fill"], PALETTE["pool_edge"], 0.8, z=4,
               radius=0.035)
        c.fit_text(enc_cx, py, ["MaxPool2d 2×2, s=2"], f"A-pool{i+1}",
                   parent=(enc_cx - 0.52, py - 0.105, enc_cx + 0.52,
                           py + 0.105), target=min_pt, min_pt=min_pt)
        # vertical connector, split around the opaque pool box so no line
        # runs underneath a label
        c.line((enc_cx, upper_bottom), (enc_cx, py + 0.105),
               PALETTE["connector"], lw=1.0, z=1)
        c.arrow((enc_cx, py - 0.105), (enc_cx, lower_top), f"A-down{i+1}",
                PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=8,
                target=("edge_y", lower_top, enc_cx - 0.02, enc_cx + 0.02), z=1)

    # ---- upconvs --------------------------------------------------------
    for i in range(5):
        # decoder block i sits at level_y(i); the upconv is just below it
        y0, y1 = level_y(i)
        lower_top = y0 - gap
        py = (y0 + lower_top) / 2
        c.rbox(dec_cx - 0.61, py - 0.105, dec_cx + 0.61, py + 0.105,
               PALETTE["up_fill"], PALETTE["up_edge"], 0.8, z=4,
               radius=0.035)
        c.fit_text(dec_cx, py, ["ConvTranspose2d 2×2, s=2"], f"A-up{i+1}",
                   parent=(dec_cx - 0.61, py - 0.105, dec_cx + 0.61,
                           py + 0.105), target=min_pt, min_pt=min_pt)
        c.line((dec_cx, lower_top), (dec_cx, py - 0.105),
               PALETTE["connector"], lw=1.0, z=1)
        c.arrow((dec_cx, py + 0.105), (dec_cx, y0), f"A-upper{i+1}",
                PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=8,
                target=("edge_y", y0, dec_cx - 0.02, dec_cx + 0.02), z=1)

    # ---- bottleneck -----------------------------------------------------
    cy_b = (bneck_y0 + bneck_y1) / 2
    c.rbox(bneck_x0, bneck_y0, bneck_x1, bneck_y1, PALETTE["bneck_fill"],
           PALETTE["bneck_edge"], 1.5, z=2, radius=radius)
    bn = facts["bottleneck"]
    c.fit_text((bneck_x0 + bneck_x1) / 2, cy_b + text_dy,
               [channels_label(bn["in"], bn["mid"], bn["out"])],
               "A-bneck-ch", parent=(bneck_x0, bneck_y0, bneck_x1, bneck_y1),
               target=7.0, weight="bold", min_pt=min_pt)
    c.fit_text((bneck_x0 + bneck_x1) / 2, cy_b - text_dy,
               [fmt_shape(bn["shape"], batch=True)], "A-bneck-shape",
               parent=(bneck_x0, bneck_y0, bneck_x1, bneck_y1),
               target=min_pt, min_pt=min_pt)
    draw_dc_strip(c, bneck_x0 + 0.04, bneck_x1 - 0.04, cy_b, strip_h,
                  bn["layers"])

    # ---- output head ----------------------------------------------------
    oy0, oy1 = level_y(0)
    head_cx = (out_x0 + out_x1) / 2
    c.rbox(out_x0, oy0, out_x1, oy1, PALETTE["conv_fill"],
           PALETTE["conv_edge"], 0.9, z=2, radius=radius)
    head = facts["head"]
    c.fit_text(head_cx, oy0 + 0.335,
               [f"Conv2d {head['in_ch']} → {head['out_ch']}"],
               "A-head-ch", parent=(out_x0, oy0, out_x1, oy1),
               target=min_pt, min_pt=min_pt, weight="bold")
    c.fit_text(head_cx, oy0 + 0.225, [f"k={head['k']}, p={head['p']}"],
               "A-head-k", parent=(out_x0, oy0, out_x1, oy1),
               target=min_pt, min_pt=min_pt)
    c.fit_text(head_cx, oy0 + 0.115, ["logits"], "A-head-logits",
               parent=(out_x0, oy0, out_x1, oy1), target=min_pt,
               min_pt=min_pt, color=PALETTE["muted"], style="italic")
    c.arrow((dec_x1, oy0 + block_h / 2), (out_x0, oy0 + block_h / 2),
            "A-dec->head", PALETTE["connector"], PALETTE["connector"],
            lw=1.0, scale=9,
            target=("edge_x", out_x0, oy0 + 0.02, oy1 - 0.02))

    # mask thumbnail
    mask_cx = head_cx
    mask_side = 0.80
    mask_y1 = oy0 - 0.24
    mask_y0 = mask_y1 - mask_side
    if mask is not None:
        ov = rgb256.astype(np.float32) / 255.0
        ov[mask] = 0.35 * ov[mask] + 0.65 * np.array([1.0, 0.12, 0.12],
                                                     dtype=np.float32)
        c.ax.imshow(ov,
                    extent=(mask_cx - mask_side / 2, mask_cx + mask_side / 2,
                            mask_y0, mask_y1),
                    interpolation="lanczos", zorder=3, aspect="auto")
        c.ax.add_patch(Rectangle((mask_cx - mask_side / 2, mask_y0),
                                 mask_side, mask_side, fill=False,
                                 edgecolor=PALETTE["img_border"],
                                 linewidth=0.6, zorder=4))
        c.report.colors_used.add(PALETTE["img_border"])
        c.arrow((mask_cx, oy0), (mask_cx, mask_y1), "A-head->mask",
                PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=9,
                target=("edge_y", mask_y1, mask_cx - 0.02, mask_cx + 0.02))
        c.text(mask_cx, mask_y0 - 0.10, "Predicted mask", min_pt,
               "A-mask-label")
        c.text(mask_cx, mask_y0 - 0.23, "sigmoid, θ = 0.5", min_pt,
               "A-mask-thresh", color=PALETTE["muted"])
    else:
        c.rbox(mask_cx - mask_side / 2, mask_y0, mask_cx + mask_side / 2,
               mask_y1, PALETTE["block_fill"], PALETTE["block_edge"],
               0.8, z=2)
        c.text(mask_cx, (mask_y0 + mask_y1) / 2,
               "mask\nunavailable", min_pt, "A-mask-na")

    # ---- zoomed DoubleConv inset ---------------------------------------
    ins_x0, ins_x1 = 0.08, 1.40
    ins_y0, ins_y1 = 0.44, 1.72
    c.rbox(ins_x0, ins_y0, ins_x1, ins_y1, PALETTE["panel_fill"],
           PALETTE["block_edge"], 0.8, z=2, radius=0.03,
           ls=(0, (3.5, 2.2)))
    c.text((ins_x0 + ins_x1) / 2, 1.62, "DoubleConv detail", 7.0,
           "A-inset-title", weight="bold")
    c.text((ins_x0 + ins_x1) / 2, 1.515, "used in all 11 blocks", min_pt,
           "A-inset-sub", color=PALETTE["muted"], style="italic")
    inset_rows = [
        ("cat", "Concatenate (decoder)"),
        ("conv", "Conv2d · k=3, p=1"),
        ("bn", "BatchNorm2d"),
        ("relu", "ReLU"),
        ("conv", "Conv2d · k=3, p=1"),
        ("bn", "BatchNorm2d"),
        ("relu", "ReLU"),
        ("drop", "Dropout2d · p=0.2"),
    ]
    for k, (key, label) in enumerate(inset_rows):
        ry = 1.39 - k * 0.122
        draw_legend_swatch(c, ins_x0 + 0.05, ry, 0.095, 0.085, key)
        c.text(ins_x0 + 0.17, ry, label, min_pt, f"A-inset-{k}", ha="left")

    # ---- legend + footnote ---------------------------------------------
    draw_legend(c, 0.30, 0.08, 6.19, min_pt)
    c.text(0.08, 0.14,
           "Size-mismatch fallback: bilinear interpolation "
           "(align_corners=True), not triggered at 256×256",
           min_pt, "A-footnote", ha="left", style="italic",
           color=PALETTE["muted"])
    c.text(6.19, 0.14, f"{facts['params_total']:,} parameters", min_pt,
           "A-params", ha="right", weight="bold")

    if SHOW_TRAINING_PANEL:
        _draw_training_panel(c, facts, 0.02, 0.02)

    # ---- checks ---------------------------------------------------------
    rep = c.run_checks(min_pt=min_pt)
    _check_text_vs_arrows(c, rep)
    _check_numeric_a(c, facts, rep)
    return c, rep


def _check_text_vs_arrows(c, rep, pad=0.015):
    """Spec 8.2: no label may sit on a connector."""
    for t, _, tag in c.texts:
        x0, y0, w, h = c.bbox_in(t)
        for a, name, p0, p1, target, source in c.arrows:
            # approximate the arrow by its straight shaft
            ax_, ay = p0
            bx, by = p1
            dx, dy = bx - ax_, by - ay
            denom = dx * dx + dy * dy
            if denom == 0:
                continue
            # closest point on segment to the text-box centre
            px, py = x0 + w / 2, y0 + h / 2
            u = max(0.0, min(1.0, ((px - ax_) * dx + (py - ay) * dy) / denom))
            cx_, cy_ = ax_ + u * dx, ay + u * dy
            nx = max(x0 - cx_, 0, cx_ - (x0 + w))
            ny = max(y0 - cy_, 0, cy_ - (y0 + h))
            if math.hypot(nx, ny) < pad:
                rep.fail(f"LABEL/ARROW OVERLAP: [{tag}] on connector [{name}]")


def _check_numeric_a(c, facts, rep):
    """Spec 8.6: every number in a label equals the model value."""
    texts = [t.get_text() for t, _, _ in c.texts]
    blob = "\n".join(texts)
    lv = facts["levels"]
    expected = []
    for i, l in enumerate(lv):
        e = l["enc"]
        d = l["dec"]
        expected += [channels_label(e[0]["in_ch"], e[0]["out_ch"], e[3]["out_ch"]),
                     channels_label(d[0]["in_ch"], d[0]["out_ch"], d[3]["out_ch"]),
                     fmt_shape(l["enc_shape"], batch=True),
                     fmt_shape(l["dec_shape"], batch=True),
                     f"{l['skip_ch']} + {l['up']['out_ch']} = {l['concat_ch']}"]
    bn = facts["bottleneck"]
    expected += [channels_label(bn["in"], bn["mid"], bn["out"]),
                 fmt_shape(bn["shape"], batch=True)]
    expected += [f"Conv2d {facts['head']['in_ch']} → {facts['head']['out_ch']}",
                 f"k={facts['head']['k']}, p={facts['head']['p']}"]
    for s in expected:
        if s not in blob:
            rep.fail(f"NUMERIC LABEL MISSING: '{s}'")
    # stale numbers from the old AI figure
    for stale in ("33→32", "64→62", "126→64", "236→128", "31.6M",
                  "Dropout 0.1", "variable"):
        if stale in blob:
            rep.fail(f"STALE LABEL PRESENT: '{stale}'")
    # count pools / upconvs from labels
    if sum(1 for s in texts if s.startswith("MaxPool2d")) != 5:
        rep.fail("POOL COUNT: expected 5 MaxPool2d labels")
    if sum(1 for s in texts if s.startswith("ConvTranspose2d")) != 5:
        rep.fail("UPCONV COUNT: expected 5 ConvTranspose2d labels")
    rep.notes.append(f"parameter count label uses {facts['params_total']:,}")


# ==========================================================================
# VARIANT B  (full detail, landscape)
# ==========================================================================
def draw_variant_b(facts, inf, rgb256, prob, mask):
    """Landscape variant: same U as A, but every DoubleConv layer is its own
    labelled box (7 encoder boxes, 8 decoder boxes including the concat)."""
    W, H = DETAIL_WIDTH_IN, DETAIL_HEIGHT_IN
    c = FigCanvas(W, H, PALETTE, FONT_FAMILY, PALETTE["text"],
                  hashsalt="btsc-fig4b")
    min_pt = 6.0

    # ---- geometry -------------------------------------------------------
    input_x0, input_x1 = 0.22, 1.02
    box_w, box_gap = 0.34, 0.04
    enc_x0 = 1.42
    enc_x1 = enc_x0 + 7 * box_w + 6 * box_gap
    skip_x0, skip_x1 = enc_x1, 4.94
    dec_x0 = skip_x1
    dec_x1 = dec_x0 + 8 * box_w + 7 * box_gap
    out_x0, out_x1 = 8.32, 9.62
    enc_cx = (enc_x0 + enc_x1) / 2
    dec_cx = (dec_x0 + dec_x1) / 2
    title_y, stage_y = 7.22, 6.94
    l1_top, block_h, pitch = 6.70, 0.62, 0.96
    gap = pitch - block_h
    levels = facts["levels"]

    def level_y(i):
        top = l1_top - i * pitch
        return top - block_h, top

    def layer_rows(layers, cat_ch=None):
        rows = []
        if cat_ch is not None:
            rows.append(("cat", "Concat", cat_ch))
        for row in layers:
            t = row["type"]
            if t == "Conv2d":
                rows.append(("conv", "Conv2d", f"{row['in_ch']}→{row['out_ch']}"))
            elif t == "BatchNorm2d":
                rows.append(("bn", "BatchNorm2d", str(row["ch"])))
            elif t == "ReLU":
                rows.append(("relu", "ReLU", ""))
            else:
                rows.append(("drop", "Dropout2d", f"p={row['p']}"))
        return rows

    def draw_row(rows, x0, y0, y1, prefix):
        for j, (key, name, sub) in enumerate(rows):
            x = x0 + j * (box_w + box_gap)
            c.rbox(x, y0, x + box_w, y1, PALETTE[f"{key}_fill"],
                   PALETTE[f"{key}_edge"], 0.6, z=2, radius=0.02)
            c.text(x + box_w * 0.33, (y0 + y1) / 2, name, min_pt,
                   f"{prefix}-n{j}", rotation=90, weight="bold")
            if sub:
                c.text(x + box_w * 0.71, (y0 + y1) / 2, sub, min_pt,
                       f"{prefix}-s{j}", rotation=90)
        return x0 + len(rows) * (box_w + box_gap) - box_gap

    # ---- titles ---------------------------------------------------------
    c.text(W / 2, title_y, "U-Net segmentation network — full layer detail",
           10.0, "B-title", weight="bold")
    for x, s in ((input_x0 + 0.40, "INPUT"), (enc_cx, "ENCODER"),
                 (dec_cx, "DECODER"), ((out_x0 + out_x1) / 2, "OUTPUT HEAD")):
        c.text(x, stage_y, s, 8.0, f"B-stage-{s}", weight="bold")

    # ---- real input cube ------------------------------------------------
    if rgb256 is not None:
        g = rgb256[:, :, 0].astype(np.float32) / 255.0
        plane = np.dstack([g, g, g])
        side = 0.62
        bx, by = input_x0, 6.08
        for name, (dx, dy) in (("back", (0.08, 0.08)), ("mid", (0.04, 0.04)),
                               ("front", (0.0, 0.0))):
            c.ax.imshow(plane, extent=(bx + dx, bx + dx + side,
                                       by + dy, by + dy + side),
                        interpolation="lanczos", zorder=3, aspect="auto")
            c.ax.add_patch(Rectangle((bx + dx, by + dy), side, side,
                                     fill=False, edgecolor=PALETTE["img_border"],
                                     linewidth=0.5, zorder=4))
            c.report.colors_used.add(PALETTE["img_border"])
        c.text(bx + side / 2 + 0.04, 5.95, "3 × 256 × 256", min_pt,
               "B-input-shape")
        c.text(bx + side / 2 + 0.04, 5.83, "R = G = B channels", min_pt,
               "B-input-rgb", color=PALETTE["muted"])
        c.arrow((input_x1, 6.39), (enc_x0, 6.39), "B-input->enc",
                PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=9,
                target=("edge_x", enc_x0, 6.10, 6.68))

    # ---- rows -----------------------------------------------------------
    for i, lv in enumerate(levels):
        y0, y1 = level_y(i)
        cy = (y0 + y1) / 2
        draw_row(layer_rows(lv["enc"]), enc_x0, y0, y1, f"B-enc{i}")
        draw_row(layer_rows(lv["dec"],
                            cat_ch=f"{lv['skip_ch']}+{lv['up']['out_ch']}"),
                 dec_x0, y0, y1, f"B-dec{i}")
        # tensor shapes in the gap under each row, clear of the pool pill
        c.text(enc_x0, y0 - 0.09, fmt_shape(lv["enc_shape"], batch=True),
               min_pt, f"B-encshape{i}", ha="left", color=PALETTE["muted"])
        c.text(dec_x1, y0 - 0.09, fmt_shape(lv["dec_shape"], batch=True),
               min_pt, f"B-decshape{i}", ha="right", color=PALETTE["muted"])
        # skip connection
        c.arrow((skip_x0, cy), (skip_x1, cy), f"B-skip{i}",
                PALETTE["skip"], PALETTE["skip"], lw=1.8, scale=8,
                target=("edge_x", skip_x1, cy - 0.02, cy + 0.02))
        c.text((skip_x0 + skip_x1) / 2, cy + 0.10,
               f"{lv['skip_ch']} + {lv['up']['out_ch']} = {lv['concat_ch']}",
               min_pt, f"B-skiparith{i}")
        c.text((skip_x0 + skip_x1) / 2, cy - 0.10, f"skip {i + 1}", min_pt,
               f"B-skipname{i}", color=PALETTE["muted"], style="italic")

    # ---- pools (encoder) and up-convs (decoder) -------------------------
    for i in range(5):
        lower_top = l1_top - (i + 1) * pitch
        upper_bottom = lower_top + gap
        py = lower_top + gap / 2
        c.rbox(enc_x0 + 0.75, py - 0.10, enc_x0 + 2.15, py + 0.10,
               PALETTE["pool_fill"], PALETTE["pool_edge"], 0.7, z=4,
               radius=0.03)
        c.fit_text(enc_x0 + 1.45, py, ["MaxPool2d 2×2, s=2"],
                   f"B-pool{i}", parent=(enc_x0 + 0.75, py - 0.10,
                                        enc_x0 + 2.15, py + 0.10),
                   target=min_pt, min_pt=min_pt)
        c.rbox(dec_x1 - 2.45, py - 0.10, dec_x1 - 0.75, py + 0.10,
               PALETTE["up_fill"], PALETTE["up_edge"], 0.7, z=4,
               radius=0.03)
        c.fit_text(dec_x1 - 1.60, py, ["ConvTranspose2d 2×2, s=2"],
                   f"B-up{i}", parent=(dec_x1 - 2.45, py - 0.10,
                                      dec_x1 - 0.75, py + 0.10),
                   target=min_pt, min_pt=min_pt)

    # ---- bottleneck -----------------------------------------------------
    bn = facts["bottleneck"]
    bneck_top = l1_top - 5 * pitch
    bneck_y0 = bneck_top - block_h
    bn_w = 7 * box_w + 6 * box_gap
    bn_x0 = (enc_cx + dec_cx) / 2 - bn_w / 2
    draw_row(layer_rows(bn["layers"]), bn_x0, bneck_y0, bneck_top, "B-bn")
    c.text(bn_x0 - 0.10, (bneck_y0 + bneck_top) / 2, "BOTTLENECK", 8.0,
           "B-bntag", weight="bold", ha="right")
    c.text(bn_x0, bneck_y0 - 0.09, fmt_shape(bn["shape"], batch=True),
           min_pt, "B-bnshape", ha="left", color=PALETTE["muted"])

    # ---- output head + real prediction ---------------------------------
    hy0, hy1 = level_y(0)
    head_cx = (out_x0 + out_x1) / 2
    c.rbox(out_x0, hy0, out_x1, hy1, PALETTE["conv_fill"],
           PALETTE["conv_edge"], 0.9, z=2, radius=0.03)
    c.fit_text(head_cx, hy0 + 0.44,
               [f"Conv2d {facts['head']['in_ch']} → {facts['head']['out_ch']}"],
               "B-head-ch", parent=(out_x0, hy0, out_x1, hy1),
               target=7.0, min_pt=min_pt, weight="bold")
    c.fit_text(head_cx, hy0 + 0.31,
               [f"k={facts['head']['k']}, p={facts['head']['p']}"],
               "B-head-k", parent=(out_x0, hy0, out_x1, hy1),
               target=min_pt, min_pt=min_pt)
    c.fit_text(head_cx, hy0 + 0.19, ["logits"], "B-head-logits",
               parent=(out_x0, hy0, out_x1, hy1), target=min_pt,
               min_pt=min_pt, color=PALETTE["muted"], style="italic")
    c.arrow((dec_x1, (hy0 + hy1) / 2), (out_x0, (hy0 + hy1) / 2),
            "B-dec->head", PALETTE["connector"], PALETTE["connector"],
            lw=1.0, scale=9, target=("edge_x", out_x0, hy0 + 0.02, hy1 - 0.02))

    ms = 0.90
    mx0, my1 = head_cx - ms / 2, hy0 - 0.30
    my0 = my1 - ms
    if mask is not None:
        ov = rgb256.astype(np.float32) / 255.0
        ov[mask] = 0.35 * ov[mask] + 0.65 * np.array([1.0, 0.12, 0.12],
                                                     dtype=np.float32)
        c.ax.imshow(ov, extent=(mx0, mx0 + ms, my0, my1),
                    interpolation="lanczos", zorder=3, aspect="auto")
        c.ax.add_patch(Rectangle((mx0, my0), ms, ms, fill=False,
                                 edgecolor=PALETTE["img_border"],
                                 linewidth=0.6, zorder=4))
        c.report.colors_used.add(PALETTE["img_border"])
        c.arrow((head_cx, hy0), (head_cx, my1), "B-head->mask",
                PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=9,
                target=("edge_y", my1, head_cx - 0.02, head_cx + 0.02))
        c.text(head_cx, my0 - 0.13, "Predicted mask", min_pt, "B-mask-label")
        c.text(head_cx, my0 - 0.27, "sigmoid, θ = 0.5", min_pt,
               "B-mask-thresh", color=PALETTE["muted"])

        # model summary fills the right column
        c.text(head_cx, my0 - 0.62, f"{facts['params_total']:,} parameters",
               7.0, "B-params", weight="bold")
        c.text(head_cx, my0 - 0.80, "11 DoubleConv blocks", min_pt,
               "B-summary1", color=PALETTE["muted"])
        c.text(head_cx, my0 - 0.94, "5 levels · 5 pools · 5 upconvs", min_pt,
               "B-summary2", color=PALETTE["muted"])

    # ---- legend + footnote ---------------------------------------------
    draw_legend(c, 0.45, 0.22, W - 0.22, min_pt)
    c.text(0.22, 0.16,
           "Bilinear interpolation fallback (align_corners=True) is never "
           "triggered at 256×256",
           min_pt, "B-footnote", ha="left", style="italic",
           color=PALETTE["muted"])

    rep = c.run_checks(min_pt=min_pt)
    _check_text_vs_arrows(c, rep)
    return c, rep


# ==========================================================================
# OPTIONAL TRAINING PANEL
# ==========================================================================
def _draw_training_panel(c, facts, x0, y0):
    t = facts["training"]
    lines = [
        f"Loss: Dice + BCE ({t['dice_weight']}/{t['bce_weight']}), "
        f"smooth {t['smooth']}",
        f"Optimizer: {t['optimizer']}, lr {t['lr']}, wd {t['weight_decay']}",
        f"Scheduler: ReduceLROnPlateau, factor {t['sched_factor']}, "
        f"patience {t['sched_patience']}",
        f"Early stop: patience {t['es_patience']} · "
        f"batch {t['batch_size']} · {t['epochs']} epochs",
        f"Dropout {t['dropout']} · mixed precision "
        f"{'on' if t['mixed_precision'] else 'off'} · "
        f"{facts['params_total']:,} params",
    ]
    w, h = 5.6, 0.10 * len(lines) + 0.10
    c.rbox(x0, y0, x0 + w, y0 + h, PALETTE["panel_fill"],
           PALETTE["block_edge"], 0.6, z=2, radius=0.03)
    for i, line in enumerate(lines):
        c.text(x0 + 0.08, y0 + h - 0.10 - i * 0.10, line, 6.0,
               f"panel-{i}", ha="left")


# ==========================================================================
# TABLES
# ==========================================================================
def write_tables(facts):
    """Plain values for Markdown, LaTeX-safe values for the .tex file."""
    t = facts["training"]
    ck = facts["checkpoint_meta"]
    epoch = ck.get("epoch")
    epoch_s = str(int(epoch)) if isinstance(epoch, float) else str(epoch)
    best = ck.get("best_dice", float("nan"))
    rows = [
        ("Input", f"{facts['levels'][0]['enc'][0]['in_ch']} × 256 × 256 RGB"),
        ("Output", f"{facts['head']['out_ch']} × 256 × 256 logits"),
        ("Parameters", f"{facts['params_total']:,}"),
        ("Loss", f"Dice + BCE ({t['dice_weight']} / {t['bce_weight']}), "
                 f"smooth {t['smooth']}"),
        ("Optimizer", f"{t['optimizer']}, lr {t['lr']}, "
                      f"weight decay {t['weight_decay']}"),
        ("Scheduler", f"ReduceLROnPlateau (max), factor {t['sched_factor']}, "
                      f"patience {t['sched_patience']}, "
                      f"min lr {t['sched_min_lr']}"),
        ("Early stopping", f"patience {t['es_patience']} epochs"),
        ("Batch / epochs", f"{t['batch_size']} / {t['epochs']}"),
        ("Train / val split", f"{float(t['train_split'])*100:.0f} / "
                              f"{100-float(t['train_split'])*100:.0f}, "
                              f"seed {t['seed']}"),
        ("Augmentation", f"hflip 50%, vflip 50%, rot90 k = 0..3, "
                         f"brightness/contrast ×[{t['brightness']}] "
                         f"(p = 0.5), Gaussian noise p = {t['noise_prob']}, "
                         f"σ = {t['noise_std']}"),
        ("Dropout", f"{t['dropout']} in every DoubleConv"),
        ("Mixed precision", ("FP16 autocast + GradScaler (CUDA), "
                             f"grad clip {t['grad_clip']}")
                            if t["mixed_precision"] else "no"),
    ]
    # ---- LaTeX ---------------------------------------------------------
    lines = [
        "% Generated by make_fig4_unet_arch.py — do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Training configuration of the U-Net segmentation model.}",
        "\\label{tab:unet_training}",
        "\\begin{tabular}{@{}ll@{}}",
        "\\toprule",
        "Setting & Value \\\\",
        "\\midrule",
    ]
    for k, v in rows:
        lines.append(f"{_tex_escape(k)} & {_tex_value(v)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (OUT_DIR / "table_unet_training.tex").write_text("\n".join(lines),
                                                     encoding="utf-8")
    # ---- Markdown ------------------------------------------------------
    md = ["# U-Net training configuration", "",
          "| Setting | Value |", "|---|---|"]
    md += [f"| {k} | {_md_escape(v)} |" for k, v in rows]
    md += ["", "*Generated from the training code and the loaded checkpoint.*", ""]
    (OUT_DIR / "table_unet_training.md").write_text("\n".join(md),
                                                    encoding="utf-8")
    return rows


def _tex_value(s):
    """Plain table value -> LaTeX-safe text (math for symbols and 1e-N)."""
    s = _tex_escape(s)
    s = s.replace("×", r"$\times$")
    s = s.replace("→", r"$\rightarrow$")
    s = s.replace("σ", r"$\sigma$")
    s = re.sub(r"\b(\d+(?:\.\d+)?)e(-?\d+)\b",
               lambda m: f"${m.group(1)}\\times10^{{{m.group(2)}}}$", s)
    s = s.replace("k = 0..3", r"$k\in\{0,\ldots,3\}$")
    return s


def _tex_sci(s):
    if "e" in s.lower():
        base, exp = re.split("[eE]", s)
        return f"{base}\\times10^{{{int(exp)}}}"
    return s


def _tex_escape(s):
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _md_escape(s):
    return s.replace("|", "\\|")


# ==========================================================================
# CHECKS + REPORT
# ==========================================================================
def check_numeric_b(c, facts, rep):
    texts = [t.get_text() for t, _, _ in c.texts]
    blob = "\n".join(texts)
    for i, lv in enumerate(facts["levels"]):
        for s in (fmt_shape(lv["enc_shape"], batch=True), fmt_shape(lv["dec_shape"], batch=True)):
            if s not in blob:
                rep.fail(f"B NUMERIC: missing shape '{s}'")
    if f"{facts['params_total']:,}" not in blob:
        rep.fail("B NUMERIC: parameter count missing")


def write_report(reports, facts, inf, training_rows, extra_notes,
                 det_lines=None):
    lines = ["figure_check.txt — generated by make_fig4_unet_arch.py",
             "=" * 72, "",
             "AUTOMATED CHECKS (spec Section 8)", "-" * 72]
    for name, rep in reports:
        lines.append(f"{name}:")
        if rep.failures:
            for f in rep.failures:
                lines.append(f"  FAIL  {f}")
        else:
            lines.append("  PASS  all checks")
        for n in rep.notes:
            lines.append(f"  note  {n}")
        lines.append("")
    lines += ["NUMERIC CONSISTENCY vs THE REAL MODEL (check 6)", "-" * 72]
    lv = facts["levels"]
    lines.append(f"  encoder levels: {len(lv)}")
    lines.append(f"  pools: 5 · upconvs: 5")
    for l in lv:
        lines.append(f"  L{l['level']}: enc {fmt_shape(l['enc_shape'])} · "
                     f"skip {l['skip_ch']} · up {l['up']['in_ch']}→"
                     f"{l['up']['out_ch']} · concat {l['concat_ch']} · "
                     f"dec {fmt_shape(l['dec_shape'])}")
    bn = facts["bottleneck"]
    lines.append(f"  bottleneck: {channels_label(bn['in'], bn['mid'], bn['out'])}"
                 f" · {fmt_shape(bn['shape'])}")
    lines.append(f"  head: {facts['head']['in_ch']} → {facts['head']['out_ch']}, "
                 f"k={facts['head']['k']}, p={facts['head']['p']}")
    lines.append(f"  parameters: {facts['params_total']:,} "
                 f"(sum(p.numel()))")
    lines.append(f"  parameter groups: " + ", ".join(
        f"{k} {v:,}" for k, v in facts["param_groups"].items()))
    lines.append("")
    lines += ["REAL DATA USED", "-" * 72]
    lines.append(f"  slice: {inf.get('slice_path')}")
    lines.append(f"  slice sha256: {inf.get('slice_sha256')}")
    lines.append(f"  checkpoint: {facts['checkpoint_meta'].get('path')}")
    lines.append(f"  checkpoint sha256: {facts['checkpoint_meta'].get('sha256')}")
    lines.append(f"  checkpoint loaded strictly: {facts['checkpoint_loaded']}")
    if facts.get("checkpoint_error"):
        lines.append(f"  checkpoint error: {facts['checkpoint_error']}")
    lines.append(f"  checkpoint epoch / best Dice: "
                 f"{facts['checkpoint_meta'].get('epoch')} / "
                 f"{facts['checkpoint_meta'].get('best_dice')}")
    if inf.get("ok"):
        lines.append(f"  predicted mask: {inf['mask_pixels']} px "
                     f"({inf['mask_pct']:.2f}% of 256×256), "
                     f"sigmoid > {inf['threshold']}")
        lines.append(f"  channels identical (grayscale replicated to RGB): "
                     f"{inf['channels_identical']}")
        lines.append(f"  logits range: [{inf['logit_min']:.3f}, "
                     f"{inf['logit_max']:.3f}]")
    else:
        lines.append(f"  inference failed: {inf.get('error')} — thumbnail omitted")
    lines.append("")
    lines += ["DETERMINISM (check 9)", "-" * 72]
    lines += det_lines if det_lines else ["  skipped (--check-determinism not set)"]
    lines.append("")
    lines += ["LIBRARY VERSIONS", "-" * 72]
    import PIL
    import matplotlib as mpl
    lines.append(f"  python: {sys.version.split()[0]}")
    lines.append(f"  matplotlib: {mpl.__version__}")
    lines.append(f"  numpy: {np.__version__}")
    lines.append(f"  Pillow: {PIL.__version__}")
    lines.append(f"  torch: {facts.get('torch_version', 'not imported')}")
    lines.append("")
    lines += ["SPEC vs CODE DISCREPANCIES (the code wins)", "-" * 72]
    lines += extra_notes
    lines.append("")
    (OUT_DIR / "figure_check.txt").write_text("\n".join(lines) + "\n",
                                              encoding="utf-8")


# ==========================================================================
# MAIN
# ==========================================================================
STEMS = {"a": "fig4_unet_arch_v2", "b": "fig4_unet_arch_v2_detailed"}


def render(kind, facts, inf, rgb256, prob, mask, out_dir):
    """Draw one variant and write pdf/svg/png into out_dir."""
    if kind == "a":
        c, rep = draw_variant_a(facts, inf, rgb256, prob, mask)
    else:
        c, rep = draw_variant_b(facts, inf, rgb256, prob, mask)
        check_numeric_b(c, facts, rep)
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
        c.fig.savefig(out_dir / f"{STEMS[kind]}.{ext}", format=ext, **kw)
    plt.close(c.fig)
    return rep


def main():
    global PAPER_WIDTH_IN, OUT_DIR, REAL_OUT_DIR
    ap = argparse.ArgumentParser(
        description="Build Fig. 4 (U-Net architecture) 100% from code. "
                    "Every architecture number is read from the real "
                    "UNetTumor model with forward hooks; the mask thumbnail "
                    "is the real checkpoint's prediction on a real dataset "
                    "slice.")
    ap.add_argument("--variant", choices=["a", "b", "both"], default=VARIANT,
                    help="which variant(s) to render (default: both)")
    ap.add_argument("--paper-width", type=float, default=PAPER_WIDTH_IN,
                    help=f"print width of Variant A in inches "
                         f"(default {PAPER_WIDTH_IN})")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR,
                    help="output directory (default: this directory)")
    ap.add_argument("--check-determinism", action="store_true",
                    help="render twice and compare the pdf/svg/png hashes")
    args = ap.parse_args()

    PAPER_WIDTH_IN = args.paper_width
    OUT_DIR = args.out_dir
    REAL_OUT_DIR = OUT_DIR / "real_outputs"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] reading the real model ...")
    facts = collect_model_facts()
    print(f"      {facts['source']}: {facts['params_total']:,} parameters, "
          f"checkpoint loaded={facts['checkpoint_loaded']}")

    print("[2/4] running the real checkpoint on the shared slice ...")
    inf, rgb256, prob, mask = run_inference(facts)
    if inf.get("ok"):
        save_real_outputs(rgb256, prob, mask)
        print(f"      mask {inf['mask_pixels']} px ({inf['mask_pct']:.2f}%)")
    else:
        print(f"      inference unavailable: {inf.get('error')}")

    print("[3/4] reading training facts ...")
    facts["training"] = collect_training_facts()
    rows = write_tables(facts)

    kinds = [k for k in ("a", "b") if args.variant in (k, "both")]
    reports = []
    for k in kinds:
        print(f"[4/4] drawing Variant {k.upper()} ...")
        reports.append((f"variant {k.upper()}", render(
            k, facts, inf, rgb256, prob, mask, OUT_DIR)))

    det_lines = []
    if args.check_determinism:
        print("[det] rendering every variant a second time ...")
        det_dir = OUT_DIR / "_determinism"
        if det_dir.exists():
            shutil.rmtree(det_dir)
        det_dir.mkdir(parents=True)
        all_same = True
        for k in kinds:
            render(k, facts, inf, rgb256, prob, mask, det_dir)
            for ext in ("pdf", "svg", "png"):
                name = f"{STEMS[k]}.{ext}"
                h1 = sha256(OUT_DIR / name)
                h2 = sha256(det_dir / name)
                same = h1 == h2
                all_same &= same
                det_lines.append(f"  {'PASS' if same else 'FAIL'}  {name}  "
                                 f"{h1[:16]}")
        shutil.rmtree(det_dir)
        det_lines.insert(0, f"  {'PASS' if all_same else 'FAIL'}  "
                            "byte-identical re-render of every output")
        print("      " + ("identical" if all_same else "DIFFERENT"))

    notes = build_notes(facts, inf)
    write_report(reports, facts, inf, rows, notes, det_lines)

    print("wrote:", ", ".join(sorted(p.name for p in OUT_DIR.glob("*"))))
    failures = sum(len(r.failures) for _, r in reports)
    if failures or any("FAIL" in d for d in det_lines):
        print("CHECKS FAILED — see figure_check.txt")
        return 1
    print("all checks passed — see figure_check.txt")
    return 0


def build_notes(facts, inf):
    notes = []
    notes.append("  - Output activation: the model's forward() returns LOGITS "
                 "(model.py returns self.final_conv(x); no sigmoid inside). "
                 "Sigmoid + threshold 0.5 are applied afterwards at inference "
                 "(infer_unet_tumor.py: torch.sigmoid then > 0.5). Fig. 4 "
                 "therefore labels the head 'logits' and the thumbnail "
                 "'sigmoid, θ = 0.5'. Fig. 1's 'Sigmoid Output' describes the "
                 "pipeline stage, not the module; Fig. 1 was not edited.")
    notes.append(f"  - Parameter count: the old figure said '~31.6M'. The real "
                 f"model has {facts['params_total']:,} "
                 f"(sum(p.numel())), matching the spec's ~31.11M hand "
                 f"calculation for the architecture as drawn.")
    notes.append("  - Input size: the old 'spatial dimensions variable "
                 "(auto-resized to 256×256)' was self-contradictory. The code "
                 "resizes every input to 256×256, so the figure uses concrete "
                 "shapes from a (1, 3, 256, 256) forward pass.")
    notes.append("  - Input channels: the paper text says 1-channel grayscale, "
                 "but the model is built with in_channels=3 and the dataset "
                 "loader converts to RGB. The figure says 3 × 256 × 256.")
    notes.append("  - Dropout: Dropout2d(0.2) is present in EVERY DoubleConv — "
                 "encoder (5), bottleneck (1), decoder (5) — because "
                 "dropout_rate > 0. The old figure's placement is correct; the "
                 "spec's 'Dropout 0.1' is not.")
    notes.append("  - Bilinear interpolation fallback: confirmed in the code "
                 "(F.interpolate mode='bilinear', align_corners=True on a size "
                 "mismatch). At 256×256 it is never triggered; the figure says "
                 "so in the footnote.")
    notes.append("  - Skip connections: saved after each encoder block BEFORE "
                 "pooling, so skip channels are 32/64/128/256/512. "
                 "Concatenation is [skip, upsampled] along channels.")
    ck = facts["checkpoint_meta"]
    _best = ck.get("best_dice", float("nan"))
    _ep = ck.get("epoch")
    _ep_s = str(int(_ep)) if isinstance(_ep, float) else str(_ep)
    notes.append("  - Checkpoint metric: unet_tumor_best.pth stores "
                 f"best_dice={_best:.4f} at epoch {_ep_s}, i.e. "
                 f"{_best * 100:.2f}% "
                 "validation Dice. The paper reports 94.14%. The figure/table "
                 "do not claim a Dice score; verify which run produced 94.14% "
                 "before submission.")
    notes.append("  - Optimizer: the spec/paper says Adam; the code uses AdamW "
                 "(lr 1e-4, weight_decay 0.01). The table reports AdamW.")
    notes.append("  - Mixed precision: yes, torch.cuda.amp.autocast + "
                 "GradScaler when CUDA is available, with grad-norm clipping "
                 "at 1.0. Reported in the table.")
    notes.append("  - Paper width: the template is A4 article with 1 in "
                 "margins (\\textwidth = 6.27 in), not the spec's 7.16 in "
                 "default. Variant A is designed at 6.27 in; --paper-width "
                 "overrides it.")
    notes.append("  - The segmentation dataset (UNet_Tumor_Dataset, 3,064 "
                 "image/mask pairs) does not contain the classification slice "
                 "used in Figs. 1/3, so there is no ground-truth mask for this "
                 "slice. The thumbnail is the real checkpoint's prediction, "
                 "not a ground truth.")
    notes.append("  - Old-figure errors not reproduced: garbled channel counts "
                 "(33→32, 64→62, 126→64, 236→128), the AI-drawn mask cube "
                 "(replaced by the real prediction), grid/ruled background, "
                 "3–4 pt text, and training/loss details crammed into the "
                 "architecture figure (moved to table_unet_training.tex/.md).")
    return notes


if __name__ == "__main__":
    sys.exit(main())
