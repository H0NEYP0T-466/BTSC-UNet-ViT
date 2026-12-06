#!/usr/bin/env python3
"""
Fig. 1 — BTSC-UNet-ViT pipeline diagram, generated 100% by this script.

Every box, arrow, colour and string is drawn with matplotlib from the layout
constants below.  No image-generation model, no traced artwork, no synthetic
brains: the only raster pixels embedded are (a) real MRI slices from the
project dataset and, in Variant B, (b) real mask / heatmap / overlay /
segmented-image artifacts produced by the repo's own inference code
(backend/app/models/vit + backend/app/models/unet_tumor).

Design is done AT print size: the canvas data coordinates are inches and the
figure is 6.27 in wide (= \textwidth of the A4 article template in
ResearchPaper/BTSC-UNet-ViT.tex, 1 in margins).  The script measures every
text with the renderer and shrinks it towards MIN_PT (6.5 pt) if it would
overflow its box; anything that still overflows is reported and the run fails.

Style helpers, the palette discipline and the automated checks live in
figures/common/figstyle.py, shared with Fig. 3.

Usage (run with the backend venv python so Variant B can load the checkpoints):
    backend/venv/bin/python make_fig1_pipeline.py
    backend/venv/bin/python make_fig1_pipeline.py --variant a
    backend/venv/bin/python make_fig1_pipeline.py --check-determinism

Outputs (in this directory):
    fig1_pipeline.pdf / .svg / .png                (Variant A)
    fig1_pipeline_with_outputs.pdf / .svg / .png   (Variant B, real inference)
    real_outputs/                                  (real inference artifacts)
    figure_check.txt                               (automated checks + notes)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from figstyle import (FigCanvas, Report, MIN_PT, BODY_PT, TITLE_PT, SMALL_PT,
                      PAD_IN, sha256, load_gray_square, fit_inside_box)

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image

# ==========================================================================
# CONFIG
# ==========================================================================
PAPER_WIDTH_IN = 6.27      # A4 article, 1 in margins -> \textwidth (see .tex)
FIG_HEIGHT_IN = 3.42       # ~0.545 x width (original AI figure was ~0.535)

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]

TITLE = False              # no big title inside the figure (caption carries it)
SHOW_PATHS = False         # True -> print the real backend file paths
SHOW_CLASS_THUMBS = False  # True -> real dataset thumb beside each class circle
VARIANT_B = True           # True -> run the repo's real ViT+UNet inference

# --- dataset (real images only) -------------------------------------------
REPO = Path(__file__).resolve().parents[2]          # .../BTSC-UNet-ViT
BACKEND = REPO / "backend"
DATASET_DIR = BACKEND / "dataset" / "Vit_Dataset"
SAMPLE_CLASS_DIR = "giloma"    # on-disk folder name; the dataset misspells glioma
SAMPLE_FRONT = "brain_glioma_0035.jpg"   # clear, well-centred ring lesion
SAMPLE_BACK = "brain_glioma_0006.jpg"    # second slice for the stack

OUT_DIR = Path(__file__).resolve().parent
REAL_OUT_DIR = OUT_DIR / "real_outputs"

# ==========================================================================
# PALETTE (sampled from the original design; every colour used is in here)
# ==========================================================================
PALETTE = {
    "page_bg":               "#FFFFFF",
    "preproc_fill":          "#D4E2F3", "preproc_edge":          "#5F7BAA",
    "step_fill":             "#EAF1FA", "step_edge":             "#7A8FAE",
    "vit_fill":              "#F9EBBF", "vit_edge":              "#C9A24A",
    "vit_inner_fill":        "#FDF4D6", "vit_inner_edge":        "#C2A966",
    "unet_fill":             "#DCC7DA", "unet_edge":             "#845D87",
    "unet_inner_fill":       "#F0E4EF", "unet_inner_edge":       "#855B87",
    "out_fill":              "#D3D4D1", "out_edge":              "#403C3C",
    "out_inner_fill":        "#F1F2EE", "out_inner_edge":        "#6B6B6B",
    "notumor_fill":          "#D3D3CF", "notumor_edge":          "#404040",
    "circle_fill":           "#E94347", "circle_edge":           "#712126",
    "red_arrow":             "#E95958", "red_arrow_edge":        "#9E3732",
    "unet_out_arrow":        "#D5BCD2", "unet_out_arrow_edge":   "#845D87",
    "preproc_vit_arrow":     "#D8E5F5", "preproc_vit_arrow_edge": "#5F7BAA",
    "input_arrow":           "#C8C6C1", "input_arrow_edge":      "#6B6B6B",
    "fan_line":              "#595959",
    "text":                  "#181716",
    "img_border":            "#181716",
}

# ==========================================================================
# GEOMETRY (inches; x -> right, y -> up).  Named variables only.
# ==========================================================================
ML, MR = 0.05, 0.074              # page margins
IN_W = 0.36                       # input column
G1 = 0.10                         # input -> preprocessing gutter
PRE_W = 1.15                      # preprocessing block
G2 = 0.135                        # preprocessing -> ViT gutter (rotated label)
VIT_W = 1.09                      # ViT block
CH_W = 0.64                       # class-circle channel
G3 = 0.10                         # channel -> UNet gutter
UNET_W = 1.03                      # UNet block
OG = 0.627                        # UNet -> outputs gutter (labels + thumbs)
OUT_W = 0.914                     # final outputs block

X_IN0 = ML
X_IN1 = X_IN0 + IN_W
X_PRE0 = X_IN1 + G1
X_PRE1 = X_PRE0 + PRE_W
X_VIT0 = X_PRE1 + G2
X_VIT1 = X_VIT0 + VIT_W
X_CH0, X_CH1 = X_VIT1, X_VIT1 + CH_W
X_UNET0 = X_CH1 + G3
X_UNET1 = X_UNET0 + UNET_W
X_OUT0 = X_UNET1 + OG
X_OUT1 = X_OUT0 + OUT_W
assert abs(X_OUT1 - (PAPER_WIDTH_IN - MR)) < 1e-9, "width budget exceeded"

TOP = 3.34                        # top edge of all four blocks
PRE_Y0, PRE_Y1 = 0.34, TOP
VIT_Y0, VIT_Y1 = 1.10, TOP
UNET_Y0, UNET_Y1 = 0.75, TOP
OUT_Y0, OUT_Y1 = 0.35, TOP

CIRC_R = 0.125
CIRC_CX = 3.10
CIRC_YS = [2.80, 2.34, 1.88, 1.42]          # glioma, meningioma, pituitary, notumor
CLASS_LABEL_CX = (CIRC_CX + (X_CH1 + G3)) / 2   # centred above the red arrows
CLASS_LABEL_DY = 0.21                        # label centre above the arrow line
FAN_PORT = (X_VIT1, 1.88)                    # single port on ViT right edge

NOTUMOR_BOX = (2.48, 0.05, 3.60, 1.05)       # x0, y0, x1, y1

IN_CY = 1.85                                 # input image + A->B connector height
OUT_ARROW_YS = [3.05, 2.30, 1.55, 0.80]      # UNet right-edge ports, top->down

STEP_H, STEP_GAP = 0.32, 0.11
STEP_TOP = PRE_Y1 - 0.08 - 0.33 - 0.06       # below 2-line block title

# ==========================================================================
# CONTENT (verified against backend code; see DISCREPANCIES in the checks)
# ==========================================================================
STEPS = [
    ["Grayscale", "Conversion"],
    ["Denoising", "(NLM, h = 8)"],
    ["Bilateral Filter"],
    ["Contrast Enhancement", "(CLAHE, clip ≈ 1.5)"],
    ["Sharpening"],
    ["Normalization"],
]
VIT_TF = (["Input Transforms"], ["RGB · 224×224", "ImageNet norm"])
VIT_INF = (["ViT Inference"],
           ["Patch Embedding", "(16×16)", "12-Layer", "Transformer Encoder",
            "Multi-Head Attention", "MLP · LayerNorm"])
UNET_TF = (["Input Transforms"], ["Convert to RGB", "Resize 256×256"])
UNET_INF = (["UNet Tumor", "Inference"],
            ["Encoder–Decoder", "Skip Connections", "DoubleConv Blocks",
             "MaxPool & UpConv", "Bottleneck", "Sigmoid Output"])
OUT_JSON = (["Return", "JSON/Objects"],
            ["classification:", "{class label,", "confidence /", "probabilities}",
             "segmentation:", "{mask, overlay,", "heatmap,", "segmented",
             "image}", "(tumor detected)"])
OUT_STORE = (["Storage &", "Logging"],
             ["Artifacts saved", "via storage", "service", "Structured logs",
              "at each stage"])
NOTUMOR_TITLE = ["Output: Classification", "Result Only"]
NOTUMOR_JSON = ["JSON: {classification:", "class label,",
                "confidence /", "probabilities}"]
OUT_LABELS = [["Binary Mask"], ["Probability", "Heatmap"],
              ["Overlay", "(Mask on", "Original)"], ["Segmented", "Image"]]
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]

PATHS = {
    "pre": "backend/app/utils/preprocessing.py",
    "vit": "backend/app/models/vit/",
    "unet": "backend/app/models/unet_tumor/",
    "pipe": "backend/app/services/pipeline_service.py",
}

DISCREPANCIES = [
    "CLAHE clip limit: spec said ~2.0; code uses settings.CLAHE_CLIP_LIMIT = 1.5 "
    "(config.py:77, passed by pipeline_service.py:108). Figure shows 1.5.",
    "Denoising: spec said 'Denoising / Median Filter'; code defaults to non-local "
    "means (h=8, preprocessing.py:409-414); Figure says 'Denoising (NLM, h = 8)'.",
    "Bilateral filter: code uses a light edge-preserving bilateral filter "
    "(d=3, sigmaColor=30, sigmaSpace=30, preprocessing.py:288) with preserve_detail=True; "
    "Figure says 'Bilateral Filter'.",
    "Sharpening: unsharp mask radius=1.0, amount=1.0 (config.py:81-82; the "
    "pipeline function defaults 1.5/1.5 are overridden by the service).",
    "Normalization: z-score rescaled to [0,255] uint8 (preprocessing.py:338-343, "
    "pipeline_service.py:113).",
    "'crop info': the spec's connector label said 'Normalized Image (and crop "
    "info)' but no crop metadata exists anywhere in the preprocessing/pipeline "
    "path (crop_to_bounding_box is only used inside UNet post-processing for the "
    "'segmented' artifact). Figure label is 'Normalized Image (H x W)'; the "
    "normalized image is a 2-D grayscale array.",
    "ViT 'Normalize' = ImageNet statistics mean=[0.485,0.456,0.406] "
    "std=[0.229,0.224,0.225] (infer_vit.py:51); UNet input is only scaled to "
    "[0,1] (infer_unet_tumor.py:114), no ImageNet stats.",
    "UNet architecture facts confirmed: DoubleConv encoder/decoder, MaxPool2d, "
    "bottleneck DoubleConv(512->1024), ConvTranspose2d upconv, skip connections, "
    "sigmoid (model.py). Post-processing: threshold 0.5, <100 tumor pixels falls "
    "back to the probability map, heatmap = 'hot' colormap blended 0.6/0.4 with "
    "the image, overlay = green (0,255,0) alpha 0.5, segmented = bbox crop with "
    "padding 10 (infer_unet_tumor.py).",
    "Dataset folder is spelled 'giloma' on disk (typo in the dataset itself); "
    "class labels in the figure use the code's spelling 'glioma'.",
    "Class index order in code is [notumor, glioma, meningioma, pituitary] "
    "(config.py:67); the figure shows the four class nodes in the spec's order "
    "glioma/meningioma/pituitary/notumor - labels are explicit so order is "
    "presentational only.",
    "Paper width: template is A4 article 12 pt with 1 in margins "
    "(ResearchPaper/BTSC-UNet-ViT.tex), so \\textwidth = 6.27 in, not the spec's "
    "7.16 in default. The figure is designed at 6.27 in.",
    "Variant B thumbnails sit below their output arrows (the gutter is too narrow "
    "to place them beside the labels); the outputs themselves are the real "
    "artifacts returned by segment_image().",
    "The repo's infer_unet_tumor.py calls matplotlib.cm.get_cmap, removed in "
    "matplotlib 3.9; this script shims it to matplotlib.colormaps[name] before "
    "importing the repo code (repo files untouched).",
    "Old AI-figure typos are not reproduced: 256x258 -> 256x256, 'lumor' -> "
    "tumor, garbled paths dropped (SHOW_PATHS=False).",
    "Wording: 'Encoder-Decoder with Skip Connections' is rendered as two stacked "
    "lines ('Encoder-Decoder' / 'Skip Connections') - the word 'with' is dropped "
    "so the line fits the 6.5 pt minimum at print width; all architecture "
    "elements are preserved. '(where tumor detected)' is shortened to "
    "'(tumor detected)' for the same reason.",
    "Preprocessing block carries the badge 'optional · default OFF' "
    "(skip_preprocessing defaults True in config.py); the six stages stay "
    "detailed because the UI exposes each one when the stage is enabled.",
    "Classification and Segmentation blocks carry model-selector lines: the "
    "figure depicts the benchmark path (ViT-B/16 classifier, U-Net segmenter); "
    "EffNetV2-B2 and U-Net++ are the selectable defaults in the deployment "
    "(backend/app/models/registry.py).",
]


# ==========================================================================
# ENV + REAL INFERENCE (Variant B) - uses the repo's own code, unmodified
# ==========================================================================
def check_env():
    import numpy
    import skimage  # noqa: F401  (needed by the repo's preprocessing code)
    return {"matplotlib": matplotlib.__version__,
            "PIL": Image.__version__,
            "numpy": numpy.__version__,
            "scikit-image": skimage.__version__}


def run_real_inference(log):
    """Run preprocess -> ViT classify -> UNet segment on the chosen input."""
    import matplotlib.cm as _cm  # shim for mpl>=3.9 (repo uses cm.get_cmap)
    if not hasattr(_cm, "get_cmap"):
        _cm.get_cmap = lambda name: matplotlib.colormaps[name]
    import cv2
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, str(BACKEND))
    from app.utils.preprocessing import preprocess_pipeline
    from app.config import settings
    from app.models.vit.infer_vit import get_vit_inference
    from app.models.unet_tumor.infer_unet_tumor import get_unet_tumor_inference
    from app.utils.imaging import read_image

    REAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_path = DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_FRONT
    image = read_image(str(img_path), as_rgb=True)      # real RGB array

    cfg = {"median_kernel_size": settings.MEDIAN_KERNEL_SIZE,
           "clahe_clip_limit": settings.CLAHE_CLIP_LIMIT,
           "clahe_tile_grid_size": settings.CLAHE_TILE_GRID_SIZE,
           "unsharp_radius": settings.UNSHARP_RADIUS,
           "unsharp_amount": settings.UNSHARP_AMOUNT,
           "preserve_detail": settings.MOTION_PRESERVE_DETAIL,
           "normalize_method": "zscore", "use_nlm_denoising": True,
           "nlm_h": settings.NLM_H}
    pre = preprocess_pipeline(image, config=cfg, image_id="fig1")
    normalized = pre["normalized"]

    vit = get_vit_inference()
    cls = vit.classify(normalized, image_id="fig1")
    log.append(f"inference: ViT predicted '{cls['class']}' "
               f"(confidence {cls['confidence']:.4f})")

    unet = get_unet_tumor_inference()
    seg = unet.segment_image(normalized, image_id="fig1")

    import cv2 as _cv
    _cv.imwrite(str(REAL_OUT_DIR / "input.png"), _cv.cvtColor(image, _cv.COLOR_RGB2BGR))
    for key in ("mask", "overlay", "segmented", "heatmap", "probability_map"):
        arr = seg[key]
        if arr.ndim == 2:
            _cv.imwrite(str(REAL_OUT_DIR / f"{key}.png"), arr)
        else:
            _cv.imwrite(str(REAL_OUT_DIR / f"{key}.png"),
                        _cv.cvtColor(arr, _cv.COLOR_RGB2BGR))
    meta = {"input_image": f"dataset/{SAMPLE_CLASS_DIR}/{SAMPLE_FRONT}",
            "predicted_class": cls["class"],
            "confidence": cls["confidence"],
            "probabilities": dict(zip(settings.VIT_CLASS_NAMES,
                                      [round(p, 4) for p in cls["probabilities"]])),
            "outputs": ["mask", "overlay", "segmented", "heatmap", "probability_map"]}
    (REAL_OUT_DIR / "inference_result.json").write_text(json.dumps(meta, indent=2))
    log.append("inference: real artifacts written to real_outputs/")
    return meta


# ==========================================================================
# FIGURE BUILDER (drawing via the shared FigCanvas)
# ==========================================================================
def build_figure(variant_b, thumbs, class_thumbs):
    c = FigCanvas(PAPER_WIDTH_IN, FIG_HEIGHT_IN, PALETTE, FONT_FAMILY,
                  PALETTE["text"], hashsalt="btsc-unet-vit-fig1")
    ax = c.ax
    rep = c.report
    W, H = c.W, c.H
    text, fit_text = c.text, c.fit_text
    rbox, inner_box, arrow, line, inset_image = c.rbox, c.inner_box, c.arrow, c.line, c.inset_image

    def block_title(cx, ytop, lines):
        y = ytop - 0.08
        for i, ln in enumerate(lines):
            text(cx, y - 0.08 - i * 0.165, ln, TITLE_PT, "block-title",
                 weight="bold")

    # ---------------- input column ----------------
    front = load_gray_square(DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_FRONT)
    back = load_gray_square(DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_BACK)
    off = 0.042
    s = 0.30
    inset_image(X_IN0 + IN_W / 2 + off / 2, IN_CY + off / 2, s, s, back, "input-back")
    inset_image(X_IN0 + IN_W / 2 - off / 2, IN_CY - off / 2, s, s, front, "input-front")
    fit_text(X_IN0 + IN_W / 2, IN_CY + s / 2 + off + 0.20, ["Input:", "MRI Image"],
             "input-title", target=7.0, weight="bold")
    fit_text(X_IN0 + IN_W / 2, IN_CY - s / 2 - off - 0.20,
             ["(grayscale", "or RGB)"], "input-sub", target=SMALL_PT)
    arrow((X_IN1, IN_CY), (X_PRE0, IN_CY), "input->preproc",
          PALETTE["input_arrow"], PALETTE["input_arrow_edge"], lw=1.0, scale=9,
          target=("edge_x", X_PRE0, PRE_Y0, PRE_Y1))

    # ---------------- preprocessing block ----------------
    rbox(X_PRE0, PRE_Y0, X_PRE1, PRE_Y1, PALETTE["preproc_fill"],
         PALETTE["preproc_edge"], 1.2)
    block_title((X_PRE0 + X_PRE1) / 2, PRE_Y1, ["Preprocessing"])
    fit_text((X_PRE0 + X_PRE1) / 2, PRE_Y1 - 0.37,
             ["optional · default OFF"], "preproc-optional",
             parent=(X_PRE0 + 0.04, PRE_Y1 - 0.47, X_PRE1 - 0.04, PRE_Y1 - 0.22),
             target=SMALL_PT, style="italic")
    if SHOW_PATHS:
        fit_text((X_PRE0 + X_PRE1) / 2, PRE_Y1 - 0.50, [PATHS["pre"]],
                 "paths-pre", target=SMALL_PT)
    sx0, sx1 = X_PRE0 + 0.06, X_PRE1 - 0.06
    for i, lines in enumerate(STEPS):
        stop = STEP_TOP - i * (STEP_H + STEP_GAP)
        sbot = stop - STEP_H
        rbox(sx0, sbot, sx1, stop, PALETTE["step_fill"], PALETTE["step_edge"], 0.8, z=2)
        fit_text((sx0 + sx1) / 2, (sbot + stop) / 2, lines, f"step{i+1}",
                 parent=(sx0, sbot, sx1, stop), target=BODY_PT)
        if i < len(STEPS) - 1:
            arrow(((X_PRE0 + X_PRE1) / 2, sbot),
                  ((X_PRE0 + X_PRE1) / 2, stop - STEP_H - STEP_GAP),
                  f"step{i+1}->step{i+2}", PALETTE["preproc_vit_arrow_edge"],
                  PALETTE["preproc_vit_arrow_edge"], lw=0.8, scale=6,
                  target=("edge_y", stop - STEP_H - STEP_GAP, sx0, sx1))

    # ---------------- preprocessing -> ViT connector ----------------
    arrow((X_PRE1, IN_CY), (X_VIT0, IN_CY), "preproc->vit",
          PALETTE["preproc_vit_arrow"], PALETTE["preproc_vit_arrow_edge"],
          lw=1.0, scale=9, target=("edge_x", X_VIT0, VIT_Y0, VIT_Y1))
    fit_text((X_PRE1 + X_VIT0) / 2, 2.40, ["Normalized Image (H × W)"],
             "conn-label", target=SMALL_PT, rotation=90)

    # ---------------- ViT block ----------------
    rbox(X_VIT0, VIT_Y0, X_VIT1, VIT_Y1, PALETTE["vit_fill"], PALETTE["vit_edge"], 1.2)
    block_title((X_VIT0 + X_VIT1) / 2, VIT_Y1, ["Classification"])
    fit_text((X_VIT0 + X_VIT1) / 2, VIT_Y1 - 0.31, ["ViT-B/16 (shown)"],
             "cls-selector-shown",
             parent=(X_VIT0 + 0.03, VIT_Y1 - 0.56, X_VIT1 - 0.03, VIT_Y1 - 0.21),
             target=SMALL_PT)
    fit_text((X_VIT0 + X_VIT1) / 2, VIT_Y1 - 0.46, ["EffNetV2-B2 (default)"],
             "cls-selector-default",
             parent=(X_VIT0 + 0.03, VIT_Y1 - 0.56, X_VIT1 - 0.03, VIT_Y1 - 0.21),
             target=SMALL_PT)
    if SHOW_PATHS:
        fit_text((X_VIT0 + X_VIT1) / 2, VIT_Y1 - 0.34, [PATHS["vit"]],
                 "paths-vit", target=SMALL_PT)
    ix0, ix1 = X_VIT0 + 0.06, X_VIT1 - 0.06
    cx = (X_VIT0 + X_VIT1) / 2
    b1_top = VIT_Y1 - 0.54
    b1_h = 0.54
    inner_box(ix0, b1_top - b1_h, ix1, b1_top, VIT_TF[0], VIT_TF[1], "vit-tf",
              PALETTE["vit_inner_fill"], PALETTE["vit_inner_edge"])
    arrow((cx, b1_top - b1_h), (cx, b1_top - b1_h - 0.16), "vit-tf->inf",
          PALETTE["vit_inner_edge"], PALETTE["vit_inner_edge"], lw=0.8, scale=6,
          target=("edge_y", b1_top - b1_h - 0.16, ix0, ix1))
    fit_text(cx - 0.06, b1_top - b1_h - 0.08, ["224×224×3"],
             "dim-vit", target=SMALL_PT, ha="right")
    b2_top = b1_top - b1_h - 0.16
    b2_h = 0.92
    inner_box(ix0, b2_top - b2_h, ix1, b2_top, VIT_INF[0], VIT_INF[1], "vit-inf",
              PALETTE["vit_inner_fill"], PALETTE["vit_inner_edge"])

    # ---------------- fan lines + class circles ----------------
    for cy_i, cname in zip(CIRC_YS, CLASS_NAMES):
        line(FAN_PORT, (CIRC_CX, cy_i), PALETTE["fan_line"], lw=1.0, z=2)
    for cy_i, cname in zip(CIRC_YS, CLASS_NAMES):
        if cname == "notumor":
            continue  # notumor branches DOWN only; no arrow into the UNet block
        arrow((CIRC_CX, cy_i), (X_UNET0, cy_i), f"red->{cname}",
              PALETTE["red_arrow"], PALETTE["red_arrow_edge"], lw=1.6,
              scale=11, z=3, target=("edge_x", X_UNET0, UNET_Y0, UNET_Y1),
              source="circle")
    for cy_i, cname in zip(CIRC_YS, CLASS_NAMES):
        c.circle_centres.append((CIRC_CX, cy_i))
        circ = Circle((CIRC_CX, cy_i), CIRC_R, facecolor=PALETTE["circle_fill"],
                      edgecolor=PALETTE["circle_edge"], linewidth=1.2, zorder=4)
        ax.add_patch(circ)
        rep.colors_used.update([PALETTE["circle_fill"], PALETTE["circle_edge"]])
        fit_text(CLASS_LABEL_CX, cy_i + CLASS_LABEL_DY, [cname],
                 f"class-{cname}", target=SMALL_PT)
        if class_thumbs and cname in class_thumbs:
            tw, th = fit_inside_box(class_thumbs[cname], 0.15, 0.15)
            tx = CIRC_CX - 0.16 if cname == "notumor" else CIRC_CX
            inset_image(tx, cy_i - CIRC_R - 0.10, tw, th, class_thumbs[cname],
                        f"thumb-{cname}")

    # ---------------- notumor branch ----------------
    nx0, ny0, nx1, ny1 = NOTUMOR_BOX
    arrow((CIRC_CX, CIRC_YS[3]), (CIRC_CX, ny1), "notumor->out",
          PALETTE["red_arrow"], PALETTE["red_arrow_edge"], lw=1.6, scale=11,
          z=3, target=("edge_y", ny1, nx0, nx1), source="circle")
    rbox(nx0, ny0, nx1, ny1, PALETTE["notumor_fill"], PALETTE["notumor_edge"], 1.2)
    ncx = (nx0 + nx1) / 2
    _, tb, _ = fit_text(ncx, ny1 - 0.08, NOTUMOR_TITLE, "notumor-title",
                        parent=(nx0, ny0, nx1, ny1), target=7.0, weight="bold",
                        va="top")
    jx0, jx1 = nx0 + 0.06, nx1 - 0.06
    jy1 = tb[1] - 0.05
    jy0 = ny0 + 0.06
    rbox(jx0, jy0, jx1, jy1, PALETTE["out_inner_fill"], PALETTE["out_inner_edge"],
         0.8, z=2)
    fit_text(ncx, (jy0 + jy1) / 2, NOTUMOR_JSON, "notumor-json",
             parent=(jx0, jy0, jx1, jy1), target=SMALL_PT)

    # ---------------- UNet block ----------------
    rbox(X_UNET0, UNET_Y0, X_UNET1, UNET_Y1, PALETTE["unet_fill"],
         PALETTE["unet_edge"], 1.2)
    block_title((X_UNET0 + X_UNET1) / 2, UNET_Y1, ["Segmentation"])
    fit_text((X_UNET0 + X_UNET1) / 2, UNET_Y1 - 0.31, ["U-Net (shown)"],
             "seg-selector-shown",
             parent=(X_UNET0 + 0.03, UNET_Y1 - 0.56, X_UNET1 - 0.03, UNET_Y1 - 0.21),
             target=SMALL_PT)
    fit_text((X_UNET0 + X_UNET1) / 2, UNET_Y1 - 0.46, ["U-Net++ (default)"],
             "seg-selector-default",
             parent=(X_UNET0 + 0.03, UNET_Y1 - 0.56, X_UNET1 - 0.03, UNET_Y1 - 0.21),
             target=SMALL_PT)
    if SHOW_PATHS:
        fit_text((X_UNET0 + X_UNET1) / 2, UNET_Y1 - 0.50, [PATHS["unet"]],
                 "paths-unet", target=SMALL_PT)
    ux0, ux1 = X_UNET0 + 0.06, X_UNET1 - 0.06
    ucx = (X_UNET0 + X_UNET1) / 2
    u1_top = UNET_Y1 - 0.54
    u1_h = 0.54
    inner_box(ux0, u1_top - u1_h, ux1, u1_top, UNET_TF[0], UNET_TF[1], "unet-tf",
              PALETTE["unet_inner_fill"], PALETTE["unet_inner_edge"])
    arrow((ucx, u1_top - u1_h), (ucx, u1_top - u1_h - 0.16), "unet-tf->inf",
          PALETTE["unet_inner_edge"], PALETTE["unet_inner_edge"], lw=0.8, scale=6,
          target=("edge_y", u1_top - u1_h - 0.16, ux0, ux1))
    fit_text(ucx - 0.06, u1_top - u1_h - 0.08, ["256×256×3"],
             "dim-unet", target=SMALL_PT, ha="right")
    u2_top = u1_top - u1_h - 0.16
    u2_h = 1.04
    inner_box(ux0, u2_top - u2_h, ux1, u2_top, UNET_INF[0], UNET_INF[1], "unet-inf",
              PALETTE["unet_inner_fill"], PALETTE["unet_inner_edge"])

    # ---------------- outputs block ----------------
    rbox(X_OUT0, OUT_Y0, X_OUT1, OUT_Y1, PALETTE["out_fill"], PALETTE["out_edge"], 1.2)
    block_title((X_OUT0 + X_OUT1) / 2, OUT_Y1, ["Final Outputs", "& Artifacts"])
    ox0, ox1 = X_OUT0 + 0.06, X_OUT1 - 0.06
    ocx = (X_OUT0 + X_OUT1) / 2
    o1_top = OUT_Y1 - 0.50
    o1_h = 1.43
    inner_box(ox0, o1_top - o1_h, ox1, o1_top, OUT_JSON[0], OUT_JSON[1], "out-json",
              PALETTE["out_inner_fill"], PALETTE["out_inner_edge"])
    o2_top = o1_top - o1_h - 0.10
    o2_h = 0.94
    inner_box(ox0, o2_top - o2_h, ox1, o2_top, OUT_STORE[0], OUT_STORE[1], "out-store",
              PALETTE["out_inner_fill"], PALETTE["out_inner_edge"])

    # ---------------- output arrows (+ Variant B thumbnails) ----------------
    for yport, lab in zip(OUT_ARROW_YS, OUT_LABELS):
        arrow((X_UNET1, yport), (X_OUT0, yport), "unet->out",
              PALETTE["unet_out_arrow"], PALETTE["unet_out_arrow_edge"],
              lw=1.2, scale=9, target=("edge_x", X_OUT0, OUT_Y0, OUT_Y1))
        ogx = (X_UNET1 + X_OUT0) / 2
        fit_text(ogx, yport + 0.10 + 0.11 * (len(lab) - 1) + 0.045, lab,
                 f"out-label-{lab[0]}", target=SMALL_PT)
        if variant_b and thumbs:
            key = {0: "mask", 1: "heatmap", 2: "overlay", 3: "segmented"}[
                OUT_ARROW_YS.index(yport)]
            tw, th = fit_inside_box(thumbs[key], 0.21, 0.21)
            inset_image(ogx, yport - 0.03 - th / 2, tw, th, thumbs[key],
                        f"thumb-{key}")

    if TITLE:
        text(W / 2, H - 0.18, "BTSC-UNet-ViT Pipeline", 12, "title", weight="bold")

    c.run_checks()
    return c.fig, rep


# ==========================================================================
# SAVE + CHECK REPORT
# ==========================================================================
def pdf_meta(stem):
    # None dates keep the output byte-reproducible across runs
    return {"Creator": "BTSC-UNet-ViT fig1 script", "Title": stem,
            "CreationDate": None, "ModDate": None}


def svg_meta(stem):
    return {"Title": stem, "Date": None}


def save(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf", metadata=pdf_meta(stem))
    fig.savefig(OUT_DIR / f"{stem}.svg", format="svg", metadata=svg_meta(stem))
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, format="png")
    plt.close(fig)


def load_thumbs():
    thumbs = {}
    for key in ("mask", "heatmap", "overlay", "segmented"):
        p = REAL_OUT_DIR / f"{key}.png"
        if p.exists():
            thumbs[key] = Image.open(p).convert("RGB" if key != "mask" else "L")
    return thumbs


def load_class_thumbs():
    thumbs = {}
    for cname in CLASS_NAMES:
        d = DATASET_DIR / SAMPLE_CLASS_DIR if cname == "glioma" else DATASET_DIR / cname
        files = sorted(d.glob("*.jpg")) if d.exists() else []
        if files:
            thumbs[cname] = load_gray_square(files[0])
    return thumbs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["a", "b", "both"], default="both",
                    help="a = diagram only; b = with real inference outputs")
    ap.add_argument("--check-determinism", action="store_true",
                    help="render variant A twice and compare SHA256")
    args = ap.parse_args()

    log = []
    versions = check_env()
    log.append(f"library versions: {versions}")

    do_b = args.variant in ("b", "both") and VARIANT_B
    meta = None
    thumbs = {}
    report_b = None
    if do_b:
        try:
            meta = run_real_inference(log)
            thumbs = load_thumbs()
            if len(thumbs) < 4:
                raise RuntimeError(f"expected 4 real outputs, got {sorted(thumbs)}")
        except Exception as e:  # graceful fallback, never fabricate
            log.append(f"Variant B FAILED ({e}); falling back to Variant A")
            do_b, thumbs, meta = False, {}, None

    report_a = Report()
    fig_a, report_a = build_figure(False, None, None)
    save(fig_a, "fig1_pipeline")
    log.append("variant A written: fig1_pipeline.{pdf,svg,png}")

    if do_b:
        class_thumbs = load_class_thumbs() if SHOW_CLASS_THUMBS else {}
        fig_b, report_b = build_figure(True, thumbs, class_thumbs)
        save(fig_b, "fig1_pipeline_with_outputs")
        log.append("variant B written: fig1_pipeline_with_outputs.{pdf,svg,png}")

    # ---------------- figure_check.txt ----------------
    lines = []
    lines.append("figure_check.txt - generated by make_fig1_pipeline.py")
    lines.append("=" * 72)
    lines.append("")
    lines.append("AUTOMATED CHECKS (Section 8 of the spec)")
    lines.append("-" * 72)
    for r in [report_a] + ([report_b] if do_b else []):
        lines.append(f"variant: {'A' if r is report_a else 'B'}")
        for n in r.notes:
            lines.append(f"  PASS  {n}")
        for f in r.failures:
            lines.append(f"  FAIL  {f}")
        if not r.failures:
            lines.append("  PASS  all text inside parent boxes (>= 1.2 mm padding)")
            lines.append("  PASS  no text bbox overlaps")
            lines.append("  PASS  no label touches an arrow/fan line")
            lines.append("  PASS  connector endpoints lie on their target shapes")
    lines.append("")
    lines.append("DATASET IMAGES USED")
    lines.append("-" * 72)
    lines.append(f"  input front slice: dataset/Vit_Dataset/{SAMPLE_CLASS_DIR}/{SAMPLE_FRONT}")
    lines.append(f"  input back slice:  dataset/Vit_Dataset/{SAMPLE_CLASS_DIR}/{SAMPLE_BACK}")
    if meta:
        lines.append(f"  ViT prediction on the front slice: {meta['predicted_class']} "
                     f"(confidence {meta['confidence']:.4f})")
        lines.append(f"  class probabilities: {meta['probabilities']}")
        lines.append("  Variant B thumbnails (mask/heatmap/overlay/segmented) are the")
        lines.append("  real outputs of backend/app/models/unet_tumor on the same image.")
    else:
        lines.append("  Variant B did not run (weights/inference unavailable); no")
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
        fig_d, _ = build_figure(False, None, None)
        tmp = OUT_DIR / "_determinism_tmp"
        tmp.mkdir(exist_ok=True)
        fig_d.savefig(tmp / "a.pdf", metadata=pdf_meta("fig1_pipeline"))
        fig_d.savefig(tmp / "a.svg", metadata=svg_meta("fig1_pipeline"))
        fig_d.savefig(tmp / "a.png", dpi=600)
        plt.close(fig_d)
        same = all(sha256(OUT_DIR / f"fig1_pipeline.{ext}") == sha256(tmp / f"a.{ext}")
                   for ext in ("pdf", "svg", "png"))
        lines.append("DETERMINISM (same inputs -> same output file)")
        lines.append("-" * 72)
        lines.append(f"  two renders of variant A byte-identical: {'YES' if same else 'NO'}")
        lines.append("")

    (OUT_DIR / "figure_check.txt").write_text("\n".join(lines))
    print("\n".join(log))
    print("figure_check.txt written")
    if report_a.failures or (do_b and report_b.failures):
        print("CHECKS FAILED - see figure_check.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
