#!/usr/bin/env python3
"""
Fig. 3 — BTSC-ViT classifier architecture, generated 100% by this script.

Every box, arrow, colour and string is drawn with matplotlib.  The only raster
pixels are the real MRI slice from the project dataset (R/G/B channel cards +
the 14x14 patch mosaic).  The architecture numbers are not typed in by hand:
the script instantiates the real model (backend/app/models/vit, timm
vit_base_patch16_224) and asserts every label against it before rendering.

Design is done AT print size: canvas data coordinates are inches, figure width
6.27 in (= \textwidth of the A4 article template, same as Fig. 1).  Style,
palette discipline and the automated text-fit checks are shared with Fig. 1
via figures/common/figstyle.py.

Usage (run with the backend venv python so the real model can be inspected):
    backend/venv/bin/python make_fig3_vit_arch.py
    backend/venv/bin/python make_fig3_vit_arch.py --check-determinism

Outputs (in this directory):
    fig3_vit_arch.pdf / .svg / .png
    figure_check.txt   (automated checks + spec-vs-code discrepancy list)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from figstyle import (FigCanvas, Report, MIN_PT, BODY_PT, TITLE_PT, SMALL_PT,
                      sha256)

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from PIL import Image

# ==========================================================================
# CONFIG
# ==========================================================================
PAPER_WIDTH_IN = 6.27      # same A4 article template as Fig. 1 (1 in margins)
FIG_HEIGHT_IN = 3.85       # denser than Fig. 1 -> taller (0.61 x width)

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]

TITLE = False              # no title inside the figure (caption carries it)
SHOW_PATHS = False         # kept for consistency with Fig. 1 (paths are not
                           # printed in paper figures)

# --- dataset + model (real images / real architecture only) ----------------
REPO = Path(__file__).resolve().parents[2]          # .../BTSC-UNet-ViT
BACKEND = REPO / "backend"
DATASET_DIR = BACKEND / "dataset" / "Vit_Dataset"
SAMPLE_CLASS_DIR = "giloma"    # on-disk folder name; the dataset misspells glioma
SAMPLE_FRONT = "brain_glioma_0035.jpg"   # same slice as Fig. 1 (clear lesion)

OUT_DIR = Path(__file__).resolve().parent

# ==========================================================================
# PALETTE (sampled from the original design; every colour used is in here)
# ==========================================================================
PALETTE = {
    "page_bg":               "#FFFFFF",
    "token_fill":            "#E4B55E", "token_edge":            "#1E1E1E",
    "pos_fill":              "#B2D4EF", "pos_edge":              "#1E1E1E",
    "msa_fill":              "#BC8FC6", "msa_edge":              "#1E1E1E",
    "mlp_fill":              "#9DCB8E", "mlp_edge":              "#1E1E1E",
    "ln_fill":               "#B8B5AC", "ln_edge":               "#1E1E1E",
    "linear_fill":           "#D97375", "linear_edge":           "#1E1E1E",
    "softmax_fill":          "#D5D3CB", "softmax_edge":          "#1E1E1E",
    "container_edge":        "#1E1E1E",
    "stacked_fill":          "#E6E5DF", "stacked_edge":          "#1E1E1E",
    "panel_fill":            "#FFFFFF",
    "legend_fill":           "#E7E2D9", "legend_edge":           "#6B6B6B",
    "connector":             "#1E1E1E",
    "text":                  "#111111",
    "img_border":            "#1E1E1E",
    "circle_fill":           "#FFFFFF", "circle_edge":           "#1E1E1E",
}

# ==========================================================================
# GEOMETRY (inches; x -> right, y -> up).  Named variables only.
# ==========================================================================
STAGE_TOP = 3.38                  # top edge of all stage containers
TITLE_Y = 3.47                    # stage titles sit over the containers

IN_X0, IN_X1 = 0.06, 1.08         # INPUT container
IN_Y0, IN_Y1 = 2.10, STAGE_TOP
PE_X0, PE_X1 = 1.22, 3.28         # PATCH EMBEDDING container
PE_Y0, PE_Y1 = 0.98, STAGE_TOP
EN_X0, EN_X1 = 3.44, 4.78         # ENCODER container
EN_Y0, EN_Y1 = 0.55, STAGE_TOP
HD_X0, HD_X1 = 4.92, 6.21         # CLASSIFICATION HEAD container
HD_Y0, HD_Y1 = 1.02, STAGE_TOP

# input cards
CARD_S = 0.50
CARD_CX, CARD_CY = 0.57, 2.75
CARD_OFF = 0.07

# patch mosaic
MOS_X0, MOS_Y1 = 1.36, 3.20
MOS_S = 0.76

# token / positional rows
ROW_Y0, ROW_Y1 = 2.04, 2.18       # token bars
POS_Y0, POS_Y1 = 1.50, 1.62       # positional bars
BAR_W, BAR_GAP = 0.145, 0.045
ROW_X0 = 1.36
TOKEN_XS = [ROW_X0 + i * (BAR_W + BAR_GAP) for i in range(4)] + [2.28]
ELL_X = (TOKEN_XS[3] + BAR_W + TOKEN_XS[4]) / 2
ROW_CX = (TOKEN_XS[0] + TOKEN_XS[4] + BAR_W) / 2

# encoder
EN_CX = (EN_X0 + EN_X1) / 2       # 4.11 main flow line
PANEL_X0, PANEL_X1 = 3.52, 4.70
PANEL_Y0, PANEL_Y1 = 0.62, 2.72
RES_X = 3.475                     # residual elbow x (between container and panel)
BOX_W = 0.80                      # LayerNorm boxes
SUB_W = 0.98                      # MSA / MLP boxes
ADD_R = 0.075

LN1_Y0, LN1_Y1 = 0.72, 0.92
MSA_Y0, MSA_Y1 = 1.02, 1.42
ADD1_Y = 1.60
LN2_Y0, LN2_Y1 = 1.77, 1.97
MLP_Y0, MLP_Y1 = 2.07, 2.45
ADD2_Y = 2.62
FLN_Y0, FLN_Y1 = 2.80, 3.00
EXIT_Y = 3.24

# classification head
CLS_X0, CLS_X1 = 5.02, 5.17
CLS_Y0, CLS_Y1 = 2.97, 3.11
LIN_X0, LIN_X1 = 4.98, 5.68
LIN_Y0, LIN_Y1 = 2.34, 2.86
SM_X0, SM_X1 = 4.98, 5.68
SM_Y0, SM_Y1 = 1.90, 2.22
TRUNK_X = 5.08
CLS_ROW_YS = [1.78, 1.56, 1.34, 1.12]     # code order, top -> bottom
CIRCLE_R = 0.055
CIRCLE_X = 5.32
CLASS_LABEL_X = 5.40

# legend
LG_X0, LG_X1, LG_Y0, LG_Y1 = 0.06, 2.95, 0.10, 0.88

# ==========================================================================
# CONTENT
# ==========================================================================
CLASS_NAMES = ["notumor", "glioma", "meningioma", "pituitary"]   # code order

LEGEND = [
    ("Tokens", "token_fill", 0, 0),
    ("Positional Embeddings", "pos_fill", 0, 1),
    ("Multi-Head Self-Attention", "msa_fill", 0, 2),
    ("MLP with GELU", "mlp_fill", 1, 0),
    ("Layer Normalisation", "ln_fill", 1, 1),
    ("Linear Classifier", "linear_fill", 1, 2),
]

DISCREPANCIES = [
    "LayerNorm placement: the old figure (and this spec's example) showed "
    "post-norm 'Add & LayerNorm' blocks. The real code is PRE-norm: timm "
    "Block.forward is x = x + drop_path1(attn(norm1(x))); x = x + "
    "drop_path2(mlp(norm2(x))). The figure draws LayerNorm BEFORE each "
    "sublayer with residual elbows into the Add nodes, exactly as the code.",
    "Dropout: the spec said p = 0.1 (attention/MLP/embedding). The real model "
    "(timm vit_base_patch16_224 created without drop arguments) has ALL drop "
    "rates 0.0: attn_drop 0.0, proj_drop 0.0, mlp drop1 0.0, pos_drop 0.0, "
    "drop_path = Identity. No dropout is drawn or claimed anywhere.",
    "Final LayerNorm: the code applies a final LayerNorm after the last "
    "encoder block (VisionTransformer.forward_features: x = self.norm(x)); "
    "drawn explicitly as 'LayerNorm (final)' between the stack and the head.",
    "Classification head: the code pools the [CLS] token "
    "(global_pool='token') and applies Linear 768->4 (model.py replaces the "
    "timm head). Softmax is applied at inference only (infer_vit.classify "
    "uses F.softmax), which is how the figure labels it.",
    "Class order: the code's output-index order is [notumor, glioma, "
    "meningioma, pituitary] (config.py:67, used by training and inference). "
    "Fig. 3 uses this order. Fig. 1 shows the same four classes in the order "
    "glioma/meningioma/pituitary/notumor, which is presentational only; "
    "Fig. 1 is unchanged, as required.",
    "Backbone: the classifier is a timm vit_base_patch16_224 (ViT-B/16) "
    "initialised from ImageNet-pretrained weights when trained "
    "(train_vit_colab.py: get_vit_model(num_classes, pretrained=True)), so the "
    "'ViT-B/16 (timm)' footnote is accurate.",
    "Heatmap branch: REMOVED. There is no attention-rollout or Grad-CAM "
    "implementation anywhere in the repo (grepped backend/app, src/ and the "
    "training scripts), and the old thumbnail was an AI-generated image. Per "
    "the spec the branch and its legend entry are dropped; nothing fabricated.",
    "Patch embedding confirmed from the instantiated model: Conv2d kernel "
    "16x16 stride 16 -> 14x14 = 196 patches, embed dim 768; learned "
    "positional embeddings of shape (1, 197, 768); [CLS] token prepended "
    "(sequence length 197).",
    "Paper width: the paper template is A4 article with 1 in margins, so "
    "\\textwidth = 6.27 in (same measurement as Fig. 1), not the spec's 7.16 "
    "in default. The figure is designed at 6.27 in.",
    "Input channel cards: the dataset JPEG stores the MRI as an RGB image "
    "whose R, G and B channels are (near-)identical, i.e. grayscale replicated "
    "to RGB. The red/green/blue tints are therefore a channel VISUALISATION, "
    "not three physically different acquisitions (stated in the README).",
    "Token rows are representative: [CLS] + three patch tokens + ellipsis + "
    "last token, with the 'Total 197 Tokens' brace carrying the true count.",
    "Old AI-figure errors are not reproduced: 'Token dim=766' -> 768; the "
    "patch grid is a true 14x14 (the old one drew 6x6); class labels are "
    "horizontal and correctly spelled; clean '...' ellipsis; no graph-paper "
    "background; no 'dataset organized by class' trivia; no 'Dropout 0.1' "
    "loops; legend uses real colour swatches, not coloured words.",
]


# ==========================================================================
# REAL MODEL VERIFICATION (check 6)
# ==========================================================================
def verify_model_numbers():
    """Instantiate the real model and assert every number used in the figure."""
    sys.path.insert(0, str(BACKEND))
    import torch
    from app.models.vit.model import get_vit_model
    from app.config import settings

    lines = []
    fails = []
    m = get_vit_model(num_classes=4, pretrained=False)
    bb = m.backbone
    b0 = bb.blocks[0]

    def ck(name, got, want):
        ok = got == want
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {name}: code={got!r} "
                     f"figure={'matches' if ok else 'MISMATCH'} (expected {want!r})")
        if not ok:
            fails.append(name)

    ck("patch embed kernel", tuple(bb.patch_embed.proj.kernel_size), (16, 16))
    ck("patch embed stride", tuple(bb.patch_embed.proj.stride), (16, 16))
    ck("patch grid", tuple(bb.patch_embed.grid_size), (14, 14))
    ck("num patches", bb.patch_embed.num_patches, 196)
    ck("pos embed shape", tuple(bb.pos_embed.shape), (1, 197, 768))
    ck("cls token shape", tuple(bb.cls_token.shape), (1, 1, 768))
    ck("encoder layers", len(bb.blocks), 12)
    ck("attention heads", b0.attn.num_heads, 12)
    ck("mlp hidden size", b0.mlp.fc1.out_features, 3072)
    ck("mlp activation", type(b0.mlp.act).__name__, "GELU")
    ck("attn dropout p", b0.attn.attn_drop.p, 0.0)
    ck("proj dropout p", b0.attn.proj_drop.p, 0.0)
    ck("mlp dropout p", b0.mlp.drop1.p, 0.0)
    ck("pos dropout p", bb.pos_drop.p, 0.0)
    ck("head linear", (bb.head.in_features, bb.head.out_features), (768, 4))
    ck("final layer norm", type(bb.norm).__name__, "LayerNorm")
    ck("pooling (cls token)", bb.global_pool, "token")
    ck("class order", list(settings.VIT_CLASS_NAMES), CLASS_NAMES)

    # checkpoint: prove the drawn architecture is the trained one
    ckpt_path = settings.CHECKPOINTS_VIT / settings.VIT_CHECKPOINT_NAME
    lines.append(f"  checkpoint: {ckpt_path.relative_to(REPO)} "
                 f"({'exists' if ckpt_path.exists() else 'MISSING'})")
    if ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ckpt.get("model_state_dict", ckpt)
            m.load_state_dict(sd, strict=True)
            lines.append("  PASS  trained checkpoint loads into the drawn "
                         "architecture with strict=True")
        except Exception as e:
            lines.append(f"  FAIL  checkpoint did not load strictly: {e}")
            fails.append("checkpoint")

    # label consistency (labels vs verified numbers)
    label_checks = [
        ("224×224×3 RGB Image", True), ("Conv 16×16, stride 16", True),
        ("14×14 = 196 patches", True), ("Linear Embed Dim 768", True),
        ("Total 197 Tokens", True), ("Token dim = 768", True),
        ("Sequence length = 197", True),
        ("(12 heads)", True), ("(Hidden Size 3072)", True), ("×12", True),
        ("768 → 4", True), ("[CLS]", True), ("Softmax", True),
        ("766", False), ("0.1", False), ("Add & LayerNorm", False),
        ("Dropout", False), ("gliome", False), ("Thumbnall", False),
    ]
    drawn = " | ".join(DRAWN_STRINGS)
    for s, want in label_checks:
        ok = (s in drawn) == want
        lines.append(f"  {'PASS' if ok else 'FAIL'}  label '{s}' "
                     f"{'present' if want else 'absent'}")
        if not ok:
            fails.append(f"label {s!r}")

    ck("mosaic tiles", MOSAIC_TILE_COUNT, 196)
    return lines, fails


# ==========================================================================
# FIGURE BUILDER
# ==========================================================================
DRAWN_STRINGS = []
MOSAIC_TILE_COUNT = 0


def load_rgb_slice():
    """The real dataset slice as RGB (as the model sees it after read_image)."""
    import cv2
    img = cv2.imread(str(DATASET_DIR / SAMPLE_CLASS_DIR / SAMPLE_FRONT))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def build_mosaic(rgb):
    """Real 224x224 slice -> 14x14 mosaic with thin white gaps (one image)."""
    global MOSAIC_TILE_COUNT
    im = Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)  # model input size
    arr = np.asarray(im)
    g = 2
    size = 14 * 16 + 13 * g
    mosaic = np.full((size, size, 3), 255, np.uint8)
    n = 0
    for i in range(14):
        for j in range(14):
            tile = arr[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16]
            mosaic[i * (16 + g):i * (16 + g) + 16,
                   j * (16 + g):j * (16 + g) + 16] = tile
            n += 1
    MOSAIC_TILE_COUNT = n
    return Image.fromarray(mosaic).convert("L")


def build_figure():
    c = FigCanvas(PAPER_WIDTH_IN, FIG_HEIGHT_IN, PALETTE, FONT_FAMILY,
                  PALETTE["text"], hashsalt="btsc-unet-vit-fig3")
    ax = c.ax
    rep = c.report
    text, fit_text = c.text, c.fit_text
    rbox, arrow, line = c.rbox, c.arrow, c.line

    def rec(s):
        DRAWN_STRINGS.append(s)
        return s

    def stage_title(cx, s):
        fit_text(cx, TITLE_Y, [rec(s)], "stage-title", target=TITLE_PT,
                 weight="bold")

    def brace(x0, x1, y, t=0.035):
        """Classic brace: ends curl up, middle spike points down."""
        xm = (x0 + x1) / 2
        pts = [(x0, y), (x0, y + t), (xm - 0.05, y + t), (xm, y - t),
               (xm + 0.05, y + t), (x1, y + t), (x1, y)]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=PALETTE["connector"], linewidth=1.0,
                zorder=2, solid_capstyle="butt", solid_joinstyle="miter")
        rep.colors_used.add(PALETTE["connector"])

    def elbow(points, name, target):
        """Polyline connector; arrowhead only on the last segment."""
        for p0, p1 in zip(points[:-2], points[1:-1]):
            line(p0, p1, PALETTE["connector"], lw=1.0, z=3)
        arrow(points[-2], points[-1], name, PALETTE["connector"],
              PALETTE["connector"], lw=1.0, scale=7, z=3, target=target)

    # ---------------- real image material ----------------
    rgb = load_rgb_slice()
    gray_equal = bool(np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and
                      np.array_equal(rgb[:, :, 1], rgb[:, :, 2]))
    mosaic = build_mosaic(rgb)
    tint_cmaps = {
        "R": LinearSegmentedColormap.from_list("tintR", [(0, 0, 0), (1, 0, 0)]),
        "G": LinearSegmentedColormap.from_list("tintG", [(0, 0, 0), (0, 1, 0)]),
        "B": LinearSegmentedColormap.from_list("tintB", [(0, 0, 0), (0, 0, 1)]),
    }

    # ---------------- INPUT stage ----------------
    rbox(IN_X0, IN_Y0, IN_X1, IN_Y1, PALETTE["page_bg"],
         PALETTE["container_edge"], 1.0, z=1, ls=(0, (3, 2)))
    stage_title((IN_X0 + IN_X1) / 2, "INPUT")
    for tag, dx, dy in (("B", -CARD_OFF, -CARD_OFF), ("G", 0, 0),
                        ("R", CARD_OFF, CARD_OFF)):
        ch = {"R": 0, "G": 1, "B": 2}[tag]
        im = Image.fromarray(rgb[:, :, ch])
        c.inset_image(CARD_CX + dx, CARD_CY + dy, CARD_S, CARD_S, im,
                      f"card-{tag}", cmap=tint_cmaps[tag])
    fit_text((IN_X0 + IN_X1) / 2, 2.34, [rec("224×224×3 RGB Image")],
             "input-label", target=BODY_PT)
    arrow((IN_X1, CARD_CY), (PE_X0, CARD_CY), "input->patch",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("edge_x", PE_X0, PE_Y0, PE_Y1))

    # ---------------- PATCH EMBEDDING stage ----------------
    rbox(PE_X0, PE_Y0, PE_X1, PE_Y1, PALETTE["page_bg"],
         PALETTE["container_edge"], 1.0, z=1, ls=(0, (3, 2)))
    stage_title((PE_X0 + PE_X1) / 2, "PATCH EMBEDDING")
    c.inset_image(MOS_X0 + MOS_S / 2, MOS_Y1 - MOS_S / 2, MOS_S, MOS_S, mosaic,
                  "patch-mosaic")
    fit_text(2.70, 2.90, [rec("Conv 16×16, stride 16"),
                          rec("14×14 = 196 patches")],
             "conv-label", target=BODY_PT)
    arrow((1.74, MOS_Y1 - MOS_S), (1.74, ROW_Y1), "mosaic->tokens",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("edge_y", ROW_Y1, TOKEN_XS[0], TOKEN_XS[4] + BAR_W))

    # token row: [CLS] + 3 patch tokens + ... + last token
    for i, x in enumerate(TOKEN_XS):
        rbox(x, ROW_Y0, x + BAR_W, ROW_Y1, PALETTE["token_fill"],
             PALETTE["token_edge"], 0.8, z=4, radius=0.02)
    text(ELL_X, (ROW_Y0 + ROW_Y1) / 2, rec("…"), 9, "ellipsis-tokens")
    fit_text(TOKEN_XS[0] + BAR_W / 2, ROW_Y1 + 0.055, [rec("[CLS]")],
             "cls-label", target=SMALL_PT)
    brace(TOKEN_XS[0], TOKEN_XS[4] + BAR_W, 1.97)
    fit_text(ROW_CX, 1.865, [rec("Linear Embed Dim 768")],
             "brace-dim", target=SMALL_PT)
    text(ROW_CX, 1.715, rec("+"), 11, "plus", weight="bold")

    # positional embedding row: one bar per token, same widths, aligned
    for x in TOKEN_XS:
        rbox(x, POS_Y0, x + BAR_W, POS_Y1, PALETTE["pos_fill"],
             PALETTE["pos_edge"], 0.8, z=4, radius=0.02)
    text(ELL_X, (POS_Y0 + POS_Y1) / 2, rec("…"), 9, "ellipsis-pos")
    fit_text(ROW_CX, 1.40, [rec("Positional Embeddings")],
             "pos-label", target=SMALL_PT)
    brace(TOKEN_XS[0], TOKEN_XS[4] + BAR_W, 1.30)
    fit_text(ROW_CX, 1.205, [rec("Total 197 Tokens")],
             "brace-total", target=SMALL_PT)
    fit_text(ROW_CX, 1.075, [rec("Token dim = 768"), rec("Sequence length = 197")],
             "dim-seq", target=SMALL_PT)

    # patch embedding -> encoder (elbow through the gutter, under the legend)
    elbow([(PE_X1, ROW_Y0 + 0.01), (3.36, ROW_Y0 + 0.01), (3.36, 0.40),
           (EN_CX, 0.40), (EN_CX, LN1_Y0)], "patch->encoder",
          ("edge_y", LN1_Y0, EN_CX - 0.02, EN_CX + 0.02))
    fit_text(3.74, 0.295, [rec("197×768")], "shape-pe->en", target=SMALL_PT)

    # ---------------- TRANSFORMER ENCODER stage ----------------
    rbox(EN_X0, EN_Y0, EN_X1, EN_Y1, PALETTE["page_bg"],
         PALETTE["container_edge"], 1.0, z=1, ls=(0, (3, 2)))
    # stacked cards behind the drawn layer (equal steps)
    for k in range(4, 0, -1):
        off = 0.015 * k
        rbox(PANEL_X0 + off, PANEL_Y0 + off, PANEL_X1 + off, PANEL_Y1 + off,
             PALETTE["stacked_fill"], PALETTE["stacked_edge"], 0.8, z=2)
    rbox(PANEL_X0, PANEL_Y0, PANEL_X1, PANEL_Y1, PALETTE["panel_fill"],
         PALETTE["connector"], 1.0, z=3)
    # x12 badge on the container's top-left corner
    rbox(EN_X0, 3.28, 3.72, 3.50, PALETTE["softmax_fill"],
         PALETTE["connector"], 1.0, z=6)
    text((EN_X0 + 3.72) / 2, 3.39, rec("×12"), TITLE_PT, "badge",
         weight="bold")
    fit_text(3.76, 3.63, ["TRANSFORMER"], "stage-title-enc1", target=TITLE_PT,
             weight="bold", ha="left")
    fit_text(3.76, 3.47, ["ENCODER STACK"], "stage-title-enc2", target=TITLE_PT,
             weight="bold", ha="left")
    DRAWN_STRINGS.extend(["TRANSFORMER ENCODER STACK", "×12"])

    def enc_box(y0, y1, lines, tag, fill, edge, w=BOX_W):
        x0, x1 = EN_CX - w / 2, EN_CX + w / 2
        rbox(x0, y0, x1, y1, fill, edge, 0.8, z=4)
        fit_text(EN_CX, (y0 + y1) / 2, [rec(l) for l in lines], tag,
                 parent=(x0, y0, x1, y1), target=BODY_PT)

    def add_node(cy, tag):
        circ = Circle((EN_CX, cy), ADD_R, facecolor=PALETTE["ln_fill"],
                      edgecolor=PALETTE["ln_edge"], linewidth=0.8, zorder=5)
        ax.add_patch(circ)
        rep.colors_used.update([PALETTE["ln_fill"], PALETTE["ln_edge"]])
        text(EN_CX, cy, rec("+"), 9, tag, weight="bold")

    # main flow, bottom -> top (pre-norm, exactly as the code)
    arrow((EN_CX, 0.40), (EN_CX, LN1_Y0), "in->ln1",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("edge_y", LN1_Y0, EN_CX - 0.02, EN_CX + 0.02))
    enc_box(LN1_Y0, LN1_Y1, ["LayerNorm"], "enc-ln1", PALETTE["ln_fill"],
            PALETTE["ln_edge"])
    arrow((EN_CX, LN1_Y1), (EN_CX, MSA_Y0), "ln1->msa",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("edge_y", MSA_Y0, EN_CX - 0.02, EN_CX + 0.02))
    enc_box(MSA_Y0, MSA_Y1, ["Multi-Head", "Self-Attention", "(12 heads)"],
            "enc-msa", PALETTE["msa_fill"], PALETTE["msa_edge"], w=SUB_W)
    arrow((EN_CX, MSA_Y1), (EN_CX, ADD1_Y), "msa->add1",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("point", EN_CX, ADD1_Y, 0))
    add_node(ADD1_Y, "add1")
    arrow((EN_CX, ADD1_Y + ADD_R), (EN_CX, LN2_Y0), "add1->ln2",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("edge_y", LN2_Y0, EN_CX - 0.02, EN_CX + 0.02))
    enc_box(LN2_Y0, LN2_Y1, ["LayerNorm"], "enc-ln2", PALETTE["ln_fill"],
            PALETTE["ln_edge"])
    arrow((EN_CX, LN2_Y1), (EN_CX, MLP_Y0), "ln2->mlp",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("edge_y", MLP_Y0, EN_CX - 0.02, EN_CX + 0.02))
    enc_box(MLP_Y0, MLP_Y1, ["MLP with GELU", "(Hidden Size 3072)"],
            "enc-mlp", PALETTE["mlp_fill"], PALETTE["mlp_edge"], w=SUB_W)
    arrow((EN_CX, MLP_Y1), (EN_CX, ADD2_Y), "mlp->add2",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("point", EN_CX, ADD2_Y, 0))
    add_node(ADD2_Y, "add2")
    arrow((EN_CX, ADD2_Y + ADD_R), (EN_CX, FLN_Y0), "add2->fln",
          PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
          target=("edge_y", FLN_Y0, EN_CX - 0.02, EN_CX + 0.02))
    enc_box(FLN_Y0, FLN_Y1, ["LayerNorm (final)"], "enc-fln",
            PALETTE["ln_fill"], PALETTE["ln_edge"])

    # residual elbows (same stroke as connectors, clearly separate path);
    # they end inside the Add circles (under the fill, clear of the "+" text)
    line((EN_CX, 0.63), (RES_X, 0.63), PALETTE["connector"], lw=1.0, z=3)
    line((RES_X, 0.63), (RES_X, ADD1_Y), PALETTE["connector"], lw=1.0, z=3)
    line((RES_X, ADD1_Y), (EN_CX - 0.06, ADD1_Y), PALETTE["connector"], lw=1.0, z=3)
    line((EN_CX, 1.72), (RES_X, 1.72), PALETTE["connector"], lw=1.0, z=3)
    line((RES_X, 1.72), (RES_X, ADD2_Y), PALETTE["connector"], lw=1.0, z=3)
    line((RES_X, ADD2_Y), (EN_CX - 0.06, ADD2_Y), PALETTE["connector"], lw=1.0, z=3)

    # encoder -> head (elbow over the stacked cards, into the [CLS] token)
    elbow([(EN_CX, FLN_Y1), (EN_CX, EXIT_Y), (4.85, EXIT_Y), (4.85, 3.07),
           (CLS_X0, 3.07)], "encoder->head",
          ("edge_x", CLS_X0, CLS_Y0, CLS_Y1))
    fit_text(4.48, 3.175, [rec("197×768")], "shape-en->hd", target=SMALL_PT)

    # ---------------- CLASSIFICATION HEAD stage ----------------
    rbox(HD_X0, HD_Y0, HD_X1, HD_Y1, PALETTE["page_bg"],
         PALETTE["container_edge"], 1.0, z=1, ls=(0, (3, 2)))
    stage_title((HD_X0 + HD_X1) / 2, "CLASSIFICATION HEAD")
    rbox(CLS_X0, CLS_Y0, CLS_X1, CLS_Y1, PALETTE["token_fill"],
         PALETTE["token_edge"], 0.8, z=4, radius=0.02)
    fit_text(5.20, 3.165, [rec("[CLS] token")],
             "cls-token-label", target=SMALL_PT)
    arrow(((CLS_X0 + CLS_X1) / 2, CLS_Y0), ((CLS_X0 + CLS_X1) / 2, LIN_Y1),
          "cls->linear", PALETTE["connector"], PALETTE["connector"],
          lw=1.0, scale=7, target=("edge_y", LIN_Y1, LIN_X0, LIN_X1))
    c.inner_box(LIN_X0, LIN_Y0, LIN_X1, LIN_Y1,
                [rec("Linear"), rec("Classifier")], [rec("768 → 4")],
                "linear-box", PALETTE["linear_fill"], PALETTE["linear_edge"])
    arrow(((SM_X0 + SM_X1) / 2, LIN_Y0), ((SM_X0 + SM_X1) / 2, SM_Y1),
          "linear->softmax", PALETTE["connector"], PALETTE["connector"],
          lw=1.0, scale=7, target=("edge_y", SM_Y1, SM_X0, SM_X1))
    rbox(SM_X0, SM_Y0, SM_X1, SM_Y1, PALETTE["softmax_fill"],
         PALETTE["softmax_edge"], 0.8, z=4)
    fit_text((SM_X0 + SM_X1) / 2, (SM_Y0 + SM_Y1) / 2,
             [rec("Softmax"), rec("over 4 classes")], "softmax-box",
             parent=(SM_X0, SM_Y0, SM_X1, SM_Y1), target=SMALL_PT)

    # softmax -> 4 class outputs (trunk + branches, circles drawn on top)
    line((TRUNK_X, SM_Y0), (TRUNK_X, CLS_ROW_YS[-1]), PALETTE["connector"],
         lw=1.0, z=3)
    for y in CLS_ROW_YS:
        arrow((TRUNK_X, y), (CIRCLE_X, y), "softmax->class",
              PALETTE["connector"], PALETTE["connector"], lw=1.0, scale=7,
              z=3, target=("point", CIRCLE_X, y, 0))
    for y, cname in zip(CLS_ROW_YS, CLASS_NAMES):
        circ = Circle((CIRCLE_X, y), CIRCLE_R, facecolor=PALETTE["circle_fill"],
                      edgecolor=PALETTE["circle_edge"], linewidth=1.0, zorder=5)
        ax.add_patch(circ)
        rep.colors_used.update([PALETTE["circle_fill"], PALETTE["circle_edge"]])
        fit_text(CLASS_LABEL_X, y, [rec(cname)], f"class-{cname}",
                 target=SMALL_PT, ha="left")

    # ---------------- legend (real swatches) ----------------
    rbox(LG_X0, LG_Y0, LG_X1, LG_Y1, PALETTE["legend_fill"],
         PALETTE["legend_edge"], 0.8, z=2)
    col_x = [0.16, 1.52]
    row_y = [0.72, 0.54, 0.36]
    for name, key, col, rowi in LEGEND:
        sx, sy = col_x[col], row_y[rowi]
        rbox(sx, sy - 0.055, sx + 0.11, sy + 0.055, PALETTE[key],
             PALETTE["connector"], 0.6, z=3, radius=0.015)
        fit_text(sx + 0.15, sy, [name], f"legend-{name}", target=SMALL_PT,
                 ha="left")
    fit_text(0.16, 0.175, [rec("Backbone: ViT-B/16 (timm) · ImageNet-pretrained init")],
             "legend-footnote", target=SMALL_PT, ha="left", style="italic")

    if TITLE:
        text(c.W / 2, c.H - 0.15, "BTSC-ViT Architecture", 12, "title",
             weight="bold")

    c.run_checks()
    return c, rep


# ==========================================================================
# SAVE + CHECK REPORT
# ==========================================================================
def pdf_meta(stem):
    return {"Creator": "BTSC-UNet-ViT fig3 script", "Title": stem,
            "CreationDate": None, "ModDate": None}


def svg_meta(stem):
    return {"Title": stem, "Date": None}


def save(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf", metadata=pdf_meta(stem))
    fig.savefig(OUT_DIR / f"{stem}.svg", format="svg", metadata=svg_meta(stem))
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, format="png")
    plt.close(fig)


def check_env():
    import torch
    return {"matplotlib": matplotlib.__version__,
            "PIL": Image.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "timm": __import__("timm").__version__}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-determinism", action="store_true",
                    help="render twice and compare SHA256")
    args = ap.parse_args()

    log = []
    versions = check_env()
    log.append(f"library versions: {versions}")

    c, rep = build_figure()
    save(c.fig, "fig3_vit_arch")
    log.append("written: fig3_vit_arch.{pdf,svg,png}")

    # real-model numeric verification (check 6), against the drawn labels
    model_lines, model_fails = verify_model_numbers()
    log.append(f"model verification: {len(model_fails)} failures")

    lines = []
    lines.append("figure_check.txt - generated by make_fig3_vit_arch.py")
    lines.append("=" * 72)
    lines.append("")
    lines.append("AUTOMATED CHECKS (Section 8 of the spec)")
    lines.append("-" * 72)
    for n in rep.notes:
        lines.append(f"  PASS  {n}")
    for f in rep.failures:
        lines.append(f"  FAIL  {f}")
    if not rep.failures:
        lines.append("  PASS  all text inside parent boxes (>= 1.2 mm padding)")
        lines.append("  PASS  no text bbox overlaps")
        lines.append("  PASS  no label touches an arrow/bar/line")
        lines.append("  PASS  connector endpoints lie on their target shapes")
    lines.append("")
    lines.append("NUMERIC CONSISTENCY vs THE REAL MODEL (check 6)")
    lines.append("-" * 72)
    lines.extend(model_lines)
    lines.append("")
    lines.append("DATASET IMAGE USED")
    lines.append("-" * 72)
    lines.append(f"  slice: dataset/Vit_Dataset/{SAMPLE_CLASS_DIR}/{SAMPLE_FRONT} "
                 f"(same slice as Fig. 1)")
    lines.append("  used for: the R/G/B channel cards and the 14x14 patch mosaic")
    lines.append("  NOTE: the dataset JPEG stores the MRI as RGB with (near-)identical")
    lines.append("  channels, so the red/green/blue card tints are a channel")
    lines.append("  visualisation of a grayscale scan, not three acquisitions.")
    lines.append("")
    lines.append("HEATMAP BRANCH")
    lines.append("-" * 72)
    lines.append("  REMOVED - no attention rollout / Grad-CAM implementation exists")
    lines.append("  anywhere in the repo, and the old thumbnail was AI-generated.")
    lines.append("  Nothing was fabricated; the legend has no heatmap entry.")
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
        c2, _ = build_figure()
        tmp = OUT_DIR / "_determinism_tmp"
        tmp.mkdir(exist_ok=True)
        c2.fig.savefig(tmp / "a.pdf", metadata=pdf_meta("fig3_vit_arch"))
        c2.fig.savefig(tmp / "a.svg", metadata=svg_meta("fig3_vit_arch"))
        c2.fig.savefig(tmp / "a.png", dpi=600)
        plt.close(c2.fig)
        same = all(sha256(OUT_DIR / f"fig3_vit_arch.{ext}") == sha256(tmp / f"a.{ext}")
                   for ext in ("pdf", "svg", "png"))
        lines.append("DETERMINISM (same inputs -> same output file)")
        lines.append("-" * 72)
        lines.append(f"  two renders byte-identical: {'YES' if same else 'NO'}")
        lines.append("")

    (OUT_DIR / "figure_check.txt").write_text("\n".join(lines))
    print("\n".join(log))
    print("figure_check.txt written")
    if rep.failures or model_fails:
        print("CHECKS FAILED - see figure_check.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
