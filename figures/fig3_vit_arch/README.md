# Fig. 3 — BTSC-ViT Architecture

Figure 3 of the paper: the ViT classifier architecture, generated 100% by a
Python script (matplotlib only for drawing; numpy/Pillow for the real dataset
slice; torch only to read the real model config and verify the checkpoint).
Shares fonts, palette discipline, corner radii, arrow heads and the automated
checks with Fig. 1 via `figures/common/figstyle.py`.

## Run

```bash
# from this directory, with the backend venv (needed to verify the model):
../../backend/venv/bin/python make_fig3_vit_arch.py
../../backend/venv/bin/python make_fig3_vit_arch.py --check-determinism
```

## Outputs

| File | What it is |
|---|---|
| `fig3_vit_arch.pdf` | vector, TrueType fonts embedded (Type 42) |
| `fig3_vit_arch.svg` | vector, text as paths |
| `fig3_vit_arch.png` | 600 dpi raster |
| `figure_check.txt` | automated checks + numeric verification + spec-vs-code discrepancies |

For the paper: copy `fig3_vit_arch.png` (or the PDF) into `ResearchPaper/`,
where `\includegraphics{fig3_vit_arch.png}` looks.

## Config (top of `make_fig3_vit_arch.py`)

| Flag | Default | Meaning |
|---|---|---|
| `PAPER_WIDTH_IN` | 6.27 | design width = `\textwidth` of the A4 article template (same as Fig. 1) |
| `FIG_HEIGHT_IN` | 3.85 | 0.61 x width (denser than Fig. 1, so taller) |
| `FONT_FAMILY` | Arial, Liberation Sans, DejaVu Sans | fallback chain (shared with Fig. 1) |
| `TITLE` | False | no title inside the figure |
| `SHOW_PATHS` | False | kept for consistency; paths are not printed in paper figures |
| `SAMPLE_FRONT` | `brain_glioma_0035.jpg` | the real slice (same one as Fig. 1) |

CLI: `--check-determinism` (renders twice, compares SHA256 — currently
byte-identical), `--help`.

## Real data used

- Slice: `backend/dataset/Vit_Dataset/giloma/brain_glioma_0035.jpg` — the same
  slice as Fig. 1 (clear, well-centred glioma lesion). Note the folder is
  spelled `giloma` on disk (typo in the dataset itself).
- The three offset INPUT cards are this slice's R, G and B channels, tinted
  red/green/blue. The dataset JPEG stores the MRI as RGB with (near-)
  identical channels — grayscale replicated to RGB — so the tints are a
  channel visualisation of one grayscale scan, not three acquisitions.
- The patch mosaic is the same slice resized to 224x224 (the model's input
  size) and cut into a true 14x14 grid of 16x16 tiles with thin gaps.
- No heatmap thumbnail: the repo has no attention-rollout or Grad-CAM code,
  and the old thumbnail was AI-generated, so the branch is removed (see
  `figure_check.txt`).

## Numbers — verified against the real model, not typed in

The script instantiates `backend/app/models/vit` (timm
`vit_base_patch16_224`, the exact class the app and training use), asserts
every label against it, and strict-loads the trained checkpoint
(`resources/checkpoints/vit/vit_best.pth`) into the drawn architecture:

Conv2d 16x16 stride 16 -> 14x14 = 196 patches; learned positional embeddings
(1, 197, 768); [CLS] token (sequence 197); 12 encoder layers; 12 heads;
MLP 768->3072 with GELU; ALL dropout rates 0.0; pre-norm residual blocks
(`x = x + attn(norm1(x))`); final LayerNorm; head Linear 768->4 on the [CLS]
token; class order [notumor, glioma, meningioma, pituitary].

## Library versions used for the shipped outputs

matplotlib 3.9.3, Pillow 11.0.0, numpy 1.26.4, torch 2.6.0+cu124,
timm 1.0.12.
