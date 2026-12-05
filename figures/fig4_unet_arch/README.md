# Fig. 4 — UNet Segmentation Architecture

Figure 4 of the paper: the UNet segmentation network, generated 100% by a
Python script. Two variants come from the same model facts:

- **Variant A** (`fig4_unet_arch.*`) — the print figure: each DoubleConv is a
  compact block (coloured layer strip + channels + tensor shape), with one
  zoomed legend explaining the strip colours.
- **Variant B** (`fig4_unet_arch_detailed.*`) — the supplementary figure:
  every layer drawn as its own labelled box (rotated text), correct numbers.

Shares fonts, palette discipline, corner radii, arrow heads and the automated
checks with Figs. 1/3 via `figures/common/figstyle.py`.

## Run

```bash
# from this directory, with the backend venv (needed for the model + inference):
../../backend/venv/bin/python make_fig4_unet_arch.py
../../backend/venv/bin/python make_fig4_unet_arch.py --check-determinism
```

## Outputs

| File | What it is |
|---|---|
| `fig4_unet_arch.pdf / .svg / .png` | Variant A (print, 6.27 in wide) |
| `fig4_unet_arch_detailed.pdf / .svg / .png` | Variant B (supplementary, 10 in wide) |
| `table_unet_training.tex / .md` | training/loss details (booktabs), values read from the training code |
| `real_outputs/` | real input slice, predicted mask, probability map |
| `figure_check.txt` | automated checks + numeric verification + spec-vs-code discrepancies |

For the paper: copy `fig4_unet_arch.png` (or the PDF) into `ResearchPaper/`.

## Config (top of `make_fig4_unet_arch.py`)

| Flag | Default | Meaning |
|---|---|---|
| `PAPER_WIDTH_IN` | 6.27 | Variant A width = `\textwidth` of the A4 article template (same as Figs. 1/3) |
| `FIG_HEIGHT_IN` | 4.70 | deep U (0.75 x width) |
| `PAPER_WIDTH_IN_B` / `FIG_HEIGHT_IN_B` | 10.0 / 7.5 | Variant B landscape page |
| `MIN_PT_B` | 6.0 | Variant B minimum font (A uses the shared 6.5) |
| `SHAPE_STYLE` | `"concrete"` | `"32 × 256 × 256"` shapes from the forward hooks (`"symbolic"` = C × H/2 × W/2) |
| `SHOW_FEATURE_THUMBS` | False | tiny channel-mean activation thumbnails at each level (from the same hooks) |
| `SHOW_TRAINING_PANEL` | False | draw the training-table values as a panel under the figure |
| `SAMPLE_FRONT` | `brain_glioma_0035.jpg` | the real slice (same as Figs. 1/3) |

## Where the numbers come from

No layer number is hand-typed. The script instantiates the real UNet
(`backend/app/models/unet_tumor/model.py`, features (32, 64, 128, 256, 512),
dropout 0.2), registers forward hooks on every block, runs a dummy
(1, 3, 256, 256) forward pass, and reads every channel count, kernel size,
padding, output shape and the parameter count (31,106,528) from the
hooks/module tree. The trained checkpoint
(`resources/checkpoints/unet_tumor/unet_tumor_best.pth`) strict-loads into
the drawn architecture. See `figure_check.txt` for the full verification
output and the spec-vs-code discrepancy list (output activation = logits,
sigmoid/threshold at inference; bilinear interpolation fallback; AdamW, not
Adam; dropout in every block).

## Real data used

- Slice: `backend/dataset/Vit_Dataset/giloma/brain_glioma_0035.jpg` — the
  same slice as Figs. 1/3 (folder spelled `giloma` on disk; dataset's typo).
  The three input cards are its R/G/B channels, tinted (the JPEG stores a
  grayscale scan as RGB, so the tints are a channel visualisation).
- The mask thumbnail is the **real checkpoint's prediction** on that slice:
  logits -> sigmoid -> threshold 0.5, white-on-black
  (`real_outputs/predicted_mask.png`; mask area 1.85% on this slice). The
  UNet was trained on `dataset/UNet_Tumor_Dataset` (images + masks), which
  does not contain this classification-dataset slice — the thumbnail is the
  model's genuine prediction on the shared slice, not a ground-truth mask.
- If you cite the dataset in the caption, the images above are the ones shown.

## Library versions used for the shipped outputs

matplotlib 3.9.3, Pillow 11.0.0, numpy 1.26.4, torch 2.6.0+cu124.
