# Fig. 1 — BTSC-UNet-ViT Pipeline

Figure 1 of the paper, generated 100% by a Python script (matplotlib only for
drawing; numpy/Pillow only for loading and cropping real dataset images).
No image-generation model, no traced artwork, no synthetic brains.

## Run

```bash
# from this directory, with the backend venv (needed for Variant B):
../../backend/venv/bin/python make_fig1_pipeline.py                 # both variants
../../backend/venv/bin/python make_fig1_pipeline.py --variant a     # diagram only
../../backend/venv/bin/python make_fig1_pipeline.py --check-determinism
```

Run time is a few seconds for Variant A; Variant B adds one real
preprocess -> ViT classify -> UNet segment pass on CPU (~1 min).

## Outputs

| File | What it is |
|---|---|
| `fig1_pipeline.pdf` | vector, TrueType fonts embedded (Type 42) |
| `fig1_pipeline.svg` | vector, text as paths |
| `fig1_pipeline.png` | 600 dpi raster |
| `fig1_pipeline_with_outputs.*` | Variant B: same figure + real inference thumbnails |
| `figure_check.txt` | automated checks + spec-vs-code discrepancy list |
| `real_outputs/` | real mask / heatmap / overlay / segmented artifacts + `inference_result.json` |

For the paper: copy `fig1_pipeline.png` (or the PDF) into `ResearchPaper/`,
which is where `\includegraphics{fig1_pipeline.png}` looks.

## Config (top of `make_fig1_pipeline.py`)

| Flag | Default | Meaning |
|---|---|---|
| `PAPER_WIDTH_IN` | 6.27 | design width = `\textwidth` of the A4 article template (1 in margins). Change it if the template changes; the min-font check re-validates. |
| `FIG_HEIGHT_IN` | 3.42 | figure height (0.545 x width, matching the original's aspect) |
| `FONT_FAMILY` | Arial, Liberation Sans, DejaVu Sans | fallback chain |
| `TITLE` | False | no big title inside the figure |
| `SHOW_PATHS` | False | print the real backend file paths in the blocks |
| `SHOW_CLASS_THUMBS` | False | real dataset thumbnail beside each class circle |
| `VARIANT_B` | True | run the repo's real inference for the output thumbnails |
| `SAMPLE_FRONT` / `SAMPLE_BACK` | `brain_glioma_0035.jpg` / `brain_glioma_0006.jpg` | the two real slices in the input stack |

CLI: `--variant a|b|both`, `--check-determinism` (renders twice, compares
SHA256 — currently byte-identical), `--help`.

## Dataset images used

Both come from the ViT classification dataset
(`backend/dataset/Vit_Dataset/`), glioma class — note the folder is spelled
`giloma` on disk (typo in the dataset itself; the figure uses the code's
spelling `glioma`):

- front slice: `giloma/brain_glioma_0035.jpg` (clear, well-centred ring lesion)
- back slice: `giloma/brain_glioma_0006.jpg`

Variant B runs the repo's real code on the front slice —
`app.utils.preprocessing.preprocess_pipeline` with the exact config
`pipeline_service.py` passes, then `app.models.vit.infer_vit`, then
`app.models.unet_tumor.infer_unet_tumor` — and embeds the returned
mask / heatmap / overlay / segmented artifacts. On this input the real ViT
predicts `glioma` (confidence 1.0000), so the tumour branch shown is the
branch the system actually takes. Nothing is fabricated; if the checkpoints
were missing the script falls back to Variant A and says so in
`figure_check.txt`.

If you cite the dataset in the caption, the images above are the ones shown.

## Library versions used for the shipped outputs

matplotlib 3.9.3, Pillow 11.0.0, numpy 1.26.4, scikit-image 0.24.0,
torch 2.6.0+cu124 (CPU inference), timm 1.0.12.

## Verified against the code

Preprocessing order, NLM denoising (h=8), bilateral motion reduction, CLAHE
clip 1.5, unsharp 1.0/1.0, z-score normalization, ViT-B/16 224x224 with
ImageNet normalization, UNet 256x256 RGB /255, DoubleConv/MaxPool/UpConv/
bottleneck/sigmoid, threshold 0.5, notumor-skip routing, and the returned
JSON shape — all read from `backend/app/` before drawing. Full list of
places where the original spec differed from the code is in
`figure_check.txt`.
