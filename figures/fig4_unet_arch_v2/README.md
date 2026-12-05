# Fig. 4 — U-Net tumour-segmentation architecture

Generated **100 % from code**. No image model, no screenshot, no hand-drawn mask.
Every architecture number comes from the real `UNetTumor` module via forward hooks;
the mask thumbnail is the real checkpoint's prediction on a real dataset slice.

This is a **separate figure** from `figures/fig4_unet_arch/` (another agent's work).
That directory was not read into, written to, or reused.

```
figures/fig4_unet_arch_v2/
├── make_fig4_unet_arch.py        # the whole pipeline, one file
├── fig4_unet_arch_v2.{pdf,svg,png}            # Variant A — print figure
├── fig4_unet_arch_v2_detailed.{pdf,svg,png}   # Variant B — full layer detail
├── table_unet_training.{tex,md}  # training details, out of the figure
├── figure_check.txt              # automated checks + provenance + discrepancies
└── real_outputs/                 # the exact tensors the thumbnail was made from
    ├── input_slice.png           # 256×256 grayscale input
    ├── probability.png           # sigmoid output, 0..1
    └── predicted_mask.png        # thresholded binary mask
```

## Usage

```bash
cd figures/fig4_unet_arch_v2
../../backend/venv/bin/python make_fig4_unet_arch.py            # both variants
../../backend/venv/bin/python make_fig4_unet_arch.py --variant a
../../backend/venv/bin/python make_fig4_unet_arch.py --paper-width 7.16
../../backend/venv/bin/python make_fig4_unet_arch.py --check-determinism
```

Requires the project venv (`torch` 2.6.0+cu124, `matplotlib` 3.9.3, `numpy` 1.26.4,
`Pillow` 11.0.0). CPU is enough; inference on one 256×256 slice takes under a second.

## Variants

| | A — `fig4_unet_arch_v2` | B — `fig4_unet_arch_v2_detailed` |
|---|---|---|
| Size | 6.27 × 4.80 in (`\textwidth`) | 10.0 × 7.4 in, landscape |
| Min font | 6.5 pt | 6.0 pt |
| Blocks | DoubleConv as one colour strip | every layer its own labelled box |
| Use | the paper | appendix, slides, reviewers |

Variant A is drawn at the **actual** `\textwidth` of the template
(A4 article, 1 in margins → 6.27 in), not the 7.16 in in the spec.
`--paper-width` overrides it if the template changes.

## What is drawn from what

- **Shapes and channels** — forward hooks on the instantiated model with a
  `(1, 3, 256, 256)` input. Nothing is typed by hand.
- **Parameter count** — `sum(p.numel())` over the real module: **31,106,529**.
  Group split: encoder 4,716,192 · bottleneck 14,161,920 · decoder 9,433,920 ·
  upconvs 2,794,464 · head 33.
- **Skip arithmetic** — `skip_ch + up_ch = concat_ch` per level, read from the
  actual `torch.cat` inputs.
- **Mask thumbnail** — real checkpoint (`unet_tumor_best.pth`, epoch 100,
  best val Dice 0.8421) run on `backend/dataset/Vit_Dataset/giloma/brain_glioma_0035.jpg`,
  sigmoid → θ = 0.5, 1 213 px (1.85 %). Red overlay on the real slice.
- **Training table** — parsed from `train_unet_tumor.py` and
  `train_unet_tumor_colab.py` defaults (argparse `add_argument` lines, anchored so
  docstring examples cannot match), plus the checkpoint's stored metrics.

## Design rules

- matplotlib only. No rasterised text, no external assets, no tracing.
- `figures/common/figstyle.py` is imported read-only, so Fig. 4 matches Figs. 1/3
  in palette, fonts, rounded boxes and arrowheads. Figs. 1/3 are untouched.
- Text is auto-fitted with `fit_text`; nothing may fall below the variant's
  minimum point size. Overlap, palette and canvas-bounds checks run on every
  render and land in `figure_check.txt`.
- The decoder `Concat` is drawn as a band on the left edge of the decoder strip,
  so the horizontal skip arrow terminates exactly on it.
- The bottleneck spans the last pool pill to the first up-conv pill, so the
  bottom of the U reads as one continuous path.
- The input cube is three identical grayscale planes, because the model takes
  three identical channels (grayscale JPEG replicated to RGB). The label says so.
- Deterministic: `--check-determinism` re-renders and compares SHA-256 of all six
  output files. They match byte for byte.

## Checks (`figure_check.txt`)

1. min font size per variant
2. text–text and text–box overlap
3. palette membership
4. canvas bounds
5. numeric consistency of every label against the hook trace
6. real-data provenance (slice hash, checkpoint hash, mask pixel count)
7. determinism (byte-identical re-render)
8. library versions
9. spec-vs-code discrepancies

## Discrepancies found (reported, not silently fixed)

| Claim | Reality in code |
|---|---|
| Fig. 1: "Sigmoid Output" | `forward()` returns **logits**; sigmoid + θ = 0.5 live in `infer_unet_tumor.py` |
| Old Fig. 4: "~31.6 M" | 31,106,529 |
| Old Fig. 4: channels 33→32, 64→62, 126→64, 236→128 | 32, 64, 128, 256 |
| Paper: 1-channel grayscale input | model is `in_channels=3`; loader replicates to RGB |
| Paper: Adam | code uses **AdamW**, wd 0.01 |
| Spec: dropout 0.1 | `Dropout2d(0.2)` in every DoubleConv |
| Paper: Dice 94.14 % | checkpoint stores 84.21 % (epoch 100) — verify which run produced 94.14 % |

Fig. 1 was **not** edited. The figure labels the head `logits` and the thumbnail
`sigmoid, θ = 0.5`, which is true regardless of how Fig. 1 words its stage.
