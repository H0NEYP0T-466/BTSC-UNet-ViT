# fig_effnetv2b2_arch — EfficientNetV2-B2 classifier diagram

Same generator system as `fig3_vit_arch` and `fig_unetpp_arch`: 100% code-drawn
matplotlib on the shared `figures/common/figstyle.py` canvas, print-size font rule,
automated text-fit/overlap/connector/palette checks, and a determinism check.

## Build

```bash
cd figures/fig_effnetv2b2_arch
../../backend/venv/bin/python make_fig_effnetv2b2_arch.py --check-determinism
```

Outputs: `effnetv2b2_arch.pdf` (vector, use this in the paper), `.svg`, `.png` (600 dpi),
`figure_check.txt` (checks + measured facts), `real_outputs/input_slice.png`.

## Nothing is typed from memory

Every value in the figure is read at build time:

| What | Source |
|---|---|
| block types, kernel, expansion, stride, SE | live `timm` modules |
| channels / spatial dims per stage | forward hooks on a real `3×224×224` pass |
| parameter counts | `sum(p.numel())` per submodule |
| class probabilities | real softmax for a real test-split slice |
| checkpoint provenance | `epoch`, `best_macro_f1`, `model_name` inside the `.pth` |

The checkpoint is loaded with `strict=True` (missing 0 / unexpected 0), so a figure
that draws is a figure whose model actually matches the trained weights.

## Two things that bite

1. **The state dict carries a `backbone.` prefix.** The training notebook wrapped timm
   as `EffNetV2Classifier(self.backbone = model)`, so `strict=True` fails against a bare
   `timm.create_model(...)` until the prefix is stripped.
2. **This timm build calls the blocks `EdgeResidual` / `InvertedResidual`**, not
   `FusedMBConv` / `MBConv`, and does not expose `conv_kernel_size` / `expand_ratio` /
   `stride` as attributes. Derive them from the convolution modules
   (`conv_exp` / `conv_pw` / `conv_dw` / `conv_pwl`) instead of the constructor args.

## Layout rule that cost the most time

`figstyle.fit_text` requires a parent box at least `text + 2 × PAD_IN` in **both**
dimensions. At 9.8 pt on this canvas that is ~0.234 in of height, so a row pitch below
0.24 in makes every label "overflow" even though the width is fine. Budget 0.235 in per
text row before placing anything.
