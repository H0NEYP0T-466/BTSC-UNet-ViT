# U-Net training configuration

| Setting | Value |
|---|---|
| Input | 3 × 256 × 256 RGB |
| Output | 1 × 256 × 256 logits |
| Parameters | 31,106,529 |
| Loss | Dice + BCE (0.5 / 0.5), smooth 1e-6 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01 |
| Scheduler | ReduceLROnPlateau (max), factor 0.5, patience 5, min lr 1e-7 |
| Early stopping | patience 15 epochs |
| Batch / epochs | 16 / 100 |
| Train / val split | 80 / 20, seed 42 |
| Augmentation | hflip 50%, vflip 50%, rot90 k = 0..3, brightness/contrast ×[0.8, 1.2] (p = 0.5), Gaussian noise p = 0.3, σ = 10 |
| Dropout | 0.2 in every DoubleConv |
| Mixed precision | FP16 autocast + GradScaler (CUDA), grad clip 1.0 |

*Generated from the training code and the loaded checkpoint.*
