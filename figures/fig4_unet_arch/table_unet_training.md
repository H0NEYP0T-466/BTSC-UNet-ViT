| Parameter | Value |
| --- | --- |
| Loss | Dice + BCE (weights 0.5 / 0.5, smooth $10^{-6}$) |
| Optimizer | AdamW (lr $10^{-4}$, weight decay 0.01) |
| Scheduler | ReduceLROnPlateau (max, factor 0.5, patience 5, min lr $10^{-7}$) |
| Early stopping | patience 15 epochs |
| Augmentation | random horizontal / vertical flip, 90-degree rotations, brightness/contrast, Gaussian noise |
| Dropout | 0.2 (every DoubleConv block) |
| Mixed precision | yes (GradScaler, CUDA) |
| Parameters | 31,106,529 |
| Epochs / batch size | 100 / 16 |
