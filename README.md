<h1 align="center"><img src="docs/assets/banner.svg" width="100%" alt="BTSC-UNet-ViT — Brain MRI classification and conditional tumor segmentation"></h1>

<p align="center">
  <strong>Multi-Model Brain Tumor Classification &amp; Segmentation — ViT · EfficientNetV2-B2 · U-Net · U-Net++</strong>
</p>

<p align="center">
  <em>Four models, one pipeline. Per-request model selection, lazy loading, and a measured domain-shift study — deployed as a full-stack web application.</em>
</p>

<p align="center">

  <!-- Core -->
  ![GitHub License](https://img.shields.io/github/license/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=brightgreen)
  ![GitHub Stars](https://img.shields.io/github/stars/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=yellow)
  ![GitHub Forks](https://img.shields.io/github/forks/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=blue)
  ![GitHub Issues](https://img.shields.io/github/issues/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=red)
  ![GitHub Pull Requests](https://img.shields.io/github/issues-pr/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=orange)

  <!-- Activity -->
  ![Last Commit](https://img.shields.io/github/last-commit/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=purple)
  ![Commit Activity](https://img.shields.io/github/commit-activity/m/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=teal)
  ![Repo Size](https://img.shields.io/github/repo-size/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=blueviolet)
  ![Code Size](https://img.shields.io/github/languages/code-size/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=indigo)

  <!-- Languages -->
  ![Top Language](https://img.shields.io/github/languages/top/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=critical)
  ![Languages Count](https://img.shields.io/github/languages/count/H0NEYP0T-466/BTSC-UNet-ViT?style=for-the-badge&color=success)

</p>

---

## 📑 Table of Contents

1. [What This Is](#-what-this-is)
2. [Results](#-results)
3. [The Domain-Shift Finding](#-the-domain-shift-finding)
4. [Architecture](#-architecture)
5. [Dataset](#-dataset)
6. [Multi-Model Deployment](#-multi-model-deployment)
7. [Quick Start](#-quick-start)
8. [How to Use](#-how-to-use)
9. [API Endpoints](#-api-endpoints)
10. [Project Structure](#-project-structure)
11. [Tech Stack](#-tech-stack)
12. [Reproducing the Training](#-reproducing-the-training)
13. [License](#-license)
14. [Citation](#-citation)
15. [Contact](#-contact)

---

## 🎯 What This Is

**BTSC-UNet-ViT** is an end-to-end brain MRI analysis pipeline: classify a scan into four classes (no tumor, glioma, meningioma, pituitary), and segment the tumor **only when one is detected**.

It is not a single model — it is a **four-model system**. Two classifiers (ViT-B/16, EfficientNetV2-B2) and two segmenters (U-Net, EfficientNetV2-S U-Net++ with scSE attention) are served through one FastAPI backend. The frontend lets you pick which pair runs per request, models load lazily on first use, and the six-stage enhancement pipeline can be toggled on or off per request.

Every number in this README comes from the committed evaluation reports — split manifests are SHA-256 fingerprinted, and both classification models were evaluated on the **byte-identical held-out test set** (fingerprint `4181e2c1…784c52`).

<p align="center">
  <img src="figures/fig1_pipeline/fig1_pipeline.png" alt="System pipeline" width="820">
  <br><em>End-to-end pipeline: preprocessing → classification → conditional segmentation</em>
</p>

---

## 📈 Results

### Classification — same-split comparison (2,100-image test set)

Both models trained and evaluated on the **identical** deduplicated, leak-free split (16,793 / 2,099 / 2,100). The 8.7M-parameter CNN ties the 85.8M-parameter Transformer to within one image:

| Model | Backbone | Params | Accuracy | Macro-F1 | McNemar p |
|---|---|---|---|---|---|
| **ViT-B/16** | `vit_base_patch16_224` | 85.8M | **99.29%** | **99.29%** | — |
| **EfficientNetV2-B2** | `tf_efficientnetv2_b2` | 8.69M | 99.24% | 99.29% | **1.0000** |

- The accuracy gap is **one image out of 2,100**. 9 of the 15/16 errors are the *same images* — the ceiling is the data, not the backbone.
- With test-time augmentation: ViT **99.38%** / B2 **99.33%** accuracy.
- **Takeaway:** backbone capacity is not the binding constraint at this dataset scale — which is exactly why the domain-shift result below matters.

### Segmentation — 457-image test set

| Model | Pixel Dice | Pixel IoU | Case Dice (mean) | Case Dice (median) |
|---|---|---|---|---|
| **EffNetV2-S U-Net++ (scSE)** | **0.864** | **0.760** | **0.858** | **0.912** |
| U-Net | 0.810 | 0.680 | 0.804 | 0.885 |

U-Net++ adds scSE attention and a nested decoder on an EfficientNetV2-S encoder — a **+5.4 pp** mean case-Dice improvement over the plain U-Net, with the median case above 0.91.

### Latency (CPU-only, i7-6500U, n=30, weights hot)

| Stage | Time |
|---|---|
| Preprocessing | 0.284 s |
| ViT classification | 0.601 s |
| U-Net segmentation | 0.933 s |
| **End-to-end (tumor path)** | **1.429 s** |
| Healthy path (no segmentation) | **0.690 s** |

Conditional execution makes the healthy path **2× faster** — segmentation (the bottleneck) only runs when a tumor is detected.

---

## ⚠️ The Domain-Shift Finding

The six-stage enhancement pipeline (grayscale → denoise → contrast → sharpen → normalize…) is optional at inference. We measured what it costs when the classifier was trained on **raw** source scans:

| Classifier | Raw test acc | Preprocessed test acc | Δ | McNemar p |
|---|---|---|---|---|
| ViT-B/16 | 99.29% | 95.14% | **−4.14 pp** | 1.46e-20 |
| EfficientNetV2-B2 | 99.24% | 89.24% | **−10.00 pp** | 4.98e-57 |

The error pattern is worse than the accuracy drop: on preprocessed input the ViT flags **15.4% of healthy scans as tumor** (vs 0.2% on raw), and the B2 collapses toward a single class (196 of 226 errors land on glioma).

On the preprocessed domain the ranking flips — the ViT beats the B2 by **5.90 pp** (p = 3.1e-14). The parity above holds on the *training* domain; robustness under domain shift does not.

**Decision:** `skip_preprocessing` defaults to **true** everywhere (API and UI). The benchmark lives on source scans; the product serves source scans. Training a classifier on preprocessed scans is future work.

---

## 🏗️ Architecture

### Classification

<p align="center">
  <img src="figures/fig3_vit_arch/fig3_vit_arch.png" alt="ViT architecture" width="820">
  <br><em>ViT-B/16 classifier — 85.8M parameters, 224×224 input, 4 classes</em>
</p>

<p align="center">
  <img src="figures/fig_effnetv2b2_arch/effnetv2b2_arch.png" alt="EfficientNetV2-B2 architecture" width="820">
  <br><em>EfficientNetV2-B2 classifier — 8.69M parameters, 28 blocks across 6 stages. Every number in the figure is read from the deployed checkpoint at build time; the class probabilities shown are the model's real output on a test slice.</em>
</p>

### Segmentation

<p align="center">
  <img src="figures/fig4_unet_arch_v2/fig4_unet_arch_v2_detailed.png" alt="U-Net architecture" width="820">
  <br><em>U-Net — 5-level encoder-decoder with skip connections</em>
</p>

<p align="center">
  <img src="figures/fig_unetpp_arch/unetpp_arch.png" alt="U-Net++ architecture" width="820">
  <br><em>EfficientNetV2-S U-Net++ with scSE attention — nested decoder, 256×256 input, figure rendered from the real checkpoint</em>
</p>

### Training curves

<p align="center">
  <img src="visuals/training_curves_vit.png" alt="ViT training curves" width="820">
  <br><em>ViT training — validation accuracy and loss across epochs</em>
</p>

<p align="center">
  <img src="visuals/training_curves_Unet.png" alt="U-Net training curves" width="820">
  <br><em>U-Net training — Dice score progression</em>
</p>

### Qualitative results

<p align="center">
  <img src="visuals/segmentation.PNG" alt="Segmentation results" width="820">
  <br><em>Segmentation — original MRI, predicted mask, and overlay</em>
</p>

<p align="center">
  <img src="visuals/classification.PNG" alt="Classification results" width="820">
  <br><em>Classification — predicted tumor types with confidence scores</em>
</p>

<p align="center">
  <img src="visuals/preprocessing.PNG" alt="Preprocessing stages" width="820">
  <br><em>Six-stage enhancement — optional per request, off by default (see the domain-shift finding)</em>
</p>

---

## 📊 Dataset

### Classification — from 89,853 raw scans to 20,992 strictly unique

Two-stage hygiene audit (SHA-256 + perceptual hash):

| Stage | Count |
|---|---|
| Raw images | 89,853 |
| SHA-256 exact duplicates removed | −20,159 |
| Perceptual (pHash) duplicates removed | −41,072 |
| Cross-class pHash conflicts dropped | −7,630 |
| **Strictly unique images** | **20,992** |

Final per-class: glioma 6,986 · meningioma 5,890 · no-tumor 4,481 · pituitary 3,635. Split 16,793 / 2,099 / 2,100 (seed 42) with **zero cross-split overlap** at both SHA-256 and pHash ≤ 5. The split is fingerprinted (`split_fingerprint.txt`) and identical across every experiment — that fingerprint is how the same-split comparison above is provable rather than assumed.

### Segmentation — 3,064 image–mask pairs

| Split | Pairs |
|---|---|
| Train | 2,145 |
| Validation | 462 |
| Test | 457 |

Zero decode errors, zero dimension mismatches, zero empty masks, zero cross-split leakage. Tumor area: mean 1.69% of the scan (median 1.29%) — small objects, which is why case-level Dice matters more than pixel accuracy (99.55% pixel accuracy is trivially achieved by predicting "no tumor" everywhere).

---

## 🚀 Multi-Model Deployment

The backend serves **all four models** through one API:

| Role | Models | Default |
|---|---|---|
| Classification | `effnetv2b2`, `vit` | `effnetv2b2` |
| Segmentation | `unetpp`, `unet` | `unetpp` |

- **Lazy loading** — nothing heavy imports at boot; each model loads on its first request (cold start ~20 s for a pair, ~1.3 s warm)
- **Per-model locks** — a slow U-Net++ load never blocks an EffNet request
- **Per-request selection** — choose the pair per call, or use the defaults
- **UI model selector** — two dropdowns with defaults marked, parameter counts, and resident/cold badges
- **Preprocessing toggle** — on/off per request, default off

The frontend result card names the classifier, the segmenter, and whether preprocessing ran — so every screenshot corresponds to a known configuration.

---

## 🛠️ Quick Start

### Prerequisites

- Python 3.12+, Node 18+
- Model checkpoints placed under `backend/resources/checkpoints/` (not committed — see [Reproducing the Training](#-reproducing-the-training))

### Backend

```bash
git clone https://github.com/H0NEYP0T-466/BTSC-UNet-ViT.git
cd BTSC-UNet-ViT/backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

### Frontend

```bash
cd ..                           # repo root
npm install
npm run dev                     # http://localhost:5173
```

> **Linux note:** if `vite` fails with a rollup native-binary error after a Windows→Linux move, run `npm install @rollup/rollup-linux-x64-gnu --no-save`.

---

## 💡 How to Use

1. Start the backend (`:8080`) and frontend (`:5173`)
2. Open http://localhost:5173
3. Upload a brain MRI (PNG/JPG, axial view recommended)
4. Pick the classifier and segmenter in the **Models** card (defaults pre-selected)
5. View results: classification probabilities, segmentation mask + overlay, and whether preprocessing ran

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service health + per-model load state |
| GET | `/api/models` | Model registry — defaults, params, load state |
| POST | `/api/classify?model=effnetv2b2` | Classify an MRI (4 classes) |
| POST | `/api/segment?model=unetpp` | Segment an MRI (mask, overlay, heatmap) |
| POST | `/api/preprocess` | Run the six-stage enhancement |

```bash
# classify with the EffNetV2-B2 default
curl -X POST "http://localhost:8080/api/classify?model=effnetv2b2" -F "file=@mri.jpg"

# segment with the U-Net++ default
curl -X POST "http://localhost:8080/api/segment?model=unetpp" -F "file=@mri.jpg"
```

Example classification response:

```json
{
  "predicted_class": "meningioma",
  "confidence": 0.9190,
  "probabilities": {
    "notumor": 0.0260,
    "glioma": 0.0270,
    "meningioma": 0.9190,
    "pituitary": 0.0260
  },
  "model": "effnetv2b2",
  "model_name": "EfficientNetV2-B2",
  "preprocessing_applied": false
}
```

Interactive docs: `http://localhost:8080/docs`

---

## 📂 Project Structure

```
BTSC-UNet-ViT/
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI application
│   │   ├── config.py                 # Settings (defaults, paths, model config)
│   │   ├── models/
│   │   │   ├── registry.py           # Lazy, thread-safe model catalogue
│   │   │   ├── effnetv2b2/           # Classifier (default)
│   │   │   ├── vit/                  # Classifier
│   │   │   ├── effnetv2s_unetpp/     # Segmenter (default)
│   │   │   └── unet/                 # Segmenter
│   │   ├── routers/                  # classify / segment / preprocess / health
│   │   ├── services/                 # Pipeline orchestration, storage
│   │   ├── schemas/                  # Pydantic request/response models
│   │   └── utils/                    # Preprocessing, imaging, logging
│   └── resources/checkpoints/        # Model weights (local, not committed)
├── src/                              # React + TypeScript frontend
│   ├── components/ModelSelector/     # Per-request model picker
│   ├── pages/HomePage.tsx
│   └── services/                     # API client + types
├── figures/                          # Paper figures, generated from checkpoints
│   ├── fig1_pipeline/
│   ├── fig3_vit_arch/
│   ├── fig4_unet_arch_v2/
│   ├── fig_unetpp_arch/
│   └── fig_effnetv2b2_arch/
├── visuals/                          # Training curves, qualitative results
├── BTSC_ViT_Dedup_Train_And_Eval.ipynb
├── BTSC_EffNetV2B2_Baseline_Train_And_Eval.ipynb
├── BTSC_UNet_Train_And_Eval.ipynb
├── BTSC_EffNetV2S_UNetPP_Train_And_Eval.ipynb
├── BTSC_ViT_Preprocessed_Eval.ipynb  # The domain-shift experiment
└── package.json
```

---

## 💻 Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-007ACC?style=for-the-badge&logo=typescript&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-FF6F00?style=for-the-badge)
![segmentation_models.pytorch](https://img.shields.io/badge/smp-0197D5?style=for-the-badge)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)

**Deep learning:** PyTorch, timm (ViT + EfficientNetV2 encoders), segmentation-models-pytorch (U-Net++), MONAI
**Backend:** FastAPI, Uvicorn, Pydantic, OpenCV, scikit-image
**Frontend:** React 19, TypeScript, Vite, Axios

---

## 🔬 Reproducing the Training

All training runs on Kaggle GPUs. The notebooks are self-contained — data acquisition, hygiene audit, split fingerprinting, training, evaluation, and zip export:

| Notebook | Produces |
|---|---|
| `BTSC_ViT_Dedup_Train_And_Eval.ipynb` | ViT-B/16 classifier + the 2,100-image fingerprinted test set |
| `BTSC_EffNetV2B2_Baseline_Train_And_Eval.ipynb` | EffNetV2-B2 baseline (same split, same fingerprint) |
| `BTSC_UNet_Train_And_Eval.ipynb` | U-Net segmenter |
| `BTSC_EffNetV2S_UNetPP_Train_And_Eval.ipynb` | EffNetV2-S U-Net++ (scSE) segmenter |
| `BTSC_ViT_Preprocessed_Eval.ipynb` | The domain-shift evaluation (raw vs preprocessed) |

Each notebook exports a zip with checkpoints, metrics, per-class reports, split manifests, and fingerprint files — the fingerprints are how the same-split claims above are provable rather than assumed.

Copy the exported checkpoints into `backend/resources/checkpoints/{vit,effnetv2b2,unet_tumor,unetpp}/` to serve them.

---

## 📜 License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

## 🛡 Security

See [SECURITY.md](SECURITY.md) for responsible disclosure. **This is a research/educational project** — clinical use requires proper validation, regulatory approval, and medical expert supervision.

## 📮 Citation

```bibtex
@software{btsc_unet_vit_2026,
  title        = {BTSC-UNet-ViT: Multi-Model Brain Tumor Classification and Segmentation},
  author       = {Fezan},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/H0NEYP0T-466/BTSC-UNet-ViT},
  note         = {Four models (ViT, EfficientNetV2-B2, U-Net, U-Net++) served through
                  one lazy-loading pipeline; same-split baseline comparison and a
                  measured preprocessing domain-shift study}
}
```

## 📬 Contact

**Fezan** — [@H0NEYP0T-466](https://github.com/H0NEYP0T-466)

Project Link: [https://github.com/H0NEYP0T-466/BTSC-UNet-ViT](https://github.com/H0NEYP0T-466/BTSC-UNet-ViT)

---

<p align="center">
  <strong>Built with ❤️ for the Medical AI Community</strong><br>
  Made by <a href="https://github.com/H0NEYP0T-466">H0NEYP0T-466</a>
</p>

<p align="center">
  <sub>⭐ Star this repository if you find it useful! ⭐</sub>
</p>
