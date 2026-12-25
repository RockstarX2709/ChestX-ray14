# Explainable Chest X-Ray Classification Using Deep Learning

> **Medical Disclaimer:** This project is developed for educational and research purposes only. It is not clinically validated and must not be used for medical diagnosis or treatment decisions.

An end-to-end, reproducible medical imaging system for **14-class multi-label thoracic pathology classification** on real **NIH ChestX-ray14** radiographs. The system combines patient-disjoint multi-label splitting, three PyTorch architectures (**ResNet50**, **DenseNet121**, and a from-scratch **Custom CNN**), capped class-imbalance weighting, validation-only threshold tuning, **Grad-CAM** visual explainability, an interactive **FastAPI** web service, CPU-compatible **Docker** packaging, and automated `pytest` verification.

---

## Quick Start: How to Open & Run

### 1. Clone & Set Up Python Environment (Python 3.11 / 3.12)

```bash
git clone https://github.com/RockstarX2709/ChestX-ray14.git
cd ChestX-ray14

# macOS / Linux (use python3.12 or python3.11)
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Windows (PowerShell):** Replace `source .venv/bin/activate` with `.venv\Scripts\Activate.ps1`.
> **Tip:** Always invoke tools via `python -m ...` inside the activated `.venv` so your shell doesn't fall back to a different global Python installation.

### 2. Open the Web App & Swagger UI

> **Note on Checkpoints:** Large model weights (`artifacts/checkpoints/*/best.pt`) and raw images (`data/raw/`) are excluded via `.gitignore`. Before running predictions, either download the dataset & run training (Sections 4 & 12) or place a trained checkpoint at `artifacts/checkpoints/resnet50/best.pt` (or `densenet121/best.pt`).

```bash
# Start the FastAPI server from the activated .venv
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then open in your browser:
* **Interactive Web UI:** http://127.0.0.1:8000/ (upload a chest X-ray PNG/JPG, adjust Grad-CAM opacity, inspect all 14 probabilities, and view per-disease heatmaps)
* **Swagger API Docs:** http://127.0.0.1:8000/docs

To launch with **DenseNet121** (highest benchmark ROC-AUC) instead of ResNet50:
```bash
# macOS / Linux
MODEL_PATH=artifacts/checkpoints/densenet121/best.pt python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### 3. Open the EDA Notebook, Plots & Tests

* **EDA Notebook:** Open [`notebooks/exploratory_analysis.ipynb`](notebooks/exploratory_analysis.ipynb) in VS Code, Cursor, Antigravity, or JupyterLab (all cells are pre-executed with outputs).
* **Plots & Grad-CAM Panels:** View generated figures in [`artifacts/plots/`](artifacts/plots/) and [`artifacts/gradcam/`](artifacts/gradcam/).
* **Run Automated Tests:**
  ```bash
  python -m pytest -v tests/
  ```

---

## 1. Project Overview

Chest radiography is the most frequently performed diagnostic imaging examination worldwide, yet interpreting frontal chest X-rays across overlapping thoracic abnormalities is challenging and subject to inter-observer variability. This project implements a complete, experimentally verified deep learning pipeline covering:

1. **Dataset acquisition & automated validation** on a laptop-safe real NIH ChestX-ray14 subset (`images_001.tar.gz`, 4,999 radiographs, 1.878 GB).
2. **Exploratory data analysis (EDA)** via an executed Jupyter notebook ([notebooks/exploratory_analysis.ipynb](notebooks/exploratory_analysis.ipynb)).
3. **Patient-disjoint multi-label splitting** with strict assertions preventing cross-split patient leakage.
4. **Controlled multi-architecture benchmarking** across Custom CNN (baseline), ResNet50 (primary), and DenseNet121 (benchmark).
5. **Validation-only threshold optimization** comparing default `0.5` cutoffs against per-class F1-tuned thresholds on an untouched test split.
6. **Grad-CAM explainability** over real positive test radiographs (`Cardiomegaly`, `Effusion`, `Atelectasis`).
7. **Production-style FastAPI inference + interactive web UI** (`/` and `/docs`), live-verified against real radiographs, plus CPU-compatible Docker configuration.

---

## 2. Problem Statement

Given a frontal chest radiograph $I$, predict a 14-dimensional probability vector $\hat{y} \in [0, 1]^{14}$ corresponding to the presence of 14 non-mutually-exclusive thoracic pathologies:

`Atelectasis`, `Cardiomegaly`, `Effusion`, `Infiltration`, `Mass`, `Nodule`, `Pneumonia`, `Pneumothorax`, `Consolidation`, `Edema`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, and `Hernia` (with all zeros representing `No Finding`).

Key real-world clinical ML challenges addressed here:
- **Multi-label co-occurrence:** A single patient scan frequently presents multiple simultaneous findings (e.g., `Atelectasis|Effusion`, `Cardiomegaly|Edema`).
- **Severe class imbalance:** Positive prevalence ranges from `16.60%` (`Infiltration`) down to `0.54%` (`Hernia`, a ~184:1 negative-to-positive ratio).
- **Repeat-patient leakage risk:** `667` of `1,335` patients (`50.0%`) in our local subset have multiple follow-up scans (up to `67` scans for a single patient). Random image-level splitting leaks near-identical patient anatomy across train and test.
- **Weakly supervised NLP labels:** NIH ChestX-ray14 labels were text-mined from radiology reports (~90% estimated accuracy) rather than radiologist consensus re-reads.

---

## 3. Dataset Information & Exact Local Subset Used

### Official Full Dataset vs. Local Laptop-Safe Subset

| Attribute | Official Complete NIH ChestX-ray14 | Local Subset Used in This Repository |
|---|---|---|
| Source | NIH Clinical Center Box (`nihcc.app.box.com/v/ChestXray-NIHCC`) | NIH Clinical Center Box Option B (`Data_Entry_2017_v2020.csv` + `images_001.tar.gz`) |
| Total images | 112,120 frontal radiographs | **4,999** real radiographs (extracted from `images_001.tar.gz`) |
| Validated images | — | **4,999** (`0` corrupted, `0` invalid labels, `0` duplicate image IDs, `0` removed) |
| Unique patients | 30,805 | **1,335** (`667` with multiple scans; avg `3.745` images/patient; max `67`) |
| Image resolution | 1024 × 1024 PNG | **1024 × 1024** PNG (all 4,999 images) |
| `No Finding` scans | ~60,361 (~53.8%) | **2,754** (`55.09%`) |
| Local disk footprint | ~42–45 GB | **1.878 GB** (`1,923.53 MB`, archive deleted after extraction) |

> **Scope Note:** All experimental metrics reported below were obtained on the **4,999-image local subset** (`images_001.tar.gz`, 1,335 unique patients) and are **not directly equivalent** to training on the full 112,120-image cohort. Validation statistics are recorded in [`data/processed/dataset_validation.json`](data/processed/dataset_validation.json).

---

## 4. Dataset Acquisition Instructions

### Local Subset (Option B — NIH Public Box, ~1.9 GB, No Credentials Needed)

```powershell
# 1. Download official v2020 metadata and the first image archive (4,999 real PNGs)
curl.exe -fSL "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id=f_219760887468" -o data/raw/Data_Entry_2017_v2020.csv
curl.exe -fSL "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz" -o data/raw/images_001.tar.gz

# 2. Extract and remove the compressed archive
tar -xzf data/raw/images_001.tar.gz -C data/raw
Remove-Item data/raw/images_001.tar.gz

# 3. Validate every image and generate filtered_metadata.csv + dataset_validation.json
python -m src.data.dataset --metadata data/raw/Data_Entry_2017_v2020.csv --image_root data/raw
```

### Complete 112,120-Image Dataset (Cloud GPU Environment Only, ~45 GB)

```bash
# Requires Kaggle API credentials at ~/.kaggle/kaggle.json
kaggle datasets download -d nih-chest-xrays/data -p data/raw --unzip
# Or download all 12 archives (images_001.tar.gz .. images_012.tar.gz) from:
# https://nihcc.app.box.com/v/ChestXray-NIHCC
```

---

## 5. Patient-Level Splitting Methodology

Implemented in [`src/data/splitting.py`](src/data/splitting.py). Rather than splitting individual radiographs, all scans belonging to a given `Patient ID` are grouped together and assigned as atomic units using greedy multi-label rarity stratification targeting `70% / 15% / 15%` (`seed=42`). Strict assertions verify:

- `train_patients ∩ val_patients = ∅` (`0` overlap)
- `train_patients ∩ test_patients = ∅` (`0` overlap)
- `val_patients ∩ test_patients = ∅` (`0` overlap)

### Actual Split Sizes ([`data/splits/split_metadata.json`](data/splits/split_metadata.json))

| Split | Images | Image % | Unique Patients | Patient % | `No Finding` Images |
|---|---:|---:|---:|---:|---:|
| **Train** | 3,367 | 67.35% | 1,052 | 78.80% | 1,905 |
| **Validation** | 816 | 16.32% | 138 | 10.34% | 408 |
| **Test** | 816 | 16.32% | 145 | 10.86% | 441 |
| **Total** | **4,999** | **100.00%** | **1,335** | **100.00%** | **2,754** |

Because multi-scan patients (up to 67 scans each) must remain intact within a single split, actual image percentages deviate slightly from 70/15/15 while guaranteeing **every single disease class (including 27-case Hernia: 16 train / 7 val / 4 test)** is represented in all three splits with zero patient leakage.

---

## 6. Exploratory Data Analysis

Executed cleanly in [`notebooks/exploratory_analysis.ipynb`](notebooks/exploratory_analysis.ipynb) on all 4,999 validated radiographs:

| Disease Distribution | Label Co-occurrence |
|---|---|
| ![Class Distribution](artifacts/plots/eda/class_distribution.png) | ![Co-occurrence Heatmap](artifacts/plots/eda/label_cooccurrence_heatmap.png) |

| Labels per Image | Patient & View Distribution |
|---|---|
| ![Labels per Image](artifacts/plots/eda/labels_per_image.png) | ![Patient Distribution](artifacts/plots/eda/patient_distribution.png) |

| Image Dimensions | Real NIH Radiograph Samples |
|---|---|
| ![Image Dimensions](artifacts/plots/eda/image_dimensions.png) | ![Sample X-Rays](artifacts/plots/eda/sample_xrays.png) |

---

## 7. System Architecture & Models

```text
NIH ChestX-ray14 (4,999 real PNGs + Data_Entry_2017_v2020.csv)
       │
       ▼  src/data/dataset.py (corruption, duplicate, label & dimension checks)
filtered_metadata.csv ──► src/data/splitting.py (patient-disjoint multi-label split)
                                   │
          ┌────────────────────────┼────────────────────────┐
          ▼                        ▼                        ▼
     train.csv (3,367)        val.csv (816)            test.csv (816)
          │                        │                        │
          ▼                        │                        │
  CLAHE + Resize 224 + Augment     │                        │
          │                        │                        │
          ▼                        ▼                        │
  Custom CNN | ResNet50 | DenseNet121                       │
  (Capped pos_weight BCE + AdamW + ReduceLROnPlateau)       │
          │                        │                        │
          ▼                        ▼                        │
  artifacts/checkpoints/*/best.pt ──► Val Threshold Tuning  │
                                           │                │
                                           ▼                ▼
                          src/evaluation/evaluate.py (untouched test eval)
                                           │
                    ┌──────────────────────┴───────────────────────┐
                    ▼                                              ▼
      src/explainability/gradcam.py                     api/main.py + Web UI (/)
      (artifacts/gradcam/*.png)                         (/health, /model/info, /predict, /explain)
```

### Architectures Implemented (`models/`)

1. **ResNet50 — Primary Model** ([`models/resnet50.py`](models/resnet50.py), `23.54M` params): ImageNet `IMAGENET1K_V2` pretrained ResNet50 with `Dropout(0.2) -> Linear(2048, 14)` classification head. Grad-CAM target: `layer4[-1]`.
2. **DenseNet121 — Benchmark Model** ([`models/densenet121.py`](models/densenet121.py), `6.97M` params): ImageNet `IMAGENET1K_V1` pretrained DenseNet121 with `Dropout(0.2) -> Linear(1024, 14)` head (CheXNet backbone family). Grad-CAM target: `features.denseblock4` (avoids `norm5` preceding an in-place ReLU).
3. **Custom CNN — Baseline Model** ([`models/custom_cnn.py`](models/custom_cnn.py), `2.35M` params): Trained from scratch with a `7×7` stride-2 stem, four double-convolution `Conv2d -> BatchNorm2d -> ReLU` stages (`32 -> 64 -> 128 -> 256 -> 256`) with `MaxPool2d`, `AdaptiveAvgPool2d(1)`, `Dropout(0.3)`, and `Linear(256, 14)`. Grad-CAM target: `block4`.

---

## 8. Training Methodology, Hyperparameters & Class Imbalance

### Execution Hardware
- **OS / Python:** macOS (Apple M2), Python `3.12.14`, PyTorch `2.16.0`, Torchvision `0.29.2`
- **Compute:** Apple Silicon **MPS** GPU (`device: "auto"` resolved to `mps`, `CUDA: False`), 16 GB unified memory
- **Config:** Central YAML configuration in [`configs/config.yaml`](configs/config.yaml) with deterministic `seed: 42`

### Preprocessing & Augmentation
- Grayscale normalization -> `224 × 224` resize -> **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`) -> 3-channel ImageNet normalization.
- Training augmentations: `RandomResizedCrop(0.88–1.0)`, `RandomAffine(±7°, translate=4%)`, `ColorJitter(brightness/contrast=0.12)`. Horizontal flipping is **disabled** (`horizontal_flip: false`) to preserve cardiac/mediastinal laterality.

### Class Imbalance Strategy
Per-class positive weights $w_c = \min(\text{neg}_c / \text{pos}_c, 15.0)$ are computed **strictly from `train.csv`** (saved in [`data/splits/train_class_imbalance.csv`](data/splits/train_class_imbalance.csv)) and passed to `BCEWithLogitsLoss(pos_weight=...)`. Capping at `15.0` prevents gradient instability on ultra-rare classes such as `Hernia` (raw ratio `209.4`) and `Pneumonia` (`79.2`).

### Training Schedule & Model Selection
- **Custom CNN:** 8 epochs from scratch, `AdamW(lr=1e-3, weight_decay=1e-4)`, `batch_size=32`, `num_workers=2`, gradient clipping (`max_norm=5.0`).
- **ResNet50 & DenseNet121 (Two-Stage Transfer Learning):**
  - *Stage 1 (Epochs 1–2):* Pretrained backbone frozen; classification head warmed up at `head_lr=1e-3`.
  - *Stage 2 (Epochs 3–8):* Full network unfrozen with discriminative learning rates (`backbone_lr=1e-4`, `head_lr=1e-3`), `ReduceLROnPlateau(mode="max", factor=0.5, patience=1)` stepped on `val_macro_auc`, and best-checkpoint selection + early stopping (`patience=3`) tracking highest **validation macro ROC-AUC**.

---

## 9. Actual Experimental Results & Model Comparison

All models were evaluated on the **untouched 816-image patient-disjoint test split** after optimizing per-class decision thresholds strictly on the **816-image validation split** (max-F1). All 14 classes had both positive and negative test samples (`14/14` defined ROC-AUC & PR-AUC).

### Macro Test Set Comparison ([`artifacts/metrics/model_comparison.csv`](artifacts/metrics/model_comparison.csv))

| Model | Params (M) | Best Epoch | Best Val Loss | Val Macro ROC-AUC | Train Time (s) | **Test Macro ROC-AUC** | **Test Macro PR-AUC** | **Test F1 (Tuned)** | Test F1 (0.5) | Sensitivity (Tuned) | Specificity (Tuned) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DenseNet121** | 6.97 | 6 | **0.9593** | **0.7338** | 1,354.4 | **0.7552** | **0.1640** | **0.1748** | **0.1966** | **0.3054** | **0.9020** |
| **ResNet50** | 23.54 | 6 | 1.0073 | 0.7164 | 1,826.7 | 0.7153 | 0.1322 | 0.1463 | 0.1450 | 0.3014 | 0.8638 |
| **Custom CNN** | 2.35 | 6 | 0.9119 | 0.6862 | 480.5 | 0.6744 | 0.0909 | 0.1160 | 0.1234 | 0.2425 | 0.8647 |

### Per-Class Test ROC-AUC & F1 Across Models

| Disease | Test Positives | Custom CNN ROC-AUC | ResNet50 ROC-AUC | **DenseNet121 ROC-AUC** | DenseNet121 F1 (Tuned) |
|---|---:|---:|---:|---:|---:|
| Atelectasis | 76 | 0.6470 | 0.7041 | **0.7110** | 0.2847 |
| Cardiomegaly | 32 | 0.8347 | 0.8166 | **0.9360** | **0.5000** |
| Effusion | 81 | 0.7426 | 0.8109 | **0.8417** | 0.3602 |
| Infiltration | 145 | 0.5989 | **0.6374** | 0.6347 | 0.3397 |
| Mass | 25 | **0.5839** | 0.5279 | 0.5678 | 0.0476 |
| Nodule | 34 | 0.5443 | 0.5191 | **0.5898** | 0.1324 |
| Pneumonia | 11 | 0.6025 | **0.7260** | 0.6798 | 0.0441 |
| Pneumothorax | 30 | 0.7415 | **0.8404** | 0.7673 | 0.1333 |
| Consolidation | 32 | 0.7881 | 0.8024 | **0.8159** | 0.2065 |
| Edema | 14 | 0.7936 | 0.6999 | **0.8396** | 0.1299 |
| Emphysema | 20 | 0.6858 | 0.7355 | **0.7885** | 0.0000 |
| Fibrosis | 27 | 0.6357 | 0.7241 | **0.7593** | 0.2182 |
| Pleural_Thickening | 26 | 0.5504 | 0.7078 | **0.7664** | 0.0500 |
| Hernia | 4 | 0.6921 | 0.7614 | **0.8744** | 0.0000 |

### Curves, Loss Comparisons & Confusion Matrices

| Model Comparison | Per-Class ROC-AUC |
|---|---|
| ![Model Comparison](artifacts/plots/model_comparison.png) | ![Per-Class ROC-AUC](artifacts/plots/per_class_roc_auc.png) |

| ROC Curves (14 Classes) | Precision-Recall Curves (14 Classes) |
|---|---|
| ![ROC Curves](artifacts/plots/roc_curves.png) | ![PR Curves](artifacts/plots/pr_curves.png) |

| Training Loss Comparison | Validation Loss Comparison |
|---|---|
| ![Training Loss](artifacts/plots/training_loss_comparison.png) | ![Validation Loss](artifacts/plots/validation_loss_comparison.png) |

| DenseNet121 Confusion Matrices | ResNet50 Confusion Matrices |
|---|---|
| ![DenseNet121 CM](artifacts/plots/confusion_matrices_densenet121.png) | ![ResNet50 CM](artifacts/plots/confusion_matrices_resnet50.png) |

---

## 10. Research Analysis & Findings

1. **Clear transfer-learning hierarchy (`DenseNet121 > ResNet50 > Custom CNN`):** `DenseNet121` achieved the strongest overall generalization (**`0.7552`** test macro ROC-AUC, **`0.1640`** macro PR-AUC, **`0.1748`** tuned F1, **`0.9020`** specificity), outperforming `ResNet50` (**`0.7153`** test ROC-AUC, **`0.1322`** PR-AUC) and the from-scratch `Custom CNN` baseline (**`0.6744`** test ROC-AUC, **`0.0909`** PR-AUC). Dense feature concatenation reuses low- and mid-level radiographic textures while needing **3.4× fewer parameters** (`6.97M` vs `23.54M`), making it more sample-efficient on 3,367 training images.
2. **Impact of checkpointing on `val_macro_auc` instead of `val_loss`:** Under weighted BCE, `val_loss` starts climbing in later fine-tuning epochs (`ResNet50` `val_loss`: `0.9336` at Epoch 4 -> `1.0073` at Epoch 6; `DenseNet121` `val_loss`: `0.8947` at Epoch 4 -> `0.9593` at Epoch 6) due to sharper probability calibration on heavily weighted rare classes, even while ranking quality (`val_macro_auc`) keeps improving (`0.6832 -> 0.7164` for `ResNet50`; `0.7289 -> 0.7338` for `DenseNet121`). Selecting checkpoints and stepping `ReduceLROnPlateau(mode="max")` on `val_macro_auc` boosted `ResNet50` test macro ROC-AUC from `0.6378` to **`0.7153`** (+7.75 AUC points) and `DenseNet121` from `0.7124` to **`0.7552`**.
3. **Difficult classes & resolution limits:** `Nodule` (`0.5898` DenseNet121 AUC), `Mass` (`0.5678`), `Infiltration` (`0.6347`), and `Pneumonia` (`0.6798`) remain hardest across architectures. Downsampling `1024×1024` radiographs to `224×224` blurs small focal lesions, whereas large structural or pleural patterns (`Cardiomegaly`: `0.9360`, `Effusion`: `0.8417`, `Edema`: `0.8396`, `Consolidation`: `0.8159`) separate cleanly.
4. **Class imbalance & threshold tuning trade-offs:** Because positive prevalence is very low for most classes (`0.48%`–`4.25%`), macro PR-AUC (`0.09–0.16`) and F1 (`0.12–0.17`) are far tighter than ROC-AUC. On `ResNet50`, validation-tuned thresholds nudged test macro F1 (`0.1450 -> 0.1463`) and specificity (`0.8621 -> 0.8638`), whereas on `DenseNet121` single-point max-F1 thresholds selected on 816 validation images over-corrected rare labels (`Emphysema`, `Hernia` with only `4` test positives), lowering macro F1 slightly (`0.1966` at `0.5` vs `0.1748` tuned) while boosting specificity (`0.8517 -> 0.9020`).
5. **Dataset confounders & weak NLP label noise:** NIH ChestX-ray14 labels were text-mined from radiology reports (~10% label noise) and carry acquisition confounders (AP portable vs PA views correlated with acute illness, chest drains correlated with `Pneumothorax`, ECG leads/pacemakers), making spatial auditing via Grad-CAM essential.

---

## 11. Grad-CAM Explainability

Implemented from scratch in [`src/explainability/gradcam.py`](src/explainability/gradcam.py) using forward activation hooks and gradient hooks on ResNet50's final convolutional block (`layer4[-1]`):

$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

The resulting class activation map is normalized to `[0, 1]`, bilinearly upsampled to the original `1024×1024` radiograph resolution, colorized with JET, and overlaid on the original X-ray.

### Real Positive Test Radiographs Explained (Trained ResNet50, Zero Substitutions)

| Pathology | Test Image | Ground Truth | Pred Prob | Visualization |
|---|---|---|---:|---|
| **Cardiomegaly** | `00000211_006.png` | `Cardiomegaly\|Edema\|Effusion\|Fibrosis\|Infiltration` | `0.9927` | ![Cardiomegaly Grad-CAM](artifacts/gradcam/00000211_006_Cardiomegaly_panel.png) |
| **Effusion** | `00000211_035.png` | `Cardiomegaly\|Effusion\|Mass` | `0.9525` | ![Effusion Grad-CAM](artifacts/gradcam/00000211_035_Effusion_panel.png) |
| **Atelectasis** | `00000090_004.png` | `Atelectasis\|Effusion` | `0.8866` | ![Atelectasis Grad-CAM](artifacts/gradcam/00000090_004_Atelectasis_panel.png) |

**Limitations of Grad-CAM:** Grad-CAM highlights spatial feature regions whose positive gradients increase a target logit — it is **not proof of clinical reasoning**. Coarse final feature maps (`7×7` for ResNet50 at `224px`) have limited spatial precision for tiny nodules, and models can attend to spurious cues (view markers, tubes, diaphragm borders) even when the classification score is high.

---

## 12. Installation & Reproducible Commands

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Validate dataset & build patient-disjoint splits
python -m src.data.dataset --metadata data/raw/Data_Entry_2017_v2020.csv --image_root data/raw
python -m src.data.splitting --input data/processed/filtered_metadata.csv --out_dir data/splits --seed 42

# 3. Execute EDA notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb

# 4. Train all three models
python -m src.training.train --model custom_cnn --config configs/config.yaml
python -m src.training.train --model resnet50 --config configs/config.yaml
python -m src.training.train --model densenet121 --config configs/config.yaml

# 5. Evaluate models, tune thresholds on validation, and generate plots/tables
python -m src.evaluation.evaluate --config configs/config.yaml

# 6. Generate Grad-CAM visualizations on real test radiographs
python -m src.explainability.gradcam --checkpoint artifacts/checkpoints/resnet50/best.pt
```

---

## 13. FastAPI Inference Service & Web UI

Launch the service locally (defaults to `artifacts/checkpoints/resnet50/best.pt`, or swap to `densenet121/best.pt`):

```bash
# macOS / Linux
MODEL_PATH="artifacts/checkpoints/resnet50/best.pt" python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Windows (PowerShell)
$env:MODEL_PATH="artifacts/checkpoints/resnet50/best.pt"; python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- **Interactive Web Frontend:** http://127.0.0.1:8000/ (upload X-ray, adjust Grad-CAM opacity `alpha`, inspect all 14 probabilities and click any condition to inspect its Grad-CAM overlay)
- **Swagger UI:** http://127.0.0.1:8000/docs

### Endpoints & Live Verification

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive browser UI connected to localhost |
| `GET` | `/health` | Service status & model readiness |
| `GET` | `/model/info` | Architecture, 14 labels, tuned thresholds, checkpoint & config |
| `POST` | `/predict` | Returns all 14 classes with confidence, threshold, and positive/negative flag |
| `POST` | `/explain?label=Cardiomegaly&alpha=0.4` | Predictions + base64 Grad-CAM PNG overlay |
| `POST` | `/explain/image?label=Cardiomegaly&alpha=0.4` | Raw `image/png` Grad-CAM overlay |

Live verification was executed against the running Docker container via `python -m scripts.verify_live_api --base_url http://127.0.0.1:8001` using real test radiograph `00000045_000.png` (saved in [`artifacts/api_examples/`](artifacts/api_examples/)):
- `GET /health` → `200 OK` (`model_loaded: true`)
- `GET /model/info` → `200 OK` (`arch: resnet50`, 14 labels)
- `POST /predict` → `200 OK` (`Mass`, `Cardiomegaly`, `Atelectasis`, `Effusion`, `Pleural_Thickening`, `Hernia` flagged positive under validation thresholds)
- `POST /explain?label=Cardiomegaly&alpha=0.4` → `200 OK` (`prob: 0.8654`, saved `explain_Cardiomegaly.png`)
- Invalid uploads → `415 Unsupported Media Type` (`text/plain`) and `422 Unprocessable Entity` (corrupted PNG bytes)

---

## 14. Docker Deployment

A CPU-compatible [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), and [`docker-compose.yml`](docker-compose.yml) are included (mounting `./artifacts:/app/artifacts:ro` with `DEVICE=cpu`):

```bash
docker build -t cxr-xai-api .
docker run -d --name cxr-api -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts:ro" cxr-xai-api
curl http://localhost:8000/health
curl -F "file=@data/raw/images/00000045_000.png" http://localhost:8000/predict
docker stop cxr-api && docker rm cxr-api
```

> **Verified Live:** Built `cxr-xai-api:latest` on Docker Desktop (`29.3.0`) and verified live `GET /health`, `GET /model/info`, `POST /predict`, `POST /explain`, and invalid-upload error responses (`415` / `422`) inside the running container with `./artifacts` mounted read-only.

---

## 15. Automated Testing

Run the full `pytest` suite covering dataset loading, label encoding, missing/corrupt image handling, patient-level split leakage, all 3 model forward/backward passes, Grad-CAM hooks, and FastAPI endpoints:

```bash
pytest -v tests/
# Verified result: 38 passed
```

---

## 16. Limitations & Future Improvements

- **Local subset scale:** Training on 3,367 images (1,052 patients) limits rare-class statistical power (e.g., 4 test `Hernia` cases). Scaling to all 112,120 NIH images on a GPU is expected to raise DenseNet121 macro ROC-AUC into the ~0.80–0.84 literature range.
- **Probability calibration & rare-class thresholding:** Temperature scaling or asymmetric/focal loss can further stabilize F1 thresholds on ultra-rare classes (`Hernia`, `Emphysema`) without sacrificing calibration.
- **Higher input resolution:** Training at `320×320` or `512×512` (on GPU) improves small-lesion detection (`Mass`, `Nodule`).
- **External validation:** Evaluating on independent cohorts (e.g., CheXpert, MIMIC-CXR, PadChest) is required before assessing cross-hospital generalization.
