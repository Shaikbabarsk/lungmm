# 04 — Modules

This document defines **module boundaries**, **responsibilities**, and **interfaces** so the team can implement in parallel.

## 1. Module map

```text
configs/          → shared settings
src/data/         → datasets & transforms
src/models/       → modality encoders
src/fusion/       → fusion + task heads
src/training/     → train / val loops
src/inference/    → production predict path
src/ui/           → Streamlit app
src/utils/        → cross-cutting helpers
scripts/          → CLI entrypoints
tests/            → verification
notebooks/        → EDA (non-production)
```

## 2. Module catalog

### 2.1 `src/data` — Data module

**Owns:** loading raw samples, pairing modalities, preprocessing, augmentation, PyTorch `Dataset` / `DataLoader`.

| Component | Responsibility |
|-----------|----------------|
| `datasets.py` | `LungMMDataset` — returns `(ct, xray, clinical, label)` |
| `transforms.py` | Resize, normalize, denoise hooks, augmentations |
| `clinical.py` | Encode tabular fields, impute, scale |
| `splits.py` | Train/val/test split by patient ID (no leakage) |
| `pairing.py` | Align CT ↔ X-ray ↔ clinical by ID |

**Does not own:** model weights, UI widgets, metric plots (except dataset stats helpers).

**Interface (conceptual):**

```python
batch = {
  "ct": Tensor[B, 3, H, W],
  "xray": Tensor[B, 3, H, W],
  "clinical": Tensor[B, F],
  "label": Tensor[B],          # 0=benign, 1=malignant, 2=normal
  "id": List[str],
  "modality_mask": Tensor[B, 3]  # which inputs are real vs missing
}
```

---

### 2.2 `src/models` — Encoder module

**Owns:** modality-specific neural backbones.

| Component | Responsibility |
|-----------|----------------|
| `ct_cnn.py` | CT image → embedding `z_ct` |
| `xray_cnn.py` | X-ray image → embedding `z_xray` |
| `clinical_mlp.py` | Tabular vector → embedding `z_cli` |
| `backbones.py` | Shared ResNet/EfficientNet factory |

**Interface:**

```python
z_ct = ct_encoder(ct_images)       # [B, d_img]
z_xray = xray_encoder(xray_images) # [B, d_img]
z_cli = clinical_encoder(tabular)  # [B, d_tab]
```

---

### 2.3 `src/fusion` — Fusion & heads module

**Owns:** combining embeddings and producing task logits.

| Component | Responsibility |
|-----------|----------------|
| `fusion_layer.py` | Concat / gated / attention fusion → `z_fused` |
| `classifier.py` | 3-class disease head |
| `multitask.py` | Optional detection / staging / risk heads |
| `multimodal_model.py` | Wires encoders + fusion + heads (`nn.Module`) |

**Interface:**

```python
outputs = model(ct, xray, clinical, modality_mask=None)
# outputs["logits"]  -> [B, 3]
# outputs["probs"]   -> [B, 3]
# outputs["fused"]   -> [B, d_f]   # for analysis
```

---

### 2.4 `src/training` — Training module

**Owns:** optimization loop, validation, checkpointing, metric logging.

| Component | Responsibility |
|-----------|----------------|
| `trainer.py` | Epoch loop, device handling |
| `losses.py` | CE / weighted CE / focal |
| `metrics.py` | Accuracy, F1, ROC-AUC, confusion matrix |
| `callbacks.py` | Early stopping, best-checkpoint save |
| `ablation.py` | Helpers to freeze / drop modalities |

**Entrypoint:** `scripts/train.py`

---

### 2.5 `src/inference` — Inference module

**Owns:** load checkpoint, single-sample / batch predict, postprocess for UI.

| Component | Responsibility |
|-----------|----------------|
| `predictor.py` | `predict(ct_path, xray_path=None, clinical=None) -> Result` |
| `postprocess.py` | Label name, confidence, risk color band |
| `explain.py` | Optional Grad-CAM for CT/X-ray |

**Result schema (UI contract):**

```python
{
  "label": "Malignant",           # or Benign / Normal
  "confidence": 0.93,
  "probs": {"Benign": 0.05, "Malignant": 0.93, "Normal": 0.02},
  "cancer_flag": True,            # derived or dedicated head
  "disclaimer": "Not a medical diagnosis."
}
```

---

### 2.6 `src/ui` — Presentation module

**Owns:** Streamlit pages matching mockups.

| Component | Responsibility |
|-----------|----------------|
| `app.py` | App shell, sidebar nav |
| `views/dashboard.py` | Welcome + summary metrics + recent patients |
| `views/new_case.py` | Register/find patient, upload CT, analyze & save visit |
| `views/history.py` | Patient table + search |
| `views/patient_detail.py` | Demographics + visit timeline |
| `views/auth.py` | Login / Sign up |
| `views/detection.py` / `report.py` | Legacy standalone screens (not in main nav) |
| `components.py` | Upload widget, info/disclaimer boxes |

**Does not own:** training logic or raw model definition (calls `inference` only).

---

### 2.7 `src/utils` — Shared utilities

| Component | Responsibility |
|-----------|----------------|
| `config.py` | Load YAML → nested config object |
| `seed.py` | Deterministic seeds |
| `logging.py` | Standard logger setup |
| `paths.py` | Project root / artifact path helpers |
| `constants.py` | Class names, ID maps |

---

### 2.8 `configs` — Configuration module (not Python package)

| File (planned) | Purpose |
|----------------|---------|
| `default.yaml` | Paths, image size, batch size, LR |
| `model.yaml` | Backbone names, embedding dims, fusion type |
| `train.yaml` | Epochs, optimizer, class weights |
| `infer.yaml` | Checkpoint path, UI defaults |

---

### 2.9 `scripts` — CLI module

| Script | Action |
|--------|--------|
| `prepare_data.py` | Build processed manifests from raw |
| `train.py` | Train multimodal model |
| `evaluate.py` | Metrics on test split |
| `run_app.py` | Launch Streamlit UI |

---

### 2.10 `tests` — Quality module

| Focus | Examples |
|-------|----------|
| Shapes | Encoder output dims |
| Pairing | No patient leakage across splits |
| Inference | Predictor returns valid probs summing ≈ 1 |
| UI smoke | Optional; often manual |

## 3. Dependency direction (allowed imports)

```text
ui ──► inference ──► fusion/models
              └────► data (transforms only)
training ──► fusion/models/data/utils
scripts ──► training | inference | data
tests ──► anything under src/
```

**Rule:** `models` must not import `ui` or `training`.  
**Rule:** `data` must not import `fusion` or `ui`.

## 4. Team split suggestion

| Member focus | Modules |
|--------------|---------|
| Data & preprocessing | `src/data`, `scripts/prepare_data.py` |
| Model & fusion | `src/models`, `src/fusion` |
| Training & metrics | `src/training`, `scripts/train.py`, `evaluate.py` |
| UI & inference glue | `src/inference`, `src/ui` |
| Shared | docs, configs, README (all) |

## 5. Implementation order

1. `utils` + `configs`  
2. `data` (even with sample/dummy set)  
3. `models` + `fusion`  
4. `training` + `scripts/train.py`  
5. `inference`  
6. `ui`  
7. Ablations, report figures, polish  
