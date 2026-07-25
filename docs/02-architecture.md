# 02 — System & Model Architecture

## 1. Design principles

1. **Late fusion** — each modality gets a specialist encoder; fuse high-level embeddings (matches methodology & architecture slides).
2. **Modular encoders** — CT CNN, X-ray CNN, and clinical MLP can be trained/frozen independently for ablation.
3. **Multi-task-ready head** — shared fused vector; MVP uses one 3-class head; optional heads plug in later.
4. **Inference-first packaging** — same preprocessing used in training and Streamlit inference.
5. **Explainability hooks** — Grad-CAM / saliency optional on image branches (literature uses CAM-style interpretability).

## 2. End-to-end system context

```text
┌─────────────────────────────────────────────────────────────┐
│                     Presentation (UI)                        │
│  Streamlit: Detection | Patient Report / Result              │
└────────────────────────────┬────────────────────────────────┘
                             │ pred request (images + clinical)
┌────────────────────────────▼────────────────────────────────┐
│                   Inference Service Layer                     │
│  preprocess → MultimodalModel.forward → postprocess + conf   │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│                 Multimodal Deep Learning Model                │
│  CT-CNN │ XRay-CNN │ Clinical-MLP │ Fusion │ Task Head(s)    │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│              Data & Artifact Layer                            │
│  datasets │ checkpoints │ configs │ metrics logs              │
└─────────────────────────────────────────────────────────────┘
```

## 3. Methodology pipeline (aligned to project flowchart)

```text
Data Acquisition
   ├─ CT Images
   ├─ X-Ray Images
   └─ Clinical Data (age, smoking, symptoms, …)
           │
           ▼
Data Preprocessing → Noise removal / Normalization
           │
           ├─ CT ──────► CNN ──┐
           ├─ X-Ray ───► CNN ──┼─► Feature Fusion
           └─ Clinical ► MLP ──┘
                              │
                              ▼
                   Multimodal Deep Learning Model
                              │
                              ▼
                   Disease Classification
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
           Benign         Malignant         Normal
```

## 4. Extended multi-task architecture (architecture slide)

After fusion, optional parallel heads:

| Head | Type | Output |
|------|------|--------|
| Disease classification (MVP) | Multiclass | Benign / Malignant / Normal |
| Cancer detection | Binary | Cancer / No Cancer |
| Staging | Multiclass | Stage I / II / III / IV |
| Risk prediction | Regression or calibrated score | Risk ∈ [0, 1] |

**Recommendation:** Implement MVP 3-class first. Add detection as a derived mapping or second head; staging/risk only when labels exist.

## 5. Model block design

### 5.1 Image encoders (CT & X-ray)

| Aspect | Choice (baseline) |
|--------|-------------------|
| Backbone | ResNet-18 / EfficientNet-B0 (ImageNet pretrained) |
| Input size | 224×224 (RGB or 3-channel replicated grayscale) |
| Output | Embedding dim `d_img` (e.g. 256) via projection MLP |
| Notes | Separate weights for CT vs X-ray (domain shift) |

Optional later: 3D CNN / slice-aggregation for volumetric CT.

### 5.2 Clinical MLP

| Aspect | Choice (baseline) |
|--------|-------------------|
| Input | Normalized numeric + one-hot/binary clinical fields |
| Layers | Linear → ReLU → Dropout → … → `d_tab` (e.g. 64–128) |
| Missing values | Impute + missingness indicator flags |

### 5.3 Fusion layer

| Strategy | Description | MVP? |
|----------|-------------|------|
| **Concatenation** | `[z_ct; z_xray; z_cli]` → MLP | **Yes (default)** |
| Gated fusion | Learn modality gates | Optional |
| Attention fusion | Cross-modal attention | Stretch |

Concatenation is simplest, ablatable, and matches “feature fusion” in the literature survey.

### 5.4 Classification head

```text
fused_dim → Linear → ReLU → Dropout → Linear → logits (C=3)
softmax → class probabilities → argmax + confidence = max(prob)
```

## 6. Missing-modality policy

Real demos often upload only CT. Policy:

| Case | Behavior |
|------|----------|
| All three present | Full multimodal forward |
| One image missing | Zero / learned missing token for that embedding; or image-only path |
| Clinical missing | Default population priors + flag features |
| UI MVP | Require CT; X-ray & clinical optional with graceful degradation |

Document which policy is active in `configs/`.

## 7. Training-time architecture notes

- Loss: Cross-entropy (class weights if imbalanced); optional focal loss.
- Multi-task (later): weighted sum of task losses.
- Ablations: CT-only, X-ray-only, clinical-only, all pairs, full multimodal.

## 8. Security & clinical safety (architecture-level)

- UI always shows **“Not a medical diagnosis.”**
- No PHI stored by default in demo mode; uploads kept in session memory / temp only.
- Model outputs are probabilistic decision **support**, not orders.

## 9. Future architecture extensions

- Additional encoders: PET, MRI, genomics, pathology text.
- Real-time hospital integration (HL7/FHIR, PACS viewers).
- Larger, multi-site datasets for generalization.
