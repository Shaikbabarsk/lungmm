# 05 — Data Pipeline

## 1. Goals

- Ingest CT, X-ray, and clinical modalities under a **shared sample ID**.
- Preprocess consistently for train and inference.
- Prevent **patient-level leakage** across splits.
- Support **missing modalities** for realistic demos.

## 2. Recommended public data strategy

Paired CT + X-ray + clinical for the same patient is rare. Practical MVP approach:

| Modality | Candidate sources (examples) | Notes |
|----------|------------------------------|-------|
| CT / nodule classes | IQ-OTH/NCCD-style CT sets, LIDC-IDRI (advanced) | Map to Benign / Malignant / Normal where possible |
| X-ray | Public chest X-ray corpora | Use as second view when paired IDs unavailable → **study-level pairing policy** (see below) |
| Clinical | CSV from dataset metadata or **engineered proxies** | Age, smoking, symptom flags — must be documented if synthetic |

### Pairing policies (choose one; document in config)

| Policy | Description | Honesty |
|--------|-------------|---------|
| **A — True pairs** | Same patient ID across modalities | Best; may yield small N |
| **B — Label-matched pairing** | Pair CT & X-ray with same class for training fusion under scarcity | Must disclose in report |
| **C — CT-primary** | Train multimodal when pairs exist; UI allows CT-only inference | Good for demos |

**Recommendation for mega project:** Policy C + honest reporting; collect as many true pairs as feasible.

## 3. Directory layout

```text
data/
  raw/                 # immutable downloads (gitignored)
  processed/           # manifests, normalized tables
    manifest.csv       # sample_id, paths, label, split
    clinical.csv
  samples/             # tiny demo images for UI screenshots
```

### Manifest schema (`processed/manifest.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `sample_id` | str | Unique ID |
| `patient_id` | str | For leakage-safe splits |
| `ct_path` | str | Relative path or empty |
| `xray_path` | str | Relative path or empty |
| `label` | str | `benign` \| `malignant` \| `normal` |
| `split` | str | `train` \| `val` \| `test` |

Clinical joined on `sample_id` / `patient_id`.

## 4. Preprocessing

### Images (CT & X-ray)

1. Load → grayscale or RGB  
2. Optional denoise (Gaussian / median — light touch)  
3. Resize to `image_size` (e.g. 224×224)  
4. Intensity normalize (dataset mean/std or ImageNet stats if using pretrained RGB)  
5. Augment (train only): flip, small rotate, contrast jitter  

### Clinical

1. Select feature columns (age, smoking, symptoms, …)  
2. Impute missing (median / mode)  
3. Scale numeric (StandardScaler fit on **train only**)  
4. Encode categoricals  
5. Persist scaler/encoder artifacts for inference  

## 5. Label mapping

| Class | ID | UI color cue |
|-------|----|--------------|
| Benign | 0 | Neutral / yellow band (optional) |
| Malignant | 1 | Red — “Cancer Detected” style |
| Normal | 2 | Green — “No Cancer” style |

Binary **Cancer / No Cancer** derivation (if needed):

- Malignant → Cancer  
- Benign + Normal → No Cancer  

(Or train a dedicated binary head when labels allow.)

## 6. Splits

- Split by **`patient_id`**, not by image file.
- Typical ratios: 70% / 15% / 15% (adjust for small N; prefer stratified by label).
- Stratify on primary disease label when possible.

## 7. Quality checks

- No overlapping `patient_id` across splits  
- Corrupt image skip list  
- Class distribution table logged before training  
- Verify clinical scaler not fit on test  

## 8. Privacy

- Strip filenames that contain patient names when preparing demos  
- Do not commit PHI  
- For the college MVP, prefer **in-repo synthetic CT/X-ray** (`prepare_data.py --demo`) over Kaggle downloads when graders disallow external datasets  
- Sample assets in `data/samples/` must be public-domain or approved demo imagery (optional UI texture only)
