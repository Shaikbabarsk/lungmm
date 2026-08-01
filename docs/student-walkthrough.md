# Student walkthrough — LungMM-Detect

Teaching notes for peers and viva. Engineering narrative only.

## 1. Problem

Lung cancer needs early support. Single-modality reading is slow and can miss context. This project fuses **CT** (required), optional **X-ray**, and optional **clinical** features to classify **Benign / Malignant / Normal** as **decision support** — not a medical diagnosis.

## 2. Multimodal idea

```text
CT CNN ──┐
X-ray CNN┼─► late fusion (concat) ─► 3-class head
Clinical MLP┘
```

**CT-primary:** if X-ray is missing, that branch is masked to zero so demos still work without perfect paired data.

## 3. Build order (why)

1. **Data** — batches with patient-safe splits  
2. **Model** — forward pass + probabilities  
3. **Train** — loss down, `best.pt`  
4. **Clinic UI** — Dashboard / New Case / History with patient+visit records  

You cannot train without batches or demo without a checkpoint.

## 4. Code map

| Path | Role |
|------|------|
| `src/data/` | Dataset, transforms, clinical encoder, splits |
| `src/models/` | CT/X-ray CNNs, clinical MLP |
| `src/fusion/` | Fusion + classifier |
| `src/training/` | Trainer, metrics, ablations |
| `src/inference/` | Predictor for UI |
| `src/records/` | SQLite patients + visits |
| `src/ui/` | Streamlit pages |

## 5. Clinic workflow

1. **Dashboard** — welcome doctor, summary counts  
2. **New Case** — search patient **or Register new patient** → upload CT → Analyze & save **visit**  
3. **History** — table + search → open **Patient Detail** (all visits)  
4. Returning patient → same Patient ID → **new visit**, not a duplicate patient row  

## 6. How to run

```bash
source .venv/bin/activate
python scripts/prepare_data.py --demo
python scripts/train.py --epochs 3 --no-pretrained
python scripts/run_app.py
pytest tests/ -q
```

## 7. Reading results honestly

- Demo/synthetic metrics are for pipeline proof, not clinical claims.  
- Low confidence (&lt; 50%) → uncertain banner — discuss calibration.  
- Always state the disclaimer and CT-primary / proxy-clinical limits in the report.

## 8. One-minute pitch

> We built a multimodal lung classifier with late fusion, patient-level training splits, and a clinic-style Streamlit app that stores patients and visits in SQLite. Returning patients get new visits under the same ID. Outputs are probabilistic decision support with an explicit non-diagnostic disclaimer.
