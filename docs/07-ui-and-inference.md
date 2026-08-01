# 07 — UI & Inference

## 1. Product surface

Streamlit app titled **Lung Cancer Detection Using Multimodalities** (branding **LungMM-Detect**).

### Navigation (sidebar)

| Page | Purpose |
|------|---------|
| **Dashboard** | Landing page: welcome doctor + profile + summary cards |
| **New Case** | Find existing patient or **Register new patient** → upload scans/clinical → Analyze & save visit |
| **History** | Patient table + search (name / Patient ID / visit date) → open detail |
| **Patient Detail** | Demographics + all visits; add new visit for same Patient ID |

> Disclaimer **“Not a medical diagnosis.”** is always visible.

## 2. Patient data model

- **One patient row** (`patients`) with unique auto Patient ID (`LMM-YYYYMMDD-XXXX`).
- **Many visits** (`visits`) per patient — returning patients get a new visit mapped to the same ID (no duplicate patient rows).
- SQLite store: `data/records/lungmm.db` (local academic demo, not a hospital EMR).

## 3. New Case flow

1. Search existing by ID/name **or** click **Register new patient** (name, age, gender → auto ID).
2. Set visit date/time.
3. Upload CT (required), optional X-ray + clinical fields.
4. **Analyze & save visit** → run predictor → persist visit + images under `data/records/files/`.

## 4. History & detail

- Table columns: Name, Patient ID, Age/Gender, Visits, Last visit, Latest result, Confidence.
- Search filters by name, Patient ID, or visit date substring.
- Open detail → demographics + visit timeline; select a visit for images, clinical JSON, AI banner/probs.
- **Add new visit** pre-selects that patient on New Case.

## 5. Doctor profile

Configured in `configs/default.yaml` (`ui.doctor_name`, optional `ui.doctor_avatar`). No login/SSO for the academic demo.

## 6. Inference sequence

```text
Select/register patient
  → upload CT (+ optional X-ray/clinical)
  → Predictor (checkpoint + same transforms as training)
  → postprocess (banner, confidence, uncertain flag)
  → save visit row + files
  → History / Patient Detail can reopen
```

## 7. UX rules

1. Never claim certainty; always show disclaimer.
2. Disable Analyze until CT is present and a patient is active.
3. Show spinner during predict.
4. On corrupt image, show actionable error.
5. Returning patients: lookup then append visit — do not create a second patient row.
