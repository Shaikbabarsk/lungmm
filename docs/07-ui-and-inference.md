# 07 — UI & Inference

## 1. Product surface

Streamlit app titled **Lung Cancer Detection Using Multimodalities** (branding **LungMM-Detect**).

### Authentication (required)

| Screen | Purpose |
|--------|---------|
| **Login** | Email + password for existing doctor |
| **Sign up** | Full name, email, password (min 6) → local account |

- Passwords stored as salted PBKDF2 hashes in SQLite `doctors` (never plaintext).
- Session gate: clinic pages require login; **Logout** in sidebar.
- Not hospital SSO — academic local accounts only.

### Navigation (sidebar, after login)

| Page | Purpose |
|------|---------|
| **Dashboard** | Landing page: welcome **logged-in doctor** + summary cards |
| **New Case** | **Register new patient**, or continue a patient opened from History → upload scans/clinical → Analyze & save visit |
| **History** | Patient table + search (name / Patient ID / visit date) → open detail |
| **Patient Details** | Demographics + all visits; add new visit for same Patient ID |

> Disclaimer **“Not a medical diagnosis.”** is always visible.

## 2. Patient data model

- **One patient row** (`patients`) with unique auto Patient ID (`LMM-YYYYMMDD-XXXX`), owned by the logged-in **`doctor_id`** (private per doctor account).
- **Many visits** (`visits`) per patient — returning patients get a new visit mapped to the same ID (no duplicate patient rows).
- Each visit also stores **`doctor_id`** (who was logged in when Analyze ran).
- Dashboard / History / Patient Details only list patients belonging to the signed-in doctor.
- SQLite store: `data/records/lungmm.db` (local academic demo, not a hospital EMR).

## 3. New Case flow

1. **Register new patient** (name, phone, gender → auto ID), **or** open an existing patient from **History** and choose **Add new visit**.
2. Set visit date/time.
3. Upload CT and X-ray (both required), optional clinical symptoms **and blood report labs** (WBC, hemoglobin, platelets, neutrophils %, lymphocytes %, CRP, CEA).
4. **Analyze & save visit** → run predictor → persist visit + images under `data/records/files/`.

Patient search lives on **History** only.

## 4. History & detail

- Table columns: Name, Patient ID, Age/Gender, Visits, Last visit, Latest result, Confidence.
- Search filters by name, Patient ID, or visit date substring.
- Open detail → demographics + visit timeline; select a visit for images, clinical/blood inputs, prediction result.
- **Add new visit** pre-selects that patient on New Case.

## 5. Doctor profile

Comes from the logged-in session (`full_name`, `email`, `doctor_id`). Shown in the header and sidebar after Login / Sign up.

## 6. Inference sequence

```text
Register patient (New Case) or Add visit from History
  → upload CT + X-ray (+ optional symptoms & blood labs)
  → Predictor (checkpoint + same transforms as training)
  → postprocess (banner, confidence, uncertain flag)
  → save visit row + files
  → History / Patient Details can reopen
```

## 7. UX rules

1. Never claim certainty; always show disclaimer.
2. Disable Analyze until CT and X-ray are present and a patient is active.
3. Show spinner during predict.
4. On corrupt image, show actionable error.
5. Returning patients: lookup then append visit under the **same doctor account** — do not create a second patient row. Other doctor accounts cannot see your patients.
