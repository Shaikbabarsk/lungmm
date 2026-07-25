# 07 — UI & Inference

## 1. Product surface

Streamlit app titled **Lung Cancer Detection Using Multimodalities** (UI text can keep project branding **LungMM-Detect**).

### Navigation (sidebar)

| Page | Purpose |
|------|---------|
| **Detection** | Upload inputs, trigger analysis |
| **Patient Report** | Show uploaded image(s) + AI analysis status |

## 2. Detection page (mockup alignment)

| UI element | Behavior |
|------------|----------|
| Title | App name + subtitle “Scan multimodal images” |
| Upload CT | Drag-and-drop; JPG/PNG/JPEG; size limit (e.g. 200MB) |
| Upload X-ray | Optional second uploader (extend mockup) |
| Clinical form | Optional fields: age, smoking, key symptoms |
| System Info | “Upload image to analyze lung condition.” |
| Disclaimer | **“Not a medical diagnosis.”** (always visible) |
| CTA | Analyze / Run detection |

## 3. Result / report page (mockup alignment)

| UI element | Behavior |
|------------|----------|
| Uploaded Image | Preview of CT (and X-ray if provided) |
| AI Analysis | Status bar with icon |
| Positive band | Red/pink: “Cancer Detected — Confidence: XX%” (when malignant or cancer_flag) |
| Negative band | Green: “No Cancer Detected — Confidence: XX%” |
| Detail (recommended) | Expandable probs for Benign / Malignant / Normal |

Confidence = max class probability (or dedicated detection head probability).

## 4. Inference sequence

```text
User uploads → UI validates file type
    → inference.Predictor loads checkpoint (cached in session)
    → same transforms as training (no augment)
    → MultimodalModel.forward
    → postprocess → Result dict
    → render status bar + optional Grad-CAM overlay
```

## 5. UX rules

1. Never claim certainty; always show disclaimer.  
2. Disable Analyze until minimum required input (CT) is present.  
3. Show spinner during predict.  
4. On failure (corrupt image), show actionable error — do not crash.  
5. Do not persist uploads to disk in default demo mode.

## 6. Mapping 3-class → Result mockup language

| Model label | Primary banner |
|-------------|----------------|
| Malignant | Cancer Detected |
| Normal | No Cancer Detected |
| Benign | Prefer explicit “Benign nodule suspected” (amber); or map to No Cancer with secondary text — **decide in config** and keep consistent in report |

Recommended: three distinct UI states (red / amber / green) even if mockup showed two.
