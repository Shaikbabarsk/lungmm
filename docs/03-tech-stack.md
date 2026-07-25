# 03 — Tech Stack

## 1. Stack summary

| Layer | Technology | Why |
|-------|------------|-----|
| Language | **Python 3.10+** | ML ecosystem standard for academic DL |
| Deep learning | **PyTorch** | Flexible multimodal graphs, research-friendly |
| Vision helpers | **torchvision**, **Pillow**, **OpenCV** | Transforms, I/O, basic denoising |
| Tabular / numeric | **pandas**, **NumPy**, **scikit-learn** | Clinical features, metrics, splits |
| Config | **PyYAML** (+ simple dataclasses) | Reproducible experiments |
| Experiment tracking | **TensorBoard** or CSV logs | Lightweight for college project |
| App UI | **Streamlit** | Matches dashboard mockups; fast demo |
| Packaging | `requirements.txt` / optional `pyproject.toml` | Simple install |
| VCS | **Git** | Already initialized |
| Notebooks | **Jupyter** (optional) | EDA & figures for report |

## 2. Version targets (baseline)

Pin exact versions during implementation; indicative targets:

```text
python>=3.10,<3.13
torch>=2.1
torchvision>=0.16
streamlit>=1.28
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
opencv-python-headless>=4.8
Pillow>=10.0
PyYAML>=6.0
tqdm>=4.66
matplotlib>=3.7
seaborn>=0.13
```

GPU optional: CUDA-enabled PyTorch when available; CPU training acceptable for small backbones / subset demos.

## 3. Why this stack (vs alternatives)

| Alternative | Decision |
|-------------|----------|
| TensorFlow/Keras | PyTorch preferred for custom fusion & ablations |
| FastAPI + React | Heavier than needed; Streamlit matches provided UI mockups |
| MONAI | Excellent for medical imaging; optional later if 3D CT becomes core |
| Docker | Recommended in deployment doc for “hospital scalable” narrative; not required for MVP demo |

## 4. Development tooling

| Tool | Use |
|------|-----|
| `venv` / `conda` | Isolated environment |
| `pytest` | Unit tests for preprocess & shapes |
| `ruff` or `black` (optional) | Formatting |
| `.gitignore` | Exclude `data/raw`, checkpoints, secrets |

## 5. Runtime environments

| Environment | Purpose |
|-------------|---------|
| Local laptop | Dev, UI demo, small train runs |
| GPU workstation / Colab | Full training |
| Packaged demo | Streamlit + frozen checkpoint in `artifacts/checkpoints/` |

## 6. Data formats

| Modality | Format |
|----------|--------|
| CT / X-ray (MVP) | `.jpg`, `.png`, `.jpeg` (as in UI mock); DICOM optional later via `pydicom` |
| Clinical | `.csv` / `.parquet` aligned by `patient_id` / `sample_id` |
| Labels | Column or sidecar JSON: `benign` \| `malignant` \| `normal` |
| Checkpoints | `.pt` / `.pth` PyTorch state dicts |
| Configs | `.yaml` |

## 7. External services

None required for MVP (offline-capable demo). Optional later: cloud GPU training, object storage for datasets.
