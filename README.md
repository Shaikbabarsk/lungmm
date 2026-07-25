# LungMM-Detect

**Lung cancer disease detection using multimodalities based on deep learning**

College mega project (CSE, AY 2025–26) — decision-support system that fuses **CT**, **X-ray**, and **clinical** data to classify lung condition and assist early diagnosis.

> **Disclaimer:** Research / academic prototype only. Not a medical diagnosis or substitute for clinical judgment.

---

## Project name

| Item | Value |
|------|--------|
| **Folder / repo** | `lungmm-detect` |
| **Product name** | LungMM-Detect |
| **Meaning** | **Lung** + **M**ulti**M**odal **Detect**ion |

Short, memorable, and accurate for GitHub, reports, and demos.

---

## Quick links (documentation)

| Doc | Description |
|-----|-------------|
| [docs/00-INDEX.md](docs/00-INDEX.md) | Documentation map |
| [docs/01-project-overview.md](docs/01-project-overview.md) | Problem, objectives, scope |
| [docs/02-architecture.md](docs/02-architecture.md) | System & model architecture |
| [docs/03-tech-stack.md](docs/03-tech-stack.md) | Languages, libraries, tools |
| [docs/04-modules.md](docs/04-modules.md) | Module boundaries & ownership |
| [docs/05-data-pipeline.md](docs/05-data-pipeline.md) | Datasets, preprocessing, splits |
| [docs/06-training-evaluation.md](docs/06-training-evaluation.md) | Training loop, metrics, experiments |
| [docs/07-ui-and-inference.md](docs/07-ui-and-inference.md) | Dashboard, API-style inference flow |
| [docs/08-deployment.md](docs/08-deployment.md) | Local run, packaging, hospital-oriented notes |
| [docs/09-project-structure.md](docs/09-project-structure.md) | Folder tree & conventions |

---

## High-level architecture

```text
CT Image ──► CNN Backbone ──┐
X-Ray ─────► CNN Backbone ──┼─► Fusion Layer ─► Multimodal Head(s)
Clinical ──► MLP Backbone ──┘
                              ├─ Disease: Benign / Malignant / Normal
                              ├─ Detection: Cancer / No Cancer (optional)
                              ├─ Staging: I–IV (optional / future)
                              └─ Risk score (optional / future)
```

---

## Modules (summary)

| Module | Path | Role |
|--------|------|------|
| **data** | `src/data/` | Load, clean, augment, batch multimodal samples |
| **models** | `src/models/` | CT CNN, X-ray CNN, clinical MLP |
| **fusion** | `src/fusion/` | Late fusion + classification / multi-task heads |
| **training** | `src/training/` | Train, validate, checkpoint, log metrics |
| **inference** | `src/inference/` | Load weights, preprocess, predict, explain |
| **ui** | `src/ui/` | Streamlit dashboard (Detection + Report) |
| **utils** | `src/utils/` | Config, logging, seeds, paths |
| **configs** | `configs/` | YAML/JSON experiment & app settings |
| **scripts** | `scripts/` | CLI entrypoints (prep, train, eval, demo) |
| **tests** | `tests/` | Unit / smoke tests |

---

## Status

**Phase:** Academic MVP demo-ready on `feature/streamlit-ui`
(data → model → train/eval → Streamlit UI).

```bash
source .venv/bin/activate
python scripts/prepare_data.py --demo
python scripts/train.py --epochs 3 --no-pretrained
python scripts/run_app.py   # open http://localhost:8501
pytest tests/ -q
```

**Examiner notes:** demo CT images are synthetic; clinical fields may be proxies.
Always show the on-screen disclaimer. Prefer real public CT data for report metrics.

---

## Team

| Role | Name |
|------|------|
| Guide | P.P. Mane |
| Members | Bumika Sachin Kamble (06), Sakshi Anil Kolekar (07), Shreya Pramod Mohite (10) |
| Institute | Sharad Institute of Technology College of Engineering, Yadrav |
