# 09 — Project Structure

## Folder tree

```text
lungmm-detect/
├── README.md
├── docs/
│   ├── 00-INDEX.md
│   ├── 01-project-overview.md
│   ├── 02-architecture.md
│   ├── 03-tech-stack.md
│   ├── 04-modules.md
│   ├── 05-data-pipeline.md
│   ├── 06-training-evaluation.md
│   ├── 07-ui-and-inference.md
│   ├── 08-deployment.md
│   └── 09-project-structure.md
├── configs/                 # YAML experiment & app configs
├── src/
│   ├── data/                # datasets, transforms, clinical encoding
│   ├── models/              # CT CNN, X-ray CNN, clinical MLP
│   ├── fusion/              # fusion layer + multimodal model + heads
│   ├── training/            # trainer, losses, metrics
│   ├── inference/           # predictor, postprocess, explain
│   ├── ui/                  # Streamlit app & views (screens)
│   └── utils/               # config, seed, logging, paths
├── scripts/                 # prepare_data, train, evaluate, run_app
├── tests/
├── notebooks/               # EDA only
├── data/
│   ├── raw/                 # gitignored
│   ├── processed/
│   └── samples/             # tiny public demo assets
├── artifacts/
│   ├── checkpoints/         # gitignored except optional tiny demo
│   ├── logs/
│   └── metrics/
└── final_review_gate.py     # interactive review helper (tooling)
```

## Conventions

| Rule | Detail |
|------|--------|
| Package imports | Prefer `from src...` with project root on `PYTHONPATH`, or install editable later |
| Secrets / PHI | Never commit |
| Large binaries | Gitignore checkpoints & raw data |
| Docs vs code | Design decisions live in `docs/`; code stays thin |
| One module, one job | See [04-modules.md](04-modules.md) |

## Naming

| Kind | Style | Example |
|------|-------|---------|
| Files / folders | `snake_case` | `clinical_mlp.py` |
| Classes | `PascalCase` | `MultimodalLungModel` |
| Config keys | `snake_case` | `image_size` |
| Checkpoints | descriptive | `mm_resnet18_fold0_best.pt` |
