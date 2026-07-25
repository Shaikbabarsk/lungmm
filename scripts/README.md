# CLI entrypoints

| Script | Purpose |
|--------|---------|
| `prepare_data.py` | Build `manifest.csv` / `clinical.csv` from raw CT folders or `--demo` |
| `smoke_dataloader.py` | Print one batch of tensor shapes |
| `smoke_model.py` | Random tensors through `MultimodalLungModel` (shape + CT-only mask) |
| `train.py` | Train multimodal model |
| `evaluate.py` | Metrics on test split |
| `run_app.py` | Launch Streamlit UI |

```bash
# From repo root, with venv active:
python scripts/prepare_data.py --demo
python scripts/smoke_dataloader.py
python scripts/smoke_model.py
pytest tests/test_data_pipeline.py tests/test_multimodal_model.py -q
```
