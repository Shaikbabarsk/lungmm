# CLI entrypoints

| Script | Purpose |
|--------|---------|
| `prepare_data.py` | Build `manifest.csv` / `clinical.csv` from raw CT folders or `--demo` |
| `smoke_dataloader.py` | Print one batch of tensor shapes (Day 1 check) |
| `train.py` | Train multimodal model (Day 3) |
| `evaluate.py` | Metrics on test split (Day 3) |
| `run_app.py` | Launch Streamlit UI (Day 4) |

```bash
# From repo root, with venv active:
python scripts/prepare_data.py --demo
python scripts/smoke_dataloader.py
```
