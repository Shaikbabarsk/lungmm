# CLI entrypoints

| Script | Purpose |
|--------|---------|
| `prepare_data.py` | Build manifests from raw CT folders or `--demo` |
| `smoke_dataloader.py` | Print one batch of tensor shapes |
| `smoke_model.py` | Random tensors through the multimodal model |
| `train.py` | Train and save `artifacts/checkpoints/best.pt` |
| `evaluate.py` | Test metrics + confusion matrix image |
| `run_app.py` | Launch Streamlit UI |

```bash
source .venv/bin/activate
python scripts/prepare_data.py --demo
python scripts/train.py --epochs 3 --no-pretrained
python scripts/evaluate.py
pytest tests/ -q
```
