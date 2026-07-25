# CLI entrypoints

| Script | Purpose |
|--------|---------|
| `prepare_data.py` | Build manifests from raw CT folders or `--demo` |
| `smoke_dataloader.py` | Print one batch of tensor shapes |
| `smoke_model.py` | Random tensors through the multimodal model |
| `train.py` | Train and save `artifacts/checkpoints/best.pt` |
| `evaluate.py` | Test metrics + confusion matrix image |
| `run_app.py` | Launch Streamlit web UI |

```bash
source .venv/bin/activate
python scripts/prepare_data.py --demo
python scripts/train.py --epochs 3 --no-pretrained
python scripts/evaluate.py
python scripts/run_app.py
# then open the Local URL shown in the terminal (usually http://localhost:8501)
pytest tests/ -q
```
