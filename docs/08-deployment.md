# 08 — Deployment

## 1. MVP deployment goal

Run a **local or lab-machine Streamlit demo** with a frozen checkpoint. This satisfies “scalable system” as an architecture story; full hospital PACS integration is Future Scope.

## 2. Local run (target flow)

```bash
cd lungmm-detect
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/ui/app.py
# or: python scripts/run_app.py
```

## 3. Packaging levels

| Level | What | Audience |
|-------|------|----------|
| L0 | Source + venv + checkpoint path in config | Developers |
| L1 | `requirements.txt` + `scripts/run_app.py` | Demo day |
| L2 | Docker image with app + weights | Lab / pilot |
| L3 | Behind reverse proxy + auth + audit logs | Hospital pilot (future) |

## 4. Docker sketch (future)

```text
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "src/ui/app.py", "--server.address=0.0.0.0"]
```

Do not bake PHI into images. Mount checkpoints via volume if large.

## 5. Hospital-oriented scalability notes (for report)

| Concern | Approach |
|---------|----------|
| Throughput | Batch inference; GPU worker process |
| Integration | Export inference as REST later (FastAPI wrapping `Predictor`) |
| Audit | Log prediction ID, timestamp, model version (not raw PHI by default) |
| Model updates | Versioned checkpoints; config points to active version |
| Safety | Human-in-the-loop; disclaimer; no auto-treatment actions |

## 6. Hardware guidance

| Scenario | Hardware |
|----------|----------|
| UI demo inference | CPU laptop acceptable (ResNet-18) |
| Full training | NVIDIA GPU 8GB+ preferred |
| Classroom demo | Pre-trained `best.pt` mandatory |

## 7. Operational checklist before demo

- [ ] Checkpoint loads without internet  
- [ ] Sample images produce stable labels  
- [ ] Disclaimer visible on Detection & Report  
- [ ] Known “cancer” and “no cancer” samples rehearsed  
