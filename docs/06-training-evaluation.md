# 06 — Training & Evaluation

## 1. Training objectives (MVP)

Minimize cross-entropy on **Benign / Malignant / Normal** using fused multimodal features.

Optional later:

- Multi-task loss = `λ1 L_disease + λ2 L_detect + λ3 L_stage + λ4 L_risk`

## 2. Training loop (logical)

```text
for epoch in 1..E:
  train_mode:
    for batch in train_loader:
      logits = model(ct, xray, clinical, mask)
      loss = criterion(logits, label)
      backward; optimizer.step()
  eval_mode on val:
    compute metrics; save best checkpoint by val macro-F1 (or AUC)
early stop if no improvement for P epochs
final evaluate on test with best checkpoint
```

## 3. Optimization defaults (starting point)

| Hyperparameter | Suggested start |
|----------------|-----------------|
| Optimizer | AdamW |
| LR | 1e-4 (backbone), 1e-3 (heads) — or single 1e-4 |
| Weight decay | 1e-4 |
| Batch size | 16–32 (GPU); 4–8 (CPU) |
| Epochs | 30–50 with early stopping |
| Scheduler | Cosine or ReduceLROnPlateau |
| Dropout | 0.3 in MLP / fusion |

Freeze backbone for few epochs (linear probe), then fine-tune — useful on small medical sets.

## 4. Metrics (must report)

| Metric | Why |
|--------|-----|
| Accuracy | Simple overall view |
| Precision / Recall / F1 (macro & per-class) | Class imbalance |
| Confusion matrix | Error modes (esp. false positives) |
| ROC-AUC (OvR macro) | Literature-comparable |
| Expected Calibration Error (optional) | Confidence trust |

Align with Objective 3: call out **false positive rate** for malignant / cancer-positive decisions.

## 5. Ablation matrix (for report)

| Experiment | Modalities |
|------------|------------|
| A | CT only |
| B | X-ray only |
| C | Clinical only |
| D | CT + X-ray |
| E | CT + clinical |
| F | Full multimodal (CT + X-ray + clinical) |

Hypothesis: **F ≥ best single modality** on macro-F1 / AUC under fair training budget.

## 6. Artifacts

```text
artifacts/
  checkpoints/best.pt
  logs/
  metrics/test_metrics.json
  metrics/confusion_matrix.png
```

Checkpoint should store: model state, config hash, class map, clinical scaler path, git commit if available.

## 7. Reproducibility checklist

- [ ] Seed all RNGs (`torch`, `numpy`, `random`)  
- [ ] Config YAML committed with run  
- [ ] Manifest + split version recorded  
- [ ] Library versions pinned in `requirements.txt`  

## 8. Evaluation protocol for demo day

1. Freeze `best.pt`  
2. Run `scripts/evaluate.py` → paste metrics into report  
3. Run Streamlit on `data/samples/` for live demo  
4. Show one malignant-high-confidence and one normal-high-confidence case (matches Result mockup)  
