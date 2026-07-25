# 01 — Project Overview

## 1. Title

**Lung cancer disease detection using multimodalities based on deep learning**  
(Product / repo name: **LungMM-Detect**)

## 2. Problem statement

To design and develop a lung cancer disease detection system using **multimodalities** based on **deep learning**.

Traditional workflows rely on expert reading of a **single** imaging modality (CT, X-ray, or MRI). That is time-consuming, expert-dependent, and can miss early disease. A multimodal deep learning system can combine complementary signals for more robust support of early detection.

## 3. Motivation (from introduction)

- Lung cancer is life-threatening; early detection improves survival odds.
- Early symptoms are often unclear.
- Imaging alone still needs expert interpretation and is error-prone.
- Single-modality AI systems underuse clinical context (age, smoking, symptoms, etc.).

## 4. Objectives

1. Design a deep learning model for accurate lung cancer–related detection from imaging (CT-centric, multimodal-capable).
2. Improve early-stage **nodule** identification and classification accuracy (note: slides may say “module”; clinically this means **nodule**).
3. Reduce false positives and diagnostic errors versus naive single-modal baselines.
4. Design a **scalable** system suitable for hospital-oriented deployment (demo + clear packaging path).

## 5. Scope

### In scope (MVP)

| Item | Detail |
|------|--------|
| Modalities | CT image, X-ray image, clinical tabular features |
| Model pattern | Late fusion: CNN + CNN + MLP → fusion → classifier |
| Primary labels | **Benign / Malignant / Normal** |
| Application | Web dashboard: upload → analyze → confidence result |
| Users | Academic demo, radiologist-style decision support mock |

### Out of scope (MVP) — listed under Future Scope

- PET, MRI, genomic / pathology streams in production
- Full HIS/PACS real-time hospital integration
- Regulatory clearance / clinical certification
- Guaranteed clinical-grade accuracy on all scanners / populations

### Stretch (aligned with architecture slide)

- Binary **Cancer / No Cancer** head  
- **Staging** (I–IV)  
- **Risk score** head  

These can share the same fused embedding (multi-task learning) after the 3-class MVP is stable.

## 6. Success criteria (academic)

| Criterion | Target (MVP) |
|-----------|----------------|
| Working multimodal pipeline | End-to-end train + infer on held-out split |
| UI | Detection page + Result / report view with confidence |
| Baselines | Report single-modal vs multimodal metrics |
| Reproducibility | Config-driven runs, README run steps, fixed seeds |
| Documentation | Architecture, stack, modules (this `docs/` set) |
| Ethics | Clear “not a medical diagnosis” disclaimer in UI |

## 7. Stakeholders

| Role | Interest |
|------|----------|
| Project guide | Correct methodology & academic rigor |
| Student team | Implementable modules, demo-ready system |
| Examiners | Clear architecture, literature alignment, results |
| Future clinicians (concept) | Fast second opinion / triage aid — not autonomous diagnosis |

## 8. Literature alignment (summary)

Prior multimodal work (2025 survey themes) uses imaging + clinical / omics fusion (ResNet/CNN + MLP/RNN, feature-level fusion, high AUC in constrained settings). Common limitations: hard-to-collect modalities, limited external validation, compute cost.

**Our positioning:** Practically collectible modalities for a college mega project — **CT + X-ray + clinical** — with late fusion and a deployable UI, without requiring multi-omics.

## 9. Non-goals / explicit constraints

- Not a replacement for radiologists.
- Not trained or validated for unsupervised clinical use.
- Paired real-world CT+X-ray+clinical triplets are scarce; pipeline must allow **aligned public datasets** and/or carefully documented **synthetic clinical features** when needed (see data doc).
