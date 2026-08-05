"""Train / validate loops for MultimodalLungModel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.ablation import apply_ablation_mask
from src.training.callbacks import EarlyStopping, save_checkpoint
from src.training.losses import build_criterion
from src.training.metrics import compute_classification_metrics
from src.utils.logging import get_logger

logger = get_logger("trainer")


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        device: str = "auto",
        ablation: str = "full",
        class_weights: torch.Tensor | None = None,
        checkpoint_dir: str | Path = "artifacts/checkpoints",
        monitor: str = "macro_f1",
        patience: int = 8,
        config_dict: dict[str, Any] | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.ablation = ablation
        self.criterion = build_criterion(
            class_weights=class_weights.to(self.device) if class_weights is not None else None
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=max(2, patience // 2),
        )
        self.early_stopping = EarlyStopping(patience=patience, mode="max")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_path = self.checkpoint_dir / "best.pt"
        self.monitor = monitor
        self.config_dict = config_dict or {}
        self.history: list[dict[str, Any]] = []

    def _forward_batch(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        ct = batch["ct"].to(self.device)
        xray = batch["xray"].to(self.device)
        clinical = batch["clinical"].to(self.device)
        labels = batch["label"].to(self.device)
        mask = batch["modality_mask"].to(self.device)
        mask = apply_ablation_mask(mask, self.ablation)
        out = self.model(ct, xray, clinical, modality_mask=mask)
        loss = self.criterion(out["logits"], labels)
        return loss, out["probs"]

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        n = 0
        for batch in tqdm(loader, desc="train", leave=False):
            self.optimizer.zero_grad(set_to_none=True)
            loss, _ = self._forward_batch(batch)
            loss.backward()
            self.optimizer.step()
            bs = batch["label"].size(0)
            total += float(loss.item()) * bs
            n += bs
        return total / max(n, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, Any]:
        self.model.eval()
        losses: list[float] = []
        y_true: list[int] = []
        y_pred: list[int] = []
        y_prob: list[np.ndarray] = []

        for batch in tqdm(loader, desc="eval", leave=False):
            loss, probs = self._forward_batch(batch)
            labels = batch["label"].cpu().numpy()
            preds = probs.argmax(dim=-1).cpu().numpy()
            losses.append(float(loss.item()))
            y_true.extend(labels.tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(probs.cpu().numpy())

        metrics = compute_classification_metrics(y_true, y_pred, np.asarray(y_prob))
        metrics["loss"] = float(np.mean(losses)) if losses else 0.0
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        *,
        epochs: int = 40,
    ) -> dict[str, Any]:
        best_metrics: dict[str, Any] = {}
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            monitor_value = float(val_metrics.get(self.monitor, val_metrics["macro_f1"]))
            self.scheduler.step(monitor_value)

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_roc_auc": val_metrics.get("roc_auc_ovr_macro"),
            }
            self.history.append(row)
            logger.info(
                "epoch %d | train_loss=%.4f | val_loss=%.4f | val_acc=%.3f | val_macro_f1=%.3f",
                epoch,
                train_loss,
                val_metrics["loss"],
                val_metrics["accuracy"],
                val_metrics["macro_f1"],
            )

            improved = self.early_stopping.step(monitor_value)
            # If F1 plateaus at a high value, still keep refining via lower val loss
            # so the UI gets a better-calibrated checkpoint (not the first perfect F1).
            loss_improved = False
            if (
                not improved
                and best_metrics
                and abs(monitor_value - float(best_metrics.get(self.monitor, best_metrics["macro_f1"])))
                <= 1e-6
                and float(val_metrics["loss"]) < float(best_metrics.get("loss", 1e9)) - 1e-4
            ):
                loss_improved = True
                self.early_stopping.bad_epochs = 0

            if improved or loss_improved:
                best_metrics = val_metrics
                save_checkpoint(
                    self.best_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=val_metrics,
                    config=self.config_dict,
                    extra={"ablation": self.ablation, "monitor": self.monitor},
                )
                logger.info(
                    "Saved best checkpoint → %s (macro_f1=%.3f val_loss=%.4f%s)",
                    self.best_path,
                    monitor_value,
                    val_metrics["loss"],
                    " [loss]" if loss_improved else "",
                )

            if self.early_stopping.should_stop:
                logger.info("Early stopping at epoch %d", epoch)
                break

        return {"best_metrics": best_metrics, "history": self.history, "best_path": str(self.best_path)}
