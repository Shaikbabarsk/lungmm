"""Training callbacks: early stopping and best-checkpoint tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class EarlyStopping:
    """Stop when monitored metric does not improve for ``patience`` epochs."""

    def __init__(self, patience: int = 8, *, mode: str = "max", min_delta: float = 1e-4) -> None:
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best: float | None = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Return True if this step is a new best."""
        improved = False
        if self.best is None:
            improved = True
        elif self.mode == "max" and value > self.best + self.min_delta:
            improved = True
        elif self.mode == "min" and value < self.best - self.min_delta:
            improved = True

        if improved:
            self.best = value
            self.bad_epochs = 0
            return True

        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict[str, Any],
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "metrics": metrics,
        "config": config or {},
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path
