"""Base LightningModule with common functionality."""

from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig

from vision_toolbelt.optimizers.factory import create_optimizer, create_scheduler


class BaseLitModule(pl.LightningModule):
    """Base LightningModule with standard boilerplate.

    Features:
    - Automatic optimizer/scheduler configuration via Hydra config
    - Standardized logging
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer_cfg: DictConfig,
        scheduler_cfg: DictConfig | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "loss_fn"])

        self.model = model
        self.loss_fn = loss_fn
        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def configure_optimizers(self) -> dict[str, Any]:
        """Configure optimizer and scheduler from config."""
        optimizer = create_optimizer(self.parameters(), self.optimizer_cfg)

        config: dict[str, Any] = {"optimizer": optimizer}

        if self.scheduler_cfg is not None:
            scheduler = create_scheduler(optimizer, self.scheduler_cfg)
            config["lr_scheduler"] = {
                "scheduler": scheduler,
                "interval": self.scheduler_cfg.get("interval", "epoch"),
                "frequency": self.scheduler_cfg.get("frequency", 1),
                "monitor": self.scheduler_cfg.get("monitor", "val/loss"),
            }

        return config

    def _log_metrics(
        self,
        metrics: dict[str, torch.Tensor],
        prefix: str,
        prog_bar: bool = False,
    ) -> None:
        """Helper for consistent metric logging."""
        for name, value in metrics.items():
            self.log(
                f"{prefix}/{name}",
                value,
                on_step=prefix == "train",
                on_epoch=True,
                prog_bar=prog_bar and name == "loss",
                logger=True,
                sync_dist=True,
            )

