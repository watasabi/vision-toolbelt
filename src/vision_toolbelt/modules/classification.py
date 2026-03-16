"""Classification LightningModule."""

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torchmetrics import Accuracy, F1Score, MetricCollection

from vision_toolbelt.modules.base import BaseLitModule


class ClassificationModule(BaseLitModule):
    """LightningModule for image classification.

    Includes standard metrics: accuracy, f1-score.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer_cfg: DictConfig,
        scheduler_cfg: DictConfig | None = None,
        num_classes: int = 2,
    ):
        super().__init__(model, loss_fn, optimizer_cfg, scheduler_cfg)

        metrics = MetricCollection(
            {
                "acc": Accuracy(task="multiclass", num_classes=num_classes),
                "f1": F1Score(task="multiclass", num_classes=num_classes, average="macro"),
            }
        )

        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def _shared_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Shared step for train/val/test."""
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=1)

        return {"loss": loss, "preds": preds, "targets": y}

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        outputs = self._shared_step(batch)

        self.train_metrics.update(outputs["preds"], outputs["targets"])
        self.log("train/loss", outputs["loss"], prog_bar=True)

        return outputs["loss"]

    def on_train_epoch_end(self) -> None:
        self.log_dict(self.train_metrics.compute())
        self.train_metrics.reset()

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        outputs = self._shared_step(batch)
        self.val_metrics.update(outputs["preds"], outputs["targets"])
        self.log("val/loss", outputs["loss"], prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute())
        self.val_metrics.reset()

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        outputs = self._shared_step(batch)
        self.test_metrics.update(outputs["preds"], outputs["targets"])
        self.log("test/loss", outputs["loss"])

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metrics.compute())
        self.test_metrics.reset()

