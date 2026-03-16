"""Metric Learning LightningModule."""

import torch
import torch.nn as nn
from omegaconf import DictConfig
from pytorch_metric_learning import miners
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator

from vision_toolbelt.modules.base import BaseLitModule


class MetricLearningModule(BaseLitModule):
    """LightningModule for metric learning tasks.

    Supports:
    - Embedding learning with various losses (ArcFace, Triplet, etc.)
    - Hard negative mining
    - Metric learning specific metrics (Precision@K, MAP@R, etc.)
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer_cfg: DictConfig,
        scheduler_cfg: DictConfig | None = None,
        miner: miners.BaseMiner | None = None,
        embedding_size: int = 512,
        compute_metrics: bool = True,
    ):
        super().__init__(model, loss_fn, optimizer_cfg, scheduler_cfg)

        self.miner = miner
        self.embedding_size = embedding_size
        self.compute_metrics = compute_metrics

        # Accuracy calculator for metric learning (requires faiss)
        self.accuracy_calculator: AccuracyCalculator | None = None
        if compute_metrics:
            self.accuracy_calculator = AccuracyCalculator(
                include=("precision_at_1", "mean_average_precision_at_r"),
                k=1,
            )

        # Store embeddings for validation
        self.val_embeddings: list[torch.Tensor] = []
        self.val_labels: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract embeddings."""
        return self.model(x)

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        x, labels = batch
        embeddings = self(x)

        # Mine hard pairs/triplets if miner is configured
        if self.miner is not None:
            indices_tuple = self.miner(embeddings, labels)
            loss = self.loss_fn(embeddings, labels, indices_tuple)
        else:
            loss = self.loss_fn(embeddings, labels)

        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> None:
        x, labels = batch
        embeddings = self(x)

        # Store for epoch-end metrics
        self.val_embeddings.append(embeddings.detach())
        self.val_labels.append(labels.detach())

        # Compute loss
        if self.miner is not None:
            indices_tuple = self.miner(embeddings, labels)
            loss = self.loss_fn(embeddings, labels, indices_tuple)
        else:
            loss = self.loss_fn(embeddings, labels)

        self.log("val/loss", loss, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        """Compute metric learning metrics."""
        if not self.val_embeddings:
            return

        embeddings = torch.cat(self.val_embeddings, dim=0)
        labels = torch.cat(self.val_labels, dim=0)

        # Compute metrics if accuracy calculator is configured
        if self.accuracy_calculator is not None:
            embeddings_np = embeddings.cpu().numpy()
            labels_np = labels.cpu().numpy()

            metrics = self.accuracy_calculator.get_accuracy(
                query=embeddings_np,
                query_labels=labels_np,
                reference=embeddings_np,
                reference_labels=labels_np,
                ref_includes_query=True,
            )

            self.log("val/precision_at_1", metrics["precision_at_1"])
            self.log("val/map_at_r", metrics["mean_average_precision_at_r"])

        # Clear stored embeddings
        self.val_embeddings.clear()
        self.val_labels.clear()

    def test_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> None:
        # Reuse validation logic
        self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self) -> None:
        self.on_validation_epoch_end()

