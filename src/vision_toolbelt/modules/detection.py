"""Detection LightningModule."""

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from vision_toolbelt.modules.base import BaseLitModule


class DetectionModule(BaseLitModule):
    """LightningModule for object detection."""

    def __init__(
        self,
        model: nn.Module,
        optimizer_cfg: DictConfig,
        scheduler_cfg: DictConfig | None = None,
        loss_fn: nn.Module | None = None,  # Many detection models compute loss internally
    ):
        # We pass None as loss_fn to base because detection training step handles it differently
        super().__init__(model, loss_fn=nn.Identity(), optimizer_cfg=optimizer_cfg, scheduler_cfg=scheduler_cfg)
        self.loss_fn_override = loss_fn
        
        # Metrics
        try:
            self.map_metric = MeanAveragePrecision()
            self.has_map_metric = True
        except (ModuleNotFoundError, ImportError):
            print("Warning: pycocotools not found, mAP metric disabled.")
            self.map_metric = None
            self.has_map_metric = False

    def training_step(self, batch, batch_idx):
        """Training step."""
        images, targets = batch
        
        # Detection models usually return a dict of losses during training
        loss_dict = self.model(images, targets)
        
        # If model returns raw predictions instead of loss (unlikely for torchvision-style but possible)
        if not isinstance(loss_dict, dict):
             if self.loss_fn_override:
                 return self.loss_fn_override(loss_dict, targets)
             raise ValueError("Model returned non-dict output but no loss_fn provided")

        # Sum all losses
        losses = sum(loss for loss in loss_dict.values())
        
        # Log individual losses
        for k, v in loss_dict.items():
            self.log(f"train/{k}", v)
            
        self.log("train/loss", losses, prog_bar=True)
        return losses

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        images, targets = batch
        
        # For validation, model should return predictions
        # (boxes, scores, labels)
        preds = self.model(images)
        
        # Update metric
        if self.has_map_metric:
            self.map_metric.update(preds, targets)

    def on_validation_epoch_end(self):
        """Compute metrics."""
        if not self.has_map_metric:
            return

        metrics = self.map_metric.compute()
        
        # Log main metrics
        self.log("val/map", metrics["map"], prog_bar=True)
        self.log("val/map_50", metrics["map_50"])
        self.log("val/map_75", metrics["map_75"])
        
        self.map_metric.reset()

    def test_step(self, batch, batch_idx):
        """Test step."""
        self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self):
        """Compute test metrics."""
        if not self.has_map_metric:
            return

        metrics = self.map_metric.compute()
        self.log("test/map", metrics["map"])
        self.map_metric.reset()
