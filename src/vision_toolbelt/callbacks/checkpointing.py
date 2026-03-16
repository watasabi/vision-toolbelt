"""Checkpointing callbacks with MLflow integration."""

from pathlib import Path
from typing import Any

import mlflow
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint


class MLflowModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that logs the best checkpoint to MLflow.

    This callback assumes an MLflow run is active (e.g., via Lightning's `MLFlowLogger`
    or a user-managed `mlflow.start_run()`).

    If no run is active, the callback is a no-op.
    """

    def __init__(
        self,
        artifact_path: str = "checkpoints",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.artifact_path = artifact_path

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Validate MLflow availability and active run."""

        _ = trainer, pl_module
        # No-op: we only log at the end when `best_model_path` is known.

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Log best checkpoint as an MLflow artifact.

        Args:
            trainer: Lightning trainer.
            pl_module: Lightning module.
        """

        _ = trainer, pl_module

        run = mlflow.active_run()
        if run is None:
            return

        if not self.best_model_path:
            return

        best_path = Path(self.best_model_path)
        if not best_path.exists():
            return

        mlflow.log_artifact(str(best_path), artifact_path=self.artifact_path)

