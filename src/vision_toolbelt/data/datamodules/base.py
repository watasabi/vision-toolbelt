"""Base DataModule with common configuration."""

from abc import ABC, abstractmethod
from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset


class BaseDataModule(pl.LightningDataModule, ABC):
    """Base DataModule with standardized DataLoader configuration."""

    def __init__(
        self,
        data_dir: str | Path,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.train_dataset: Dataset | None = None
        self.val_dataset: Dataset | None = None
        self.test_dataset: Dataset | None = None

    @abstractmethod
    def setup(self, stage: str | None = None) -> None:
        """Setup datasets for each stage."""
        pass

    def _create_dataloader(
        self,
        dataset: Dataset,
        shuffle: bool = False,
        drop_last: bool = False,
    ) -> DataLoader:
        """Create DataLoader with standard configuration."""
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            drop_last=drop_last,
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_dataset is not None
        return self._create_dataloader(self.train_dataset, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        assert self.val_dataset is not None
        return self._create_dataloader(self.val_dataset)

    def test_dataloader(self) -> DataLoader:
        assert self.test_dataset is not None
        return self._create_dataloader(self.test_dataset)

