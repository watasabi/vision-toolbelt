"""Classification DataModule."""

from pathlib import Path
from typing import Any

import albumentations as A

from vision_toolbelt.data.datamodules.base import BaseDataModule
from vision_toolbelt.data.datasets.image_folder import ImageFolderDataset
from vision_toolbelt.data.transforms.classification import get_train_transforms, get_val_transforms


class ClassificationDataModule(BaseDataModule):
    """DataModule for image classification.

    Expects folder structure:
        data_dir/
            train/
                class_a/
                class_b/
            val/
                class_a/
                class_b/
            test/ (optional)
                class_a/
                class_b/
    """

    def __init__(
        self,
        data_dir: str | Path,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        image_size: int = 224,
        mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        std: tuple[float, ...] = (0.229, 0.224, 0.225),
        train_transforms: A.Compose | None = None,
        val_transforms: A.Compose | None = None,
    ):
        super().__init__(data_dir, batch_size, num_workers, pin_memory)
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self._train_transforms = train_transforms
        self._val_transforms = val_transforms

    def setup(self, stage: str | None = None) -> None:
        # Use provided transforms or build defaults
        train_transforms = self._train_transforms or get_train_transforms(
            self.image_size, self.mean, self.std
        )
        val_transforms = self._val_transforms or get_val_transforms(
            self.image_size, self.mean, self.std
        )

        if stage == "fit" or stage is None:
            train_dir = self.data_dir / "train"
            val_dir = self.data_dir / "val"

            if train_dir.exists():
                self.train_dataset = ImageFolderDataset(train_dir, transform=train_transforms)
            if val_dir.exists():
                self.val_dataset = ImageFolderDataset(val_dir, transform=val_transforms)

        if stage == "test" or stage is None:
            test_dir = self.data_dir / "test"
            if test_dir.exists():
                self.test_dataset = ImageFolderDataset(test_dir, transform=val_transforms)

    @property
    def num_classes(self) -> int:
        """Return number of classes."""
        if self.train_dataset is not None:
            return len(self.train_dataset.classes)
        if self.val_dataset is not None:
            return len(self.val_dataset.classes)
        raise ValueError("Call setup() first")
