"""Detection DataModule."""

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
# import torchvision # Removed dependency
# from torchvision.datasets import CocoDetection # Removed dependency

from vision_toolbelt.data.datamodules.base import BaseDataModule


from vision_toolbelt.data.datasets.detection import SimpleCocoDataset, YoloDataset

def collate_fn(batch):
    """Collate function for variable size targets."""
    return tuple(zip(*batch))


class DetectionDataModule(BaseDataModule):
    """DataModule for Object Detection (COCO or YOLO format)."""

    def __init__(
        self,
        data_dir: str,
        dataset_format: str = "coco",
        train_ann: str = "train.json", 
        val_ann: str = "val.json",
        test_ann: str = "test.json",
        train_transforms: Any = None,
        val_transforms: Any = None,
        test_transforms: Any = None,
        collate_fn_: Any = collate_fn,
        num_classes: int = 80,
        **kwargs,
    ):
        super().__init__(data_dir, **kwargs)
        # Store num_classes to pass to YoloDataset (it can't infer from JSON)
        self.num_classes_override = num_classes
        self.dataset_format = dataset_format.lower()
        self.train_ann = train_ann
        self.val_ann = val_ann
        self.test_ann = test_ann
        self.train_transforms = train_transforms
        self.val_transforms = val_transforms
        self.test_transforms = test_transforms or val_transforms
        self.collate_fn = collate_fn_

    def setup(self, stage: str | None = None) -> None:
        """Setup datasets."""
        from pathlib import Path
        root = Path(self.data_dir)
        
        if stage == "fit" or stage is None:
            if self.dataset_format == "coco":
                self.train_dataset = SimpleCocoDataset(
                    root=str(root / "train"),
                    annFile=str(root / "annotations" / self.train_ann),
                    transform=self.train_transforms,
                )
                self.val_dataset = SimpleCocoDataset(
                    root=str(root / "val"),
                    annFile=str(root / "annotations" / self.val_ann),
                    transform=self.val_transforms,
                )
            elif self.dataset_format == "yolo":
                 self.train_dataset = YoloDataset(
                    img_dir=str(root / "images" / "train"),
                    label_dir=str(root / "labels" / "train"),
                    transform=self.train_transforms,
                    num_classes=self.num_classes_override, # Pass from config if available or kwargs
                )
                 self.val_dataset = YoloDataset(
                    img_dir=str(root / "images" / "val"),
                    label_dir=str(root / "labels" / "val"),
                    transform=self.val_transforms,
                    num_classes=self.num_classes_override,
                )
            else:
                raise ValueError(f"Unknown dataset format: {self.dataset_format}")
            
        if stage == "test" or stage is None:
            if self.dataset_format == "coco":
                 self.test_dataset = SimpleCocoDataset(
                    root=str(root / "test"),
                    annFile=str(root / "annotations" / self.test_ann),
                    transform=self.test_transforms,
                )
            elif self.dataset_format == "yolo":
                 self.test_dataset = YoloDataset(
                    img_dir=str(root / "images" / "test"),
                    label_dir=str(root / "labels" / "test"),
                    transform=self.test_transforms,
                    num_classes=self.num_classes_override,
                )

    @property
    def num_classes(self) -> int:
        if self.train_dataset:
            return self.train_dataset.num_classes
        return 0 # Should validly be handled if accessed before setup

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=True,
            collate_fn=self.collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
        )
