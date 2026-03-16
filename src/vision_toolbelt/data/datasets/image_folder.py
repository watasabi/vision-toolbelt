"""Image folder dataset with Albumentations support."""

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class ImageFolderDataset(Dataset):
    """Dataset for image classification from folder structure.

    Expected structure:
        root/
            class_a/
                img1.jpg
                img2.jpg
            class_b/
                img3.jpg
    """

    def __init__(
        self,
        root: str | Path,
        transform: Callable | None = None,
        extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp"),
    ):
        self.root = Path(root)
        self.transform = transform

        # Collect samples
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.samples: list[tuple[Path, int]] = []
        for cls in self.classes:
            cls_dir = self.root / cls
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in extensions:
                    self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        img_path, label = self.samples[idx]

        try:
            # Load image as numpy array for Albumentations
            image = np.array(Image.open(img_path).convert("RGB"))
        except Exception as e:
            # Handle corrupted images by returning a black placeholder
            print(f"Warning: Failed to load {img_path}: {e}. Using black placeholder.")
            image = np.zeros((224, 224, 3), dtype=np.uint8)

        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed["image"]

        return image, label

