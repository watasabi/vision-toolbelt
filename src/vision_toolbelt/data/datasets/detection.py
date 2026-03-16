import json
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms.functional as F

class SimpleCocoDataset(Dataset):
    """Simple COCO dataset reader (no pycocotools dependency)."""

    def __init__(self, root: str, annFile: str, transform: Any = None):
        self.root = Path(root)
        self.transform = transform
        
        with open(annFile, "r") as f:
            self.coco = json.load(f)
            
        # Create data mappings
        self.images = {img["id"]: img for img in self.coco["images"]}
        self.img_ids = list(self.images.keys())
        
        # Determine num_classes
        if "categories" in self.coco:
            self.num_classes = len(self.coco["categories"])
        else:
            # Fallback based on max category_id found
            max_id = 0
            for ann in self.coco["annotations"]:
                max_id = max(max_id, ann["category_id"])
            self.num_classes = max_id + 1

        # Map image_id to annotations
        self.img_to_anns = {img_id: [] for img_id in self.img_ids}
        for ann in self.coco["annotations"]:
            self.img_to_anns[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, torch.Tensor]]:
        img_id = self.img_ids[index]
        img_info = self.images[img_id]
        file_name = img_info["file_name"]
        
        # Load image
        img_path = self.root / file_name
        img = Image.open(img_path).convert("RGB")
        image_np = np.array(img)
        
        # Get annotations
        anns = self.img_to_anns[img_id]
        
        boxes = []
        labels = []
        
        for obj in anns:
            boxes.append(obj["bbox"])
            labels.append(obj["category_id"])
            
        if self.transform:
            transformed = self.transform(image=image_np, bboxes=boxes, labels=labels)
            img = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]
        else:
            # Fallback transform to tensor
            img = F.to_tensor(img)
            
        # Reconstruct target dict expected by models
        new_target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([img_id]),
        }
        
        # Convert xywh to xyxy (Albumentations coco is xywh, PyTorch needs xyxy)
        if len(new_target["boxes"]) > 0:
             # x, y, w, h -> x1, y1, x2, y2
             b = new_target["boxes"]
             b[:, 2] = b[:, 0] + b[:, 2]
             b[:, 3] = b[:, 1] + b[:, 3]
             new_target["boxes"] = b
             
        return img, new_target


class YoloDataset(Dataset):
    """
    Dataset for YOLO format.
    Expects data_dir structure:
      data_dir/
        images/
          img1.jpg
        labels/
          img1.txt
    
    Label format: class_id x_center y_center width height (normalized)
    """

    def __init__(self, img_dir: str, label_dir: str, transform: Any = None, num_classes: int = 80):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform
        self.num_classes = num_classes
        
        # List images
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.img_files = sorted([
            f for f in self.img_dir.iterdir() 
            if f.suffix.lower() in valid_exts and f.is_file()
        ])
        
    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, torch.Tensor]]:
        img_path = self.img_files[index]
        label_path = self.label_dir / (img_path.stem + ".txt")
        
        # Load image
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        image_np = np.array(img)
        
        boxes = []
        labels = []
        
        if label_path.exists():
            with open(label_path, "r") as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_c = float(parts[1])
                    y_c = float(parts[2])
                    bw = float(parts[3])
                    bh = float(parts[4])
                    
                    # Convert normalized xywh to absolute xyxy for Albumentations/Pytorch
                    # First to absolute xywh (top-left) for Albumentations 'coco' format if used, 
                    # OR we can use 'yolo' format in Albumentations.
                    # Currently transforms/detection.py uses format="coco" (xywh).
                    # So we convert YOLO (x_c, y_c, w, h) norm -> COCO (x_min, y_min, w, h) abs
                    
                    abs_w = bw * w
                    abs_h = bh * h
                    abs_x = (x_c * w) - (abs_w / 2)
                    abs_y = (y_c * h) - (abs_h / 2)
                    
                    boxes.append([abs_x, abs_y, abs_w, abs_h])
                    labels.append(cls_id)

        if self.transform:
            # Transforms expect coco format boxes (xywh)
            transformed = self.transform(image=image_np, bboxes=boxes, labels=labels)
            img = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]
        else:
            img = F.to_tensor(img)
            
        new_target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([index]), # Use index as ID
        }
        
        # Convert xywh to xyxy for Model
        if len(new_target["boxes"]) > 0:
             b = new_target["boxes"]
             b[:, 2] = b[:, 0] + b[:, 2]
             b[:, 3] = b[:, 1] + b[:, 3]
             new_target["boxes"] = b
             
        return img, new_target
