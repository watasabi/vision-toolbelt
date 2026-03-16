"""Factory functions for optimizers and schedulers."""

from typing import Iterator

import torch.nn as nn
from omegaconf import DictConfig
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    ReduceLROnPlateau,
    StepLR,
)


def create_optimizer(
    params: Iterator[nn.Parameter],
    cfg: DictConfig,
) -> Optimizer:
    """Create optimizer from config.

    Args:
        params: Model parameters
        cfg: Optimizer config with 'name', 'lr', and optimizer-specific args

    Supported optimizers: adam, adamw, sgd
    """
    name = cfg.name.lower()
    lr = cfg.lr

    if name == "adam":
        return Adam(
            params,
            lr=lr,
            betas=cfg.get("betas", (0.9, 0.999)),
            weight_decay=cfg.get("weight_decay", 0.0),
        )
    elif name == "adamw":
        return AdamW(
            params,
            lr=lr,
            betas=cfg.get("betas", (0.9, 0.999)),
            weight_decay=cfg.get("weight_decay", 0.01),
        )
    elif name == "sgd":
        return SGD(
            params,
            lr=lr,
            momentum=cfg.get("momentum", 0.9),
            weight_decay=cfg.get("weight_decay", 0.0),
            nesterov=cfg.get("nesterov", False),
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}. Supported: adam, adamw, sgd")


def create_scheduler(
    optimizer: Optimizer,
    cfg: DictConfig,
) -> LRScheduler:
    """Create learning rate scheduler from config.

    Args:
        optimizer: Optimizer instance
        cfg: Scheduler config with 'name' and scheduler-specific args

    Supported schedulers: cosine, step, plateau
    """
    name = cfg.name.lower()

    if name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=cfg.T_max,
            eta_min=cfg.get("eta_min", 0),
        )
    elif name == "step":
        return StepLR(
            optimizer,
            step_size=cfg.step_size,
            gamma=cfg.get("gamma", 0.1),
        )
    elif name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=cfg.get("mode", "min"),
            factor=cfg.get("factor", 0.1),
            patience=cfg.get("patience", 10),
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}. Supported: cosine, step, plateau")

