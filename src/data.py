"""
Dataset and DataLoader builders for image generation.
Supports CIFAR-10 (32x32x3, 10 classes) with channel-wise mean/std normalization.
"""

import os
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T


# CIFAR-10 channel-wise mean and std (for [0,1] pixel range)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10_normalize():
    """Return transform that normalizes to zero-mean unit-variance (for flow matching)."""
    return T.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)


def get_cifar10_denormalize():
    """Return transform that inverts CIFAR-10 normalization (for visualization)."""
    inv_mean = tuple(-m / s for m, s in zip(CIFAR10_MEAN, CIFAR10_STD))
    inv_std = tuple(1.0 / s for s in CIFAR10_STD)
    return T.Normalize(mean=inv_mean, std=inv_std)


# Folder name torchvision expects under root for CIFAR-10 (Python version)
CIFAR10_FOLDER = "cifar-10-batches-py"


def _cifar10_root_and_download(root: str, download: bool) -> tuple:
    """
    Resolve CIFAR-10 root and whether to download.
    - If root points to the folder 'cifar-10-batches-py' itself, use its parent as root.
    - If root/cifar-10-batches-py exists, do not download (use local data).
    Returns (resolved_root, should_download).
    """
    root = os.path.abspath(os.path.expanduser(root))
    if os.path.basename(root) == CIFAR10_FOLDER:
        root = os.path.dirname(root)
    local_exists = os.path.isdir(os.path.join(root, CIFAR10_FOLDER))
    should_download = download and not local_exists
    return root, should_download


def build_dataset(
    dataset_name: str = "cifar10",
    root: str = "./data",
    train: bool = True,
    download: bool = True,
    **kwargs,
) -> Dataset:
    """
    Build a dataset by name.
    Args:
        dataset_name: "cifar10" only for now.
        root: Root directory: either the parent of 'cifar-10-batches-py', or the path to
              'cifar-10-batches-py' itself. If the folder exists, download is skipped.
        train: True for training set, False for test.
        download: If True, download only when local data not found; if False, never download.
        **kwargs: Passed to dataset constructor.
    Returns:
        Dataset that returns (image, label). Images are normalized with CIFAR mean/std.
    """
    if dataset_name.lower() == "cifar10":
        root, should_download = _cifar10_root_and_download(root, download)
        transform = T.Compose(
            [
                T.ToTensor(),
                get_cifar10_normalize(),
            ]
        )
        dataset = torchvision.datasets.CIFAR10(
            root=root,
            train=train,
            download=should_download,
            transform=transform,
            **kwargs,
        )
        return dataset
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def build_loaders(
    dataset_name: str = "cifar10",
    data_root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last_train: bool = True,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Build train and (if applicable) test/val loaders.
    Args:
        dataset_name: "cifar10" only for now.
        data_root: Root directory for datasets.
        batch_size: Batch size per loader.
        num_workers: DataLoader num_workers.
        pin_memory: DataLoader pin_memory.
        drop_last_train: Drop last incomplete train batch.
    Returns:
        (train_loader, test_loader). test_loader is None for now if not used.
    """
    train_dataset = build_dataset(
        dataset_name=dataset_name,
        root=data_root,
        train=True,
        download=True,  # only downloads if local cifar-10-batches-py not found
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last_train,
    )
    test_dataset = build_dataset(
        dataset_name=dataset_name,
        root=data_root,
        train=False,
        download=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, test_loader
