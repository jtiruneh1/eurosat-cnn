"""EuroSAT download, stratified split, normalization and augmentation."""
import random

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


class RandomRotate90:
    """Satellite patches have no fixed 'up', so 90-degree turns are safe."""

    def __call__(self, x):
        return torch.rot90(x, random.randint(0, 3), dims=(1, 2))


class Transformed(Dataset):
    def __init__(self, subset, transform):
        self.subset, self.transform = subset, transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        image, label = self.subset[i]
        return self.transform(image), label


def split_indices(labels, seed=42):
    """70% train, 15% validation, 15% test, same class proportions in each."""
    idx = np.arange(len(labels))
    train, rest = train_test_split(idx, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(
        rest, test_size=0.50, stratify=np.array(labels)[rest], random_state=seed
    )
    return train, val, test


def channel_stats(dataset, indices, max_images=3000):
    """Mean and std per channel, computed from training images only."""
    to_tensor = transforms.ToTensor()
    picked = np.random.default_rng(0).permutation(indices)[:max_images]
    x = torch.stack([to_tensor(dataset[int(i)][0]) for i in picked])
    return x.mean(dim=(0, 2, 3)).tolist(), x.std(dim=(0, 2, 3)).tolist()


def eval_transform(mean, std):
    return transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def train_transform(mean, std):
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        RandomRotate90(),
        transforms.Normalize(mean, std),
    ])


def load_eurosat(root="data"):
    return datasets.EuroSAT(root=root, download=True)


def make_loaders(root="data", batch_size=64, workers=2, subset=1.0, seed=42, stats=None):
    base = load_eurosat(root)
    train_idx, val_idx, test_idx = split_indices(base.targets, seed)

    if subset < 1.0:  # quick trial runs on a slow computer
        rng = np.random.default_rng(seed)
        train_idx, val_idx, test_idx = (
            rng.choice(a, max(len(base.classes), int(len(a) * subset)), replace=False)
            for a in (train_idx, val_idx, test_idx)
        )

    mean, std = stats if stats else channel_stats(base, train_idx)

    def loader(idx, tf, shuffle):
        return DataLoader(
            Transformed(Subset(base, idx.tolist()), tf),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )

    return (
        loader(train_idx, train_transform(mean, std), True),
        loader(val_idx, eval_transform(mean, std), False),
        loader(test_idx, eval_transform(mean, std), False),
        base.classes,
        (mean, std),
    )
