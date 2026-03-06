import torch
from dataclasses import dataclass
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

@dataclass
class DataConfig:
    batch_size: int = 128
    num_workers: int = 2
    data_dir: str = "./datasets"

def create_dataloaders(config: DataConfig):

    from torchvision import transforms

    CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
    CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

    transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    transforms.RandomErasing(
        p=0.25,
        scale=(0.02, 0.2),
        ratio=(0.3, 3.3),
        value=0
    ),
])

    transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

    train_dataset = datasets.CIFAR10(
        root=config.data_dir,
        train=True,
        download=True,
        transform=transform_train
    )

    test_dataset = datasets.CIFAR10(
        root=config.data_dir,
        train=False,
        download=True,
        transform=transform_test
    )

    train_loader = DataLoader(
    train_dataset,
    batch_size=config.batch_size,
    shuffle=True,
    num_workers=config.num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=(config.num_workers > 0),
    prefetch_factor=2 if config.num_workers > 0 else None,
)

    test_loader = DataLoader(
    test_dataset,
    batch_size=config.batch_size,
    shuffle=False,
    num_workers=config.num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=(config.num_workers > 0),
    prefetch_factor=2 if config.num_workers > 0 else None,
)

    return train_loader, test_loader