"""
CIFAR-10 dataset loaders with augmentation.
"""

import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_transforms(train=True):
    if train:
        return T.Compose(
            [
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.RandAugment(num_ops=2, magnitude=9),
                T.ToTensor(),
                T.Normalize(CIFAR_MEAN, CIFAR_STD),
            ]
        )
    else:
        return T.Compose(
            [
                T.ToTensor(),
                T.Normalize(CIFAR_MEAN, CIFAR_STD),
            ]
        )


def get_dataloaders(data_root="./data", batch_size=128, num_workers=4):
    train_set = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=get_transforms(True)
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=get_transforms(False)
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader
