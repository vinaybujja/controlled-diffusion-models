"""Dataset loaders and preprocessors for diffusion experiments."""

import math
from typing import List, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


class SyntheticShapesDataset(Dataset):
    """Offline synthetic geometric shapes dataset (Circles, Squares, Triangles, Stars, Crosses).

    Guarantees fast offline training without needing an active internet connection.
    """

    def __init__(self, num_samples: int = 5000, img_size: int = 28, num_classes: int = 5):
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Deterministic generation per index or random
        label = idx % self.num_classes
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, self.img_size),
            torch.linspace(-1, 1, self.img_size),
            indexing="ij",
        )
        r = torch.sqrt(grid_x**2 + grid_y**2)

        img = torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)

        if label == 0:  # Circle
            img[0] = (r < 0.6).float()
        elif label == 1:  # Square
            img[0] = ((torch.abs(grid_x) < 0.5) & (torch.abs(grid_y) < 0.5)).float()
        elif label == 2:  # Triangle
            img[0] = ((grid_y < 0.5) & (grid_y > -0.5 + torch.abs(grid_x) * 1.5)).float()
        elif label == 3:  # Cross
            img[0] = (((torch.abs(grid_x) < 0.2) & (torch.abs(grid_y) < 0.7)) |
                      ((torch.abs(grid_y) < 0.2) & (torch.abs(grid_x) < 0.7))).float()
        elif label == 4:  # Ring
            img[0] = ((r < 0.7) & (r > 0.4)).float()

        # Rescale from [0, 1] to [-1, 1]
        img = img * 2.0 - 1.0
        return img, label


FASHION_MNIST_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

MNIST_CLASSES = [str(i) for i in range(10)]

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

SYNTHETIC_CLASSES = ["Circle", "Square", "Triangle", "Cross", "Ring"]


def get_class_names(dataset_name: str) -> List[str]:
    name = dataset_name.lower()
    if "fashion" in name:
        return FASHION_MNIST_CLASSES
    elif "mnist" in name:
        return MNIST_CLASSES
    elif "cifar" in name:
        return CIFAR10_CLASSES
    elif "synthetic" in name:
        return SYNTHETIC_CLASSES
    return [f"Class {i}" for i in range(10)]


def get_dataset(
    dataset_name: str = "fashion_mnist",
    data_dir: str = "./data",
    train: bool = True,
    img_size: int = 28,
) -> Tuple[Dataset, int, int, int]:
    """Factory function to load and preprocess datasets.

    Returns:
        Tuple of (dataset, in_channels, img_size, num_classes)
    """
    name = dataset_name.lower()

    if name in ["fashion_mnist", "fashion"]:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),  # Scale to [-1, 1]
        ])
        dataset = datasets.FashionMNIST(root=data_dir, train=train, download=True, transform=transform)
        return dataset, 1, img_size, 10

    elif name == "mnist":
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),  # Scale to [-1, 1]
        ])
        dataset = datasets.MNIST(root=data_dir, train=train, download=True, transform=transform)
        return dataset, 1, img_size, 10

    elif name == "cifar10":
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # Scale to [-1, 1]
        ])
        dataset = datasets.CIFAR10(root=data_dir, train=train, download=True, transform=transform)
        return dataset, 3, img_size, 10

    elif name == "synthetic":
        dataset = SyntheticShapesDataset(num_samples=5000, img_size=img_size, num_classes=5)
        return dataset, 1, img_size, 5

    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from 'fashion_mnist', 'mnist', 'cifar10', 'synthetic'.")
