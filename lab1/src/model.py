"""Легка CNN для класифікації ключових слів за лог-Mel-спектрограмою."""
import torch
from torch import nn


class KWSNet(nn.Module):
    """3 згорткові блоки (16-32-64 фільтри) + глобальний пулінг + лінійний класифікатор."""

    def __init__(self, n_classes: int = 4, mean: float = 0.0, std: float = 1.0):
        super().__init__()
        # статистики нормалізації зберігаються разом із вагами
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, n_classes))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.head(self.features(x))


ARCHITECTURE = "KWSNet: 3x[Conv2d 3x3 + BatchNorm + ReLU + MaxPool] (16-32-64) -> GlobalAvgPool -> Dropout -> Linear"


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save(model: KWSNet, path, classes):
    torch.save({"state_dict": model.state_dict(), "classes": list(classes)}, path)


def load(path) -> tuple:
    ckpt = torch.load(path, map_location="cpu")
    model = KWSNet(n_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]
