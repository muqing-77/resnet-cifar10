# models/resnet.py
import torch.nn as nn
from torchvision.models import resnet18


def build_resnet18(num_classes: int = 10) -> nn.Module:
    model = resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model