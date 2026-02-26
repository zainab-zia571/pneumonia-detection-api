# model.py
import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes=2, pretrained=True):
    model = models.resnet18(pretrained=pretrained)
    # replace final layer
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, num_classes)
    return model
