"""A small CNN trained from random initialization, not pretrained weights."""
import torch
from torch import nn

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32*7*7,64),
                                        nn.ReLU(), nn.Dropout(0.15), nn.Linear(64,10))
    def forward(self, x):
        return self.classifier(self.features(x))

def load_model(path, device="cpu"):
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True),strict=True)
    model.eval()
    return model
