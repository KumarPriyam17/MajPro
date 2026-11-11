import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, encoded_image_size=14):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        # Strip the last two layers (global pool + linear head)
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))

        # Freeze early layers
        for p in self.resnet.parameters():
            p.requires_grad = False

    def forward(self, images):
        features = self.resnet(images)  # (batch, 2048, H, W)
        features = self.adaptive_pool(features)
        features = features.permute(0, 2, 3, 1)  # (batch, 14, 14, 2048)
        features = features.view(features.size(0), -1, features.size(-1))  # (batch, 196, 2048)
        return features
