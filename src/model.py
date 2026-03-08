# model.py
# 提供 get_model(model_name, num_classes, pretrained=True) 函数

import torch.nn as nn
import torchvision.models as models
import torch

def SimpleCNN(num_classes=2):
    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
            # IMG_SIZE default 224 -> after three 2x pools: 224/8 = 28
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 28 * 28, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, num_classes)
            )

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x

    return Net()

def get_resnet18(num_classes=2, pretrained=True, freeze_backbone=True):
    """
    返回一个 ResNet18 模型，替换最后的 fc 为 num_classes
    freeze_backbone: True 时冻结除最后 fc 外的参数
    """
    # PyTorch >=1.13 supports weights enum; we'll try to be general
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    except Exception:
        model = models.resnet18(pretrained=pretrained)

    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

def get_model(name="resnet18", num_classes=2, pretrained=True, freeze_backbone=True):
    if name.lower() == "resnet18":
        return get_resnet18(num_classes=num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone)
    elif name.lower() in ["simplecnn", "cnn"]:
        return SimpleCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {name}")
