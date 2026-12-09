import torch
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34


def heatmap_peaks(logits):
    """Decode each channel's peak to normalized (x, y) in row-major order."""
    height, width = logits.shape[-2:]
    peak = logits.flatten(2).argmax(dim=-1)
    x = (peak % width) / (width - 1)
    y = (peak // width) / (height - 1)
    return torch.stack((x, y), dim=-1).flatten(1)


class HeatmapLandmarkNet(nn.Module):
    """ResNet-34 spatial features and one heatmap for each ordered WL endpoint."""

    def __init__(self, pretrained=True):
        super().__init__()
        net = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        # Each stage doubles the spatial resolution: 12 -> 24 -> 48 -> 96.
        layers = []
        for in_channels, out_channels in [(512, 128), (128, 64), (64, 32)]:
            layers.extend(
                [
                    nn.ConvTranspose2d(
                        in_channels, out_channels, 4, stride=2, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
        self.head = nn.Sequential(*layers, nn.Conv2d(32, 2, 1))

    def forward(self, image, **batch):
        logits = self.head(self.backbone(image))
        return {"heatmap_logits": logits, "pred_landmarks": heatmap_peaks(logits)}
