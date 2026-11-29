import torch
import torchvision
from torch import nn


class LandmarkNet(nn.Module):
    """
    Pretrained CNN backbone + regression head for the two WL landmarks.

    Output coordinates are normalized to [0, 1] (sigmoid), in the same
    convention as AntLandmarkDataset: [x1, y1, x2, y2].
    """

    def __init__(
        self,
        backbone="resnet34",
        pretrained=True,
        n_landmarks=2,
        dropout=0.2,
        hidden_dims=None,
    ):
        """
        Args:
            backbone (str): torchvision ResNet variant or efficientnet_b0.
            pretrained (bool): load ImageNet weights (downloaded once).
            n_landmarks (int): number of (x, y) points to predict.
            dropout (float): dropout before the regression head.
            hidden_dims: optional hidden layer widths; None keeps the legacy head.
        """
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, backbone)(weights=weights)
        if backbone == "efficientnet_b0":
            in_features = net.classifier[-1].in_features
            net.classifier = nn.Identity()
        elif hasattr(net, "fc") and isinstance(net.fc, nn.Linear):
            in_features = net.fc.in_features
            net.fc = nn.Identity()
        else:
            raise ValueError("Use a ResNet backbone or efficientnet_b0")

        self.backbone = net
        layers = [nn.Dropout(dropout)]
        for width in hidden_dims or []:
            if not isinstance(width, int) or width <= 0:
                raise ValueError("hidden_dims must contain positive integers")
            layers.extend(
                [
                    nn.Linear(in_features, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_features = width
        layers.append(nn.Linear(in_features, 2 * n_landmarks))
        self.head = nn.Sequential(*layers)

    def forward(self, image, **batch):
        """
        Args:
            image (Tensor): (B, 3, S, S) normalized images.
        Returns:
            output (dict): {"pred_landmarks": (B, 2 * n_landmarks)} in [0, 1].
        """
        features = self.backbone(image)
        return {"pred_landmarks": torch.sigmoid(self.head(features))}

    def __str__(self):
        all_parameters = sum(p.numel() for p in self.parameters())
        trainable_parameters = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        result_info = f"LandmarkNet(head={self.head})"
        result_info += f"\nAll parameters: {all_parameters}"
        result_info += f"\nTrainable parameters: {trainable_parameters}"
        return result_info
