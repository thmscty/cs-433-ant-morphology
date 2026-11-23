import torch
import torchvision
from torch import nn


class LandmarkNet(nn.Module):
    """
    Pretrained CNN backbone + linear head regressing the two WL landmarks.

    Output coordinates are normalized to [0, 1] (sigmoid), in the same
    convention as AntLandmarkDataset: [x1, y1, x2, y2].
    """

    def __init__(
        self, backbone="resnet34", pretrained=True, n_landmarks=2, dropout=0.2
    ):
        """
        Args:
            backbone (str): any torchvision classification model with an
                `fc` head (resnet18/34/50, ...).
            pretrained (bool): load ImageNet weights (downloaded once).
            n_landmarks (int): number of (x, y) points to predict.
            dropout (float): dropout before the regression head.
        """
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, backbone)(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Identity()

        self.backbone = net
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, 2 * n_landmarks)
        )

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
