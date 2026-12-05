import torch
from torch import nn
from torch.nn import functional as F


class HeatmapLoss(nn.Module):
    """Spatial cross entropy against a Gaussian at each annotated endpoint."""

    def __init__(self, sigma=2.0):
        super().__init__()
        if sigma <= 0:
            raise ValueError("sigma must be positive (in heatmap cells)")
        self.sigma = sigma

    def forward(self, heatmap_logits, landmarks, **batch):
        batch_size, channels, height, width = heatmap_logits.shape
        xy = landmarks.reshape(batch_size, channels, 2)
        x = xy[..., 0, None, None] * (width - 1)
        y = xy[..., 1, None, None] * (height - 1)
        cols = torch.arange(width, device=x.device)
        rows = torch.arange(height, device=y.device)[:, None]
        squared_distance = (cols - x).square() + (rows - y).square()
        targets = F.softmax(-squared_distance.flatten(2) / (2 * self.sigma**2), dim=-1)
        log_probs = F.log_softmax(heatmap_logits.flatten(2), dim=-1)
        return {"loss": -(targets * log_probs).sum(dim=-1).mean()}
