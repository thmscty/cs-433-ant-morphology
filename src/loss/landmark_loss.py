import torch
import torch.nn.functional as F
from torch import nn

from src.metrics.wl_metrics import landmarks_to_px, wl_length_px


class LandmarkLoss(nn.Module):
    """
    loss = coord_loss + wl_weight * wl_loss

    coord_loss: SmoothL1 (or MSE) between predicted and true normalized
        landmark coordinates.
    wl_loss: mean relative error of the predicted WL length (in pixels of
        the original image). Pushes the model to get the *length* right,
        which is what the lab measures. Off by default (wl_weight=0) but
        always logged.
    """

    def __init__(self, kind="smooth_l1", beta=0.01, wl_weight=0.0):
        super().__init__()
        assert kind in ("smooth_l1", "mse")
        self.kind = kind
        self.beta = beta
        self.wl_weight = wl_weight

    def forward(self, pred_landmarks, landmarks, orig_size, **batch):
        if self.kind == "smooth_l1":
            coord_loss = F.smooth_l1_loss(pred_landmarks, landmarks, beta=self.beta)
        else:
            coord_loss = F.mse_loss(pred_landmarks, landmarks)

        pred_len = wl_length_px(landmarks_to_px(pred_landmarks, orig_size))
        true_len = wl_length_px(landmarks_to_px(landmarks, orig_size))
        wl_loss = (torch.abs(pred_len - true_len) / true_len.clamp(min=1e-6)).mean()

        loss = coord_loss + self.wl_weight * wl_loss
        return {"loss": loss, "coord_loss": coord_loss, "wl_loss": wl_loss}
