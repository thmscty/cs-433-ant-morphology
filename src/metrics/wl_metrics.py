"""
Metrics for Weber's length (WL) landmark prediction.

All metrics are computed in the ORIGINAL image space. The mm conversion
uses the manually digitalized scale bar (px_per_mm), so they measure the
landmark model alone. Once the automatic scale-bar extraction works, plug
its px_per_mm in to measure the full pipeline.
"""

import torch

from src.metrics.base_metric import BaseMetric


def landmarks_to_px(landmarks, orig_size):
    """
    (B, 4) normalized [x1, y1, x2, y2] -> (B, 2, 2) points in original pixels.
    """
    points = landmarks.view(-1, 2, 2)
    return points * orig_size.view(-1, 1, 2)


def wl_length_px(points_px):
    """(B, 2, 2) points -> (B,) distance between the two points."""
    return torch.linalg.norm(points_px[:, 1] - points_px[:, 0], dim=-1)


def predicted_wl_mm(pred_landmarks, orig_size, px_per_mm):
    return wl_length_px(landmarks_to_px(pred_landmarks, orig_size)) / px_per_mm


class WLAbsErrorMM(BaseMetric):
    """Mean absolute error of the predicted WL, in mm."""

    def __call__(self, pred_landmarks, orig_size, px_per_mm, wl_mm, **batch):
        pred = predicted_wl_mm(pred_landmarks.detach(), orig_size, px_per_mm)
        return torch.abs(pred - wl_mm).mean().item()


class WLRelErrorPct(BaseMetric):
    """Mean absolute percentage error of the predicted WL."""

    def __call__(self, pred_landmarks, orig_size, px_per_mm, wl_mm, **batch):
        pred = predicted_wl_mm(pred_landmarks.detach(), orig_size, px_per_mm)
        return (100 * torch.abs(pred - wl_mm) / wl_mm).mean().item()


class LandmarkErrorPx(BaseMetric):
    """Mean Euclidean distance between predicted and true points, in pixels."""

    def __call__(self, pred_landmarks, landmarks, orig_size, **batch):
        pred = landmarks_to_px(pred_landmarks.detach(), orig_size)
        true = landmarks_to_px(landmarks, orig_size)
        return torch.linalg.norm(pred - true, dim=-1).mean().item()
