"""Joint image/landmark transforms preserving distances in original pixels."""

import torch
from torchvision.transforms import functional as TF


class RandomLandmarkGeometry:
    """Horizontal reflection and integer translation before normalization.

    Coordinates use continuous image boundaries (x / width, y / height).
    Translation is rejected if it would move either landmark outside the image.
    No rotation or scaling: the existing original-size/mm metadata stays valid,
    including for non-square original photographs. Uses PyTorch's worker RNG.
    """

    def __init__(self, flip_p=0.5, translate=0.05):
        if not 0 <= flip_p <= 1 or not 0 <= translate < 1:
            raise ValueError("flip_p must be in [0, 1]; translate in [0, 1)")
        self.flip_p = flip_p
        self.translate = translate

    def __call__(self, sample):
        result = dict(sample)
        image = sample["image"]
        points = sample["landmarks"].reshape(2, 2).clone()
        if torch.rand(()).item() < self.flip_p:
            image = image.flip(-1)
            points[:, 0] = 1 - points[:, 0]
            points = points[torch.argsort(points[:, 0])]

        height, width = image.shape[-2:]
        max_dx, max_dy = int(width * self.translate), int(height * self.translate)
        dx = int(torch.randint(-max_dx, max_dx + 1, ()).item())
        dy = int(torch.randint(-max_dy, max_dy + 1, ()).item())
        translated = points + points.new_tensor([dx / width, dy / height])
        if ((translated >= 0) & (translated <= 1)).all():
            image = TF.affine(
                image, angle=0, translate=[dx, dy], scale=1, shear=[0.0, 0.0], fill=1.0
            )
            points = translated
        result["image"] = image
        result["landmarks"] = points.reshape(4)
        return result
