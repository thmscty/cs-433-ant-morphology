"""Three-block EB-Net for insect landmarks (Le et al., 2020).

Architecture reference: github.com/linhlevandlu/CNN_Beetles_Landmarks
See cnnmodel.py (create_network) and readCSV.py (centered coordinates).
"""

from torch import nn


class EBNet(nn.Module):
    """Regress WL endpoints from a grayscale photograph (height, width)."""

    def __init__(self, n_landmarks=2, pretrained=False, input_size=(192, 256)):
        super().__init__()
        if pretrained:
            raise ValueError(
                "EB-Net is trained from scratch. Load a checkpoint for inference."
            )

        def block(inputs, outputs, kernel, dropout):
            return nn.Sequential(
                nn.Conv2d(inputs, outputs, kernel),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(dropout),
            )

        self.features = nn.Sequential(
            block(1, 32, 3, 0.1),
            block(32, 64, 2, 0.2),
            block(64, 128, 2, 0.3),
        )
        # Valid convolutions and floor pooling yield 23x31 at the original size.
        height, width = input_size
        for kernel in (3, 2, 2):
            height = (height - kernel + 1) // 2
            width = (width - kernel + 1) // 2
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * height * width, 1000),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1000, 1000),
            nn.ReLU(),
            nn.Linear(1000, 2 * n_landmarks),
        )
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, image, **batch):
        # Convert centered linear outputs to the project's relative coordinates.
        centered = self.head(self.features(image))
        return {"pred_landmarks": (centered + 1) / 2}
