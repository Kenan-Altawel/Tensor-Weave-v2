from __future__ import annotations

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn import (
    Conv2d,
    Flatten,
    FusionLayer,
    Linear,
    LSTMCell,
    MaxPool2d,
    Module,
    ReLU,
)


class VisualEncoder(Module):
    """Extract an eight-dimensional feature vector from an 8x8 grayscale image."""

    def __init__(self) -> None:
        super().__init__()
        self.convolution = Conv2d(1, 4, kernel_size=3, padding=1)
        self.activation = ReLU()
        self.pool = MaxPool2d(kernel_size=2, stride=2)
        self.flatten = Flatten(start_dim=1)
        self.projection = Linear(4 * 4 * 4, 8)
        self.output_activation = ReLU()

    def forward(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor):
            raise TypeError("images must be a Tensor")
        if images.ndim != 4 or images.shape[1:] != (1, 8, 8):
            raise ValueError("images must have shape (batch, 1, 8, 8)")

        features = self.convolution(images)
        features = self.activation(features)
        features = self.pool(features)
        features = self.flatten(features)
        return self.output_activation(self.projection(features))


class MotionEncoder(Module):
    """Encode a batch-first sequence of four sensor readings with an LSTM."""

    def __init__(self) -> None:
        super().__init__()
        self.cell = LSTMCell(input_size=4, hidden_size=8)

    def forward(self, sensor_sequences: Tensor) -> Tensor:
        if not isinstance(sensor_sequences, Tensor):
            raise TypeError("sensor_sequences must be a Tensor")
        if sensor_sequences.ndim != 3 or sensor_sequences.shape[2] != 4:
            raise ValueError(
                "sensor_sequences must have shape (batch, time, 4)"
            )
        if sensor_sequences.shape[1] == 0:
            raise ValueError("sensor sequence time dimension must be nonempty")

        state: tuple[Tensor, Tensor] | None = None
        for step in range(sensor_sequences.shape[1]):
            state = self.cell(sensor_sequences[:, step, :], state)
        if state is None:
            raise RuntimeError("MotionEncoder requires a nonempty sequence")
        return state[0]


class SelfDrivingFusionModel(Module):
    """Combine image and sensor encodings to predict a three-way route."""

    def __init__(self) -> None:
        super().__init__()
        self.visual_encoder = VisualEncoder()
        self.motion_encoder = MotionEncoder()
        self.fusion = FusionLayer(visual_dim=8, motion_dim=8, fused_dim=8)
        self.classifier = Linear(8, 3)

    def forward(
        self,
        images: Tensor,
        sensor_sequences: Tensor,
    ) -> Tensor:
        visual_features = self.visual_encoder(images)
        motion_features = self.motion_encoder(sensor_sequences)
        fused_features = self.fusion(visual_features, motion_features)
        return self.classifier(fused_features)


class ImageOnlyModel(Module):
    """Predict the route using only the current image."""

    def __init__(self) -> None:
        super().__init__()
        self.visual_encoder = VisualEncoder()
        self.classifier = Linear(8, 3)

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.visual_encoder(images))


class SensorOnlyModel(Module):
    """Predict the route using only the sensor sequence."""

    def __init__(self) -> None:
        super().__init__()
        self.motion_encoder = MotionEncoder()
        self.classifier = Linear(8, 3)

    def forward(self, sensor_sequences: Tensor) -> Tensor:
        return self.classifier(self.motion_encoder(sensor_sequences))
