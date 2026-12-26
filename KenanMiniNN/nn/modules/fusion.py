from __future__ import annotations

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.module import Module
from KenanMiniNN.nn.modules.activation import ReLU
from KenanMiniNN.nn.modules.linear import Linear


class FusionLayer(Module):
    """Concatenate visual and motion features, then project and activate."""

    def __init__(
        self,
        visual_dim: int,
        motion_dim: int,
        fused_dim: int,
    ) -> None:
        super().__init__()
        if visual_dim <= 0 or motion_dim <= 0 or fused_dim <= 0:
            raise ValueError("FusionLayer dimensions must be positive")

        self.visual_dim = visual_dim
        self.motion_dim = motion_dim
        self.fused_dim = fused_dim
        self.linear = Linear(visual_dim + motion_dim, fused_dim)
        self.activation = ReLU()

    def forward(
        self,
        visual_features: Tensor,
        motion_features: Tensor,
    ) -> Tensor:
        if not isinstance(visual_features, Tensor) or not isinstance(
            motion_features,
            Tensor,
        ):
            raise TypeError("visual_features and motion_features must be Tensors")
        if visual_features.ndim != 2 or motion_features.ndim != 2:
            raise ValueError("visual_features and motion_features must be 2-D tensors")
        if visual_features.shape[1] != self.visual_dim:
            raise ValueError(
                f"visual feature width must be {self.visual_dim}"
            )
        if motion_features.shape[1] != self.motion_dim:
            raise ValueError(
                f"motion feature width must be {self.motion_dim}"
            )
        if visual_features.shape[0] != motion_features.shape[0]:
            raise ValueError("visual and motion batch sizes must match")

        fused = visual_features.concat(motion_features, axis=1)
        return self.activation(self.linear(fused))
