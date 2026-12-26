import numpy as np
import pytest

from KenanMiniNN import Tensor
from KenanMiniNN.autograd.gradcheck import gradcheck


def _fusion_layer_type():
    from KenanMiniNN.nn.modules.fusion import FusionLayer

    return FusionLayer


def test_fusion_layer_output_shape_and_computation() -> None:
    layer = _fusion_layer_type()(visual_dim=2, motion_dim=1, fused_dim=1)
    layer.linear.weight.data[...] = [[1.0, 2.0, -1.0]]
    layer.linear.bias.data[...] = [0.5]

    output = layer(
        Tensor([[1.0, 2.0], [3.0, 4.0]]),
        Tensor([[2.0], [-1.0]]),
    )

    assert output.shape == (2, 1)
    np.testing.assert_array_equal(output.data, [[3.5], [12.5]])


def test_fusion_layer_exports() -> None:
    import KenanMiniNN
    from KenanMiniNN.nn import FusionLayer

    assert FusionLayer is _fusion_layer_type()
    assert KenanMiniNN.FusionLayer is FusionLayer


def test_fusion_layer_rejects_non_tensor_features() -> None:
    layer = _fusion_layer_type()(visual_dim=2, motion_dim=1, fused_dim=3)

    with pytest.raises(TypeError, match="Tensor"):
        layer([[1.0, 2.0]], Tensor([[1.0]]))
    with pytest.raises(TypeError, match="Tensor"):
        layer(Tensor([[1.0, 2.0]]), [[1.0]])


@pytest.mark.parametrize(
    "visual,motion",
    [
        (Tensor([1.0, 2.0]), Tensor([[1.0]])),
        (Tensor([[1.0, 2.0]]), Tensor([1.0])),
        (Tensor([[1.0]]), Tensor([[1.0]])),
        (Tensor([[1.0, 2.0]]), Tensor([[1.0, 2.0]])),
    ],
)
def test_fusion_layer_rejects_wrong_rank_or_feature_width(
    visual: Tensor,
    motion: Tensor,
) -> None:
    layer = _fusion_layer_type()(visual_dim=2, motion_dim=1, fused_dim=3)

    with pytest.raises(ValueError, match="2-D|feature"):
        layer(visual, motion)


def test_fusion_layer_rejects_mismatched_batch() -> None:
    layer = _fusion_layer_type()(visual_dim=2, motion_dim=1, fused_dim=3)

    with pytest.raises(ValueError, match="batch"):
        layer(Tensor([[1.0, 2.0], [3.0, 4.0]]), Tensor([[1.0]]))


@pytest.mark.parametrize(
    "visual_dim,motion_dim,fused_dim",
    [(0, 1, 1), (1, 0, 1), (1, 1, 0)],
)
def test_fusion_layer_rejects_nonpositive_dimensions(
    visual_dim: int,
    motion_dim: int,
    fused_dim: int,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        _fusion_layer_type()(visual_dim, motion_dim, fused_dim)


def test_fusion_layer_gradcheck_inputs_and_parameters() -> None:
    layer = _fusion_layer_type()(visual_dim=2, motion_dim=1, fused_dim=2)
    original_weight = layer.linear.weight
    original_bias = layer.linear.bias

    def checked(visual, motion, weight, bias):
        layer.linear.weight = weight
        layer.linear.bias = bias
        return layer(visual, motion).sum()

    inputs = [
        Tensor([[0.3, 0.2], [0.1, 0.4]], dtype=np.float64),
        Tensor([[0.2], [0.1]], dtype=np.float64),
        Tensor([[0.2, 0.1, 0.3], [0.1, 0.2, 0.4]], dtype=np.float64),
        Tensor([1.0, 1.0], dtype=np.float64),
    ]
    try:
        assert gradcheck(checked, inputs)
    finally:
        layer.linear.weight = original_weight
        layer.linear.bias = original_bias
