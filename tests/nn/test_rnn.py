import numpy as np
import pytest

from KenanMiniNN import RNNCell, clip_grad_norm_
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.modules.activation import Tanh
from KenanMiniNN.nn.parameter import Parameter


def test_rnn_cell_shapes_parameters_and_zero_state() -> None:
    cell = RNNCell(3, 4)

    assert cell.weight_ih.shape == (4, 3)
    assert cell.weight_hh.shape == (4, 4)
    assert cell.bias_ih is not None
    assert cell.bias_ih.shape == (4,)
    assert cell.bias_hh is not None
    assert cell.bias_hh.shape == (4,)

    names = dict(cell.named_parameters())
    assert {"weight_ih", "weight_hh", "bias_ih", "bias_hh"} <= set(names)

    result = cell(Tensor(np.zeros((2, 3), dtype=np.float64)))
    assert result.shape == (2, 4)


def test_rnn_cell_without_bias() -> None:
    cell = RNNCell(3, 4, bias=False)

    assert cell.bias_ih is None
    assert cell.bias_hh is None
    assert len(list(cell.parameters())) == 2


def test_rnn_cell_matches_explicit_tanh_recurrence() -> None:
    cell = RNNCell(2, 3)
    cell.weight_ih.data[...] = np.array(
        [[0.2, -0.1], [0.3, 0.4], [-0.5, 0.2]],
        dtype=np.float64,
    )
    cell.weight_hh.data[...] = np.array(
        [[0.1, 0.2, -0.3], [-0.4, 0.5, 0.6], [0.7, -0.2, 0.1]],
        dtype=np.float64,
    )
    cell.bias_ih.data[...] = np.zeros(3, dtype=np.float64)
    cell.bias_hh.data[...] = np.zeros(3, dtype=np.float64)

    value = Tensor([[1.0, -2.0]], dtype=np.float64)
    state = Tensor([[0.5, -0.25, 0.75]], dtype=np.float64)
    actual = cell(value, state)
    expected = Tanh()(
        value @ cell.weight_ih.transpose(1, 0)
        + state @ cell.weight_hh.transpose(1, 0)
    )

    np.testing.assert_allclose(actual.data, expected.data)
    np.testing.assert_allclose(
        cell(value, Tensor([[0.0, 0.0, 0.0]], dtype=np.float64)).data,
        cell(value).data,
    )


@pytest.mark.parametrize(
    "value,hx,match",
    [
        (Tensor([1.0, 2.0]), None, "input.*batch"),
        (Tensor([[1.0, 2.0]]), None, "input_size"),
        (Tensor([[1.0, 2.0, 3.0]]), Tensor([[1.0, 2.0]]), "hidden_size"),
        (
            Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            Tensor([[1.0, 2.0, 3.0, 4.0]]),
            "batch",
        ),
    ],
)
def test_rnn_cell_validates_shapes(
    value: Tensor,
    hx: Tensor | None,
    match: str,
) -> None:
    cell = RNNCell(3, 4)
    with pytest.raises(ValueError, match=match):
        cell(value, hx)


def test_rnn_cell_rejects_bad_dimensions_and_nonlinearity() -> None:
    with pytest.raises(ValueError):
        RNNCell(0, 4)
    with pytest.raises(ValueError):
        RNNCell(3, 0)
    with pytest.raises(ValueError):
        RNNCell(3, 4, nonlinearity="sigmoid")


def test_clip_grad_norm_scales_l2_norm_to_max_norm() -> None:
    parameter = Parameter([3.0, 4.0], dtype=np.float64)
    parameter.grad = Tensor([3.0, 4.0], dtype=np.float64)

    total_norm = clip_grad_norm_([parameter], max_norm=1.0)

    assert total_norm == pytest.approx(5.0)
    np.testing.assert_allclose(
        parameter.grad.data,
        [0.6, 0.8],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.linalg.norm(parameter.grad.data),
        1.0,
        atol=1e-6,
    )


def test_clip_grad_norm_leaves_small_norm_and_missing_grad_unchanged() -> None:
    small = Parameter([1.0, 2.0], dtype=np.float64)
    small.grad = Tensor([1.0, 2.0], dtype=np.float64)
    missing = Parameter([9.0], dtype=np.float64)

    total_norm = clip_grad_norm_([small, missing], max_norm=10.0)

    assert total_norm == pytest.approx(np.sqrt(5.0))
    np.testing.assert_array_equal(small.grad.data, [1.0, 2.0])
    assert missing.grad is None


def test_clip_grad_norm_empty_invalid_and_norm_type() -> None:
    assert clip_grad_norm_([], max_norm=1.0) == 0.0
    with pytest.raises(ValueError):
        clip_grad_norm_([], max_norm=-1.0)


def test_clip_grad_norm_handles_large_finite_gradients() -> None:
    parameter = Parameter([1.0, 1.0], dtype=np.float64)
    parameter.grad = Tensor([1e308, 1e308], dtype=np.float64)

    total_norm = clip_grad_norm_([parameter], max_norm=1.0)

    assert np.isfinite(total_norm)
    assert np.isfinite(parameter.grad.data).all()
    np.testing.assert_allclose(
        np.linalg.norm(parameter.grad.data),
        1.0,
        atol=1e-6,
    )