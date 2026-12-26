import numpy as np
import pytest

from KenanMiniNN import LSTMCell, Tensor
from KenanMiniNN.autograd.gradcheck import gradcheck


def test_lstm_cell_registers_combined_parameters_and_forget_bias() -> None:
    cell = LSTMCell(3, 2)

    assert cell.weight_ih.shape == (8, 3)
    assert cell.weight_hh.shape == (8, 2)
    assert cell.bias_ih is not None
    assert cell.bias_ih.shape == (8,)
    assert cell.bias_hh is not None
    assert cell.bias_hh.shape == (8,)
    names = dict(cell.named_parameters())
    assert {"weight_ih", "weight_hh", "bias_ih", "bias_hh"} <= set(names)
    np.testing.assert_array_equal(cell.bias_ih.data, [0.0, 0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(cell.bias_hh.data, np.zeros(8))


def test_lstm_cell_without_bias_registers_only_weights() -> None:
    cell = LSTMCell(3, 2, bias=False)

    assert cell.bias_ih is None
    assert cell.bias_hh is None
    assert set(dict(cell.named_parameters())) == {"weight_ih", "weight_hh"}


def test_lstm_cell_computes_i_f_g_o_gates_and_state_equations() -> None:
    cell = LSTMCell(2, 2)
    cell.weight_ih.data[...] = np.array(
        [
            [0.1, 0.2], [0.3, -0.1],
            [-0.2, 0.4], [0.1, 0.2],
            [0.5, -0.3], [0.2, 0.1],
            [-0.4, 0.3], [0.2, -0.5],
        ],
        dtype=np.float64,
    )
    cell.weight_hh.data[...] = np.array(
        [
            [0.2, -0.1], [0.1, 0.3],
            [0.4, -0.2], [-0.3, 0.2],
            [0.1, 0.2], [-0.2, 0.4],
            [0.3, -0.4], [0.2, 0.1],
        ],
        dtype=np.float64,
    )
    cell.bias_ih.data[...] = np.array(
        [0.05, -0.04, 0.1, 0.08, -0.03, 0.06, 0.02, -0.07],
        dtype=np.float64,
    )
    cell.bias_hh.data[...] = np.array(
        [-0.02, 0.03, -0.04, 0.02, 0.05, -0.01, -0.06, 0.04],
        dtype=np.float64,
    )

    value = np.array([[0.7, -0.2]], dtype=np.float64)
    h_prev = np.array([[0.1, -0.3]], dtype=np.float64)
    c_prev = np.array([[0.4, -0.1]], dtype=np.float64)
    affine = (
        value @ cell.weight_ih.data.T
        + h_prev @ cell.weight_hh.data.T
        + cell.bias_ih.data
        + cell.bias_hh.data
    )
    i_raw, f_raw, g_raw, o_raw = np.split(affine, 4, axis=1)
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
    c_expected = sigmoid(f_raw) * c_prev + sigmoid(i_raw) * np.tanh(g_raw)
    h_expected = sigmoid(o_raw) * np.tanh(c_expected)

    h_next, c_next = cell(
        Tensor(value, dtype=np.float64),
        (
            Tensor(h_prev, dtype=np.float64),
            Tensor(c_prev, dtype=np.float64),
        ),
    )

    np.testing.assert_allclose(h_next.data, h_expected)
    np.testing.assert_allclose(c_next.data, c_expected)


def test_lstm_cell_defaults_to_zero_states() -> None:
    cell = LSTMCell(3, 2)
    value = Tensor(np.ones((4, 3), dtype=np.float64), dtype=np.float64)

    h_next, c_next = cell(value)

    assert h_next.shape == (4, 2)
    assert c_next.shape == (4, 2)


def test_lstm_cell_one_step_gradcheck_includes_state_and_parameters() -> None:
    cell = LSTMCell(2, 2)
    original_parameters = (
        cell.weight_ih,
        cell.weight_hh,
        cell.bias_ih,
        cell.bias_hh,
    )

    def checked(value, h_prev, c_prev, weight_ih, weight_hh, bias_ih, bias_hh):
        cell.weight_ih = weight_ih
        cell.weight_hh = weight_hh
        cell.bias_ih = bias_ih
        cell.bias_hh = bias_hh
        h_next, c_next = cell(value, (h_prev, c_prev))
        return h_next.sum() + c_next.sum()

    try:
        assert gradcheck(
            checked,
            [
                Tensor([[0.2, -0.1]], dtype=np.float64),
                Tensor([[0.1, 0.3]], dtype=np.float64),
                Tensor([[0.4, -0.2]], dtype=np.float64),
                Tensor(
                    np.arange(16, dtype=np.float64).reshape(8, 2) * 0.01 - 0.05,
                    dtype=np.float64,
                ),
                Tensor(
                    np.arange(16, dtype=np.float64).reshape(8, 2) * -0.0075 + 0.04,
                    dtype=np.float64,
                ),
                Tensor(np.linspace(-0.04, 0.03, 8), dtype=np.float64),
                Tensor(np.linspace(0.02, -0.01, 8), dtype=np.float64),
            ],
        )
    finally:
        (
            cell.weight_ih,
            cell.weight_hh,
            cell.bias_ih,
            cell.bias_hh,
        ) = original_parameters


@pytest.mark.parametrize(
    "input_size,hidden_size",
    [(0, 2), (2, 0)],
)
def test_lstm_cell_rejects_nonpositive_dimensions(
    input_size: int,
    hidden_size: int,
) -> None:
    with pytest.raises(ValueError):
        LSTMCell(input_size, hidden_size)


@pytest.mark.parametrize(
    "value,hx",
    [
        (Tensor([1.0, 2.0]), None),
        (Tensor([[1.0, 2.0, 3.0]]), None),
        (Tensor([[1.0, 2.0]]), (Tensor([[0.0, 0.0]]),)),
        (Tensor([[1.0, 2.0]]), (Tensor([0.0, 0.0]), Tensor([[0.0, 0.0]]))),
        (
            Tensor([[1.0, 2.0], [3.0, 4.0]]),
            (Tensor([[0.0, 0.0]]), Tensor([[0.0, 0.0]])),
        ),
        (
            Tensor([[1.0, 2.0]]),
            (Tensor([[0.0, 0.0]]), Tensor([[0.0, 0.0, 0.0]])),
        ),
    ],
)
def test_lstm_cell_rejects_malformed_input_or_state(
    value: Tensor,
    hx: tuple[Tensor, ...] | None,
) -> None:
    cell = LSTMCell(2, 2)
    with pytest.raises(ValueError):
        cell(value, hx)