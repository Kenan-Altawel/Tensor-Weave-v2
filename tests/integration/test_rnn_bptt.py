import numpy as np

from KenanMiniNN import RNNCell, Tensor
from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.models import SequenceModel
from KenanMiniNN.nn import MSELoss
from KenanMiniNN.optim import SGD


def test_rnn_full_sequence_gradcheck() -> None:
    sequence = Tensor(
        [[0.2, -0.1], [0.4, 0.3], [-0.2, 0.5], [0.1, -0.4], [0.3, 0.2]],
        dtype=np.float64,
        requires_grad=True,
    )
    weight_ih = Tensor(
        [[0.2, -0.1], [0.3, 0.4], [-0.5, 0.2]],
        dtype=np.float64,
        requires_grad=True,
    )
    weight_hh = Tensor(
        [[0.1, 0.2, -0.3], [-0.4, 0.5, 0.6], [0.7, -0.2, 0.1]],
        dtype=np.float64,
        requires_grad=True,
    )
    bias_ih = Tensor([0.1, -0.2, 0.3], dtype=np.float64, requires_grad=True)
    bias_hh = Tensor([-0.1, 0.2, 0.4], dtype=np.float64, requires_grad=True)

    def checked_sequence(sequence_value, w_ih, w_hh, b_ih, b_hh):
        from KenanMiniNN.ops.activation import Tanh

        hx = Tensor(np.zeros((1, 3), dtype=np.float64), dtype=np.float64)
        for step in range(5):
            output = sequence_value[step].unsqueeze(0) @ w_ih.transpose(1, 0)
            output = output + hx @ w_hh.transpose(1, 0)
            output = output + b_ih + b_hh
            hx = Tanh()(output)
        return hx.sum()

    assert gradcheck(
        checked_sequence,
        [sequence, weight_ih, weight_hh, bias_ih, bias_hh],
    )


def test_rnn_weight_hh_gradient_is_sum_across_time() -> None:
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

    steps = [
        Tensor([[0.2, -0.1]], dtype=np.float64),
        Tensor([[0.4, 0.3]], dtype=np.float64),
        Tensor([[-0.2, 0.5]], dtype=np.float64),
        Tensor([[0.1, -0.4]], dtype=np.float64),
        Tensor([[0.3, 0.2]], dtype=np.float64),
    ]
    initial_hx = Tensor([[0.5, -0.25, 0.75]], dtype=np.float64)
    combined_loss = sum(
        (cell(step, initial_hx).sum() for step in steps),
        Tensor(np.array(0.0, dtype=np.float64), dtype=np.float64),
    )
    combined_loss.backward()
    full_sequence_gradient = cell.weight_hh.grad.data.copy()

    cell.weight_hh.grad = None
    per_step_total = np.zeros_like(cell.weight_hh.data)
    for step in steps:
        step_state = cell(step, initial_hx)
        step_state.sum().backward()
        per_step_total += cell.weight_hh.grad.data
        cell.weight_hh.grad = None

    np.testing.assert_allclose(full_sequence_gradient, per_step_total)


def test_detach_stops_graph_tracking_and_sequence_model_registration() -> None:
    source = Tensor([1.0, 2.0], requires_grad=True)
    detached = source.detach()

    assert detached.requires_grad is False
    assert detached.creator is None

    model = SequenceModel(2, 3, num_classes=1)
    names = dict(model.named_parameters())
    assert "rnn.weight_ih" in names
    assert "rnn.weight_hh" in names
    assert "output.weight" in names
    assert "output.bias" in names

    result = model(Tensor([[[1.0, 2.0], [0.5, -1.0]]], dtype=np.float64))
    assert result.shape == (1, 1)


def test_sequence_model_learns_small_sequence_task() -> None:
    np.random.seed(1701)
    model = SequenceModel(2, 4, num_classes=1)
    sequence = Tensor(
        [[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]],
        dtype=np.float64,
    )
    target = Tensor([[1.0], [-1.0]], dtype=np.float64)
    loss_fn = MSELoss()
    optimizer = SGD(model.parameters(), lr=0.1)

    initial_loss = loss_fn(model(sequence), target).item()
    for _ in range(100):
        model.zero_grad()
        loss = loss_fn(model(sequence), target)
        loss.backward()
        optimizer.step()
    final_loss = loss_fn(model(sequence), target).item()

    assert np.isfinite(initial_loss)
    assert final_loss < initial_loss * 0.2


def test_sequence_model_validates_hidden_width_for_empty_sequence() -> None:
    model = SequenceModel(2, 3)
    empty_sequence = Tensor(np.empty((1, 0, 2), dtype=np.float64))
    wrong_hidden = Tensor(np.zeros((1, 2), dtype=np.float64))

    import pytest

    with pytest.raises(ValueError, match="hidden_size"):
        model(empty_sequence, wrong_hidden)