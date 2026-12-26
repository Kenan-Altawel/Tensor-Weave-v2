import numpy as np
import pytest

from KenanMiniNN import Tensor
from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.models import LSTMSequenceModel, SequenceModel
from KenanMiniNN.nn import MSELoss
from KenanMiniNN.optim import SGD


def test_lstm_sequence_model_outputs_and_registers_nested_parameters() -> None:
    model = LSTMSequenceModel(2, 3, num_classes=2)
    sequence = Tensor(np.ones((4, 5, 2), dtype=np.float64), dtype=np.float64)

    output = model(sequence)

    assert output.shape == (4, 2)
    names = set(dict(model.named_parameters()))
    assert {
        "lstm.weight_ih",
        "lstm.weight_hh",
        "lstm.bias_ih",
        "lstm.bias_hh",
        "output.weight",
        "output.bias",
    } <= names


def test_lstm_sequence_model_accepts_zero_batch_and_rejects_empty_time() -> None:
    model = LSTMSequenceModel(2, 3, num_classes=2)
    empty_batch = Tensor(np.empty((0, 4, 2), dtype=np.float64), dtype=np.float64)

    assert model(empty_batch).shape == (0, 2)

    empty_time = Tensor(np.empty((2, 0, 2), dtype=np.float64), dtype=np.float64)
    with pytest.raises(ValueError, match="time"):
        model(empty_time)


@pytest.mark.parametrize(
    "sequence,hx",
    [
        (Tensor([1.0, 2.0]), None),
        (Tensor(np.ones((2, 3, 4))), None),
        (
            Tensor(np.ones((2, 3, 2))),
            (Tensor(np.zeros((2, 3))),),
        ),
        (
            Tensor(np.ones((2, 3, 2))),
            (Tensor(np.zeros((1, 3))), Tensor(np.zeros((1, 3)))),
        ),
        (
            Tensor(np.ones((2, 3, 2))),
            (Tensor(np.zeros((2, 4))), Tensor(np.zeros((2, 3)))),
        ),
        (
            Tensor(np.ones((2, 3, 2))),
            (Tensor(np.zeros((2, 3))), Tensor(np.zeros((2, 4)))),
        ),
    ],
)
def test_lstm_sequence_model_validates_sequence_and_state(
    sequence: Tensor,
    hx: tuple[Tensor, ...] | None,
) -> None:
    model = LSTMSequenceModel(2, 3)
    with pytest.raises(ValueError):
        model(sequence, hx)


def test_lstm_sequence_model_full_sequence_gradcheck() -> None:
    model = LSTMSequenceModel(1, 1)
    original_lstm = (
        model.lstm.weight_ih,
        model.lstm.weight_hh,
        model.lstm.bias_ih,
        model.lstm.bias_hh,
    )
    original_output = (model.output.weight, model.output.bias)

    def checked(
        sequence,
        h0,
        c0,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        output_weight,
        output_bias,
    ):
        model.lstm.weight_ih = weight_ih
        model.lstm.weight_hh = weight_hh
        model.lstm.bias_ih = bias_ih
        model.lstm.bias_hh = bias_hh
        model.output.weight = output_weight
        model.output.bias = output_bias
        return model(sequence, (h0, c0)).sum()

    try:
        assert gradcheck(
            checked,
            [
                Tensor([[[0.2], [-0.1], [0.3], [0.4]]], dtype=np.float64),
                Tensor([[0.1]], dtype=np.float64),
                Tensor([[-0.2]], dtype=np.float64),
                Tensor([[0.1], [0.2], [-0.1], [0.05]], dtype=np.float64),
                Tensor([[0.04], [-0.03], [0.02], [0.01]], dtype=np.float64),
                Tensor([0.01, -0.02, 0.03, -0.01], dtype=np.float64),
                Tensor([-0.02, 0.01, 0.0, 0.03], dtype=np.float64),
                Tensor([[0.5]], dtype=np.float64),
                Tensor([0.1], dtype=np.float64),
            ],
        )
    finally:
        (
            model.lstm.weight_ih,
            model.lstm.weight_hh,
            model.lstm.bias_ih,
            model.lstm.bias_hh,
        ) = original_lstm
        model.output.weight, model.output.bias = original_output


def test_lstm_sequence_model_backpropagates_through_25_steps() -> None:
    rng = np.random.default_rng(2025)
    model = LSTMSequenceModel(3, 4)
    sequence = Tensor(
        rng.normal(size=(2, 25, 3)),
        dtype=np.float64,
        requires_grad=True,
    )

    model(sequence).sum().backward()

    assert sequence.grad is not None
    assert np.isfinite(sequence.grad.data).all()
    parameters = dict(model.named_parameters())
    for parameter in parameters.values():
        assert parameter.grad is not None
        assert np.isfinite(parameter.grad.data).all()
    assert np.linalg.norm(parameters["lstm.weight_ih"].grad.data) > 0.0
    assert np.linalg.norm(parameters["lstm.weight_hh"].grad.data) > 0.0


def test_lstm_remembers_first_value_better_than_rnn() -> None:
    rng = np.random.default_rng(2025)

    def make_data(size: int) -> tuple[np.ndarray, np.ndarray]:
        marker = rng.choice(np.array([-1.0, 1.0]), size=(size, 1, 1))
        distractors = rng.uniform(-1.0, 1.0, size=(size, 19, 1))
        return (
            np.concatenate([marker, distractors], axis=1),
            marker[:, 0, :].copy(),
        )

    train_data, train_targets = make_data(128)
    test_data, test_targets = make_data(64)
    loss_fn = MSELoss()

    def train_and_score(model_type):
        np.random.seed(2025)
        model = model_type(input_size=1, hidden_size=8, num_classes=1)
        optimizer = SGD(model.parameters(), lr=0.1)
        inputs = Tensor(train_data, dtype=np.float64)
        targets = Tensor(train_targets, dtype=np.float64)
        for _ in range(200):
            model.zero_grad()
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()

        predictions = model(Tensor(test_data, dtype=np.float64)).data
        return float(np.mean((predictions >= 0.0) == (test_targets >= 0.0)))

    lstm_accuracy = train_and_score(LSTMSequenceModel)
    rnn_accuracy = train_and_score(SequenceModel)

    assert lstm_accuracy >= 0.8
    assert lstm_accuracy > rnn_accuracy