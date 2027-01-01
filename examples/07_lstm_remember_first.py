import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from KenanMiniNN import Tensor
from KenanMiniNN._backend import to_host
from KenanMiniNN.models import LSTMSequenceModel, SequenceModel
from KenanMiniNN.nn import MSELoss
from KenanMiniNN.optim import SGD


def make_dataset(
    rng: np.random.Generator,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    first_value = rng.choice(np.array([-1.0, 1.0]), size=(size, 1, 1))
    distractors = rng.uniform(-1.0, 1.0, size=(size, 19, 1))
    sequences = np.concatenate([first_value, distractors], axis=1)
    return sequences, first_value[:, 0, :].copy()


def train_and_measure_accuracy(model_type, train_data, train_targets, test_data, test_targets) -> float:
    np.random.seed(2025)
    model = model_type(input_size=1, hidden_size=8, num_classes=1)
    optimizer = SGD(model.parameters(), lr=0.1)
    loss_fn = MSELoss()
    inputs = Tensor(train_data, dtype=np.float64)
    targets = Tensor(train_targets, dtype=np.float64)

    for _ in range(200):
        model.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()

    predictions = to_host(model(Tensor(test_data, dtype=np.float64)).data)
    return float(np.mean((predictions >= 0.0) == (test_targets >= 0.0)))


def main() -> None:
    rng = np.random.default_rng(2025)
    train_data, train_targets = make_dataset(rng, 128)
    test_data, test_targets = make_dataset(rng, 64)

    lstm_accuracy = train_and_measure_accuracy(
        LSTMSequenceModel,
        train_data,
        train_targets,
        test_data,
        test_targets,
    )
    rnn_accuracy = train_and_measure_accuracy(
        SequenceModel,
        train_data,
        train_targets,
        test_data,
        test_targets,
    )

    print(f"LSTM held-out accuracy: {lstm_accuracy:.3f}")
    print(f"RNN held-out accuracy:  {rnn_accuracy:.3f}")


if __name__ == "__main__":
    main()