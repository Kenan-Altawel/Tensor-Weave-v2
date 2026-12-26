from __future__ import annotations

from KenanMiniNN.autograd.grad_mode import no_grad
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn import CrossEntropyLoss, Module
from KenanMiniNN.optim import Adam


def train_full_batch(
    model: Module,
    model_inputs: tuple[Tensor, ...],
    labels: Tensor,
    *,
    updates: int,
    learning_rate: float,
) -> None:
    optimizer = Adam(model.parameters(), lr=learning_rate)
    loss_fn = CrossEntropyLoss()
    model.train()

    for _ in range(updates):
        optimizer.zero_grad()
        loss = loss_fn(model(*model_inputs), labels)
        loss.backward()
        optimizer.step()


def evaluate_model(
    model: Module,
    model_inputs: tuple[Tensor, ...],
    labels: Tensor,
) -> tuple[float, float]:
    with no_grad():
        logits = model(*model_inputs)
        loss = CrossEntropyLoss()(logits, labels).item()
    accuracy = (logits.data.argmax(axis=1) == labels.data).mean()
    return float(loss), float(accuracy)
