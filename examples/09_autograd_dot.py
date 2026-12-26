from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from KenanMiniNN import (
    Adam,
    Linear,
    MSELoss,
    ReLU,
    Sequential,
    Tensor,
    make_dot,
    no_grad,
    save_dot,
)


np.random.seed(42)
model = Sequential(
    Linear(2, 4),
    ReLU(),
    Linear(4, 1),
)
inputs = Tensor(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
)
targets = Tensor([[0.0], [1.0], [1.0], [2.0]])
loss_fn = MSELoss()
optimizer = Adam(model.parameters(), lr=0.03)

initial_loss = loss_fn(model(inputs), targets).item()
for step in range(100):
    optimizer.zero_grad()
    predictions = model(inputs)
    loss = loss_fn(predictions, targets)

    if step == 0:
        dot_graph = make_dot(loss)
        print("DOT graph for the first training loss:")
        print(dot_graph)
        with TemporaryDirectory() as temporary_directory:
            dot_path = save_dot(
                loss,
                Path(temporary_directory) / "training_graph.dot",
            )
            print("Wrote DOT file:", dot_path.name)

    loss.backward()
    optimizer.step()

with no_grad():
    final_loss = loss_fn(model(inputs), targets).item()

print("initial loss:", initial_loss)
print("final loss:", final_loss)
