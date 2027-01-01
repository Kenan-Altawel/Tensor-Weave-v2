from __future__ import annotations

import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import cupy
except ImportError:
    cupy = None

from KenanMiniNN import (
    Conv2d,
    CrossEntropyLoss,
    Flatten,
    Linear,
    ReLU,
    SGD,
    Sequential,
    Tensor,
    no_grad,
)
from KenanMiniNN._backend import (
    get_backend,
    set_backend,
    to_host,
    use_backend,
)
from KenanMiniNN._random import manual_seed


SEED = 2026
UPDATES = 12
rng = np.random.default_rng(SEED)
images = rng.standard_normal((96, 1, 32, 32), dtype=np.float32)
labels = (
    images[:, 0, :16, :16].mean(axis=(1, 2)) > 0
).astype(np.int64)


def train_once(name: str) -> tuple[float, float, float]:
    with use_backend(name):
        if name == "numpy":
            np.random.seed(SEED)
        manual_seed(SEED)
        model = Sequential(
            Conv2d(1, 8, kernel_size=3, stride=2, padding=1),
            ReLU(),
            Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            ReLU(),
            Flatten(start_dim=1),
            Linear(16 * 8 * 8, 2),
        )
        inputs = Tensor(images)
        targets = Tensor(labels, dtype=np.int64)
        loss_fn = CrossEntropyLoss()
        optimizer = SGD(model.parameters(), lr=0.03)

        if name == "cupy":
            cupy.cuda.get_current_stream().synchronize()
        started = time.perf_counter()
        for _ in range(UPDATES):
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
        with no_grad():
            logits = model(inputs)
            final_loss = loss_fn(logits, targets).item()
            accuracy = (
                to_host(logits.data).argmax(axis=1) == labels
            ).mean()
        if name == "cupy":
            cupy.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter() - started
        return elapsed, float(final_loss), float(accuracy)


numpy_result = train_once("numpy")
print(
    f"backend=numpy time={numpy_result[0]:.3f}s "
    f"loss={numpy_result[1]:.5f} accuracy={numpy_result[2]:.3f}"
)

try:
    set_backend("cupy")
except RuntimeError as error:
    print(f"CuPy run unavailable: {error}")
else:
    device_name = cupy.cuda.runtime.getDeviceProperties(
        cupy.cuda.Device().id
    )["name"]
    if isinstance(device_name, bytes):
        device_name = device_name.decode()
    print(f"backend={get_backend()} device={device_name}")
    cupy_result = train_once("cupy")
    print(
        f"backend=cupy time={cupy_result[0]:.3f}s "
        f"loss={cupy_result[1]:.5f} accuracy={cupy_result[2]:.3f}"
    )
    print(f"NumPy/CuPy elapsed-time ratio: {numpy_result[0] / cupy_result[0]:.2f}x")
