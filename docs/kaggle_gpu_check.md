# Kaggle GPU verification

Run these cells from top to bottom in a Kaggle notebook with the repository
root as the notebook's working directory. Kaggle usually has CuPy preinstalled.
If it does not, the first cell installs the CUDA 12 package. With the NumPy
backend the library runs on the CPU even inside a GPU session, so the GPU stays
idle; only the CuPy backend uses it.

## Cell 1 — environment and devices

```python
import importlib.util

if importlib.util.find_spec("cupy") is None:
    !pip install cupy-cuda12x

!nvidia-smi

import cupy

print("CuPy:", cupy.__version__)
device_count = cupy.cuda.runtime.getDeviceCount()
print("CUDA device count:", device_count)
for index in range(device_count):
    properties = cupy.cuda.runtime.getDeviceProperties(index)
    name = properties.get("name", properties.get(b"name"))
    if isinstance(name, bytes):
        name = name.decode()
    print(f"device {index}: {name}")
```

## Cell 2 — select CuPy

```python
import cupy

from KenanMiniNN._backend import get_backend, set_backend

print("initial backend:", get_backend())
set_backend("cupy")
device = cupy.cuda.Device()
properties = cupy.cuda.runtime.getDeviceProperties(device.id)
device_name = properties.get("name", properties.get(b"name"))
if isinstance(device_name, bytes):
    device_name = device_name.decode()
print("active backend:", get_backend())
print("active device:", device.id, device_name)
```

## Cell 3 — same training loop on CPU and GPU

```python
import time

import numpy as np
import cupy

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
from KenanMiniNN._backend import as_device, to_host, use_backend
from KenanMiniNN._random import manual_seed

SEED = 2026
UPDATES = 12
rng = np.random.default_rng(SEED)
images = rng.standard_normal((96, 1, 32, 32), dtype=np.float32)
labels = (
    images[:, 0, :16, :16].mean(axis=(1, 2)) > 0
).astype(np.int64)


def train_once(name):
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
        return (
            time.perf_counter() - started,
            float(final_loss),
            float(accuracy),
        )


numpy_result = train_once("numpy")
cupy_result = train_once("cupy")
for name, result in (("numpy", numpy_result), ("cupy", cupy_result)):
    print(
        f"backend={name} wall_seconds={result[0]:.3f} "
        f"final_loss={result[1]:.5f} final_accuracy={result[2]:.3f}"
    )
print(f"NumPy/CuPy time ratio: {numpy_result[0] / cupy_result[0]:.2f}x")
```

## Cell 4 — forward correctness with identical weights

```python
import numpy as np

from KenanMiniNN import Linear, Tensor
from KenanMiniNN._backend import as_device, to_host, use_backend

inputs = np.array(
    [[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]],
    dtype=np.float32,
)
weights = np.array(
    [[0.1, -0.2, 0.3], [0.4, 0.05, -0.1]],
    dtype=np.float32,
)
bias = np.array([0.2, -0.3], dtype=np.float32)

with use_backend("numpy"):
    numpy_model = Linear(3, 2)
    numpy_model.weight.data[...] = as_device(weights)
    numpy_model.bias.data[...] = as_device(bias)
    numpy_output = to_host(numpy_model(Tensor(inputs)).data).copy()

with use_backend("cupy"):
    cupy_model = Linear(3, 2)
    cupy_model.weight.data[...] = as_device(weights)
    cupy_model.bias.data[...] = as_device(bias)
    cupy_output = to_host(cupy_model(Tensor(inputs)).data)

max_abs_difference = np.max(np.abs(numpy_output - cupy_output))
print("max abs difference:", float(max_abs_difference))
print("allclose:", np.allclose(numpy_output, cupy_output, rtol=1e-5, atol=1e-5))
```

## Cell 5 — restore the default

```python
from KenanMiniNN._backend import set_backend

set_backend("numpy")
print("backend restored:", get_backend())
```
