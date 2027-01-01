# Tensor-Weave

**A PyTorch-inspired neural-network library built from scratch with NumPy — and an optional CuPy GPU backend.**

Tensor-Weave shows how a deep-learning framework works under the hood:
dynamic automatic differentiation, reusable neural-network modules,
optimizers, data loading, and compact CNN, VGG, RNN, and LSTM models, all
implemented by hand. The Python package is named `KenanMiniNN`.

> Tensor-Weave is an independent, limited-scope teaching implementation.
> Its API uses familiar PyTorch-style names, but it is not a replacement
> for PyTorch.

## At a glance

| | |
|---|---|
| **Autograd** | Define-by-run dynamic graphs, iterative reverse-mode backward, gradient accumulation, `no_grad`, higher-order gradients with `create_graph=True` |
| **Layers** | Linear, Conv2d, max/average pooling, BatchNorm2d, Dropout, activations, losses, and a multimodal FusionLayer |
| **Models** | Sequential / ModuleList containers, configurable VGG, RNNCell and LSTMCell sequence wrappers |
| **Training** | SGD with momentum, Adam, datasets, samplers, and a DataLoader |
| **Backends** | NumPy on CPU by default; optional CuPy on an NVIDIA GPU |
| **Extras** | Autograd graph export to Graphviz DOT, reproducible seeding with `manual_seed()` |

## Demo result: self-driving steering classification

Three models were trained with KenanMiniNN on a Tesla T4 GPU (Kaggle notebook
"first training") to classify steering direction — left, straight, or right —
from camera images and vehicle sensors. Training used horizontal-flip
augmentation and left/right side cameras with a ±0.2 steering correction,
giving 8,616 training samples. The test set was left untouched and uses the
center camera only.

| Model | Test balanced accuracy |
|---|---|
| **Fusion (image + sensors)** | **0.748** |
| Image-only (CNN) | 0.705 |
| Sensor-only (LSTM) | 0.780 |
| Always-straight baseline | 0.333 |

Balanced accuracy is the meaningful number here because most of the test set
is "straight": a model that always predicts straight scores 0.849 accuracy
but only 0.333 balanced accuracy. The sensor-only model is strong because
recent steering history is itself highly predictive of the current steering
class. The fusion model remains the main model because it also uses the
camera image, like a real driver.

## Install

From the repository root, create and activate a virtual environment, then
install the runtime and development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

NumPy is the only required runtime dependency. Pytest is only needed to run
the tests, and CuPy is optional for GPU runs.

## Quick start

```python
import numpy as np

from KenanMiniNN import (
    CrossEntropyLoss,
    Linear,
    ReLU,
    SGD,
    Sequential,
    Tensor,
    no_grad,
)

model = Sequential(
    Linear(2, 4),
    ReLU(),
    Linear(4, 2),
)

loss_fn = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9)

inputs = Tensor([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
labels = Tensor([0, 1], dtype=np.int64)

model.train()
for _ in range(100):
    optimizer.zero_grad()
    logits = model(inputs)
    loss = loss_fn(logits, labels)
    loss.backward()
    optimizer.step()

print("last loss:", loss.item())

model.eval()
with no_grad():
    predictions = model(inputs)
print("predictions:", predictions.data)
```

`Module.train()` and `Module.eval()` set layer behavior; `no_grad()`
separately controls whether operations build an autograd graph.

## Optional GPU backend

NumPy is always the default and remains the only dependency installed by
`requirements.txt`. To use a CUDA 12 GPU, install the matching optional CuPy
package separately:

```bash
python -m pip install cupy-cuda12x
```

Select the backend explicitly; importing the package never enables the GPU:

```python
from KenanMiniNN import get_backend, set_backend
from KenanMiniNN._backend import use_backend

print(get_backend())  # "numpy"

set_backend("cupy")
print(get_backend())  # "cupy"

with use_backend("numpy"):
    # This block uses CPU NumPy arrays.
    ...
```

CuPy selection raises a clear `RuntimeError` if CuPy or a CUDA device is
unavailable. Tensors remain on the backend where they were created, so select
a backend before constructing the model and its inputs.

`manual_seed(seed)` makes random draws reproducible within the active
backend, including module initialization. NumPy and CuPy use different
random-number streams, so equal seeds do not guarantee identical initial
weights or training metrics across backends.

## How it is organized

```mermaid
flowchart LR
    A["Tensor + autograd engine"] --> B["Ops and derivatives"]
    B --> C["nn: modules, layers, losses"]
    C --> D["Models: VGG, RNN/LSTM, Fusion"]
    E["Backend: NumPy (CPU) or CuPy (GPU)"] -.-> A
    F["Optimizers + DataLoader"] -.-> C
```

```text
KenanMiniNN/
├── autograd/       Tensor, Function, gradient modes, backward engine,
│                   and DOT export
├── ops/            NumPy/CuPy operations and their derivatives
├── nn/             Parameters, modules, layers, containers, and losses
├── models/         VGG and sequence-model compositions
├── optim/          Optimizer base, SGD, and Adam
└── utils/data/     Dataset, samplers, and DataLoader

tests/              Unit, integration, and assignment-requirement tests
examples/           Runnable demonstrations
docs/               API map, architecture, and discussion preparation
```

The dependency direction is from low-level autograd and operations toward
`nn` and composed models. Optimizers and data utilities operate on core
objects rather than depending on model implementations. See
[ARCHITECTURE.md](docs/ARCHITECTURE.md) for responsibilities and boundaries.

## Run the tests and examples

Run the complete test suite from the repository root:

```bash
python -m pytest -q
```

Run any example with the project root on `PYTHONPATH`:

```bash
PYTHONPATH=. python examples/01_xor_mlp.py
PYTHONPATH=. python examples/10_self_driving_fusion.py
PYTHONPATH=. python examples/11_optional_cupy_backend.py
```

In PowerShell, set the path once with `$env:PYTHONPATH = "."`, then run the
same `python examples/<script>.py` commands.

| Example | Demonstrates |
|---|---|
| `00_assignment_graph.py` | Forward value and gradients for the assignment expression |
| `01_xor_mlp.py` | End-to-end MLP training with SGD |
| `02_dataloader_demo.py` | TensorDataset batches and per-iteration shuffling |
| `03_second_derivative.py` | Higher-order differentiation with `create_graph=True` |
| `04_cnn_lines.py` | NCHW Conv2d classification model shape |
| `05_vgg_tiny.py` | VGG-style forward and backward pass |
| `06_rnn_sequence.py` | RNNCell unrolled over a batch-first sequence |
| `07_lstm_remember_first.py` | LSTM and RNN comparison on a sequence-memory task |
| `08_adam.py` | Parameter optimization using Adam |
| `09_autograd_dot.py` | Adam training and export of a live autograd graph to DOT |
| `10_self_driving_fusion.py` | CNN/LSTM multimodal fusion against image-only and sensor-only baselines |
| `11_optional_cupy_backend.py` | Selecting the optional CuPy GPU backend |

Note: example `10` uses seeded synthetic cues because no real dataset is
bundled with the repository; it demonstrates the training and comparison
workflow. The demo results above come from the separate Kaggle training run.

## Public API

The main imports are exposed from `KenanMiniNN`, for example: `Tensor`,
`Linear`, `Conv2d`, `BatchNorm2d`, `Dropout`, `VGG`, `RNNCell`, `LSTMCell`,
`FusionLayer`, `SGD`, `Adam`, `DataLoader`, `no_grad`, `make_dot`, and
`save_dot`. `VGG`, `VGGBlock`, `SequenceModel`, and `LSTMSequenceModel` are
imported from `KenanMiniNN.models`.

The complete PyTorch-style name to Tensor-Weave name and implementation map
is in [API_MAPPING.md](docs/API_MAPPING.md). Similar names do not imply
complete PyTorch API or behavioral compatibility.

## Scope and known limits

Tensor-Weave is a teaching project with a deliberately bounded API:

- It targets NumPy CPU arrays by default, with an optional CuPy GPU backend.
  It does not implement distributed training or the full PyTorch surface,
  and tensors stay on the backend where they were created — there is no
  automatic CPU/GPU transfer API yet.
- Adam uses the standard `lr=0.001`, `betas=(0.9, 0.999)`, and `eps=1e-8`
  defaults and does not implement weight decay.
- `state_dict()` and `load_state_dict()` copy module parameters and buffers
  in memory; they do not provide a file serialization format yet.
- Sequence wrappers unroll the included recurrent cells over time; they are
  intentionally smaller than full framework RNN/LSTM modules.
- Graph export writes Graphviz DOT text with `make_dot(tensor)` /
  `save_dot(tensor, path)`. Export before a non-retained backward pass,
  which releases saved inputs. Graphviz itself is an optional external CLI;
  Tensor-Weave has no Graphviz runtime dependency.

See [QA_DEFENSE.md](docs/QA_DEFENSE.md) for the project walkthrough, design
rationale, and oral-discussion questions.

## Author

Built by **Kenan Altawel** as a neural-networks course project at Damascus
University, Faculty of Informatics Engineering.
