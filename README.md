Tensor-Weave
Tensor-Weave is a small educational neural-network library implemented with
NumPy and an optional CuPy GPU backend. It demonstrates dynamic automatic
differentiation, reusable neural-network modules, optimizers, data loading,
and compact CNN/VGG/RNN/LSTM models.
Its API uses familiar PyTorch-style names, but it is an independent,
limited-scope implementation—not a replacement for PyTorch.
The Python package is named KenanMiniNN.
Features
NumPy-backed Tensor objects by default, with optional CuPy arrays, and an
  iterative reverse-mode autograd engine.
Gradient accumulation, graph release/retention, no_grad, and
  higher-order gradients with create_graph=True.
Registered Parameters and nested Modules, including Sequential,
  ModuleList, buffers, and recursive train/eval modes.
Linear and convolutional layers; max/average pooling; activations and
  losses; BatchNorm2d and Dropout; and a differentiable multimodal
  FusionLayer.
SGD with momentum and Adam; dependency-free autograd graph export to
  Graphviz DOT; datasets and data loaders; configurable VGG and sequence
  wrappers for RNNCell and LSTMCell.
NumPy as the default runtime backend, with an optional CuPy GPU backend.
  Pytest is used for development tests.
Self-driving demo results
Three models were trained with KenanMiniNN on a Tesla T4 GPU (Kaggle notebook
"first training") to classify steering direction (left / straight / right)
from camera images and vehicle sensors. Training used horizontal-flip
augmentation and left/right side cameras with a ±0.2 steering correction,
giving 8,616 training samples. The test set was left untouched and uses the
center camera only.
Model
Test balanced accuracy
Fusion (image + sensors)
0.748
Image-only (CNN)
0.705
Sensor-only (LSTM)
0.780
Always-straight baseline
0.333
Balanced accuracy is the meaningful number here because most of the test set
is "straight": a model that always predicts straight scores 0.849 accuracy
but only 0.333 balanced accuracy. The sensor-only model is strong because
recent steering history is itself highly predictive of the current steering
class; the fusion model remains the main model because it also uses the
camera image, like a real driver.
Install
From the repository root, create and activate a virtual environment, then
install the runtime and development dependencies:
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
On Windows PowerShell, activate with .venv\Scripts\Activate.ps1 instead.
The library runtime dependency is NumPy; pytest is only needed to run tests.
Optional GPU backend
NumPy is always the default and remains the only dependency installed by
requirements.txt. To use a CUDA 12 GPU, install the matching optional CuPy
package separately:
python -m pip install cupy-cuda12x
Select the backend explicitly; importing the package never enables the GPU:
from KenanMiniNN import get_backend, set_backend
from KenanMiniNN._backend import use_backend

print(get_backend())  # "numpy"

set_backend("cupy")
print(get_backend())  # "cupy"

with use_backend("numpy"):
    # This block uses CPU NumPy arrays.
    ...
CuPy selection raises a clear RuntimeError if CuPy or a CUDA device is
unavailable. Tensors remain on the backend where they were created; select a
backend before constructing the model and its inputs.
manual_seed(seed) makes random draws reproducible within the active
backend, including module initialization. NumPy and CuPy use different
random-number streams, so equal seeds do not guarantee identical initial
weights or training metrics across backends.
Quick start
This example runs one small classification model through a training loop:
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
Module.train() and Module.eval() set layer behavior; no_grad()
separately controls whether operations build an autograd graph.
Run tests and examples
Run the complete test suite from the repository root:
python -m pytest -q
The scripts in examples/ can be run from the repository root with the
project root on PYTHONPATH:
PYTHONPATH=. python examples/00_assignment_graph.py
PYTHONPATH=. python examples/01_xor_mlp.py
PYTHONPATH=. python examples/02_dataloader_demo.py
PYTHONPATH=. python examples/03_second_derivative.py
PYTHONPATH=. python examples/04_cnn_lines.py
PYTHONPATH=. python examples/05_vgg_tiny.py
PYTHONPATH=. python examples/06_rnn_sequence.py
PYTHONPATH=. python examples/07_lstm_remember_first.py
PYTHONPATH=. python examples/08_adam.py
PYTHONPATH=. python examples/09_autograd_dot.py
PYTHONPATH=. python examples/10_self_driving_fusion.py
PYTHONPATH=. python examples/11_optional_cupy_backend.py
In PowerShell, set the path once with $env:PYTHONPATH = ".", then run the
same python examples/<script>.py commands.
Example
Demonstrates
00_assignment_graph.py
Forward value and gradients for the assignment expression
01_xor_mlp.py
End-to-end MLP training with SGD
02_dataloader_demo.py
TensorDataset batches and per-iteration shuffling
03_second_derivative.py
Higher-order differentiation with create_graph=True
04_cnn_lines.py
NCHW Conv2d classification model shape
05_vgg_tiny.py
VGG-style forward and backward pass
06_rnn_sequence.py
RNNCell unrolled over a batch-first sequence
07_lstm_remember_first.py
LSTM and RNN comparison on a sequence-memory task
08_adam.py
Parameter optimization using Adam
09_autograd_dot.py
Adam training and export of a live autograd graph to DOT
10_self_driving_fusion.py
CNN/LSTM multimodal fusion against image-only and sensor-only baselines
11_optional_cupy_backend.py
Selecting the optional CuPy GPU backend
Project structure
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
The dependency direction is from low-level autograd and operations toward
nn and composed models. Optimizers and data utilities operate on core
objects rather than depending on model implementations. See
docs/ARCHITECTURE.md for responsibilities and boundaries.
Public API mapping
The main imports are exposed from KenanMiniNN, for example: Tensor,
Linear, Conv2d, BatchNorm2d, Dropout, VGG, RNNCell, LSTMCell,
FusionLayer, SGD, Adam, DataLoader, no_grad, make_dot, and
save_dot. VGG, VGGBlock, SequenceModel, and LSTMSequenceModel are
imported from KenanMiniNN.models.
The complete PyTorch-style name to Tensor-Weave name and implementation map
is in docs/API_MAPPING.md. Similar names do not imply complete PyTorch API
or behavioral compatibility.
Reproducibility
manual_seed() resets the package factory generator used by functions such
as randn() and also covers module initialization within the active backend.
NumPy and CuPy use different random-number streams, so equal seeds do not
guarantee identical results across backends.
Scope and known limits
This is a teaching project with a deliberately bounded API, not a drop-in
  PyTorch implementation. It targets NumPy CPU arrays by default, with an
  optional CuPy GPU backend; it does not implement distributed training or
  the full PyTorch surface. Tensors stay on the backend where they were
  created—there is no automatic CPU/GPU transfer API.
Adam uses the standard lr=0.001, betas=(0.9, 0.999), and eps=1e-8
  defaults and does not implement weight decay. Graph export is an optional
  feature: make_dot(tensor) returns DOT text and save_dot(tensor, path)
  writes it as UTF-8. Export the graph before a non-retained backward pass,
  which releases saved inputs. Graphviz is an optional external CLI for
  rendering DOT files; Tensor-Weave does not invoke it and has no Graphviz
  runtime dependency. If installed, render an exported file with
  dot -Tpng graph.dot -o graph.png.
state_dict() and load_state_dict() copy module parameters and buffers
  in memory. They do not provide a file serialization format.
Sequence wrappers unroll the included recurrent cells over time; they are
  intentionally smaller than full framework RNN/LSTM modules.
See docs/QA_DEFENSE.md for the project walkthrough, design rationale, and
oral-discussion questions.