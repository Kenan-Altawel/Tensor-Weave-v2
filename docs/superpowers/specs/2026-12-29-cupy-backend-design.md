# Optional CuPy Backend Design

## Intent

Add an opt-in CuPy GPU array backend to Tensor-Weave while preserving NumPy as
the default and only required runtime dependency. The change lets existing
models run on a CUDA device without requiring CuPy on CPU-only installations.

## Goals

- Keep all current behavior and public names, signatures, defaults, and dtype
  resolution unchanged with NumPy selected.
- Provide one backend API: `xp`, `is_gpu`, `backend_name`, `get_backend()`,
  `set_backend(name)`, `use_backend(name)`, `import_array_module()`,
  `to_host(value)`, `as_device(value)`, and `rng_permutation(n)`.
- Make switching reliable for library modules that import `xp` directly by
  refreshing their `xp` globals whenever the active backend changes.
- Keep user-provided host data usable with either backend; return host arrays
  only at existing public NumPy interop boundaries.
- Cover switching, conversions, RNG behavior, GPU availability, and a
  forward/backward numerical comparison in tests.
- Document optional installation and provide runnable GPU/Kaggle checks.

## Non-goals

- Do not change defaults or results of existing examples.
- Do not add PyTorch, TensorFlow, automatic GPU selection, or a hard CuPy
  dependency.
- Do not change tests outside the approved NumPy-only runtime spec, or change
  public function signatures.
- Do not push, stage, or commit this work.

## Constraints

- NumPy is always the initial backend. CuPy is imported lazily and selected
  only on explicit request.
- Selecting CuPy validates importability and CUDA device availability and
  reports a clear `RuntimeError` without leaving the backend partially
  switched.
- CuPy arrays must be copied to host with `.get()` and never passed through
  `numpy.asarray`; host inputs are moved with `cupy.asarray`.
- CuPy's generator does not provide `permutation()` or `normal()`. Permutation
  uses a backend-aware helper; random APIs used internally must be compatible
  with each backend while retaining NumPy seeding behavior.
- `tests/reference.py` remains NumPy-only, including its `np.nditer` use.

## Approaches

1. **Active module plus refreshed package bindings (selected).** Keep `_backend.xp`
   as the actual NumPy or CuPy module. Since `from _backend import xp` captures
   a reference, `set_backend` refreshes loaded `KenanMiniNN` modules' `xp`
   globals. This satisfies the requested actual-module API and allows
   `use_backend` to switch and restore it.
2. **Stable proxy/facade.** Every internal `xp` reference would be a proxy that
   forwards operations to the active array module. This avoids refreshing
   modules, but `xp` would not be the NumPy/CuPy module itself and dtype/type
   checks would rely on a facade, contrary to the specified API.

## Design

`KenanMiniNN/_backend.py` owns backend selection and conversion. The initial
state is NumPy. The optional CuPy import occurs only when requested. A failed
CuPy selection leaves NumPy active. The context manager saves and restores the
prior backend. The API is:

- `xp`: the actual active NumPy or CuPy module.
- `is_gpu`: whether CuPy is active; `backend_name`: `"numpy"` or `"cupy"`.
- `get_backend()`: returns the active backend name as a string.
- `set_backend(name)`: selects a backend and returns `None`; invalid names and
  unavailable CuPy raise clear `ValueError`/`RuntimeError` errors.
- `use_backend(name)`: context manager yielding the selected backend name and
  restoring the previous backend, including on exceptions.
- `import_array_module()`: returns the active NumPy or CuPy module.
- `to_host(value)`: returns NumPy data, using `.get()` for CuPy arrays.
- `as_device(value)`: returns the value as an array on the active backend.
- `rng_permutation(n)`: returns a permutation from the active backend's RNG.

The cached NumPy generator is preserved while switching away and back; calling
`manual_seed(seed)` resets the active backend's generator. CuPy uses
`cupy-cuda12x` for the documented Kaggle/CUDA 12 workflow. CuPy is opt-in and
is not installed by the normal runtime requirements.

All NumPy array operations and type/dtype references in the package use
`xp`. Tensor construction, dataset/data-loader inputs, and other accepted
host-array boundaries use `as_device`. Tensor `.numpy()` remains the explicit
host-array boundary and uses `to_host`; scalar `.item()` remains a Python
scalar. Graphviz rendering and examples that inspect or print tensor data
convert through `to_host` where host semantics are required.

Tensors remain on the backend where they were constructed. Switching the
active backend does not migrate existing tensors or model parameters; construct
or load model data while the desired backend is active, and use explicit
host/device conversion when moving values between backends.

The package RNG is created from the selected backend. NumPy's generator and
manual-seed behavior remain unchanged. `rng_permutation` provides a common
permutation operation and data samplers use it. Other backend-specific random
calls are normalized at their call sites without changing the NumPy path.

## Planned file list

- **Backend and core computation:** `KenanMiniNN/_backend.py`,
  `KenanMiniNN/_dtype.py`, `KenanMiniNN/_random.py`,
  `KenanMiniNN/factory.py`, `KenanMiniNN/autograd/{engine,function,gradcheck,tensor}.py`,
  `KenanMiniNN/ops/{_utils,activation,arithmetic,conv,elementwise,loss,pooling,reduction,regularization,shape}.py`,
  `KenanMiniNN/nn/{init,module,parameter,utils}.py`,
  `KenanMiniNN/nn/modules/{conv,linear,normalization,rnn}.py`, and
  `KenanMiniNN/optim/adam.py`.
- **Interop and ingestion:** `KenanMiniNN/autograd/tensor.py`,
  `KenanMiniNN/autograd/graphviz.py`, `KenanMiniNN/utils/data/dataset.py`,
  `KenanMiniNN/utils/data/dataloader.py`,
  `KenanMiniNN/utils/data/sampler.py`, and example code that directly
  constructs, compares, serializes, or prints tensor data (including
  `examples/00_assignment_graph.py`, `examples/07_lstm_remember_first.py`,
  `examples/09_autograd_dot.py`, `examples/verify_fusion.py`, and
  `examples/10_self_driving_fusion.py` as confirmed by code search).
- **Tests:** amend `tests/spec/test_numpy_only.py`; add focused backend tests
  for default/switch/context/failure, conversion, permutation, and GPU
  forward/backward equivalence.
- **Docs and dependency metadata:** `requirements.txt` (retain NumPy as the
  only automatically installed requirement and identify CuPy as optional),
  `README.md`,
  `docs/step/step-21.md`, and `docs/kaggle_gpu_check.md`.
- **Example:** add `examples/11_optional_cupy_backend.py` to compare a short,
  repeatable training run on NumPy and CuPy.

## Validation

- Run the complete test suite using the supplied project venv and report its
  actual test count and exit code.
- Create a fresh NumPy-only venv and verify import, forward/backward, and an
  optimizer step with `PYTHONPATH=.`.
- Run one NumPy example and, if a CUDA device is present, one CuPy example;
  report actual elapsed times and accuracy.
- Keep GPU-only tests skipped when CuPy or a CUDA device is unavailable.
- Do not stage or commit; report the final diff summary for review.

## Builder decisions

Exact implementation details not affecting the API or behavior—including
which compatible CuPy random primitive replaces unavailable generator
methods—are left to the implementation, with NumPy behavior preserved.
