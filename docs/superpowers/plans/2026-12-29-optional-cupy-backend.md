# Optional CuPy Backend Implementation Plan

> **For agentic workers:** Follow this plan task-by-task. Do not stage or commit; the user wants to review the diff first.

**Goal:** Add an explicitly selected CuPy GPU backend while preserving NumPy as the default and optional dependency.

**Architecture:** `KenanMiniNN/_backend.py` owns the current array module, backend switches, per-backend random generators, and host/device conversions. Package modules use the active `xp`; switching updates already-imported package module bindings. Tensor instances stay on the backend where they were constructed.

**Tech Stack:** Python, NumPy, optional `cupy-cuda12x`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-29-cupy-backend-design.md`

## Global Constraints

- NumPy is always the initial backend and the only automatically installed runtime dependency.
- CuPy is imported lazily; selecting it without CuPy or a CUDA device raises `RuntimeError` and does not change the active backend.
- Preserve public names, signatures, defaults, dtype resolution, and NumPy seeding behavior.
- Do not use PyTorch or TensorFlow.
- Keep `tests/reference.py` NumPy-only.
- Do not stage or commit changes.

## Review Focus

- A failed backend switch must leave the previous backend active; test unavailable CuPy and device failure.
- Nested and exceptional `use_backend` contexts must restore the prior selection; test both.
- NumPy host inputs must become active-backend arrays at Tensor and data-loader boundaries; test ndarray and tuple batches.
- Public NumPy interop must not expose CuPy arrays; test `.numpy()`, `.item()`, and graphviz export.
- CuPy RNG call sites must avoid unsupported Generator methods; test sampling, dropout, and `randn` under both backends.

---

## File Structure

- `KenanMiniNN/_backend.py`: single source of truth; module reference refresh; switching, context manager, conversions, and permutation helper.
- `KenanMiniNN/_random.py` and `KenanMiniNN/factory.py`: active-backend generator, seeding, permutation, and random tensor construction.
- NumPy-using package modules in `_dtype.py`, `autograd/`, `ops/`, `nn/`, `optim/`, and `utils/`: backend-specific operations and types.
- `autograd/tensor.py`, `autograd/graphviz.py`, `utils/data/`, and affected examples: host/device boundaries.
- `tests/test_backend.py` and `tests/spec/test_numpy_only.py`: backend behavior, numerical parity, and dependency/import contract.
- `README.md`, `requirements.txt`, `docs/step/step-21.md`, and `docs/kaggle_gpu_check.md`: installation and user verification guidance.
- `examples/11_optional_cupy_backend.py`: short NumPy-vs-CuPy training timing.

### Task 1: Add Backend Selection and RNG Foundation

**Files:**
- Create: `KenanMiniNN/_backend.py`
- Modify: `KenanMiniNN/_random.py`
- Test: `tests/test_backend.py`

**Interfaces:**
- Produces `xp`, `is_gpu`, `backend_name`, `get_backend() -> str`,
  `set_backend(name: str) -> None`, `use_backend(name: str)`, and
  `import_array_module()`.
- Produces `to_host(value)` and `as_device(value)` conversion helpers.
- Produces `rng_permutation(n: int)` and active-backend `_get_rng()`.
- `set_backend` refreshes loaded `KenanMiniNN` modules' `xp` references; failed
  CuPy validation leaves all active state unchanged.

- [ ] **Step 1: Add focused backend tests**

  Assert NumPy is the initial backend; verify set/context switching, nested and
  exception restoration, conversions, and permutation output. Skip CUDA
  assertions if CuPy or a device is unavailable. Test that unavailable CuPy
  raises without changing the prior backend.

- [ ] **Step 2: Run the focused tests and confirm missing behavior**

  Run: `./torch/bin/python -m pytest -q tests/test_backend.py`
  Expected: FAIL because the backend module/API is not implemented.

- [ ] **Step 3: Implement `_backend.py` and active RNG access**

  Keep actual NumPy/CuPy modules in `xp`; validate `cupy.cuda.runtime.getDeviceCount()`
  before selection. Cache one generator per backend, reset the active one in
  `manual_seed`, and implement permutation with the module-level CuPy
  permutation function when needed.

- [ ] **Step 4: Run focused backend tests**

  Run: `./torch/bin/python -m pytest -q tests/test_backend.py`
  Expected: PASS (GPU-specific tests may skip).

### Task 2: Route Core Tensor Computation Through `xp`

**Files:**
- Modify: `KenanMiniNN/_dtype.py`, `KenanMiniNN/factory.py`,
  `KenanMiniNN/autograd/{engine,function,gradcheck,tensor}.py`,
  `KenanMiniNN/ops/{_utils,activation,arithmetic,conv,elementwise,loss,pooling,reduction,regularization,shape}.py`,
  `KenanMiniNN/nn/{init,module,parameter,utils}.py`,
  `KenanMiniNN/nn/modules/{conv,linear,normalization,rnn}.py`,
  `KenanMiniNN/optim/adam.py`, `KenanMiniNN/utils/data/sampler.py`
- Test: `tests/test_backend.py`, existing tests

**Interfaces:**
- Consumes the `xp`, conversion, and RNG interfaces from Task 1.
- All affected core numerical functions and type annotations use the active
  array module; public signatures remain unchanged.

- [ ] **Step 1: Add a cross-backend numerical parity test**

  With fixed float32 inputs and identical Linear weights, compare forward
  outputs and input/weight gradients between NumPy and CuPy using `to_host`,
  `np.allclose(rtol=1e-5, atol=1e-5)`. Skip only when CuPy/CUDA is unavailable.

- [ ] **Step 2: Run the parity test and confirm it fails before conversion**

  Run: `./torch/bin/python -m pytest -q tests/test_backend.py`
  Expected: the GPU parity case fails or skips until core operations use `xp`.

- [ ] **Step 3: Replace NumPy bindings in the listed package modules**

  Use `from KenanMiniNN._backend import xp`, change `np.` uses and NumPy types
  to `xp.`, and convert host data at Tensor construction. Do not alter
  `tests/reference.py` or existing tests.

- [ ] **Step 4: Normalize CuPy-only RNG gaps**

  Use `rng_permutation` in the CuPy sampler path, retaining the existing
  NumPy generator seam used by the unmodified sampler test. Keep
  `standard_normal()` and `random()`, which are available on both backends.

- [ ] **Step 5: Run parity and the unchanged NumPy suite**

  Run: `./torch/bin/python -m pytest -q tests/test_backend.py tests/`
  Expected: backend tests pass or skip as specified and existing tests pass.

### Task 3: Complete Host/Device Boundaries

**Files:**
- Modify: `KenanMiniNN/autograd/tensor.py`, `KenanMiniNN/autograd/graphviz.py`,
  `KenanMiniNN/utils/data/{dataset,dataloader,sampler}.py`,
  affected examples (`00_assignment_graph.py`, `01_xor_mlp.py`,
  `03_second_derivative.py`, `05_vgg_tiny.py`, `06_rnn_sequence.py`,
  `07_lstm_remember_first.py`, `08_adam.py`, `09_autograd_dot.py`,
  `self_driving_data.py`, `self_driving_training.py`, `verify_fusion.py`,
  `10_self_driving_fusion.py`)
- Keep `KenanMiniNN/autograd/graphviz.py` unchanged if it continues to serialize
  only Tensor metadata and does not coerce or serialize `.data`.
- Test: `tests/test_backend.py`, existing `tests/data/` and
  `tests/autograd/test_graphviz.py`

**Interfaces:**
- `Tensor.numpy() -> numpy.ndarray` keeps its existing signature and returns a
  host NumPy array.
- `Tensor.item()` remains a Python scalar.
- Dataset/DataLoader accept host NumPy arrays and return Tensors on the active
  backend.

- [ ] **Step 1: Add host-boundary tests**

  Assert `.numpy()` returns a NumPy array, scalar `.item()` is host-safe,
  graphviz exports without implicit array coercion, and host arrays collate to
  active-backend tensors.

- [ ] **Step 2: Implement explicit conversions at boundaries**

  Use `as_device` for accepted host input and `to_host` only for documented
  NumPy outputs, scalar/serialization/printing, and example comparisons.
  Preserve example model behavior and output metrics.

- [ ] **Step 3: Run boundary and regression tests**

  Run: `./torch/bin/python -m pytest -q tests/autograd/test_graphviz.py tests/data tests/test_backend.py`
  Expected: all tests pass, with GPU-specific skips only when unavailable.

### Task 4: Update Dependency Spec, User Docs, and GPU Example

**Files:**
- Modify: `tests/spec/test_numpy_only.py`, `requirements.txt`, `README.md`,
  `docs/step/step-21.md`
- Create: `docs/kaggle_gpu_check.md`, `examples/11_optional_cupy_backend.py`

**Interfaces:**
- Runtime import check allows only stdlib, `numpy`, `cupy`, and `KenanMiniNN`.
- Normal requirements install NumPy only; CuPy is identified as optional and
  uses the documented `cupy-cuda12x` installation path.
- Kaggle cells verify environment/device, backend selection, timed identical
  training loops, and forward-result parity.

- [ ] **Step 1: Amend the NumPy-only spec test**

  Keep the stdlib-only external import check while allowing `numpy` and
  `cupy`; validate that CuPy remains optional rather than part of normal
  installation.

- [ ] **Step 2: Add optional-backend documentation and runnable example**

  Explain NumPy default and explicit CuPy selection in the README; note the
  R1 extension in Step 21; add five Kaggle notebook cells and a small training
  timing example that reports device, backend, elapsed time, loss, and accuracy.

- [ ] **Step 3: Run the spec test and NumPy example**

  Run: `./torch/bin/python -m pytest -q tests/spec/test_numpy_only.py`
  and `./torch/bin/python -m examples.11_optional_cupy_backend`
  Expected: spec passes; example reports NumPy and CuPy results when CUDA is
  available, otherwise reports/skips GPU execution clearly.

### Task 5: Full Verification and Clean NumPy-Only Check

**Files:**
- Verify all changes; no new implementation files.

- [ ] **Step 1: Run the full suite**

  Run: `./torch/bin/python -m pytest -q`
  Expected: all 260 baseline tests plus new tests pass, with GPU-only skips
  only if CuPy or CUDA is unavailable. Report actual count and exit code.

- [ ] **Step 2: Verify a fresh NumPy-only environment**

  Create an isolated venv with NumPy and no CuPy, set `PYTHONPATH=.`, then
  import `KenanMiniNN`, run forward/backward, and execute one optimizer step.
  Expected: successful run without importing or installing CuPy.

- [ ] **Step 3: Run one existing example on each available backend**

  Run one unchanged NumPy example and one CuPy example when a device is
  present; report actual wall-clock time and accuracy.

- [ ] **Step 4: Inspect the diff and report**

  Confirm no tests/reference or docs outside scope changed, no files were
  staged, and no commit or push occurred. Provide the diff summary and test,
  environment, and timing results for user review.
