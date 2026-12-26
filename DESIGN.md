# MiniNN Design Decisions

This log records the plan's D1–D20 design choices against the implementation
that exists now. It distinguishes implemented decisions from plan details that
are not currently implemented; see `docs/API_MAPPING.md` for the public API
scope.

## Step 03: Tensor foundation

- Chose a regular NumPy-backed `Tensor` wrapper rather than an `ndarray`
  subclass, keeping `.data` and autograd metadata explicit.
- Default floating inputs to `float32`, integers to `int64`, and respect an
  explicit dtype; copy input data to avoid accidental alias mutation.
- Store gradients as `Tensor` objects. `create_graph=True` keeps gradient
  calculations differentiable; ordinary gradients are detached.

## Decisions D1–D20

| ID | Current choice and rationale |
|---|---|
| D1 | **Lazy operator imports from Tensor methods**, rather than injecting operators from `ops.__init__`. This avoids a module-level Tensor/ops cycle and supports direct package imports. This is a documented implementation deviation from the plan's default injection choice. |
| D2 | Gradients are `Tensor`s. With `create_graph=True`, gradient addition remains differentiable; otherwise gradients are detached from the backward graph. |
| D3 | A `Function` strongly saves its input tensors and weakly references its output tensors. The output points to its creator, avoiding a strong reference cycle. |
| D4 | The backward engine uses an iterative depth-first traversal and post-order stack, avoiding Python recursion limits on deep graphs. |
| D5 | A normal backward pass releases saved Function inputs. Attempting backward through a released graph raises a clear `RuntimeError`; `retain_graph=True` preserves it. |
| D6 | The engine accumulates leaf gradients and does not retain intermediate gradients by default. An intermediate-gradient retention API is not part of the documented public surface. |
| D7 | Floating inputs default to `float32`, integer inputs to `int64`, and explicit dtypes are honored; gradcheck can request `float64`. |
| D8 | `Tensor` has high NumPy array priority and identity hashing so it can be used as a graph key. The plan's special comparison behavior (`==` and `<` returning raw tensors) is not implemented as a promised API. |
| D9 | Parameters and child modules are stored in insertion-ordered dictionaries, preserving stable traversal and parameter naming. |
| D10 | Non-trainable module state such as BatchNorm running statistics is registered as buffers and included in `state_dict()`, not in `parameters()`. |
| D11 | `ModuleList` and `Sequential` register children using the normal module assignment path, so nested registration and mode propagation are shared with other modules. |
| D12 | Cross-entropy is a fused, numerically stabilized operation with a direct softmax-minus-one-hot gradient, avoiding a separate unstable probability/log calculation. |
| D13 | BatchNorm2d is composed from existing Tensor operations, keeping its ordinary gradient flow visible and testable. Running statistics are updated separately from the differentiable calculation. |
| D14 | Conv2d uses NumPy sliding windows and tensor contraction for the forward calculation, with overlap-aware accumulation in backward, avoiding a full nested Python loop over output positions. |
| D15 | First-order gradients are the supported and tested scope for heavy spatial operations. Do not assume higher-order gradients for convolution or pooling unless a dedicated test demonstrates them. |
| D16 | `zero_grad(set_to_none=True)` is the default; `False` requests a zero-filled gradient tensor. `None` also lets SGD skip parameters without gradients. |
| D17 | SGD momentum uses `v = momentum * v + grad` and `parameter.data -= lr * v`, with the update run under `no_grad`. |
| D18 | `backward(gradient=None, retain_graph=False, create_graph=False)` supports explicit upstream gradients, graph retention, and higher-order graph creation. A missing gradient is accepted only for scalar outputs. |
| D19 | `RNNCell` and `LSTMCell` are the recurrent units; `SequenceModel` and `LSTMSequenceModel` perform time-step loops outside the cells and apply a final linear projection. |
| D20 | Linear-style initializers use fan-in-based bounds, but package-wide deterministic seeding is incomplete: `manual_seed()` controls the factory RNG, while current module initializers use NumPy's global RNG. Seed both sources as needed; this is a known deviation, not a guarantee of `manual_seed()` alone. |

## Known differences from the plan

- D1 uses lazy imports instead of operator injection.
- D8's comparison behavior is not part of the supported Tensor API.
- D20 does not route all module initializers through the package RNG.
- The implementation is intentionally a subset of PyTorch; the API map and
  tests define its actual scope.

## Step 22: Adam

- Added standard Adam moments with per-parameter step counts and bias
  correction. Weight decay was deliberately omitted to keep the optimizer
  contract focused and avoid introducing a decay convention not shared by
  SGD.

## Step 22: Autograd DOT export

- `make_dot()` traverses the reachable Tensor/Function graph with visited
  tracking, labels tensor metadata and function types, and preserves live
  multi-output edges.
- `save_dot()` writes UTF-8 DOT text and returns the destination path.
  Graphviz is an optional external renderer only; library code does not
  import or invoke it. Graphs must be exported before their saved inputs are
  released by backward.
