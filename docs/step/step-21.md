# Step 21: Requirements Coverage and Review

## Scope and method

This audit makes every row in section 7 of `MiniNN_Plan_v2.md` traceable to a
named requirement test in `tests/spec/test_requirements.py`. R1 is extended:
NumPy remains the required default runtime, while CuPy is an optional,
explicitly selected GPU backend. Existing subsystem tests remain the detailed
evidence; the requirement tests are a
concise observable index. The audit also checks the assignment's named edge
cases, public exports, package dependency direction, and a clean NumPy-only
runtime smoke flow.

The audit does not claim full PyTorch compatibility or prove the absence of all
memory leaks. Implementation changes were limited to a confirmed architecture
violation; no unrelated behavior was changed.

## Section 7 coverage map

| Requirement row | Requirement test | Detailed evidence |
|---|---|---|
| R1 NumPy-default package/name with optional CuPy | `test_r1_numpy_only_runtime_and_package_name` | `tests/spec/test_numpy_only.py` |
| R3 Tensor contract | `test_r3_tensor_contract` | `tests/autograd/test_tensor.py` |
| R4 operator overloading | `test_r4_tensor_operator_overloads` | `tests/ops/test_arithmetic.py` |
| R5 graph release and retain_graph | `test_r5_backward_release_and_retain_graph` | `tests/autograd/test_backward.py` |
| R5 create_graph | `test_r5_create_graph_second_derivative` | `tests/autograd/test_backward.py`, `tests/autograd/test_higher_order.py` |
| R6 gradient accumulation | `test_r6_backward_accumulates_shared_contributions` | `tests/autograd/test_backward.py`, `tests/integration/test_rnn_bptt.py` |
| R7 Function weak references/no weights | `test_r7_function_is_weightless_and_weakly_references_outputs` | `tests/autograd/test_function.py` |
| R8 Parameter inheritance | `test_r8_parameter_is_tensor` | `tests/nn/test_module.py` |
| R9 module registration/generator | `test_r9_nested_module_registration_contract` | `tests/nn/test_module.py`, `tests/nn/test_containers.py` |
| R9 recursive train/eval | `test_r9_train_eval_propagates_recursively` | `tests/nn/test_module.py` |
| R12 Sequential/ModuleList | `test_r12_registered_containers_compose` | `tests/nn/test_containers.py` |
| R10 Linear | `test_r10_linear_public_forward_contract` | `tests/nn/test_linear.py` |
| R11 activations | `test_r11_activation_outputs_and_stability` | `tests/nn/test_linear.py` |
| R11 losses | `test_r11_losses_are_finite_for_large_inputs` | `tests/nn/test_losses.py` |
| R13–14 Optimizer/SGD/momentum | `test_r13_r14_sgd_constructor_and_momentum` | `tests/optim/test_sgd.py` |
| R13 zero_grad | `test_r13_optimizer_zero_grad_clears_gradients` | `tests/optim/test_sgd.py` |
| R15 `.data`-only update | `test_r15_repeated_updates_do_not_retain_graphs` | `tests/optim/test_sgd.py` |
| R16 no_grad | `test_r16_no_grad_disables_recording` | `tests/autograd/test_no_grad.py` |
| R17–18 Dataset/DataLoader | `test_r17_r18_loader_contract`, `test_r17_r18_loader_reshuffles_each_iteration` | `tests/data/test_dataset.py`, `tests/data/test_dataloader.py` |
| R10 Conv2d | `test_r10_conv2d_reference_and_gradients` | `tests/ops/test_conv.py` |
| R10 MaxPool2d | `test_r10_maxpool_backward_contract` | `tests/ops/test_pooling.py` |
| R10/R9 BatchNorm2d and Dropout | `test_r10_r9_batchnorm_dropout_modes` | `tests/nn/test_batchnorm.py`, `tests/nn/test_dropout.py`, `tests/integration/test_conv_bn_dropout.py` |
| R19 VGG | `test_r19_vgg_registration_and_training` | `tests/nn/test_vgg.py`, `tests/integration/test_vgg_overfit.py` |
| R10 RNNCell | `test_r10_rnncell_bptt_accumulation` | `tests/integration/test_rnn_bptt.py` |
| R10 LSTMCell | `test_r10_lstmcell_forward_and_gradient_contract` | `tests/nn/test_lstm.py`, `tests/integration/test_lstm_memory.py` |
| Assignment figure | `test_assignment_figure_forward_and_backward_values` | `tests/spec/test_assignment_figure.py` |
| R20 architecture/extensibility | `test_r20_public_exports_and_import_direction`, `test_r20_one_file_module_extension_composes` | `docs/ARCHITECTURE.md`, package `__all__` exports |

Additional bounded edge checks cover single-item BatchNorm2d training,
scalar and empty Tensor behavior, repeated shuffled-loader iteration, optimizer
graph collection, and external runtime imports. The package import check
permits only standard library modules, `numpy`, optional `cupy`, and
`KenanMiniNN`.

## Findings and dispositions

### Important — fixed: autograd engine imported ops at module scope

`autograd/engine.py` imported `ops.arithmetic.Add` at module scope to assemble
higher-order gradients. This reversed the documented `autograd -> ops`
dependency boundary and created an avoidable module-level cycle. The engine
now uses Tensor's existing lazy `+` operator for graph-building gradient
addition. The architecture regression test initially failed on the direct
import; the focused higher-order gradient test passed after the fix, and the
import-boundary check passed after its AST scan was limited to module-level
imports.

### Minor — documented exception: optimizer imports `nn.Parameter`

`optim` imports only `nn.parameter.Parameter` for identity validation and
zero-gradient construction. The dependency is retained to preserve the
existing optimizer contract; imports from `nn` layers and models remain
forbidden. `docs/ARCHITECTURE.md` now records this narrow exception. Extracting
Parameter into a lower-level module remains a possible future refactor, not a
Step 21 requirement.

No other confirmed implementation defects were found by the bounded audit.

## Clean runtime smoke

A fresh Python 3.14.4 virtual environment was created outside the repository
with NumPy 2.5.5 as its only installed runtime package. Importing the public
Tensor/Linear/SGD API, running forward/backward, and applying an optimizer step
passed. `pip list` showed NumPy and pip only.

## Validation

Final focused suite: `python -m pytest tests/spec tests/autograd tests/nn tests/ops tests/optim tests/data tests/integration -q` — 224 passed, 0 failed, exit code 0.

Final full suite: `python -m pytest -q` — 225 passed, 0 failed, 0 skipped, exit code 0.

Initial baseline: `python -m pytest -q` — 195 passed, exit code 0. The direct
`pytest` launcher failed before collection because it loaded an incompatible
system `_pytest`; all audit verification uses `python -m pytest`.

## Step 21 files changed

- `KenanMiniNN/autograd/engine.py`
- `docs/ARCHITECTURE.md`
- `tests/spec/test_numpy_only.py`
- `tests/spec/test_requirements.py`
