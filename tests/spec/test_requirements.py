import gc
import weakref

import numpy as np
import pytest

import KenanMiniNN
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops.arithmetic import Mul


def test_r1_numpy_only_runtime_and_package_name() -> None:
    assert KenanMiniNN.__name__.isidentifier()
    assert KenanMiniNN.Tensor is Tensor


def test_r3_tensor_contract() -> None:
    tensor = KenanMiniNN.Tensor([1.0], requires_grad=True)

    assert isinstance(tensor.data, np.ndarray)
    assert tensor.grad is None
    assert tensor.creator is None
    assert tensor.requires_grad is True
    assert not hasattr(KenanMiniNN.Tensor, "forward")


def test_r7_function_is_weightless_and_weakly_references_outputs() -> None:
    value = KenanMiniNN.Tensor([2.0], requires_grad=True)
    output = Mul()(value, value)
    creator = output.creator
    creator_ref = weakref.ref(creator)

    assert creator.inputs == (value, value)
    assert creator.outputs[0]() is output
    assert set(vars(creator)) == {"inputs", "outputs"}

    del output, creator
    gc.collect()

    assert creator_ref() is None


def test_r4_tensor_operator_overloads() -> None:
    left = Tensor(2.0)
    right = Tensor(3.0)

    assert (left + right).item() == 5.0
    assert (left - right).item() == -1.0
    assert (left * right).item() == 6.0
    assert (left**3).item() == 8.0
    assert (-left).item() == -2.0
    assert (2 + left).item() == 4.0


def test_r5_backward_release_and_retain_graph() -> None:
    value = Tensor(2.0, requires_grad=True)
    output = value * value
    creator = output.creator

    output.backward()

    assert creator is not None
    assert creator.released is True
    with pytest.raises(RuntimeError, match="freed"):
        output.backward()

    retained_value = Tensor(2.0, requires_grad=True)
    retained_output = retained_value * retained_value
    retained_output.backward(retain_graph=True)
    retained_output.backward(retain_graph=True)

    assert retained_value.grad is not None
    assert retained_value.grad.item() == 8.0
    assert retained_output.creator is not None
    assert retained_output.creator.released is False


def test_r5_create_graph_second_derivative() -> None:
    value = Tensor(3.0, requires_grad=True)
    cubic = value * value * value

    cubic.backward(create_graph=True)

    first_derivative = value.grad
    assert first_derivative is not None
    assert first_derivative.item() == 27.0

    value.grad = None
    first_derivative.backward()

    assert value.grad is not None
    assert value.grad.item() == 18.0


def test_r6_backward_accumulates_shared_contributions() -> None:
    value = Tensor(3.0, requires_grad=True)
    result = value * value + value + value

    result.backward()

    assert value.grad is not None
    assert value.grad.item() == 8.0


def test_r8_parameter_is_tensor() -> None:
    from KenanMiniNN.nn import Parameter

    parameter = Parameter([1.0, 2.0])

    assert isinstance(parameter, Tensor)
    assert parameter.requires_grad is True


def test_r9_nested_module_registration_contract() -> None:
    import inspect

    from KenanMiniNN.nn import Module, Parameter

    class Leaf(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])

        def forward(self, value: Tensor) -> Tensor:
            return value

    class Root(Module):
        def __init__(self) -> None:
            super().__init__()
            self.left = Leaf()
            self.right = Leaf()

        def forward(self, value: Tensor) -> Tensor:
            return value

    model = Root()
    parameters = model.parameters()

    assert inspect.isgenerator(parameters)
    assert [name for name, _ in model.named_parameters()] == [
        "left.weight",
        "right.weight",
    ]
    assert len(list(parameters)) == 2


def test_r9_train_eval_propagates_recursively() -> None:
    from KenanMiniNN.nn import BatchNorm2d, Dropout, Sequential

    model = Sequential(BatchNorm2d(2), Dropout(p=0.25))

    model.eval()
    assert all(not module.training for module in model.modules())

    model.train()
    assert all(module.training for module in model.modules())


def test_r12_registered_containers_compose() -> None:
    from KenanMiniNN.nn import Linear, ModuleList, Sequential

    model = Sequential(
        Linear(2, 3),
        Sequential(Linear(3, 2)),
    )
    module_list = ModuleList([Linear(2, 3), Sequential(Linear(3, 2))])

    assert len(list(model.parameters())) == 4
    assert len(list(module_list.parameters())) == 4


def test_r10_linear_public_forward_contract() -> None:
    from KenanMiniNN.nn import Linear

    layer = Linear(2, 1)
    layer.weight.data[...] = [[1.0, 2.0]]
    layer.bias.data[...] = [0.5]

    output = layer(Tensor([[3.0, 4.0]]))

    assert output.shape == (1, 1)
    assert output.item() == 11.5


def test_r11_activation_outputs_and_stability() -> None:
    from KenanMiniNN.nn import ReLU, Sigmoid, Softmax, Tanh

    logits = Tensor([[1000.0, 1001.0], [-1000.0, -999.0]])
    probabilities = Softmax(dim=-1)(logits)

    np.testing.assert_array_equal(ReLU()(Tensor([-1.0, 0.0, 2.0])).data, [0.0, 0.0, 2.0])
    assert np.isfinite(Sigmoid()(Tensor([1000.0, -1000.0])).data).all()
    np.testing.assert_allclose(Tanh()(Tensor([0.0, 1.0])).data, [0.0, np.tanh(1.0)])
    assert np.isfinite(probabilities.data).all()
    np.testing.assert_allclose(probabilities.data.sum(axis=-1), [1.0, 1.0])


def test_r11_losses_are_finite_for_large_inputs() -> None:
    from KenanMiniNN.nn import CrossEntropyLoss, MSELoss

    mse = MSELoss()(Tensor([1000.0]), Tensor([0.0]))
    cross_entropy = CrossEntropyLoss()(
        Tensor([[1000.0, 1001.0, 999.0]]),
        Tensor([1], dtype=np.int64),
    )

    assert np.isfinite(mse.item())
    assert np.isfinite(cross_entropy.item())


def test_r10_conv2d_reference_and_gradients() -> None:
    from KenanMiniNN.nn import Conv2d

    layer = Conv2d(1, 1, kernel_size=2)
    layer.weight.data[...] = 1.0
    layer.bias.data[...] = 0.0
    value = Tensor(np.ones((1, 1, 3, 3)), requires_grad=True)

    output = layer(value)

    assert output.shape == (1, 1, 2, 2)
    np.testing.assert_array_equal(output.data, np.full((1, 1, 2, 2), 4.0))
    output.sum().backward()
    assert value.grad is not None
    assert layer.weight.grad is not None


def test_r10_maxpool_backward_contract() -> None:
    from KenanMiniNN.nn import MaxPool2d

    value = Tensor([[[[1.0, 3.0], [2.0, 4.0]]]], requires_grad=True)
    output = MaxPool2d(kernel_size=2)(value)

    assert output.shape == (1, 1, 1, 1)
    assert output.item() == 4.0
    output.backward()

    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.data, [[[[0.0, 0.0], [0.0, 1.0]]]])


def test_r10_r9_batchnorm_dropout_modes() -> None:
    from KenanMiniNN.nn import BatchNorm2d, Dropout, Sequential

    normalization = BatchNorm2d(1)
    model = Sequential(normalization, Dropout(p=0.5))
    value = Tensor(np.arange(1.0, 5.0).reshape(1, 1, 2, 2))
    initial_mean = normalization.running_mean.data.copy()

    model.train()
    train_output = model(value)
    assert np.isfinite(train_output.data).all()
    assert not np.array_equal(normalization.running_mean.data, initial_mean)

    running_mean = normalization.running_mean.data.copy()
    running_var = normalization.running_var.data.copy()
    model.eval()
    first_eval = model(value)
    second_eval = model(value)

    np.testing.assert_array_equal(first_eval.data, second_eval.data)
    np.testing.assert_array_equal(normalization.running_mean.data, running_mean)
    np.testing.assert_array_equal(normalization.running_var.data, running_var)


def test_r19_vgg_registration_and_training() -> None:
    from KenanMiniNN.models import VGG

    model = VGG(
        config=[2, "M"],
        in_channels=1,
        num_classes=3,
        input_size=4,
        dropout_p=0.0,
    )
    output = model(Tensor(np.ones((1, 1, 4, 4))))

    assert output.shape == (1, 3)
    assert list(model.parameters())
    assert dict(model.named_parameters())


def test_r10_rnncell_bptt_accumulation() -> None:
    from KenanMiniNN.nn import RNNCell

    cell = RNNCell(1, 1)
    cell.weight_ih.data[...] = 0.3
    cell.weight_hh.data[...] = 0.2
    cell.bias_ih.data[...] = 0.0
    cell.bias_hh.data[...] = 0.0
    value = Tensor([[0.5]])

    first = cell(value)
    second = cell(value, first)
    second.sum().backward()

    assert cell.weight_hh.grad is not None
    assert np.isfinite(cell.weight_hh.grad.data).all()


def test_r10_lstmcell_forward_and_gradient_contract() -> None:
    from KenanMiniNN.nn import LSTMCell

    cell = LSTMCell(2, 3)
    value = Tensor(np.ones((1, 2)), requires_grad=True)
    hidden, memory = cell(value)

    assert hidden.shape == (1, 3)
    assert memory.shape == (1, 3)
    (hidden.sum() + memory.sum()).backward()
    assert value.grad is not None
    assert cell.weight_ih.grad is not None


def test_assignment_figure_forward_and_backward_values() -> None:
    x1 = Tensor(2.0, dtype=np.float64, requires_grad=True)
    x2 = Tensor(3.0, dtype=np.float64, requires_grad=True)

    z = (x1 * x2).log() * x2.sin()
    z.backward()

    assert np.isclose(z.item(), 0.252851, rtol=1e-5)
    assert x1.grad is not None
    assert x2.grad is not None
    assert np.isclose(x1.grad.item(), 0.07056, rtol=1e-3)
    assert np.isclose(x2.grad.item(), -1.72679, rtol=1e-3)


def test_r10_r9_batchnorm_handles_single_item_training_batch() -> None:
    from KenanMiniNN.nn import BatchNorm2d

    normalization = BatchNorm2d(2)
    value = Tensor(
        np.arange(8.0, dtype=np.float32).reshape(1, 2, 2, 2),
        requires_grad=True,
    )

    output = normalization(value)

    assert output.shape == (1, 2, 2, 2)
    assert np.isfinite(output.data).all()
    np.testing.assert_allclose(output.data.mean(axis=(0, 2, 3)), [0.0, 0.0], atol=1e-6)


def test_r13_r14_sgd_constructor_and_momentum() -> None:
    from KenanMiniNN.nn import Parameter
    from KenanMiniNN.optim import SGD

    parameter = Parameter([1.0])
    parameter.grad = Tensor([2.0])
    optimizer = SGD([parameter], lr=0.1, momentum=0.9)

    optimizer.step()
    parameter.grad = Tensor([2.0])
    optimizer.step()

    np.testing.assert_allclose(parameter.data, [0.42])


def test_r13_optimizer_zero_grad_clears_gradients() -> None:
    from KenanMiniNN.nn import Parameter
    from KenanMiniNN.optim import SGD

    parameter = Parameter([1.0])
    parameter.grad = Tensor([2.0])
    optimizer = SGD([parameter], lr=0.1)

    optimizer.zero_grad()

    assert parameter.grad is None


def test_r15_repeated_updates_do_not_retain_graphs() -> None:
    from KenanMiniNN.nn import Parameter
    from KenanMiniNN.optim import SGD

    parameter = Parameter([1.0])
    optimizer = SGD([parameter], lr=0.01)
    creator_refs = []

    for _ in range(100):
        prediction = parameter * parameter
        creator_refs.append(weakref.ref(prediction.creator))
        loss = prediction.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        assert parameter.creator is None
        del prediction, loss

    gc.collect()

    assert all(creator_ref() is None for creator_ref in creator_refs)


def test_r16_no_grad_disables_recording() -> None:
    from KenanMiniNN.autograd.grad_mode import no_grad

    value = Tensor([2.0], requires_grad=True)

    with no_grad():
        output = value * value

    assert output.creator is None
    assert output.requires_grad is False


def test_r17_r18_loader_contract() -> None:
    from KenanMiniNN.utils.data import DataLoader, TensorDataset

    features = Tensor(np.arange(5, dtype=np.float32).reshape(5, 1), requires_grad=True)
    labels = np.arange(5, dtype=np.int64)
    dataset = TensorDataset(features, labels)
    loader = DataLoader(dataset, batch_size=2)
    batches = list(loader)

    assert len(dataset) == 5
    assert len(loader) == 3
    assert [feature.shape[0] for feature, _ in batches] == [2, 2, 1]
    assert all(not feature.requires_grad for feature, _ in batches)

    drop_last_loader = DataLoader(dataset, batch_size=2, drop_last=True)
    assert len(drop_last_loader) == 2
    assert [feature.shape[0] for feature, _ in drop_last_loader] == [2, 2]


def test_r17_r18_loader_reshuffles_each_iteration(monkeypatch) -> None:
    from KenanMiniNN.utils.data import DataLoader, TensorDataset
    from KenanMiniNN.utils.data import sampler as sampler_module

    permutations = [
        np.array([2, 0, 1, 3]),
        np.array([1, 3, 0, 2]),
    ]

    class ScriptedRng:
        def __init__(self) -> None:
            self.calls = 0

        def permutation(self, length: int) -> np.ndarray:
            assert length == 4
            result = permutations[self.calls]
            self.calls += 1
            return result

    rng = ScriptedRng()
    monkeypatch.setattr(sampler_module, "_get_rng", lambda: rng)
    dataset = TensorDataset(
        Tensor(np.arange(4, dtype=np.float32).reshape(4, 1)),
        np.arange(4, dtype=np.int64),
    )
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    first_epoch = np.concatenate([labels.data for _, labels in loader])
    second_epoch = np.concatenate([labels.data for _, labels in loader])

    np.testing.assert_array_equal(first_epoch, permutations[0])
    np.testing.assert_array_equal(second_epoch, permutations[1])
    assert sorted(first_epoch.tolist()) == list(range(4))
    assert sorted(second_epoch.tolist()) == list(range(4))


def test_tensor_scalar_and_empty_edge_cases() -> None:
    scalar = Tensor(3.0, requires_grad=True)
    (scalar * scalar).backward()

    assert scalar.grad is not None
    assert scalar.grad.item() == 6.0

    empty = Tensor(np.empty((0, 2), dtype=np.float32))
    result = empty.sum()

    assert empty.shape == (0, 2)
    assert result.shape == ()
    assert result.item() == 0.0


def test_r20_public_exports_and_import_direction() -> None:
    import ast
    from pathlib import Path

    import KenanMiniNN.autograd as autograd
    import KenanMiniNN.models as models
    import KenanMiniNN.nn as nn
    import KenanMiniNN.ops as ops
    import KenanMiniNN.optim as optim
    import KenanMiniNN.utils.data as data

    public_names = {
        KenanMiniNN: ("Tensor", "Module", "Parameter", "Linear", "SGD", "DataLoader"),
        autograd: ("Function", "Tensor", "no_grad", "gradcheck"),
        nn: ("Module", "Parameter", "Linear", "Conv2d", "BatchNorm2d", "Dropout", "MaxPool2d"),
        ops: ("Add", "Conv2d", "MaxPool2d", "AvgPool2d", "DropoutOp"),
        optim: ("Optimizer", "SGD"),
        data: ("Dataset", "TensorDataset", "DataLoader"),
        models: ("VGG", "VGGBlock", "SequenceModel", "LSTMSequenceModel"),
    }
    for package, names in public_names.items():
        assert set(names) <= set(package.__all__)
        assert all(hasattr(package, name) for name in names)

    package_dir = Path(__file__).resolve().parents[2] / "KenanMiniNN"
    forbidden_imports = {
        "autograd": {"ops", "nn", "models", "optim", "utils"},
        "ops": {"nn", "models", "optim", "utils"},
        "nn": {"models", "optim", "utils"},
        "models": {"ops", "optim", "utils"},
        "optim": {"ops", "nn", "models", "utils"},
        "utils.data": {"ops", "nn", "models", "optim"},
    }
    for source in package_dir.rglob("*.py"):
        relative = source.relative_to(package_dir)
        layer = "utils.data" if relative.parts[:2] == ("utils", "data") else relative.parts[0]
        if layer not in forbidden_imports:
            continue

        tree = ast.parse(source.read_text(), filename=str(source))
        imported_modules = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.append(node.module)
        internal_dependencies = set()
        for module in imported_modules:
            if not module.startswith("KenanMiniNN."):
                continue
            dependency = module.split(".")[1]
            if layer == "optim" and module == "KenanMiniNN.nn.parameter":
                continue
            internal_dependencies.add(dependency)

        assert not (internal_dependencies & forbidden_imports[layer]), source


def test_r20_one_file_module_extension_composes(tmp_path) -> None:
    import importlib.util
    import sys

    from KenanMiniNN.nn import Sequential

    extension_file = tmp_path / "leaky_relu.py"
    extension_file.write_text(
        "from KenanMiniNN.nn import Module, ReLU\n"
        "\n"
        "class LeakyReLU(Module):\n"
        "    def __init__(self, negative_slope=0.1):\n"
        "        super().__init__()\n"
        "        self.relu = ReLU()\n"
        "        self.negative_slope = negative_slope\n"
        "\n"
        "    def forward(self, value):\n"
        "        positive = self.relu(value)\n"
        "        return positive + (value - positive) * self.negative_slope\n"
    )
    module_spec = importlib.util.spec_from_file_location(
        "temporary_leaky_relu",
        extension_file,
    )
    assert module_spec is not None
    assert module_spec.loader is not None
    extension = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = extension
    try:
        module_spec.loader.exec_module(extension)
        value = Tensor([-2.0, 3.0], requires_grad=True)
        output = Sequential(extension.LeakyReLU())(value)
        output.sum().backward()
    finally:
        sys.modules.pop(module_spec.name, None)

    np.testing.assert_allclose(output.data, [-0.2, 3.0])
    assert value.grad is not None
    np.testing.assert_allclose(value.grad.data, [0.1, 1.0])
