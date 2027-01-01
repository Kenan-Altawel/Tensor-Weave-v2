import sys
import types
from typing import get_type_hints

import numpy as np
import pytest

import KenanMiniNN._backend as backend
from KenanMiniNN._random import _get_rng, manual_seed
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.autograd.graphviz import make_dot
from KenanMiniNN.nn.modules.linear import Linear
from KenanMiniNN.utils.data.dataloader import default_collate
from KenanMiniNN.utils.data.dataset import TensorDataset


@pytest.fixture(autouse=True)
def restore_backend():
    previous = backend.get_backend()
    yield
    backend.set_backend(previous)


def _cupy_or_skip():
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("CuPy is installed but no CUDA device is available")
    except Exception as error:
        pytest.skip(f"CuPy/CUDA unavailable: {error}")
    return cupy


def test_default_backend_is_numpy():
    assert backend.get_backend() == "numpy"
    assert backend.backend_name == "numpy"
    assert backend.is_gpu is False
    assert backend.xp is np
    assert backend.import_array_module() is np


def test_backend_functions_are_exported_from_package_root():
    from KenanMiniNN import get_backend, set_backend

    assert get_backend is backend.get_backend
    assert set_backend is backend.set_backend


@pytest.mark.parametrize("backend_name", ["numpy", "cupy"])
def test_manual_seed_reproduces_layer_initialization(backend_name):
    previous_backend = backend.get_backend()
    try:
        try:
            backend.set_backend(backend_name)
        except RuntimeError as error:
            if backend_name == "cupy":
                pytest.skip(f"CuPy/CUDA unavailable: {error}")
            raise

        from KenanMiniNN.nn.modules.conv import Conv2d
        from KenanMiniNN.nn.modules.linear import Linear

        def initialized_parameters():
            convolution = Conv2d(1, 2, kernel_size=3)
            linear = Linear(4, 3)
            return tuple(
                backend.to_host(parameter.data).copy()
                for parameter in (
                    convolution.weight,
                    convolution.bias,
                    linear.weight,
                    linear.bias,
                )
            )

        manual_seed(2468)
        first = initialized_parameters()
        manual_seed(2468)
        second = initialized_parameters()

        for first_parameter, second_parameter in zip(first, second):
            np.testing.assert_array_equal(first_parameter, second_parameter)
    finally:
        backend.set_backend(previous_backend)


def test_set_backend_refreshes_loaded_package_bindings():
    cupy = _cupy_or_skip()
    module = types.ModuleType("KenanMiniNN._backend_test_binding")
    module.xp = np
    sys.modules[module.__name__] = module
    try:
        backend.set_backend("cupy")
        assert module.xp is cupy
        assert backend.get_backend() == "cupy"
        assert backend.backend_name == "cupy"
        assert backend.is_gpu is True
        assert backend.import_array_module() is cupy
    finally:
        sys.modules.pop(module.__name__, None)


def test_use_backend_restores_nested_and_exceptional_contexts():
    cupy = _cupy_or_skip()
    with backend.use_backend("cupy"):
        assert backend.xp is cupy
        with backend.use_backend("numpy"):
            assert backend.xp is np
        assert backend.xp is cupy
        with pytest.raises(ValueError, match="sentinel"):
            with backend.use_backend("numpy"):
                raise ValueError("sentinel")
        assert backend.xp is cupy
    assert backend.get_backend() == "numpy"


def test_unavailable_cupy_raises_without_switching(monkeypatch):
    backend.set_backend("numpy")
    monkeypatch.setitem(sys.modules, "cupy", None)

    with pytest.raises(RuntimeError, match="CuPy"):
        backend.set_backend("cupy")

    assert backend.get_backend() == "numpy"
    assert backend.xp is np
    assert backend.is_gpu is False


def test_host_conversion_and_numpy_permutation():
    backend.set_backend("numpy")
    host = np.arange(6, dtype=np.float32).reshape(2, 3)

    assert backend.to_host(host) is host
    np.testing.assert_array_equal(backend.as_device(host), host)

    permutation = backend.rng_permutation(12)
    assert isinstance(permutation, np.ndarray)
    np.testing.assert_array_equal(np.sort(permutation), np.arange(12))


def test_cupy_conversion_and_permutation():
    cupy = _cupy_or_skip()
    backend.set_backend("cupy")
    host = np.arange(6, dtype=np.float32).reshape(2, 3)

    device = backend.as_device(host)
    assert isinstance(device, cupy.ndarray)
    host_result = backend.to_host(device)
    assert isinstance(host_result, np.ndarray)
    np.testing.assert_array_equal(host_result, host)

    permutation = backend.rng_permutation(12)
    assert isinstance(permutation, cupy.ndarray)
    np.testing.assert_array_equal(
        np.sort(backend.to_host(permutation)),
        np.arange(12),
    )


def test_random_generator_uses_active_backend_and_numpy_seed_is_stable():
    backend.set_backend("numpy")
    manual_seed(42)
    numpy_first = _get_rng().random(5)
    manual_seed(42)
    numpy_second = _get_rng().random(5)
    np.testing.assert_array_equal(numpy_first, numpy_second)

    cupy = _cupy_or_skip()
    backend.set_backend("cupy")
    manual_seed(42)
    cupy_first = backend.to_host(_get_rng().random(5))
    manual_seed(42)
    cupy_second = backend.to_host(_get_rng().random(5))
    assert isinstance(_get_rng(), cupy.random.Generator)
    np.testing.assert_array_equal(cupy_first, cupy_second)


def test_linear_forward_and_backward_match_between_backends():
    cupy = _cupy_or_skip()
    inputs = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]], dtype=np.float32)
    weights = np.array([[0.1, -0.2, 0.3], [0.4, 0.05, -0.1]], dtype=np.float32)
    bias = np.array([0.2, -0.3], dtype=np.float32)

    def run(name):
        backend.set_backend(name)
        module = backend.import_array_module()
        value = Tensor(inputs, requires_grad=True)
        layer = Linear(3, 2)
        layer.weight.data[...] = backend.as_device(weights)
        layer.bias.data[...] = backend.as_device(bias)
        output = layer(value)
        output.sum().backward()
        assert isinstance(value.data, module.ndarray)
        assert isinstance(output.data, module.ndarray)
        assert isinstance(value.grad.data, module.ndarray)
        assert isinstance(layer.weight.grad.data, module.ndarray)
        return (
            backend.to_host(output.data).copy(),
            backend.to_host(value.grad.data).copy(),
            backend.to_host(layer.weight.grad.data).copy(),
        )

    numpy_result = run("numpy")
    cupy_result = run("cupy")
    assert cupy is backend.import_array_module()
    for numpy_value, cupy_value in zip(numpy_result, cupy_result):
        assert np.allclose(numpy_value, cupy_value, rtol=1e-5, atol=1e-5)


def test_tensor_host_interop_and_graphviz_on_cupy():
    cupy = _cupy_or_skip()
    backend.set_backend("cupy")
    value = Tensor(np.array([2.5], dtype=np.float32), requires_grad=True)
    output = value * value

    assert isinstance(value.data, cupy.ndarray)
    assert isinstance(value.numpy(), np.ndarray)
    assert value.item() == 2.5
    assert "digraph autograd" in make_dot(output)


def test_tensor_repr_uses_host_conversion(monkeypatch):
    _cupy_or_skip()
    backend.set_backend("cupy")
    value = Tensor(np.array([2.5], dtype=np.float32))
    import KenanMiniNN.autograd.tensor as tensor_module

    converted = []
    original_to_host = tensor_module.to_host

    def tracked_to_host(array):
        converted.append(array)
        return original_to_host(array)

    monkeypatch.setattr(tensor_module, "to_host", tracked_to_host)

    assert "Tensor(data=" in repr(value)
    assert converted == [value.data]


def test_tensor_numpy_annotation_stays_host_numpy(monkeypatch):
    import KenanMiniNN.autograd.tensor as tensor_module

    class DeviceArray:
        pass

    monkeypatch.setattr(
        tensor_module,
        "xp",
        types.SimpleNamespace(ndarray=DeviceArray),
    )

    assert get_type_hints(Tensor.numpy)["return"] is np.ndarray


def test_tensor_dataset_moves_host_arrays_to_active_backend():
    cupy = _cupy_or_skip()
    backend.set_backend("cupy")
    dataset = TensorDataset(np.arange(6, dtype=np.float32).reshape(3, 2))
    sample = dataset[1]

    assert isinstance(sample, Tensor)
    assert isinstance(sample.data, cupy.ndarray)
    np.testing.assert_array_equal(backend.to_host(sample.data), [2.0, 3.0])


def test_default_collate_moves_host_arrays_to_active_backend():
    cupy = _cupy_or_skip()
    backend.set_backend("cupy")
    samples = [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([3.0, 4.0], dtype=np.float32),
    ]

    batch = default_collate(samples)

    assert isinstance(batch, Tensor)
    assert isinstance(batch.data, cupy.ndarray)
    np.testing.assert_array_equal(
        backend.to_host(batch.data),
        [[1.0, 2.0], [3.0, 4.0]],
    )
