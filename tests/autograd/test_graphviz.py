from pathlib import Path

import numpy as np
import pytest

from KenanMiniNN.autograd import Function, no_grad
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn import Parameter


def _make_dot(output: Tensor) -> str:
    from KenanMiniNN.autograd import make_dot

    return make_dot(output)


def _save_dot(output: Tensor, path: Path) -> Path:
    from KenanMiniNN.autograd import save_dot

    return save_dot(output, path)


def test_graph_export_helpers_are_publicly_exported() -> None:
    import KenanMiniNN
    from KenanMiniNN import autograd

    assert KenanMiniNN.make_dot is autograd.make_dot
    assert KenanMiniNN.save_dot is autograd.save_dot


class PairOutput(Function):
    def forward(
        self, value: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return value + 1.0, value - 1.0

    def backward(
        self,
        first_gradient: Tensor | None,
        second_gradient: Tensor | None,
    ) -> tuple[Tensor | None]:
        gradients = [
            gradient.data
            for gradient in (first_gradient, second_gradient)
            if gradient is not None
        ]
        if not gradients:
            return (None,)
        return (Tensor(np.sum(gradients, axis=0)),)


def test_make_dot_emits_tensor_function_edges() -> None:
    value = Tensor([2.0], requires_grad=True)
    result = value * value

    dot = _make_dot(result)

    assert dot.startswith("digraph")
    assert '[label="Tensor\\nshape=(1,)' in dot
    assert '[label="Mul\\n' in dot
    assert "tensor_1 -> function_0" in dot
    assert "function_0 -> tensor_0" in dot


def test_make_dot_deduplicates_shared_branch_nodes() -> None:
    value = Tensor([2.0], requires_grad=True)
    shared = value * value
    left = shared + value
    right = shared * value
    result = left + right

    dot = _make_dot(result)

    assert dot.count('[label="Tensor\\nshape=(1,)') == 5
    assert dot.count('[label="Mul\\n') == 2
    assert dot.count('[label="Add\\n') == 2
    assert dot.count("tensor_3 -> function_") == 2
    assert dot.count("tensor_4 -> function_") == 4


def test_make_dot_includes_all_live_multi_output_edges() -> None:
    value = Tensor([1.0], requires_grad=True)
    first, second = PairOutput()(value)

    first_dot = _make_dot(first)
    both_dot = _make_dot(first + second)

    assert first_dot.count('[label="Tensor\\nshape=(1,)') == 3
    assert both_dot.count('[label="Tensor\\nshape=(1,)') == 4
    assert "function_0 -> tensor_0" in first_dot
    assert "function_1 -> tensor_2" in both_dot


def test_make_dot_labels_parameter_leaf_and_no_grad_tensor() -> None:
    parameter = Parameter([1.0, 2.0])
    parameter_dot = _make_dot(parameter)
    assert '[label="Parameter\\nshape=(2,)\\ndtype=float32\\nrequires_grad=True"' in parameter_dot

    input_tensor = Tensor([1.0], requires_grad=True)
    with no_grad():
        result = input_tensor * 2.0

    result_dot = _make_dot(result)
    assert result_dot.count(" -> ") == 0
    assert '[label="Tensor\\nshape=(1,)\\ndtype=float32\\nrequires_grad=False"' in result_dot


def test_make_dot_rejects_released_graph() -> None:
    value = Tensor([2.0], requires_grad=True)
    result = value * value
    result.backward()

    with pytest.raises(RuntimeError, match="released"):
        _make_dot(result)


def test_make_dot_rejects_non_tensor_input() -> None:
    with pytest.raises(TypeError, match="Tensor"):
        _make_dot(object())


def test_make_dot_escapes_label_and_save_dot_writes_utf8(
    tmp_path: Path,
) -> None:
    quoted_type = type(
        'Quoted\n"Function',
        (Function,),
        {
            "forward": lambda self, value: value + 1.0,
            "backward": lambda self, gradient: (gradient,),
        },
    )
    result = quoted_type()(Tensor([1.0], requires_grad=True))

    dot = _make_dot(result)
    output_path = tmp_path / "graph.dot"
    returned_path = _save_dot(result, output_path)

    assert 'Quoted\\n\\"Function' in dot
    assert returned_path == output_path
    assert output_path.read_text(encoding="utf-8") == dot


def test_save_dot_propagates_filesystem_errors(tmp_path: Path) -> None:
    output = Tensor([1.0])

    with pytest.raises(FileNotFoundError):
        _save_dot(output, tmp_path / "missing" / "graph.dot")

