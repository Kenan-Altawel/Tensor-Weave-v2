from __future__ import annotations

from collections import deque
import os
from pathlib import Path

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


def _escape_dot_label(label: str) -> str:
    return (
        label.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _tensor_label(value: Tensor) -> str:
    is_parameter = any(
        base.__name__ == "Parameter" for base in type(value).__mro__
    )
    tensor_type = "Parameter" if is_parameter else "Tensor"
    return (
        f"{tensor_type}\n"
        f"shape={value.shape}\n"
        f"dtype={value.data.dtype.name}\n"
        f"requires_grad={value.requires_grad}"
    )


def make_dot(output: Tensor) -> str:
    """Serialize a live Tensor autograd graph as Graphviz DOT text."""
    if not isinstance(output, Tensor):
        raise TypeError("output must be a Tensor")

    tensor_ids: dict[int, str] = {}
    tensor_values: dict[int, Tensor] = {}
    tensor_labels: dict[int, str] = {}
    function_ids: dict[int, str] = {}
    function_values: dict[int, Function] = {}
    edges: list[tuple[str, str]] = []

    def add_tensor(value: Tensor) -> str:
        identity = id(value)
        if identity not in tensor_ids:
            node_id = f"tensor_{len(tensor_ids)}"
            tensor_ids[identity] = node_id
            tensor_values[identity] = value
            tensor_labels[identity] = _tensor_label(value)
        return tensor_ids[identity]

    def add_function(value: Function) -> str:
        identity = id(value)
        if identity not in function_ids:
            node_id = f"function_{len(function_ids)}"
            function_ids[identity] = node_id
            function_values[identity] = value
        return function_ids[identity]

    pending = deque([output])
    visited_tensors: set[int] = set()
    visited_functions: set[int] = set()
    add_tensor(output)

    while pending:
        value = pending.popleft()
        tensor_identity = id(value)
        if tensor_identity in visited_tensors:
            continue
        visited_tensors.add(tensor_identity)

        creator = value.creator
        if not isinstance(creator, Function):
            continue
        if creator.released:
            raise RuntimeError(
                "Cannot export an autograd graph after its saved inputs were released"
            )

        function_identity = id(creator)
        function_node = add_function(creator)
        if function_identity in visited_functions:
            continue
        visited_functions.add(function_identity)

        for input_value in creator.inputs:
            input_node = add_tensor(input_value)
            edges.append((input_node, function_node))
            pending.append(input_value)

        for output_reference in creator.outputs:
            output_value = output_reference()
            if output_value is not None:
                output_node = add_tensor(output_value)
                edges.append((function_node, output_node))

    lines = ["digraph autograd {", "  rankdir=LR;"]
    for identity, node_id in tensor_ids.items():
        label = _escape_dot_label(tensor_labels[identity])
        lines.append(f'  {node_id} [label="{label}", shape=ellipse];')
    for identity, node_id in function_ids.items():
        function = function_values[identity]
        label = _escape_dot_label(f"{type(function).__name__}\nFunction")
        lines.append(f'  {node_id} [label="{label}", shape=box];')
    for source, target in edges:
        lines.append(f"  {source} -> {target};")
    lines.append("}")
    return "\n".join(lines)


def save_dot(
    output: Tensor,
    path: str | os.PathLike[str],
) -> Path:
    """Write a Tensor autograd graph as UTF-8 DOT text and return its path."""
    destination = Path(path)
    destination.write_text(make_dot(output), encoding="utf-8")
    return destination
