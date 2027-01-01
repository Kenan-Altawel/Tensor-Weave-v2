from __future__ import annotations

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


class Reshape(Function):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.shape = shape

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.reshape(value, self.shape))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        return (
            Tensor(
                xp.reshape(grad_output.data, value.shape),
                dtype=value.data.dtype,
            ),
        )


class Transpose(Function):
    def __init__(self, axes: tuple[int, ...] | None = None) -> None:
        super().__init__()
        self.axes = axes

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.transpose(value, axes=self.axes))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        if self.axes is None:
            inverse = None
        else:
            inverse = tuple(
                sorted(range(len(self.axes)), key=self.axes.__getitem__)
            )
        gradient = xp.transpose(grad_output.data, axes=inverse)
        return (
            Tensor(
                gradient,
                dtype=self.inputs[0].data.dtype,
            ),
        )


class GetItem(Function):
    def __init__(self, key: object) -> None:
        super().__init__()
        self.key = key

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(value[self.key])

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = xp.zeros_like(value.data)
        xp.add.at(gradient, self.key, grad_output.data)
        return (Tensor(gradient, dtype=value.data.dtype),)


class Concat(Function):
    def __init__(self, axis: int = 0) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, *inputs: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.concatenate(inputs, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return tuple(None for _ in self.inputs)
        split_points = []
        offset = 0
        for value in self.inputs:
            offset += value.shape[self.axis]
            split_points.append(offset)
        gradients = xp.split(
            grad_output.data,
            split_points[:-1],
            axis=self.axis,
        )
        return tuple(
            Tensor(xp.array(gradient, copy=True), dtype=value.data.dtype)
            for gradient, value in zip(gradients, self.inputs)
        )


class Stack(Function):
    def __init__(self, axis: int = 0) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, *inputs: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.stack(inputs, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return tuple(None for _ in self.inputs)
        gradients = xp.split(
            xp.moveaxis(grad_output.data, self.axis, 0),
            len(self.inputs),
            axis=0,
        )
        return tuple(
            Tensor(xp.squeeze(gradient, axis=0), dtype=value.data.dtype)
            for gradient, value in zip(gradients, self.inputs)
        )


class BroadcastTo(Function):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.shape = shape

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.broadcast_to(value, self.shape))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        from KenanMiniNN.ops._utils import unbroadcast
        return (unbroadcast(grad_output, value.shape),)


class Squeeze(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.squeeze(value, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        return (
            Tensor(
                xp.reshape(grad_output.data, value.shape),
                dtype=value.data.dtype,
            ),
        )


class Unsqueeze(Function):
    def __init__(self, axis: int) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.expand_dims(value, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        return (
            Tensor(
                xp.reshape(grad_output.data, value.shape),
                dtype=value.data.dtype,
            ),
        )