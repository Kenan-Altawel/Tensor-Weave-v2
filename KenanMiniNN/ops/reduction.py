from __future__ import annotations

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


def _axes(axis: int | tuple[int, ...] | None, ndim: int) -> tuple[int, ...] | None:
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        axis = axis % ndim if axis < 0 else axis
        return (axis,)
    return tuple(a % ndim if a < 0 else a for a in axis)


class Sum(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.sum(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = grad_output.data
        if not self.keepdims and self.axis is not None:
            for axis in sorted(_axes(self.axis, value.ndim) or (), reverse=True):
                gradient = xp.expand_dims(gradient, axis)
        gradient = xp.broadcast_to(gradient, value.shape)
        return (Tensor(xp.array(gradient, copy=True), dtype=value.data.dtype),)


class Mean(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.mean(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = grad_output.data
        axes = _axes(self.axis, value.ndim)
        if not self.keepdims and self.axis is not None:
            for axis in sorted(axes or (), reverse=True):
                gradient = xp.expand_dims(gradient, axis)
        count = value.data.size if axes is None else int(xp.prod([value.shape[a] for a in axes]))
        gradient = xp.broadcast_to(gradient / count, value.shape)
        return (Tensor(xp.array(gradient, copy=True), dtype=value.data.dtype),)


class Var(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.var(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        axes = _axes(self.axis, value.ndim)
        count = value.data.size if axes is None else int(xp.prod([value.shape[a] for a in axes]))
        mean = xp.mean(value.data, axis=self.axis, keepdims=True)
        gradient = grad_output.data
        if not self.keepdims and self.axis is not None:
            for axis in sorted(axes or (), reverse=True):
                gradient = xp.expand_dims(gradient, axis)
        derivative = (2.0 / count) * (value.data - mean)
        gradient = xp.broadcast_to(gradient, derivative.shape) * derivative
        return (Tensor(xp.array(gradient, copy=True), dtype=value.data.dtype),)


class Max(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.max(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = grad_output.data
        if not self.keepdims and self.axis is not None:
            axes = _axes(self.axis, value.ndim) or ()
            for axis in sorted(axes, reverse=True):
                gradient = xp.expand_dims(gradient, axis)
        elif self.axis is None:
            gradient = xp.asarray(gradient).reshape((1,) * value.ndim)
        if self.axis is None:
            flat_index = int(xp.argmax(value.data))
            mask = xp.zeros_like(value.data)
            xp.put(mask, flat_index, 1.0)
        elif isinstance(self.axis, int):
            axis = self.axis % value.ndim if self.axis < 0 else self.axis
            indices = xp.argmax(value.data, axis=axis)
            mask = xp.zeros_like(value.data)
            xp.put_along_axis(
                mask,
                xp.expand_dims(indices, axis=axis),
                1.0,
                axis=axis,
            )
        else:
            maximum = xp.max(value.data, axis=self.axis, keepdims=True)
            mask = xp.equal(value.data, maximum)
            counts = xp.sum(mask, axis=self.axis, keepdims=True)
            mask = xp.asarray(mask) / xp.broadcast_to(counts, value.shape)
        gradient = xp.asarray(gradient).reshape(mask.shape if gradient.ndim == 0 else gradient.shape)
        gradient = xp.broadcast_to(gradient, value.shape)
        return (
            Tensor(
                xp.array(mask * gradient, copy=True),
                dtype=value.data.dtype,
            ),
        )