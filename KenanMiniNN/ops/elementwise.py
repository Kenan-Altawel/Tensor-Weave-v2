from __future__ import annotations

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.grad_mode import is_grad_enabled
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops.arithmetic import Mul


class Exp(Function):
    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.exp(value))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        result = Exp()(self.inputs[0])
        if not is_grad_enabled():
            return (Tensor(grad_output.data * result.data, dtype=result.data.dtype),)
        return (Mul()(grad_output, result),)


class Log(Function):
    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.log(value))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        if not is_grad_enabled():
            gradient = grad_output.data / value.data
            return (Tensor(gradient, dtype=value.data.dtype),)
        from KenanMiniNN.ops.arithmetic import Div
        return (Div()(grad_output, value),)


class Sin(Function):
    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.sin(value))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        if not is_grad_enabled():
            gradient = grad_output.data * xp.cos(value.data)
            return (Tensor(gradient, dtype=value.data.dtype),)
        from KenanMiniNN.ops.arithmetic import Cos
        return (Mul()(grad_output, Cos()(value)),)


class Cos(Function):
    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.cos(value))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        if not is_grad_enabled():
            gradient = -grad_output.data * xp.sin(value.data)
            return (Tensor(gradient, dtype=value.data.dtype),)
        return (Mul()(Neg()(grad_output), Sin()(value)),)


class Sqrt(Function):
    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.sqrt(value))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        result = Sqrt()(self.inputs[0])
        gradient = grad_output.data / (2.0 * result.data)
        return (Tensor(gradient, dtype=result.data.dtype),)


class Abs(Function):
    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.abs(value))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        derivative = xp.where(value.data > 0, 1.0, xp.where(value.data < 0, -1.0, 0.0))
        return (
            Tensor(
                grad_output.data * derivative,
                dtype=value.data.dtype,
            ),
        )


class Clip(Function):
    def __init__(self, minimum: float, maximum: float) -> None:
        super().__init__()
        self.minimum = minimum
        self.maximum = maximum

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.clip(value, self.minimum, self.maximum))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        derivative = xp.where(
            (value.data > self.minimum) & (value.data < self.maximum),
            1.0,
            0.0,
        )
        return (
            Tensor(
                grad_output.data * derivative,
                dtype=value.data.dtype,
            ),
        )


class Neg(Function):
    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(-value)

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        return (Tensor(-grad_output.data, dtype=grad_output.data.dtype),)