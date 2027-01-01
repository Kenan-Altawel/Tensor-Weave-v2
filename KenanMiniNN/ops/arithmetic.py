from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.grad_mode import is_grad_enabled
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops._utils import unbroadcast


class Add(Function):
    """Elementwise addition with NumPy broadcasting."""

    def forward(self, left: xp.ndarray, right: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.add(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        if not is_grad_enabled():
            grad_output = grad_output.detach()
        left, right = self.inputs
        return (
            unbroadcast(grad_output, left.shape),
            unbroadcast(grad_output, right.shape),
        )


class Mul(Function):
    """Elementwise multiplication with NumPy broadcasting."""

    def forward(self, left: xp.ndarray, right: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.multiply(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs
        left_grad = Mul()(grad_output, right)
        right_grad = Mul()(grad_output, left)
        return (
            unbroadcast(left_grad, left.shape),
            unbroadcast(right_grad, right.shape),
        )


class Sub(Function):
    """Elementwise subtraction with NumPy broadcasting."""

    def forward(self, left: xp.ndarray, right: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.subtract(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs
        if not is_grad_enabled():
            left_grad = grad_output.detach()
            right_grad = Tensor(
                -grad_output.data,
                dtype=grad_output.data.dtype,
            )
        else:
            left_grad = grad_output
            right_grad = Neg()(grad_output)
        return (
            unbroadcast(left_grad, left.shape),
            unbroadcast(right_grad, right.shape),
        )


class Div(Function):
    """Elementwise division with NumPy broadcasting."""

    def forward(self, left: xp.ndarray, right: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.true_divide(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs

        if is_grad_enabled():
            left_grad = Div()(grad_output, right)
            right_grad = Mul()(
                Neg()(Mul()(grad_output, left)),
                Pow()(right, -2),
            )
        else:
            left_grad = Tensor(
                xp.divide(grad_output.data, right.data),
                dtype=xp.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                -grad_output.data * left.data / xp.square(right.data),
                dtype=xp.result_type(
                    grad_output.data.dtype,
                    left.data.dtype,
                    right.data.dtype,
                ),
            )
        return (
            unbroadcast(left_grad, left.shape),
            unbroadcast(right_grad, right.shape),
        )


class Pow(Function):
    """Raise a Tensor to a Tensor or constant exponent."""

    def __init__(self, exponent: object | None = None) -> None:
        super().__init__()
        self._exponent = exponent

    def forward(self, *inputs: xp.ndarray) -> xp.ndarray:
        if len(inputs) == 1:
            return xp.asarray(xp.power(inputs[0], self._exponent))
        return xp.asarray(xp.power(inputs[0], inputs[1]))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,) * len(self.inputs)
        base = self.inputs[0]

        if len(self.inputs) == 1:
            exponent = Tensor(
                self._exponent,
                dtype=xp.dtype(xp.float32)
                if xp.isscalar(self._exponent)
                else xp.asarray(self._exponent).dtype,
            )
            left_grad = Mul()(
                grad_output,
                Mul()(exponent, Pow(self._exponent - 1)(base)),
            )
            return (left_grad,)

        exponent = self.inputs[1]
        exponent_minus_one = Tensor(
            exponent.data - 1,
            dtype=exponent.data.dtype,
        )
        if is_grad_enabled():
            left_grad = Mul()(
                grad_output,
                Mul()(exponent, Pow()(base, exponent_minus_one)),
            )
        else:
            left_grad = Tensor(
                grad_output.data
                * exponent.data
                * xp.power(base.data, exponent.data - 1),
                dtype=xp.result_type(
                    grad_output.data.dtype,
                    base.data.dtype,
                    exponent.data.dtype,
                ),
            )
        right_grad = Tensor(
            grad_output.data
            * xp.power(base.data, exponent.data)
            * xp.log(base.data),
            dtype=xp.result_type(
                grad_output.data.dtype,
                base.data.dtype,
                exponent.data.dtype,
            ),
        )
        return (
            unbroadcast(left_grad, base.shape),
            unbroadcast(right_grad, exponent.shape),
        )


class Neg(Function):
    """Negate a Tensor."""

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.negative(value))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        if not is_grad_enabled():
            return (grad_output.detach(),)
        return (Neg()(grad_output),)


class MatMul(Function):
    """Matrix multiplication for 1-D, 2-D, and batched 2-D tensors."""

    def forward(self, left: xp.ndarray, right: xp.ndarray) -> xp.ndarray:
        return xp.asarray(xp.matmul(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs

        if left.ndim == 1 and right.ndim == 1:
            left_grad = Tensor(
                grad_output.data * right.data,
                dtype=xp.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                grad_output.data * left.data,
                dtype=xp.result_type(grad_output.data.dtype, left.data.dtype),
            )
        elif left.ndim == 1:
            left_grad = Tensor(
                xp.matmul(grad_output.data, xp.swapaxes(right.data, -1, -2)),
                dtype=xp.result_type(grad_output.data.dtype, right.data.dtype),
            )
            if right.ndim == 2:
                right_grad = Tensor(
                    xp.outer(left.data, grad_output.data),
                    dtype=xp.result_type(left.data.dtype, grad_output.data.dtype),
                )
            else:
                right_grad = Tensor(
                    xp.matmul(
                        left.data.reshape((1,) * (right.ndim - 1) + (left.data.size,)),
                        grad_output.data.reshape(
                            grad_output.data.shape[:-1] + (grad_output.data.shape[-1],)
                        ),
                    ),
                    dtype=xp.result_type(left.data.dtype, grad_output.data.dtype),
                )
        elif right.ndim == 1:
            left_grad = Tensor(
                xp.multiply(
                    grad_output.data[..., xp.newaxis]
                    if grad_output.data.ndim > 1
                    else grad_output.data,
                    right.data,
                ),
                dtype=xp.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                xp.matmul(
                    xp.swapaxes(left.data, -1, -2),
                    grad_output.data,
                ),
                dtype=xp.result_type(left.data.dtype, grad_output.data.dtype),
            )
        else:
            left_grad = Tensor(
                xp.matmul(
                    grad_output.data,
                    xp.swapaxes(right.data, -1, -2),
                ),
                dtype=xp.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                xp.matmul(
                    xp.swapaxes(left.data, -1, -2),
                    grad_output.data,
                ),
                dtype=xp.result_type(left.data.dtype, grad_output.data.dtype),
            )
        return left_grad, right_grad