from __future__ import annotations

from collections.abc import Callable, Sequence

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.tensor import Tensor


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-5,
    atol: float = 1e-5,
    rtol: float = 1e-3,
) -> bool:
    """Compare analytical gradients with central numerical differences."""
    for original in inputs:
        if not isinstance(original, Tensor):
            raise TypeError("inputs must be a sequence of Tensors")
        if original.data.dtype.kind != "f":
            raise TypeError("gradcheck inputs must be floating-point")

    analytical_inputs = tuple(
        Tensor(original.data, dtype=xp.float64, requires_grad=True)
        for original in inputs
    )
    output = fn(*analytical_inputs)
    if not isinstance(output, Tensor):
        raise TypeError("gradcheck function must return a Tensor")

    projection = xp.random.default_rng(0).standard_normal(output.shape)
    if output.data.size == 1:
        projection = xp.ones_like(output.data)
    output.backward(Tensor(projection, dtype=xp.float64))

    for input_index, analytical in enumerate(analytical_inputs):
        if analytical.grad is None:
            return False
        numerical = xp.zeros_like(analytical.data)
        for index in xp.ndindex(analytical.data.shape):
            positive_inputs = [
                Tensor(value.data, dtype=xp.float64, requires_grad=True)
                for value in analytical_inputs
            ]
            negative_inputs = [
                Tensor(value.data, dtype=xp.float64, requires_grad=True)
                for value in analytical_inputs
            ]
            positive_inputs[input_index].data[index] += eps
            negative_inputs[input_index].data[index] -= eps
            plus = fn(*positive_inputs)
            minus = fn(*negative_inputs)
            numerical[index] = (
                xp.sum(plus.data * projection)
                - xp.sum(minus.data * projection)
            ) / (2.0 * eps)
        if not xp.allclose(
            analytical.grad.data,
            numerical,
            atol=atol,
            rtol=rtol,
        ):
            return False
    return True