from __future__ import annotations

from KenanMiniNN._backend import xp

from KenanMiniNN._random import _get_rng
from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


class Dropout(Function):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("Dropout probability must be between 0 and 1")
        self.p = p

    def forward(self, value: xp.ndarray) -> xp.ndarray:
        if self.p == 0.0:
            return xp.asarray(value, copy=True)
        if self.p == 1.0:
            return xp.zeros_like(value)
        keep_probability = 1.0 - self.p
        mask = (_get_rng().random(value.shape) < keep_probability).astype(value.dtype)
        self.mask = mask
        return xp.asarray(value * mask / keep_probability)

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        if self.p == 1.0:
            return (
                Tensor(
                    xp.zeros_like(grad_output.data),
                    dtype=grad_output.data.dtype,
                ),
            )
        keep_probability = 1.0 - self.p
        mask = getattr(self, "mask", xp.ones_like(grad_output.data))
        return (
            Tensor(
                grad_output.data * mask / keep_probability,
                dtype=grad_output.data.dtype,
            ),
        )