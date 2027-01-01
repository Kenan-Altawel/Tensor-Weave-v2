from __future__ import annotations

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.tensor import Tensor


class Parameter(Tensor):
    """A Tensor that represents a learnable Module parameter."""

    def __init__(
        self,
        data: object,
        dtype: xp.dtype | type | str | None = None,
    ) -> None:
        super().__init__(data, requires_grad=True, dtype=dtype)