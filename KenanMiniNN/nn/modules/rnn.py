from __future__ import annotations

import math

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.module import Module
from KenanMiniNN.nn.parameter import Parameter
from KenanMiniNN.ops.activation import ReLU as ReLUFunction
from KenanMiniNN.ops.activation import Sigmoid as SigmoidFunction
from KenanMiniNN.ops.activation import Tanh as TanhFunction


class RNNCell(Module):
    """A single recurrent step: h = activation(x @ W_ih.T + h @ W_hh.T + b)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        nonlinearity: str = "tanh",
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("RNNCell dimensions must be positive")
        if nonlinearity not in {"tanh", "relu"}:
            raise ValueError("nonlinearity must be 'tanh' or 'relu'")

        ih_bound = 1.0 / math.sqrt(input_size)
        hh_bound = 1.0 / math.sqrt(hidden_size)
        self.weight_ih = Parameter(
            xp.random.uniform(
                -ih_bound,
                ih_bound,
                size=(hidden_size, input_size),
            )
        )
        self.weight_hh = Parameter(
            xp.random.uniform(
                -hh_bound,
                hh_bound,
                size=(hidden_size, hidden_size),
            )
        )

        if bias:
            self.bias_ih = Parameter(
                xp.random.uniform(-ih_bound, ih_bound, size=(hidden_size,))
            )
            self.bias_hh = Parameter(
                xp.random.uniform(-hh_bound, hh_bound, size=(hidden_size,))
            )
        else:
            self.bias_ih = None
            self.bias_hh = None

        self.nonlinearity = nonlinearity

    def forward(self, input: Tensor, hx: Tensor | None = None) -> Tensor:
        if input.ndim != 2:
            raise ValueError("input must be a 2-D batch tensor")
        if input.shape[1] != self.weight_ih.shape[1]:
            raise ValueError("input_size does not match RNNCell input_size")

        batch_size = input.shape[0]
        hidden_size = self.weight_hh.shape[0]
        if hx is None:
            hx = Tensor(
                xp.zeros((batch_size, hidden_size), dtype=xp.float64),
                dtype=xp.float64,
            )
        else:
            if hx.ndim != 2:
                raise ValueError("hx must be a 2-D batch tensor")
            if hx.shape[1] != hidden_size:
                raise ValueError("hidden_size does not match RNNCell hidden_size")
            if hx.shape[0] != batch_size:
                raise ValueError("input and hx batch sizes must match")

        output = input @ self.weight_ih.transpose(1, 0)
        output = output + hx @ self.weight_hh.transpose(1, 0)
        if self.bias_ih is not None:
            output = output + self.bias_ih
        if self.bias_hh is not None:
            output = output + self.bias_hh

        if self.nonlinearity == "relu":
            return ReLUFunction()(output)
        return TanhFunction()(output)


class LSTMCell(Module):
    """A single LSTM step with combined input and hidden gate projections."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("LSTMCell dimensions must be positive")

        bound = 1.0 / math.sqrt(hidden_size)
        self.weight_ih = Parameter(
            xp.random.uniform(
                -bound,
                bound,
                size=(4 * hidden_size, input_size),
            )
        )
        self.weight_hh = Parameter(
            xp.random.uniform(
                -bound,
                bound,
                size=(4 * hidden_size, hidden_size),
            )
        )

        if bias:
            bias_ih = xp.zeros(4 * hidden_size)
            bias_ih[hidden_size : 2 * hidden_size] = 3.0
            self.bias_ih = Parameter(bias_ih)
            self.bias_hh = Parameter(xp.zeros(4 * hidden_size))
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(
        self,
        input: Tensor,
        hx: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        if input.ndim != 2:
            raise ValueError("input must be a 2-D batch tensor")
        if input.shape[1] != self.weight_ih.shape[1]:
            raise ValueError("input_size does not match LSTMCell input_size")

        batch_size = input.shape[0]
        hidden_size = self.weight_hh.shape[1]
        if hx is None:
            h_prev = Tensor(
                xp.zeros((batch_size, hidden_size), dtype=input.data.dtype),
                dtype=input.data.dtype,
            )
            c_prev = Tensor(
                xp.zeros((batch_size, hidden_size), dtype=input.data.dtype),
                dtype=input.data.dtype,
            )
        else:
            if not isinstance(hx, tuple) or len(hx) != 2:
                raise ValueError("hx must be a tuple of (hidden_state, cell_state)")
            h_prev, c_prev = hx
            for name, state in (("hidden_state", h_prev), ("cell_state", c_prev)):
                if not isinstance(state, Tensor) or state.ndim != 2:
                    raise ValueError(f"{name} must be a 2-D batch tensor")
                if state.shape[0] != batch_size:
                    raise ValueError("input and state batch sizes must match")
                if state.shape[1] != hidden_size:
                    raise ValueError("state hidden_size does not match LSTMCell")

        gates = input @ self.weight_ih.transpose(1, 0)
        gates = gates + h_prev @ self.weight_hh.transpose(1, 0)
        if self.bias_ih is not None:
            gates = gates + self.bias_ih
        if self.bias_hh is not None:
            gates = gates + self.bias_hh

        input_gate, forget_gate, candidate, output_gate = (
            gates[:, index * hidden_size : (index + 1) * hidden_size]
            for index in range(4)
        )
        input_gate = SigmoidFunction()(input_gate)
        forget_gate = SigmoidFunction()(forget_gate)
        candidate = TanhFunction()(candidate)
        output_gate = SigmoidFunction()(output_gate)

        c_next = forget_gate * c_prev + input_gate * candidate
        h_next = output_gate * TanhFunction()(c_next)
        return h_next, c_next