from __future__ import annotations

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.module import Module
from KenanMiniNN.nn.modules.linear import Linear
from KenanMiniNN.nn.modules.rnn import LSTMCell, RNNCell


class SequenceModel(Module):
    """Unroll an RNNCell over a batch-major sequence."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.rnn = RNNCell(input_size, hidden_size, bias=bias)
        self.output = Linear(hidden_size, num_classes, bias=bias)

    def forward(self, sequence: Tensor, hx: Tensor | None = None) -> Tensor:
        if sequence.ndim != 3:
            raise ValueError("sequence must be a 3-D batch/time/input tensor")
        if sequence.shape[2] != self.rnn.weight_ih.shape[1]:
            raise ValueError("sequence input_size does not match the RNN")

        batch_size = sequence.shape[0]
        time_steps = sequence.shape[1]
        if hx is not None:
            if hx.ndim != 2:
                raise ValueError("hx must be a 2-D batch tensor")
            if hx.shape[0] != batch_size:
                raise ValueError("sequence and hx batch sizes must match")
            if hx.shape[1] != self.rnn.weight_hh.shape[0]:
                raise ValueError("hx hidden_size does not match RNN hidden_size")

        state = hx
        for step in range(time_steps):
            state = self.rnn(sequence[:, step, :], state)
        if state is None:
            raise RuntimeError("SequenceModel requires at least one time step")
        return self.output(state)


class LSTMSequenceModel(Module):
    """Unroll an LSTMCell over a batch-first sequence."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.lstm = LSTMCell(input_size, hidden_size, bias=bias)
        self.output = Linear(hidden_size, num_classes, bias=bias)

    def forward(
        self,
        sequence: Tensor,
        hx: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        if sequence.ndim != 3:
            raise ValueError("sequence must have shape (batch, time, input_size)")
        if sequence.shape[2] != self.lstm.weight_ih.shape[1]:
            raise ValueError("sequence input_size does not match LSTM input_size")
        if sequence.shape[1] == 0:
            raise ValueError("sequence time dimension must be nonempty")

        if hx is not None:
            if not isinstance(hx, tuple) or len(hx) != 2:
                raise ValueError("hx must be a tuple of (hidden_state, cell_state)")
            hidden_size = self.lstm.weight_hh.shape[1]
            for name, state in (("hidden_state", hx[0]), ("cell_state", hx[1])):
                if not isinstance(state, Tensor) or state.ndim != 2:
                    raise ValueError(f"{name} must be a 2-D batch tensor")
                if state.shape[0] != sequence.shape[0]:
                    raise ValueError("sequence and state batch sizes must match")
                if state.shape[1] != hidden_size:
                    raise ValueError("state hidden_size does not match LSTM")

        state = hx
        for step in range(sequence.shape[1]):
            state = self.lstm(sequence[:, step, :], state)
        if state is None:
            raise RuntimeError("LSTMSequenceModel requires a nonempty sequence")
        return self.output(state[0])