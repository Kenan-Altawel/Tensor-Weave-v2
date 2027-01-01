from __future__ import annotations

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


class MSE(Function):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        prediction: xp.ndarray,
        target: xp.ndarray,
    ) -> xp.ndarray:
        squared = xp.square(prediction - target)
        if self.reduction == "none":
            return xp.asarray(squared)
        if self.reduction == "sum":
            return xp.asarray(xp.sum(squared))
        return xp.asarray(xp.mean(squared))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        prediction, target = self.inputs
        difference = prediction.data - target.data
        if self.reduction == "none":
            gradient = 2.0 * difference
            if grad_output.shape != prediction.shape:
                gradient = xp.asarray(grad_output.data).reshape(prediction.shape) * gradient
        elif self.reduction == "sum":
            gradient = 2.0 * difference
            gradient = xp.broadcast_to(grad_output.data, difference.shape) * gradient
        else:
            gradient = (2.0 / difference.size) * difference
            gradient = xp.broadcast_to(grad_output.data, difference.shape) * gradient
        return (
            Tensor(gradient, dtype=prediction.data.dtype),
            None,
        )


class CrossEntropy(Function):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        logits: xp.ndarray,
        labels: xp.ndarray,
    ) -> xp.ndarray:
        if logits.ndim != 2:
            raise ValueError("CrossEntropy logits must have shape (N, C)")
        if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
            raise ValueError("labels must have shape (N,) matching logits")
        if labels.dtype.kind not in "iu":
            raise ValueError("labels must use integer dtype")

        shifted = logits - xp.max(logits, axis=1, keepdims=True)
        log_partition = xp.log(
            xp.sum(xp.exp(shifted), axis=1, keepdims=False)
        )
        rows = xp.arange(logits.shape[0])
        losses = log_partition - shifted[rows, labels.astype(xp.int64)]
        if self.reduction == "none":
            return xp.asarray(losses)
        if self.reduction == "sum":
            return xp.asarray(xp.sum(losses))
        return xp.asarray(xp.mean(losses))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        logits, labels = self.inputs
        shifted = logits.data - xp.max(logits.data, axis=1, keepdims=True)
        probabilities = xp.exp(shifted)
        probabilities /= xp.sum(probabilities, axis=1, keepdims=True)

        gradient = probabilities
        rows = xp.arange(logits.shape[0])
        gradient[rows, labels.data.astype(xp.int64)] -= 1.0

        if self.reduction == "none":
            scale = grad_output.data[:, None]
        elif self.reduction == "sum":
            scale = grad_output.data
        else:
            scale = grad_output.data / logits.shape[0]
        gradient = xp.asarray(gradient * scale)
        return (
            Tensor(gradient, dtype=logits.data.dtype),
            None,
        )