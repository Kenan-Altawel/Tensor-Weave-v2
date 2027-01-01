from __future__ import annotations

from collections.abc import Iterable

from KenanMiniNN._backend import xp

from KenanMiniNN.nn.parameter import Parameter


def clip_grad_norm_(
    parameters: Iterable[Parameter],
    max_norm: float,
    norm_type: float = 2.0,
) -> float:
    """Clip parameter gradients to a global maximum norm in place."""
    if not xp.isfinite(max_norm) or max_norm < 0:
        raise ValueError("max_norm must be a finite non-negative number")
    if not xp.isfinite(norm_type) or norm_type <= 0:
        raise ValueError("norm_type must be finite and positive")

    gradients = [
        parameter.grad.data
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        return 0.0

    if xp.isinf(norm_type):
        total_norm = max(float(xp.max(xp.abs(gradient))) for gradient in gradients)
    else:
        scale = max(
            float(xp.max(xp.abs(gradient)))
            for gradient in gradients
        )
        if scale == 0.0:
            total_norm = 0.0
        else:
            scaled_sum = sum(
                float(
                    xp.sum(
                        xp.power(xp.abs(gradient) / scale, norm_type),
                        dtype=xp.float64,
                    )
                )
                for gradient in gradients
            )
            total_norm = float(scale * scaled_sum ** (1.0 / norm_type))

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for gradient in gradients:
            gradient *= clip_coef

    return total_norm