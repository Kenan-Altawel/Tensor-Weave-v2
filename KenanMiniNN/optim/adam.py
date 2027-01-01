from __future__ import annotations

from collections.abc import Iterable
import math

from KenanMiniNN._backend import xp

from KenanMiniNN.autograd.grad_mode import no_grad
from KenanMiniNN.nn.parameter import Parameter
from KenanMiniNN.optim.optimizer import Optimizer


class Adam(Optimizer):
    """Adaptive moment estimation with bias-corrected first and second moments."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("lr must be finite and non-negative")
        if (
            len(betas) != 2
            or any(not math.isfinite(beta) or beta < 0 or beta >= 1 for beta in betas)
        ):
            raise ValueError("betas must contain two finite values in [0, 1)")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")

        super().__init__(
            params,
            defaults={"lr": lr, "betas": betas, "eps": eps},
        )


    def step(self) -> None:
        with no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue

                    parameter_id = id(parameter)
                    state = self.state.setdefault(
                        parameter_id,
                        {
                            "step": 0,
                            "exp_avg": xp.zeros_like(parameter.data),
                            "exp_avg_sq": xp.zeros_like(parameter.data),
                        },
                    )
                    state["step"] += 1

                    gradient = parameter.grad.data
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg *= beta1
                    exp_avg += (1.0 - beta1) * gradient
                    exp_avg_sq *= beta2
                    exp_avg_sq += (1.0 - beta2) * xp.square(gradient)

                    step = state["step"]
                    corrected_avg = exp_avg / (1.0 - beta1**step)
                    corrected_avg_sq = exp_avg_sq / (1.0 - beta2**step)
                    parameter.data[...] -= (
                        lr * corrected_avg / (xp.sqrt(corrected_avg_sq) + eps)
                    )
