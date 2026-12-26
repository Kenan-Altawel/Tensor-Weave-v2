import numpy as np
import pytest

from KenanMiniNN import Tensor
from KenanMiniNN.nn import Parameter
from KenanMiniNN.optim import Optimizer


def _adam_type():
    from KenanMiniNN.optim import Adam

    return Adam


def test_adam_is_exported_from_optimizer_and_package() -> None:
    import KenanMiniNN

    adam_type = _adam_type()
    assert KenanMiniNN.Adam is adam_type


def test_adam_first_step_uses_bias_corrected_moments() -> None:
    parameter = Parameter([1.0])
    parameter.grad = Tensor([0.5])
    optimizer = _adam_type()([parameter], lr=0.1)

    optimizer.step()

    np.testing.assert_allclose(parameter.data, [0.9], rtol=0, atol=5e-8)
    state = optimizer.state[id(parameter)]
    assert state["step"] == 1
    np.testing.assert_allclose(state["exp_avg"], [0.05])
    np.testing.assert_allclose(state["exp_avg_sq"], [0.00025])


def test_adam_second_step_uses_per_parameter_bias_correction() -> None:
    parameter = Parameter([1.0])
    optimizer = _adam_type()([parameter], lr=0.1)
    parameter.grad = Tensor([0.5])
    optimizer.step()

    parameter.grad = Tensor([0.25])
    optimizer.step()

    expected_m = 0.9 * 0.05 + 0.1 * 0.25
    expected_v = 0.999 * 0.00025 + 0.001 * 0.25**2
    expected_m_hat = expected_m / (1.0 - 0.9**2)
    expected_v_hat = expected_v / (1.0 - 0.999**2)
    expected_parameter = 0.9 - 0.1 * expected_m_hat / (
        np.sqrt(expected_v_hat) + 1e-8
    )

    assert optimizer.state[id(parameter)]["step"] == 2
    np.testing.assert_allclose(parameter.data, [expected_parameter], rtol=0, atol=5e-8)


def test_adam_skips_parameters_without_grad_and_keeps_independent_steps() -> None:
    active = Parameter([1.0])
    inactive = Parameter([2.0])
    optimizer = _adam_type()([active, inactive], lr=0.1)

    active.grad = Tensor([0.5])
    optimizer.step()
    np.testing.assert_array_equal(inactive.data, [2.0])
    assert id(inactive) not in optimizer.state

    active.grad = Tensor([0.25])
    inactive.grad = Tensor([0.25])
    optimizer.step()

    assert optimizer.state[id(active)]["step"] == 2
    assert optimizer.state[id(inactive)]["step"] == 1


def test_adam_inherits_zero_grad_and_respects_param_group_overrides() -> None:
    first = Parameter([1.0])
    second = Parameter([1.0])
    optimizer = _adam_type()([first], lr=0.1)
    optimizer.add_param_group({"params": [second], "lr": 0.01})

    first.grad = Tensor([0.5])
    second.grad = Tensor([0.5])
    optimizer.step()
    np.testing.assert_allclose(first.data, [0.9], atol=1e-8)
    np.testing.assert_allclose(second.data, [0.99], atol=1e-8)

    optimizer.zero_grad(set_to_none=True)
    assert first.grad is None
    assert second.grad is None

    first.grad = Tensor([1.0])
    second.grad = Tensor([1.0])
    optimizer.zero_grad(set_to_none=False)
    np.testing.assert_array_equal(first.grad.data, [0.0])
    np.testing.assert_array_equal(second.grad.data, [0.0])


def test_adam_step_preserves_parameter_and_autograd_metadata() -> None:
    parameter = Parameter([2.0])
    optimizer = _adam_type()([parameter], lr=0.01)
    loss = (parameter * parameter).sum()
    loss.backward()
    gradient = parameter.grad
    creator = parameter.creator

    optimizer.step()

    assert optimizer.param_groups[0]["params"][0] is parameter
    assert parameter.creator is creator
    assert parameter.grad is gradient
    assert parameter.creator is None


def test_adam_validates_hyperparameters() -> None:
    adam_type = _adam_type()
    parameter = Parameter([1.0])

    with pytest.raises(ValueError, match="lr"):
        adam_type([parameter], lr=-0.1)
    with pytest.raises(ValueError, match="betas"):
        adam_type([parameter], betas=(-0.1, 0.999))
    with pytest.raises(ValueError, match="betas"):
        adam_type([parameter], betas=(0.9, 1.0))
    with pytest.raises(ValueError, match="eps"):
        adam_type([parameter], eps=0.0)

    optimizer = adam_type([parameter], betas=(0.0, 0.0))
    assert optimizer.param_groups[0]["betas"] == (0.0, 0.0)

