import numpy as np
import pytest

import KenanMiniNN._backend as backend
from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.modules.conv import Conv2d


def test_conv2d_forward_shape() -> None:
    conv = Conv2d(1, 2, kernel_size=3, padding=1)
    conv.weight.data[...] = np.arange(18, dtype=np.float32).reshape(2, 1, 3, 3)
    conv.bias.data[...] = [1.0, 2.0]

    output = conv(Tensor(np.ones((1, 1, 4, 4))))

    assert output.shape == (1, 2, 4, 4)
    assert conv.weight.shape == (2, 1, 3, 3)
    assert conv.bias is not None


def test_conv2d_stride_padding_output_shape() -> None:
    conv = Conv2d(
        3,
        2,
        kernel_size=(3, 2),
        stride=(2, 1),
        padding=(1, 0),
    )
    output = conv(Tensor(np.ones((2, 3, 8, 7))))

    assert output.shape == (2, 2, 4, 6)


def test_conv2d_gradcheck() -> None:
    input_tensor = Tensor(
        np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4),
        dtype=np.float64,
        requires_grad=True,
    )
    weight = Tensor(
        np.arange(9, dtype=np.float64).reshape(1, 1, 3, 3),
        dtype=np.float64,
        requires_grad=True,
    )
    bias = Tensor([0.25], dtype=np.float64, requires_grad=True)

    def function(x, w, b):
        from KenanMiniNN.ops.conv import Conv2d as ConvFunction
        return ConvFunction(stride=(1, 1), padding=(1, 1))(x, w, b)

    assert gradcheck(function, [input_tensor, weight, bias])


def test_conv2d_parameter_grads() -> None:
    conv = Conv2d(1, 1, kernel_size=2)
    conv.weight.data[...] = 1.0
    conv.bias.data[...] = 0.5
    input_tensor = Tensor(
        np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3),
        requires_grad=True,
    )

    conv(input_tensor).sum().backward()

    assert input_tensor.grad is not None
    assert conv.weight.grad is not None
    assert conv.bias is not None
    assert conv.bias.grad is not None
    assert conv.weight.grad.shape == conv.weight.shape
    assert conv.bias.grad.shape == conv.bias.shape


def test_conv2d_matches_reference_and_no_bias() -> None:
    from tests.reference import conv2d_forward_reference

    input_array = np.arange(48, dtype=np.float32).reshape(1, 3, 4, 4)
    weight = np.arange(54, dtype=np.float32).reshape(2, 3, 3, 3)
    conv = Conv2d(
        3,
        2,
        kernel_size=(3, 3),
        stride=(2, 1),
        padding=(1, 1),
        bias=False,
    )
    conv.weight.data[...] = weight

    fast = conv(Tensor(input_array)).data
    reference = conv2d_forward_reference(
        input_array,
        weight,
        stride=(2, 1),
        padding=(1, 1),
    )

    np.testing.assert_allclose(fast, reference)


def _spatial_loop_backward_reference(
    xp,
    input_array,
    weight,
    grad_output,
    stride,
    padding,
):
    stride_height, stride_width = stride
    pad_height, pad_width = padding
    batch, in_channels, height, width = input_array.shape
    out_channels, _, kernel_height, kernel_width = weight.shape
    padded = xp.pad(
        input_array,
        (
            (0, 0),
            (0, 0),
            (pad_height, pad_height),
            (pad_width, pad_width),
        ),
    )
    output_height, output_width = grad_output.shape[2:]
    windows = xp.lib.stride_tricks.sliding_window_view(
        padded,
        (kernel_height, kernel_width),
        axis=(2, 3),
    )[:, :, ::stride_height, ::stride_width, :, :]
    columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
        batch * output_height * output_width,
        in_channels * kernel_height * kernel_width,
    )
    grad_matrix = grad_output.transpose(0, 2, 3, 1).reshape(
        batch * output_height * output_width,
        out_channels,
    )
    grad_weight = (
        grad_matrix.T @ columns
    ).reshape(out_channels, in_channels, kernel_height, kernel_width)
    grad_columns = (grad_matrix @ weight.reshape(out_channels, -1)).reshape(
        batch,
        output_height,
        output_width,
        in_channels,
        kernel_height,
        kernel_width,
    )
    grad_padded = xp.zeros_like(padded)
    for batch_index in range(batch):
        for out_row in range(output_height):
            row = out_row * stride_height
            for out_column in range(output_width):
                column = out_column * stride_width
                grad_padded[
                    batch_index,
                    :,
                    row:row + kernel_height,
                    column:column + kernel_width,
                ] += grad_columns[batch_index, out_row, out_column]

    grad_input = grad_padded[
        :,
        :,
        pad_height:pad_height + height if pad_height else height,
        pad_width:pad_width + width if pad_width else width,
    ]
    grad_bias = xp.sum(grad_output, axis=(0, 2, 3))
    return grad_padded, grad_input, grad_weight, grad_bias, padded, grad_columns


def _spatial_loop_forward_reference(
    xp,
    input_array,
    weight,
    bias,
    stride,
    padding,
):
    stride_height, stride_width = stride
    pad_height, pad_width = padding
    batch, _, height, width = input_array.shape
    out_channels, _, kernel_height, kernel_width = weight.shape
    output_height = (
        height + 2 * pad_height - kernel_height
    ) // stride_height + 1
    output_width = (
        width + 2 * pad_width - kernel_width
    ) // stride_width + 1
    padded = xp.pad(
        input_array,
        (
            (0, 0),
            (0, 0),
            (pad_height, pad_height),
            (pad_width, pad_width),
        ),
    )
    output = xp.empty(
        (batch, out_channels, output_height, output_width),
        dtype=xp.result_type(input_array.dtype, weight.dtype),
    )
    for batch_index in range(batch):
        for out_channel in range(out_channels):
            for out_row in range(output_height):
                row = out_row * stride_height
                for out_column in range(output_width):
                    column = out_column * stride_width
                    patch = padded[
                        batch_index,
                        :,
                        row:row + kernel_height,
                        column:column + kernel_width,
                    ]
                    output[batch_index, out_channel, out_row, out_column] = xp.sum(
                        patch * weight[out_channel]
                    )
    output += bias.reshape(1, -1, 1, 1)
    return output


@pytest.mark.parametrize(
    ("kernel_size", "stride", "padding"),
    [
        ((3, 2), (2, 1), (1, 0)),
        ((2, 3), (3, 2), (2, 1)),
    ],
)
@pytest.mark.parametrize("backend_name", ["numpy", "cupy"])
def test_conv2d_forward_and_backward_match_spatial_loop_reference(
    kernel_size,
    stride,
    padding,
    backend_name,
):
    previous_backend = backend.get_backend()
    try:
        try:
            backend.set_backend(backend_name)
        except RuntimeError as error:
            if backend_name == "cupy":
                pytest.skip(f"CuPy/CUDA unavailable: {error}")
            raise

        xp = backend.import_array_module()
        random = np.random.default_rng(123)
        input_array = random.standard_normal((2, 2, 8, 9)).astype(np.float32)
        weight = random.standard_normal((3, 2, *kernel_size)).astype(np.float32)
        bias = random.standard_normal(3).astype(np.float32)
        padded_height = input_array.shape[2] + 2 * padding[0]
        padded_width = input_array.shape[3] + 2 * padding[1]
        output_height = (padded_height - kernel_size[0]) // stride[0] + 1
        output_width = (padded_width - kernel_size[1]) // stride[1] + 1
        grad_output = random.standard_normal(
            (2, 3, output_height, output_width)
        ).astype(np.float32)

        input_device = backend.as_device(input_array)
        weight_device = backend.as_device(weight)
        grad_output_device = backend.as_device(grad_output)
        (
            expected_padded,
            expected_input,
            expected_weight,
            expected_bias,
            padded,
            grad_columns,
        ) = _spatial_loop_backward_reference(
            xp,
            input_device,
            weight_device,
            grad_output_device,
            stride,
            padding,
        )
        expected_output = _spatial_loop_forward_reference(
            xp,
            input_device,
            weight_device,
            backend.as_device(bias),
            stride,
            padding,
        )

        from KenanMiniNN.ops.conv import _col2im

        xp.testing.assert_allclose(
            _col2im(grad_columns, padded, stride),
            expected_padded,
            rtol=1e-5,
            atol=1e-5,
        )

        input_tensor = Tensor(input_array, requires_grad=True)
        weight_tensor = Tensor(weight, requires_grad=True)
        bias_tensor = Tensor(bias, requires_grad=True)
        from KenanMiniNN.ops.conv import Conv2d as Conv2dFunction

        output = Conv2dFunction(stride=stride, padding=padding)(
            input_tensor,
            weight_tensor,
            bias_tensor,
        )
        np.testing.assert_allclose(
            backend.to_host(output.data),
            backend.to_host(expected_output),
            rtol=1e-5,
            atol=1e-5,
        )
        output.backward(Tensor(grad_output))

        assert input_tensor.grad is not None
        assert weight_tensor.grad is not None
        assert bias_tensor.grad is not None
        for actual, expected in (
            (input_tensor.grad.data, expected_input),
            (weight_tensor.grad.data, expected_weight),
            (bias_tensor.grad.data, expected_bias),
        ):
            np.testing.assert_allclose(
                backend.to_host(actual),
                backend.to_host(expected),
                rtol=1e-5,
                atol=1e-5,
            )
    finally:
        backend.set_backend(previous_backend)