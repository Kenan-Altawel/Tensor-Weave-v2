from KenanMiniNN import Tensor


value = Tensor(3.0, requires_grad=True)
cube = value * value * value

cube.backward(create_graph=True)
first_derivative = value.grad
assert first_derivative is not None

value.grad = None
first_derivative.backward(create_graph=True)
second_derivative = value.grad
assert second_derivative is not None

value.grad = None
second_derivative.backward()
third_derivative = value.grad
assert third_derivative is not None

print("first derivative:", first_derivative.item())
print("second derivative:", second_derivative.item())
print("third derivative:", third_derivative.item())