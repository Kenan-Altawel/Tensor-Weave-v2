import numpy as np

from KenanMiniNN import Tensor


x1 = Tensor(2.0, dtype=np.float64, requires_grad=True)
x2 = Tensor(3.0, dtype=np.float64, requires_grad=True)

z = (x1 * x2).log() * x2.sin()
z.backward()

print("z:", z.item())
print("dz/dx1:", x1.grad.item())
print("dz/dx2:", x2.grad.item())