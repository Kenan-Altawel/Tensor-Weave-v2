from KenanMiniNN import Adam, MSELoss, Parameter, Tensor


parameter = Parameter([0.0, 0.0])
target = Tensor([1.0, -1.0])
loss_fn = MSELoss()
optimizer = Adam([parameter], lr=0.1)

initial_loss = loss_fn(parameter, target).item()
for _ in range(100):
    optimizer.zero_grad()
    loss = loss_fn(parameter, target)
    loss.backward()
    optimizer.step()

final_loss = loss_fn(parameter, target).item()
print("initial loss:", initial_loss)
print("final loss:", final_loss)
