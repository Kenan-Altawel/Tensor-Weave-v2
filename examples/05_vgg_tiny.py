import numpy as np

from KenanMiniNN import CrossEntropyLoss, SGD, Tensor
from KenanMiniNN.models import VGG


np.random.seed(123)
model = VGG(
    config=[4, "M"],
    in_channels=1,
    num_classes=2,
    input_size=(4, 4),
    batch_norm=False,
    dropout_p=0.0,
)

images = np.zeros((4, 1, 4, 4), dtype=np.float32)
images[0, 0, 1, :] = 1.0
images[1, 0, 2, :] = 1.0
images[2, 0, :, 1] = 1.0
images[3, 0, :, 2] = 1.0
inputs = Tensor(images)
labels = Tensor([0, 0, 1, 1], dtype=np.int64)

loss_fn = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=0.1)
optimizer.zero_grad()
logits = model(inputs)
loss = loss_fn(logits, labels)
loss.backward()
optimizer.step()

print("logits shape:", logits.shape)
print("loss:", loss.item())