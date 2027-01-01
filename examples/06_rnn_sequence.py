import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from KenanMiniNN import Tensor
from KenanMiniNN._backend import to_host
from KenanMiniNN.models import SequenceModel


sequence = Tensor(
    [[[1.0, 0.0], [0.5, 0.25]], [[0.0, 1.0], [0.25, 0.5]]],
    dtype=np.float64,
)
model = SequenceModel(input_size=2, hidden_size=4, num_classes=1)
output = model(sequence)

print("sequence shape:", sequence.shape)
print("output shape:", output.shape)
print("output:", to_host(output.data).tolist())