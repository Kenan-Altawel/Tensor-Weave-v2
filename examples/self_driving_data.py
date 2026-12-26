from __future__ import annotations

import numpy as np

from KenanMiniNN.utils.data import TensorDataset


_LABEL_BY_CUE = {
    (0, 0): 0,
    (0, 1): 1,
    (1, 0): 2,
    (1, 1): 0,
}


def _generate_split(
    rng: np.random.Generator,
    samples_per_pair: int,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    sensor_sequences: list[np.ndarray] = []
    labels: list[int] = []

    for (visual_bit, motion_bit), label in _LABEL_BY_CUE.items():
        for _ in range(samples_per_pair):
            image = np.zeros((1, 8, 8), dtype=np.float32)
            stripe = slice(1, 3) if visual_bit == 0 else slice(5, 7)
            image[0, :, stripe] = 1.0
            image += rng.normal(0.0, 0.03, image.shape).astype(np.float32)

            sensors = rng.normal(
                0.0,
                0.2,
                size=(sequence_length, 4),
            ).astype(np.float32)
            sensors[:, 0] = (
                -1.0 if motion_bit == 0 else 1.0
            ) + rng.normal(0.0, 0.05, size=sequence_length).astype(np.float32)

            images.append(image)
            sensor_sequences.append(sensors)
            labels.append(label)

    order = rng.permutation(len(labels))
    return (
        np.asarray(images, dtype=np.float32)[order],
        np.asarray(sensor_sequences, dtype=np.float32)[order],
        np.asarray(labels, dtype=np.int64)[order],
    )


def make_synthetic_self_driving_datasets(
    train_per_pair: int = 40,
    test_per_pair: int = 20,
    sequence_length: int = 6,
    seed: int = 2026,
) -> tuple[TensorDataset, TensorDataset]:
    """Create stratified synthetic image/sensor datasets for the example."""
    if train_per_pair <= 0 or test_per_pair <= 0 or sequence_length <= 0:
        raise ValueError("sample counts and sequence_length must be positive")

    rng = np.random.default_rng(seed)
    train_data = _generate_split(rng, train_per_pair, sequence_length)
    test_data = _generate_split(rng, test_per_pair, sequence_length)
    return TensorDataset(*train_data), TensorDataset(*test_data)
