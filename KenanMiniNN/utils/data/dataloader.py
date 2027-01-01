from __future__ import annotations

from collections.abc import Iterator
from typing import Callable

from KenanMiniNN._backend import as_device, xp

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.utils.data.dataset import Dataset
from KenanMiniNN.utils.data.sampler import RandomSampler, Sampler, SequentialSampler


def default_collate(samples: list) -> tuple | Tensor:
    if not samples:
        return ()
    if isinstance(samples[0], tuple):
        return tuple(
            default_collate([sample[index] for sample in samples])
            for index in range(len(samples[0]))
        )
    if isinstance(samples[0], Tensor):
        return Tensor(
            xp.stack([sample.data for sample in samples], axis=0),
            requires_grad=False,
            dtype=samples[0].data.dtype,
        )
    sample_type = type(samples[0])
    if (
        isinstance(samples[0], xp.ndarray)
        or sample_type.__module__.split(".", 1)[0] in {"numpy", "cupy"}
    ):
        return Tensor(
            xp.stack([as_device(sample) for sample in samples], axis=0),
            requires_grad=False,
        )
    if xp.isscalar(samples[0]):
        array = xp.asarray(samples)
        return Tensor(
            array,
            requires_grad=False,
            dtype=array.dtype,
        )
    return samples


class DataLoader:
    """Batch and optionally shuffle a Dataset."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        sampler: Sampler | None = None,
        collate_fn: Callable[[list], object] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not isinstance(dataset, Dataset):
            raise TypeError("dataset must be a Dataset")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.collate_fn = collate_fn or default_collate
        if sampler is not None:
            self.sampler = sampler
        elif shuffle:
            self.sampler = RandomSampler(len(dataset))
        else:
            self.sampler = SequentialSampler(len(dataset))

    def __len__(self) -> int:
        count = len(self.dataset)
        if self.drop_last:
            return count // self.batch_size
        return (count + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[object]:
        indices = list(self.sampler)
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]
            if self.drop_last and len(batch_indices) < self.batch_size:
                continue
            samples = [self.dataset[index] for index in batch_indices]
            yield self.collate_fn(samples)