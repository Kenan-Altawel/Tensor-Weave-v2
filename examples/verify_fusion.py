from __future__ import annotations

import numpy as np

from KenanMiniNN._backend import as_device, to_host
from KenanMiniNN import Tensor
from KenanMiniNN.nn import Module
from examples.self_driving_data import make_synthetic_self_driving_datasets
from examples.self_driving_model import (
    ImageOnlyModel,
    SelfDrivingFusionModel,
    SensorOnlyModel,
)
from examples.self_driving_training import evaluate_model, train_full_batch


_SEEDS = (0, 1, 2, 3, 4)
_TRAINING_UPDATES = 120
_LEARNING_RATE = 0.01


def _sample_keys(dataset) -> set[tuple[bytes, bytes, int]]:
    images, sensors, labels = dataset.tensors
    images_data = to_host(images.data)
    sensors_data = to_host(sensors.data)
    labels_data = to_host(labels.data)
    return {
        (
            images_data[index].tobytes(),
            sensors_data[index].tobytes(),
            int(labels_data[index]),
        )
        for index in range(len(dataset))
    }


def _train_and_measure(
    model_type: type[Module],
    train_inputs: tuple[Tensor, ...],
    test_inputs: tuple[Tensor, ...],
    train_labels: Tensor,
    test_labels: Tensor,
    seed: int,
) -> tuple[Module, float, float, float]:
    np.random.seed(seed)
    model = model_type()
    train_full_batch(
        model,
        train_inputs,
        train_labels,
        updates=_TRAINING_UPDATES,
        learning_rate=_LEARNING_RATE,
    )
    train_loss, train_accuracy = evaluate_model(
        model,
        train_inputs,
        train_labels,
    )
    _, test_accuracy = evaluate_model(model, test_inputs, test_labels)
    return model, train_loss, train_accuracy, test_accuracy


def main() -> None:
    results: list[dict[str, float | int]] = []

    for seed in _SEEDS:
        train_dataset, test_dataset = make_synthetic_self_driving_datasets(
            seed=seed,
        )
        overlap = len(_sample_keys(train_dataset) & _sample_keys(test_dataset))
        if overlap:
            raise AssertionError(
                f"seed {seed}: found {overlap} samples in both train and test"
            )

        train_images, train_sensors, train_labels = train_dataset.tensors
        test_images, test_sensors, test_labels = test_dataset.tensors
        train_inputs = (train_images, train_sensors)
        test_inputs = (test_images, test_sensors)

        fusion, fusion_loss, fusion_train, fusion_test = _train_and_measure(
            SelfDrivingFusionModel,
            train_inputs,
            test_inputs,
            train_labels,
            test_labels,
            seed,
        )
        _, image_loss, image_train, image_test = _train_and_measure(
            ImageOnlyModel,
            (train_images,),
            (test_images,),
            train_labels,
            test_labels,
            seed,
        )
        _, sensor_loss, sensor_train, sensor_test = _train_and_measure(
            SensorOnlyModel,
            (train_sensors,),
            (test_sensors,),
            train_labels,
            test_labels,
            seed,
        )

        order = as_device(np.random.default_rng(seed).permutation(len(test_dataset)))
        shuffled_images = Tensor(
            test_images.data[order],
            dtype=test_images.data.dtype,
        )
        shuffled_sensors = Tensor(
            test_sensors.data[order],
            dtype=test_sensors.data.dtype,
        )
        _, shuffled_images_accuracy = evaluate_model(
            fusion,
            (shuffled_images, test_sensors),
            test_labels,
        )
        _, shuffled_sensors_accuracy = evaluate_model(
            fusion,
            (test_images, shuffled_sensors),
            test_labels,
        )

        results.append(
            {
                "seed": seed,
                "train_test_overlap": overlap,
                "fusion_loss": fusion_loss,
                "fusion_train_accuracy": fusion_train,
                "fusion": fusion_test,
                "image_only_loss": image_loss,
                "image_only_train_accuracy": image_train,
                "image_only": image_test,
                "sensor_only_loss": sensor_loss,
                "sensor_only_train_accuracy": sensor_train,
                "sensor_only": sensor_test,
                "shuffled_images": shuffled_images_accuracy,
                "shuffled_sensors": shuffled_sensors_accuracy,
            }
        )

    for row in results:
        print(row)

    accuracy_metrics = (
        "fusion_train_accuracy",
        "fusion",
        "image_only_train_accuracy",
        "image_only",
        "sensor_only_train_accuracy",
        "sensor_only",
        "shuffled_images",
        "shuffled_sensors",
    )
    summary = {
        metric: {
            "mean": float(np.mean([row[metric] for row in results])),
            "minimum": float(np.min([row[metric] for row in results])),
        }
        for metric in accuracy_metrics
    }
    print({"across_seed_accuracy": summary})


if __name__ == "__main__":
    main()
