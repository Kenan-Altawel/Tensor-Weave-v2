from __future__ import annotations

import numpy as np

from KenanMiniNN import DataLoader, Tensor
from examples.self_driving_data import make_synthetic_self_driving_datasets
from examples.self_driving_model import (
    ImageOnlyModel,
    SelfDrivingFusionModel,
    SensorOnlyModel,
)
from examples.self_driving_training import evaluate_model, train_full_batch


_TRAINING_UPDATES = 120
_LEARNING_RATE = 0.01
_SEED = 2026


def _full_batch(dataset) -> tuple[Tensor, Tensor, Tensor]:
    return next(iter(DataLoader(dataset, batch_size=len(dataset))))


def main() -> int:
    train_dataset, test_dataset = make_synthetic_self_driving_datasets()
    train_images, train_sensors, train_labels = _full_batch(train_dataset)
    test_images, test_sensors, test_labels = _full_batch(test_dataset)

    configurations = (
        (
            "fusion",
            SelfDrivingFusionModel,
            (train_images, train_sensors),
            (test_images, test_sensors),
        ),
        (
            "image-only",
            ImageOnlyModel,
            (train_images,),
            (test_images,),
        ),
        (
            "sensor-only",
            SensorOnlyModel,
            (train_sensors,),
            (test_sensors,),
        ),
    )
    results: dict[str, tuple[float, float, float]] = {}

    for name, model_type, train_inputs, test_inputs in configurations:
        np.random.seed(_SEED)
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
        _, test_accuracy = evaluate_model(
            model,
            test_inputs,
            test_labels,
        )
        results[name] = (train_loss, train_accuracy, test_accuracy)
        print(
            f"{name}: loss={train_loss:.6f} "
            f"train_accuracy={train_accuracy:.3f} "
            f"test_accuracy={test_accuracy:.3f}"
        )

    fusion_test_accuracy = results["fusion"][2]
    benchmark_met = fusion_test_accuracy >= 0.85 and all(
        fusion_test_accuracy >= results[name][2] + 0.20
        for name in ("image-only", "sensor-only")
    )
    print(f"benchmark: {'PASS' if benchmark_met else 'NOT MET'}")
    if not benchmark_met:
        print("Investigate the observed result; do not tune against the test split.")
    return 0 if benchmark_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
