from collections import Counter

import numpy as np


def _cue_pairs(dataset) -> list[tuple[int, int]]:
    images, sensors, _ = dataset.tensors
    visual_bits = (
        images.data[:, 0, :, 5:7].mean(axis=(1, 2))
        > images.data[:, 0, :, 1:3].mean(axis=(1, 2))
    ).astype(np.int64)
    motion_bits = (sensors.data[:, :, 0].mean(axis=1) > 0.0).astype(np.int64)
    return list(zip(visual_bits.tolist(), motion_bits.tolist()))


def test_synthetic_self_driving_datasets_are_seeded_and_shaped() -> None:
    from examples.self_driving_data import make_synthetic_self_driving_datasets

    train, test = make_synthetic_self_driving_datasets(seed=2026)
    repeated_train, repeated_test = make_synthetic_self_driving_datasets(seed=2026)

    assert len(train) == 160
    assert len(test) == 80
    for actual, repeated in zip(train.tensors, repeated_train.tensors):
        np.testing.assert_array_equal(actual.data, repeated.data)
    for actual, repeated in zip(test.tensors, repeated_test.tensors):
        np.testing.assert_array_equal(actual.data, repeated.data)

    train_images, train_sensors, train_labels = train.tensors
    test_images, test_sensors, test_labels = test.tensors
    assert train_images.shape == (160, 1, 8, 8)
    assert train_sensors.shape == (160, 6, 4)
    assert train_labels.shape == (160,)
    assert train_labels.data.dtype.kind in "iu"
    assert test_images.shape == (80, 1, 8, 8)
    assert test_sensors.shape == (80, 6, 4)
    assert test_labels.shape == (80,)
    assert test_labels.data.dtype.kind in "iu"


def test_synthetic_self_driving_splits_preserve_joint_cue_pairs() -> None:
    from examples.self_driving_data import make_synthetic_self_driving_datasets

    train, test = make_synthetic_self_driving_datasets(seed=2026)
    expected_labels = {
        (0, 0): 0,
        (0, 1): 1,
        (1, 0): 2,
        (1, 1): 0,
    }

    for dataset, samples_per_pair in ((train, 40), (test, 20)):
        pairs = _cue_pairs(dataset)
        assert Counter(pairs) == {
            pair: samples_per_pair for pair in expected_labels
        }
        labels = dataset.tensors[2].data
        for index, pair in enumerate(pairs):
            assert labels[index] == expected_labels[pair]


def _self_driving_model_types():
    from examples.self_driving_model import (
        ImageOnlyModel,
        SelfDrivingFusionModel,
        SensorOnlyModel,
    )

    return SelfDrivingFusionModel, ImageOnlyModel, SensorOnlyModel


def test_self_driving_models_return_three_class_logits() -> None:
    from KenanMiniNN import Tensor

    fusion_type, image_type, sensor_type = _self_driving_model_types()
    images = Tensor(np.ones((3, 1, 8, 8), dtype=np.float32))
    sensors = Tensor(np.ones((3, 6, 4), dtype=np.float32))

    assert fusion_type()(images, sensors).shape == (3, 3)
    assert image_type()(images).shape == (3, 3)
    assert sensor_type()(sensors).shape == (3, 3)


def test_self_driving_models_reject_invalid_image_and_sensor_shapes() -> None:
    import pytest

    from KenanMiniNN import Tensor

    fusion_type, image_type, sensor_type = _self_driving_model_types()
    fusion_model = fusion_type()
    image_model = image_type()
    sensor_model = sensor_type()
    valid_images = Tensor(np.ones((2, 1, 8, 8), dtype=np.float32))
    valid_sensors = Tensor(np.ones((2, 6, 4), dtype=np.float32))

    invalid_images = (
        Tensor(np.ones((2, 8, 8), dtype=np.float32)),
        Tensor(np.ones((2, 3, 8, 8), dtype=np.float32)),
        Tensor(np.ones((2, 1, 8, 7), dtype=np.float32)),
    )
    for images in invalid_images:
        with pytest.raises(ValueError, match="image"):
            image_model(images)
        with pytest.raises(ValueError, match="image"):
            fusion_model(images, valid_sensors)

    invalid_sensors = (
        Tensor(np.ones((2, 4), dtype=np.float32)),
        Tensor(np.ones((2, 6, 3), dtype=np.float32)),
        Tensor(np.ones((2, 0, 4), dtype=np.float32)),
    )
    for sensors in invalid_sensors:
        with pytest.raises(ValueError, match="sensor"):
            sensor_model(sensors)
        with pytest.raises(ValueError, match="sensor"):
            fusion_model(valid_images, sensors)

    with pytest.raises(ValueError, match="batch"):
        fusion_model(valid_images, Tensor(np.ones((3, 6, 4), dtype=np.float32)))


def test_backward_and_adam_update_reach_all_three_branches() -> None:
    from KenanMiniNN import Adam, CrossEntropyLoss
    from examples.self_driving_data import make_synthetic_self_driving_datasets

    fusion_type, _, _ = _self_driving_model_types()
    train, _ = make_synthetic_self_driving_datasets(
        train_per_pair=2,
        test_per_pair=1,
    )
    images, sensors, labels = train.tensors
    np.random.seed(2026)
    model = fusion_type()
    parameters = dict(model.named_parameters())
    checked_names = (
        "visual_encoder.convolution.weight",
        "visual_encoder.projection.weight",
        "motion_encoder.cell.weight_ih",
        "motion_encoder.cell.weight_hh",
        "fusion.linear.weight",
        "classifier.weight",
    )
    before = {
        name: parameters[name].data.copy()
        for name in checked_names
    }

    CrossEntropyLoss()(model(images, sensors), labels).backward()

    for name in checked_names:
        gradient = parameters[name].grad
        assert gradient is not None
        assert np.isfinite(gradient.data).all()
        assert np.linalg.norm(gradient.data) > 0.0

    Adam(model.parameters(), lr=0.01).step()

    for name in checked_names:
        assert not np.array_equal(parameters[name].data, before[name])


def test_self_driving_fusion_overfits_all_four_joint_cue_pairs() -> None:
    from KenanMiniNN import CrossEntropyLoss
    from examples.self_driving_data import make_synthetic_self_driving_datasets
    from examples.self_driving_model import SelfDrivingFusionModel
    from examples.self_driving_training import train_full_batch

    train, _ = make_synthetic_self_driving_datasets(
        train_per_pair=1,
        test_per_pair=1,
    )
    images, sensors, labels = train.tensors
    np.random.seed(2026)
    model = SelfDrivingFusionModel()

    train_full_batch(
        model,
        (images, sensors),
        labels,
        updates=250,
        learning_rate=0.03,
    )

    logits = model(images, sensors)
    loss = CrossEntropyLoss()(logits, labels)
    accuracy = np.mean(np.argmax(logits.data, axis=1) == labels.data)
    assert accuracy == 1.0
    assert loss.item() < 0.05
