import numpy as np
import pytest

from research.deep_training import dataset


def test_augmentation_rejected_for_validation():
    images = np.ones((6, 1, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="training"):
        dataset(images, np.arange(6), False, 2, augment=True)


def test_dataset_seed_is_repeatable_and_changes_order():
    images = np.arange(12, dtype=np.float32).reshape(12, 1, 1, 1)
    labels = np.arange(12, dtype=np.float32)
    def order(seed):
        batches = dataset(images, labels, True, 4, seed=seed).as_numpy_iterator()
        return np.concatenate([y for _, y in batches])
    np.testing.assert_array_equal(order(42), order(42))
    assert not np.array_equal(order(42), order(73))
