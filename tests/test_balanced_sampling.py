import numpy as np

from model import EnergySegDataset


def test_explicit_class_balanced_sampling_does_not_require_augmentor():
    dataset = EnergySegDataset.__new__(EnergySegDataset)
    dataset.all_samples = list(range(100))
    dataset.frames_per_epoch = 20
    dataset.fixed_subset = True
    dataset._fixed_current_indices = None
    dataset.subset_seed = 20260605
    dataset.current_indices = []
    dataset.augmentor = None
    dataset.class_balanced_sampling = True
    dataset.class_balanced_fraction = 0.5
    dataset.class_to_sample_indices = {12: [99]}

    dataset.reset_epoch()

    current = np.asarray(dataset.current_indices)
    assert np.count_nonzero(current == 99) >= 10


def test_class_balanced_sampling_can_focus_selected_classes():
    dataset = EnergySegDataset.__new__(EnergySegDataset)
    dataset.all_samples = list(range(200))
    dataset.frames_per_epoch = 60
    dataset.fixed_subset = True
    dataset._fixed_current_indices = None
    dataset.subset_seed = 20260605
    dataset.current_indices = []
    dataset.augmentor = None
    dataset.class_balanced_sampling = True
    dataset.class_balanced_fraction = 0.5
    dataset.class_balanced_classes = {10, 11}
    dataset.class_to_sample_indices = {
        5: [50],
        10: [110],
        11: [111],
    }

    dataset.reset_epoch()

    current = np.asarray(dataset.current_indices)
    selected_balanced = np.count_nonzero((current == 110) | (current == 111))
    unrelated_balanced = np.count_nonzero(current == 50)
    assert selected_balanced >= 25
    assert unrelated_balanced <= 1
