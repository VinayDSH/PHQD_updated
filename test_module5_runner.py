"""Offline tests for the Module 5 helper and synthetic data preparation."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.module5.run_epqd_experiment import _load_config, _make_dataset, train_epqd_single_model


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, x, _t):
        return self.linear(x)


def test_epqd_training_helper_import_and_bounded_cycle():
    torch.manual_seed(9)
    x0 = torch.tensor([[0.2, 0.4], [0.5, 0.1], [0.0, 0.8]])
    xt = x0 + 0.05
    t = torch.tensor([1, 2, 3])
    loader = DataLoader(TensorDataset(xt, x0, t), batch_size=2, shuffle=False)
    model = TinyDenoiser()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    train_losses, val_losses, elapsed = train_epqd_single_model(
        model, loader, loader, optimizer, torch.device("cpu"), epochs=3, max_steps=1
    )
    assert len(train_losses) == len(val_losses) == 1
    assert train_losses[0] >= 0 and val_losses[0] >= 0
    assert elapsed >= 0


def test_synthetic_patch_dataset_is_seeded_and_shaped():
    config = {
        "dataset": {"channels": 2, "height": 4, "width": 4, "patch_size": 2, "stride": 1},
        "diffusion": {"timesteps": 10, "beta_start": 0.001, "beta_end": 0.02},
    }
    first = _make_dataset(config, count=3, seed=17)
    second = _make_dataset(config, count=3, seed=17)
    assert first.tensors[0].shape == (3, 9, 8)
    assert first.tensors[1].shape == (3, 9, 8)
    assert torch.equal(first.tensors[0], second.tensors[0])
    assert torch.equal(first.tensors[2], second.tensors[2])


def test_module5_config_validation_is_clear(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        _load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("dataset: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required sections"):
        _load_config(bad)
