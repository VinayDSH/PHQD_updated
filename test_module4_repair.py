"""Small, offline tests for Module 4 evaluation and config fixes."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.evaluation.compute_cost import compute_training_cost
from src.evaluation.flop_counter import profile_model_flops
from experiments.module4.train_classical_baselines import parse_yaml_config


def test_linear_flop_counter_counts_two_flops_per_mac():
    model = nn.Linear(3, 2, bias=True)
    result = profile_model_flops(model, torch.zeros(4, 3))
    assert result["linear_conv_forward_flops"] == 4 * 2 * 3 * 2
    assert "backward" in result["definition"]


def test_conv_flop_counter_and_training_scaling():
    model = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=True)
    result = profile_model_flops(model, torch.zeros(2, 2, 4, 4))
    assert result["linear_conv_forward_flops"] == 2 * 3 * 4 * 4 * 2 * 3 * 3 * 2
    cost = compute_training_cost(2, 3, result["linear_conv_forward_flops"],
                                 profile_batch_size=2, training_batch_size=4)
    assert cost["counted_training_forward_flops"] == result["linear_conv_forward_flops"] * 12
    assert cost["quantum_cost_included"] is False


def test_training_cost_counts_partial_final_batch_once():
    cost = compute_training_cost(
        n_epochs=2,
        n_batch=3,
        c_cls=20,
        profile_batch_size=2,
        training_batch_size=2,
        training_samples=5,
    )
    assert cost["counted_training_forward_flops"] == 100


def test_flop_counter_cleans_hooks_and_restores_mixed_modes_after_error():
    class RaisingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 2)

        def forward(self, x):
            self.linear(x)
            raise RuntimeError("intentional forward failure")

    model = RaisingModel().train()
    model.linear.eval()  # Preserve this mixed mode across profiling.
    with pytest.raises(RuntimeError, match="intentional forward failure"):
        profile_model_flops(model, torch.zeros(1, 3))

    assert model.training is True
    assert model.linear.training is False
    assert len(model.linear._forward_hooks) == 0


@pytest.mark.parametrize("kwargs", [
    {"n_epochs": 0, "n_batch": 1, "c_cls": 1},
    {"n_epochs": 1, "n_batch": 1, "c_cls": -1},
    {"n_epochs": 1, "n_batch": 1, "c_cls": 1, "profile_batch_size": 0},
])
def test_training_cost_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        compute_training_cost(**kwargs)


def test_module4_config_matches_runner_schema():
    root = Path(__file__).resolve().parents[1]
    config = parse_yaml_config(root / "configs" / "module4_baselines.yaml")
    assert config["dataset"]["train_samples"] > 0
    assert config["training"]["batch_size"] > 0
    assert set(("hqcld", "mlp", "fourier_mlp", "dequantized_surrogate", "unet")) <= set(config["models"])


def test_module4_config_rejects_missing_file_and_schema(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_yaml_config(tmp_path / "absent.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("dataset: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys"):
        parse_yaml_config(bad)
