"""Module-level forward operation counts for common classical layers.

Counts multiply and add as two FLOPs for ``nn.Linear`` and ``nn.Conv2d``.
Functional operations, normalization/activation layers, backward passes, and
quantum simulator work are intentionally excluded. Results are a partial
classical forward count, not a whole-model or training FLOP measurement.
"""

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


def profile_model_flops(model: nn.Module, inputs: torch.Tensor, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Count Conv2d/Linear forward MAC FLOPs for one model invocation."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor")

    total = 0
    per_type = {"Linear": 0, "Conv2d": 0}
    handles = []

    def count_linear(module: nn.Linear, _input: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal total
        flops = int(output.numel() * module.in_features * 2)
        total += flops
        per_type["Linear"] += flops

    def count_conv2d(module: nn.Conv2d, _input: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal total
        kernel_macs = (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        flops = int(output.numel() * kernel_macs * 2)
        total += flops
        per_type["Conv2d"] += flops

    for module in model.modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(count_linear))
        elif isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(count_conv2d))
    # Preserve every module's mode independently. ``model.train(flag)`` on
    # restoration would overwrite intentionally mixed child-module states.
    training_states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            model(inputs, *args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
        for module, was_training in training_states:
            module.training = was_training

    return {
        "linear_conv_forward_flops": total,
        "per_module_type_flops": per_type,
        "counted_module_types": [name for name in per_type if any(
            isinstance(module, nn.Linear if name == "Linear" else nn.Conv2d) for module in model.modules()
        )],
        "definition": "2 FLOPs per multiply-accumulate in nn.Linear/nn.Conv2d; excludes other operators, backward, and quantum simulator work",
    }
