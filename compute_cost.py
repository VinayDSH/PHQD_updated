"""Transparent accounting for counted classical forward-layer operations.

The existing project does not define a supported quantum simulator cost
model. This module therefore does not convert qubit counts, circuit depth, or
PennyLane simulator work into FLOPs.
"""

import math
from typing import Any, Dict, List, Optional


def compute_training_cost(
    n_epochs: int,
    n_batch: int,
    c_cls: float,
    *,
    profile_batch_size: int = 1,
    training_batch_size: int = 1,
    training_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Scale a measured layer-level forward count to the training dataset.

    ``c_cls`` must be the count returned by ``profile_model_flops`` for a
    batch of ``profile_batch_size``. ``c_train`` is the aggregate counted
    Linear/Conv2d forward FLOPs over epochs and batches. It excludes backward
    work and all quantum simulator operations.
    """
    if n_epochs <= 0 or n_batch <= 0:
        raise ValueError("n_epochs and n_batch must be positive")
    if profile_batch_size <= 0 or training_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    if not math.isfinite(float(c_cls)) or c_cls < 0:
        raise ValueError("c_cls must be finite and non-negative")
    per_sample = float(c_cls) / profile_batch_size
    if training_samples is not None:
        if training_samples <= 0:
            raise ValueError("training_samples must be positive when provided")
        training_forward_flops = per_sample * training_samples * n_epochs
    else:
        training_forward_flops = per_sample * training_batch_size * n_batch * n_epochs
    return {
        "counted_training_forward_flops": training_forward_flops,
        "classical_forward_flops_per_sample": per_sample,
        "classical_forward_flops_per_training_batch": per_sample * training_batch_size,
        "quantum_cost_included": False,
        "definition": "aggregate nn.Linear/nn.Conv2d forward FLOPs only; excludes backward and quantum simulator work",
    }


def sweep_kappa(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
    """Not implemented: no scientifically supported quantum cost model exists."""
    raise NotImplementedError(
        "kappa sensitivity requires a defined quantum simulator cost model; "
        "classical module FLOPs cannot be scaled into quantum compute"
    )
