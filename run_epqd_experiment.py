"""Training utilities and entry point for synthetic-latent EPQD experiments.

The current protocol trains denoisers on seeded synthetic latent tensors. It
does not implement image sampling or the image-space Gate 2 evaluation.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def train_epqd_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 15,
    max_steps: Optional[int] = None,
) -> Tuple[List[float], List[float], float]:
    """Train single EPQD model and return train losses, val losses, and total train time."""

    model.train()

    train_loss_history = []
    val_loss_history = []

    t_start = time.time()
    total_steps = 0

    for epoch in range(epochs):

        print(
            f"        Epoch {epoch + 1}/{epochs} starting...",
            flush=True,
        )

        epoch_loss = 0.0
        n_batches = 0

        model.train()

        for x_t_batch, x_0_batch, t_batch in train_loader:

            x_t_batch = x_t_batch.to(device)
            x_0_batch = x_0_batch.to(device)
            t_batch = t_batch.to(device)

            optimizer.zero_grad()

            x_pred = model(x_t_batch, t_batch)

            loss = F.mse_loss(
                x_pred,
                x_0_batch,
            )

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            total_steps += 1

            if max_steps is not None and total_steps >= max_steps:
                break

        avg_train_loss = epoch_loss / max(n_batches, 1)
        train_loss_history.append(avg_train_loss)

        # ---------------------------------------------------------------
        # Validation pass
        # ---------------------------------------------------------------

        model.eval()

        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():

            for vx_t, vx_0, vt in val_loader:

                vx_t = vx_t.to(device)
                vx_0 = vx_0.to(device)
                vt = vt.to(device)

                v_pred = model(vx_t, vt)

                val_loss += F.mse_loss(
                    v_pred,
                    vx_0,
                ).item()

                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)
        val_loss_history.append(avg_val_loss)

        print(
            f"        Epoch {epoch + 1}/{epochs} complete | "
            f"Train MSE: {avg_train_loss:.6f} | "
            f"Val MSE: {avg_val_loss:.6f} | "
            f"Steps: {total_steps}",
            flush=True,
        )

        if max_steps is not None and total_steps >= max_steps:
            break

    total_time = time.time() - t_start

    print(
        f"        Training complete | "
        f"Time: {total_time:.2f}s | "
        f"Steps: {total_steps}",
        flush=True,
    )

    return (
        train_loss_history,
        val_loss_history,
        total_time,
    )


def _load_config(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to run the EPQD experiment") from exc
    if not path.is_file():
        raise FileNotFoundError(f"EPQD config not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    required = ("dataset", "diffusion", "training", "models", "output")
    missing = [key for key in required if not isinstance(config, dict) or key not in config]
    if missing:
        raise ValueError(f"EPQD config is missing required sections: {', '.join(missing)}")
    section_keys = {
        "dataset": ("train_samples", "val_samples", "channels", "height", "width", "patch_size", "stride"),
        "diffusion": ("timesteps", "beta_start", "beta_end"),
        "training": ("epochs", "batch_size", "learning_rate"),
    }
    for section, keys in section_keys.items():
        if not isinstance(config[section], dict):
            raise ValueError(f"EPQD config section {section!r} must be a mapping")
        missing_keys = [key for key in keys if key not in config[section]]
        if missing_keys:
            raise ValueError(f"EPQD config section {section!r} is missing: {', '.join(missing_keys)}")
    if not isinstance(config["models"], dict) or not config["models"]:
        raise ValueError("EPQD config models must be a non-empty mapping")
    for name, model_cfg in config["models"].items():
        if not isinstance(model_cfg, dict) or any(key not in model_cfg for key in ("k", "n_qubits", "n_layers")):
            raise ValueError(f"EPQD model {name!r} must define k, n_qubits, and n_layers")
    if not isinstance(config["output"], dict):
        raise ValueError("EPQD config output must be a mapping")
    return config


def _make_dataset(config: Dict[str, Any], count: int, seed: int) -> TensorDataset:
    """Build deterministic synthetic latent patches; no external dataset is used."""
    ds = config["dataset"]
    diffusion = config["diffusion"]
    channels, height, width = int(ds["channels"]), int(ds["height"]), int(ds["width"])
    patch_size, stride = int(ds["patch_size"]), int(ds["stride"])
    if count <= 0 or min(channels, height, width, patch_size, stride) <= 0:
        raise ValueError("Dataset dimensions, patch settings, and sample count must be positive")
    if patch_size > height or patch_size > width:
        raise ValueError("patch_size cannot exceed latent height or width")
    if (height - patch_size) % stride or (width - patch_size) % stride:
        raise ValueError("patch stride must evenly cover the configured latent dimensions")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    clean = torch.randn(count, channels, height, width, generator=generator)
    patches = clean.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
    patches = patches.reshape(count, -1, channels * patch_size * patch_size)
    expected_patches = ((height - patch_size) // stride + 1) * ((width - patch_size) // stride + 1)
    if patches.shape[1] != expected_patches:
        raise RuntimeError("Unexpected latent patch layout")

    timesteps = int(diffusion["timesteps"])
    beta_start, beta_end = float(diffusion["beta_start"]), float(diffusion["beta_end"])
    if timesteps <= 0 or not (0.0 < beta_start <= beta_end < 1.0):
        raise ValueError("Diffusion requires positive timesteps and 0 < beta_start <= beta_end < 1")
    betas = torch.linspace(beta_start, beta_end, timesteps, dtype=clean.dtype)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)
    t = torch.randint(timesteps, (count,), generator=generator)
    alpha = alpha_bar[t].view(count, 1, 1)
    noise = torch.randn(patches.shape, generator=generator, dtype=patches.dtype)
    noisy = alpha.sqrt() * patches + (1.0 - alpha).sqrt() * noise
    return TensorDataset(noisy, patches, t)


def run_experiment(config_path: Path, device: Optional[str] = None, max_steps: Optional[int] = None) -> Dict[str, Any]:
    """Train configured k variants on synthetic latents and save JSON histories."""
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive when provided")
    config = _load_config(config_path)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    requested_device = torch.device(device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment")

    # Import lazily so importing the experiment module does not construct a
    # PennyLane device or start work. EPQD defaults to lightning.gpu; provide a
    # clear error if the optional simulator plugin/device is unavailable.
    try:
        import pennylane as qml
        from src.models.epqd import EPQDDenoiser
    except ImportError as exc:
        raise RuntimeError("PennyLane and the project model dependencies are required for EPQD") from exc
    training = config["training"]
    dataset_cfg = config["dataset"]
    epochs, batch_size = int(training["epochs"]), int(training["batch_size"])
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("training.epochs and training.batch_size must be positive")
    patch_dim = int(dataset_cfg["channels"]) * int(dataset_cfg["patch_size"]) ** 2
    num_patches = ((int(dataset_cfg["height"]) - int(dataset_cfg["patch_size"])) // int(dataset_cfg["stride"]) + 1) ** 2

    results: Dict[str, Any] = {
        "protocol": "synthetic_latent_patch_denoising",
        "image_metrics_and_gate2": "not_evaluated; no image decoder/reference protocol is configured",
        "device": str(requested_device),
        "config_path": str(Path(config_path)),
        "config": config,
        "models": {},
    }
    for model_name, model_cfg in config["models"].items():
        k = int(model_cfg["k"])
        if int(model_cfg.get("patch_dim", patch_dim)) != patch_dim or int(model_cfg.get("num_patches", num_patches)) != num_patches:
            raise ValueError(f"{model_name} patch dimensions disagree with the dataset configuration")
        seed_results = {}
        for seed in training.get("seeds", [dataset_cfg.get("train_seed", 42)]):
            seed = int(seed)
            torch.manual_seed(seed)
            train_ds = _make_dataset(config, int(dataset_cfg["train_samples"]), seed)
            val_ds = _make_dataset(config, int(dataset_cfg["val_samples"]), seed + 1000)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                      generator=torch.Generator().manual_seed(seed))
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
            try:
                simulator_name = "lightning.gpu" if requested_device.type == "cuda" else "default.qubit"
                wires_per_patch = int(model_cfg["n_qubits"])
                simulator = qml.device(simulator_name, wires=wires_per_patch * k)
                model = EPQDDenoiser(k=k, n_qubits=int(model_cfg["n_qubits"]),
                                     n_layers=int(model_cfg["n_layers"]), patch_dim=patch_dim,
                                     num_patches=num_patches, dev=simulator).to(requested_device)
            except Exception as exc:
                if "lightning.gpu" in str(exc).lower() or "device" in str(exc).lower():
                    raise RuntimeError(
                        f"EPQD initialization failed for the requested PennyLane simulator "
                        f"{simulator_name!r} on {requested_device}: {exc}"
                    ) from exc
                raise
            optimizer = torch.optim.Adam(model.parameters(), lr=float(training["learning_rate"]))
            train_losses, val_losses, elapsed = train_epqd_single_model(
                model, train_loader, val_loader, optimizer, requested_device,
                epochs=epochs, max_steps=max_steps,
            )
            checkpoint_dir = Path(config["output"].get("checkpoints_dir", "checkpoints/module5"))
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / f"{model_name}_seed{seed}.pt"
            torch.save({"model_name": model_name, "seed": seed, "state_dict": model.state_dict()}, checkpoint_path)
            seed_results[str(seed)] = {
                "train_loss": train_losses,
                "validation_loss": val_losses,
                "training_seconds": elapsed,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "checkpoint_path": str(checkpoint_path),
            }
        results["models"][model_name] = seed_results

    output_dir = Path(config["output"].get("logs_dir", "results/logs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "module5_epqd_synthetic.json"
    results["output_path"] = str(output_path)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EPQD denoisers on synthetic latent patches")
    parser.add_argument("--config", type=Path, default=Path("configs/module5_epqd.yaml"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional per-model step limit for smoke runs")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    result = run_experiment(args.config, device=args.device, max_steps=args.max_steps)
    print(f"Saved synthetic-latent EPQD histories to {result['output_path']}")


if __name__ == "__main__":
    main()
