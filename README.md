# PHQD — Patch-Wise Hybrid Quantum-Classical Image Denoising

PHQD is a research codebase for studying diffusion-style denoising of spatial latent patches with quantum and classical models. The repository contains a Fashion-MNIST autoencoder/data path, parameterized quantum circuit (PQC) denoisers, patch stitching and seam-loss components, classical baselines, and an Entangled Patch Quantum Diffusion (EPQD) model.

The research objective is to investigate whether grouping neighboring patches and processing them with hybrid quantum-classical models is useful for image denoising. The code implements model and experiment components for that investigation; this README does not claim a measured image-quality improvement or quantum advantage. The currently supported Module 4 and Module 5 runners use synthetic latent data, and no verified experiment result artifacts are included here.

## Capabilities

- Convolutional autoencoder training and Fashion-MNIST data loading.
- Overlapping latent-patch extraction and export.
- PQC, hybrid denoiser, and EPQD circuit/model implementations in PennyLane and PyTorch.
- Classical MLP, Fourier MLP, dequantized-surrogate, and U-Net baselines for Module 4.
- Diffusion schedules, patch stitching, seam-consistency losses, and toy experiments.
- Image metrics (PSNR, SSIM, LPIPS, FID), parameter/runtime utilities, EPQD diagnostics, and statistical analysis.
- Unit tests for model behavior, data utilities, evaluation helpers, and experiment support code.

The available components do not form a verified, end-to-end quantum image-generation result. Module 5 currently trains on synthetic latent patches and does not run image reconstruction or Gate 2 evaluation.

## Repository guide

```text
configs/
  module1_fashion_mnist.yaml       Autoencoder/data configuration
  module4_baselines.yaml           Shared Module 4 baseline configuration
  module5_epqd.yaml                EPQD model, training, and output configuration
src/
  data/                            Fashion-MNIST, latent patch, and toy datasets
  models/                          Autoencoder, PQC/EPQD, stitching, and baselines
  training/                        Autoencoder training and diffusion schedule
  losses/                          Seam-consistency and combined losses
  evaluation/                      Image, compute, runtime, and EPQD analysis tools
experiments/
  module2/                         Toy and latent-patch PQC experiments
  module3/                         Diffusion, stitching, and loss experiments
  module4/                         Classical baseline training and evaluation
  module5/                         Synthetic-latent EPQD runner
scripts/
  export_latent_patches.py         Export encoded Fashion-MNIST patches
tests/                             Unit and focused integration tests
requirements-base.txt              Runtime dependency manifest
requirements-test.txt              Test dependency manifest (includes base)
```

### Main workflows

**Fashion-MNIST / Module 1:** [`src/data/datasets.py`](src/data/datasets.py) loads Fashion-MNIST and produces a seeded train/validation split plus the official test split. [`src/training/train_autoencoder.py`](src/training/train_autoencoder.py) trains the convolutional autoencoder. [`scripts/export_latent_patches.py`](scripts/export_latent_patches.py) loads its checkpoint and writes per-split patch tensors and metadata under `data/latent_patches/` by default.

**Module 4:** [`train_classical_baselines.py`](experiments/module4/train_classical_baselines.py) builds seeded synthetic latent grids, applies the configured diffusion schedule, extracts patches, and trains the selected model. [`benchmark_baselines.py`](experiments/module4/benchmark_baselines.py) evaluates checkpoints or initialized models on synthetic latents. [`run_full_module4_experiment.py`](experiments/module4/run_full_module4_experiment.py) coordinates multi-seed training, image-metric evaluation, and the parameter-tier ablation. Its configured kappa sensitivity output is explicitly marked uncomputed because the repository has no supported quantum simulator cost model.

**Module 5:** [`run_epqd_experiment.py`](experiments/module5/run_epqd_experiment.py) creates deterministic synthetic latent patches, applies the configured linear diffusion schedule, trains each configured EPQD grouping and seed, and writes loss histories/checkpoints. The runner does not decode predictions into images or calculate image-space metrics or Gate 2 acceptance.

## Technology stack

| Technology | Use in this repository |
| --- | --- |
| Python | Experiment, model, data, and test code. The repository does not declare a supported Python-version range. |
| PyTorch | Neural networks, training, tensor/data-loader operations, and Torch autograd. |
| PennyLane | PQC construction and quantum simulator QNodes for the quantum models. |
| torchvision | Fashion-MNIST loading/transforms and image-model utilities. |
| NumPy and SciPy | Numerical analysis, statistical tests, and power-law fitting. |
| PyYAML | Experiment configuration loading where used. |
| LPIPS | Learned perceptual image metric. |
| pytest | Test runner; the suite also contains `unittest` tests. |

`requirements-base.txt` pins PyTorch `2.8.0+cu126` and torchvision `0.23.0+cu126`, and includes other existing pins plus LPIPS, PennyLane, SciPy, and PyYAML. PennyLane, SciPy, PyYAML, and pytest are not version-pinned there (pytest is listed in `requirements-test.txt`). The manifest does not declare a Python support matrix, a CPU-specific Torch lock, or a PennyLane Lightning GPU plugin version. Its CUDA-tagged Torch pins may require an appropriate package source; no package index is configured by this repository.

## Setup

Use a Python installation compatible with the declared dependencies. Python 3.12.10 was present in the development environment used for the validation snapshot below, but that is not a declared project-wide support guarantee.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-base.txt
python -m pip install -r requirements-test.txt
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-base.txt
python -m pip install -r requirements-test.txt
```

`requirements-test.txt` includes `requirements-base.txt`, so installing only that manifest also installs the base requirements and pytest. The base manifest's CUDA-tagged Torch pins are retained as committed; check that your package source provides those exact builds before installation. The repository does not specify replacement CPU pins, so do not infer a supported alternate dependency set from this README.

CUDA is not required for the CPU workflows. In `src/models/epqd.py`, default circuit construction prefers `lightning.gpu` only when CUDA is available and PennyLane can construct that device; otherwise it selects `lightning.qubit`. The Module 5 command-line runner separately selects PennyLane `default.qubit` when `--device cpu` is used and `lightning.gpu` for CUDA. The GPU path needs a compatible PennyLane GPU plugin and CUDA runtime; their versions/hardware matrix are not declared here. CPU statevector simulation, especially larger circuits, can be slow.

## Data and downloads

Fashion-MNIST is loaded through `torchvision.datasets.FashionMNIST` with root `data/raw`. The loader in `src/data/datasets.py` defaults to `download=True`; autoencoder training and patch export call it with downloads enabled. Those commands therefore need the dataset locally or network access for the initial download. The seeded train/validation split is drawn from the official 60,000-image training set; the official 10,000-image test set is also exposed.

The dataset tests call the loader with `download=False`. They need Fashion-MNIST already present under `data/raw`; they do not download it. Most model/unit tests use in-memory data, but the complete suite includes these dataset tests and is not guaranteed to pass without the dataset files.

Module 4 and Module 5 runners generate synthetic latent data in memory and do not require Fashion-MNIST. Their synthetic results should not be interpreted as validated Fashion-MNIST image-denoising results.

## Tests

From the repository root:

```powershell
python -m pytest -q
```

Focused test commands:

```powershell
python -m pytest -q tests/test_epqd.py
python -m pytest -q tests/test_dataset.py
python -m pytest -q tests/test_module4_repair.py tests/test_module5_runner.py
```

`tests/test_epqd.py` covers the k=1, k=2, and k=4 model shapes, parameter counts, forward execution, and gradients. `tests/test_dataset.py` needs the local Fashion-MNIST files described above.

**Recorded local validation snapshot:** 269 passed, 7 skipped, 0 failed, with a full-suite runtime of approximately 15.72 seconds in the development environment. This is a contextual prior run, not a guarantee for other machines or dependency/data states. Passing software tests checks the tested code paths; it does not establish scientific validity or model performance.

## Running workflows

Run commands from the repository root. No training or research experiment is launched by the help commands below.

### Fashion-MNIST autoencoder and patch export

```powershell
python -m src.training.train_autoencoder
python scripts/export_latent_patches.py --help
python scripts/export_latent_patches.py --config configs/module1_fashion_mnist.yaml --checkpoint checkpoints/best_autoencoder.pt --output-dir data/latent_patches --split all
```

Autoencoder training uses `configs/module1_fashion_mnist.yaml`, downloads Fashion-MNIST when missing, and writes `checkpoints/best_autoencoder.pt` and `results/figures/reconstructions_best.png` by default. It trains for the configured 30 epochs unless called through the Python function with an override. Patch export requires the checkpoint and dataset; the default output is `data/latent_patches/`.

### Module 4 baselines

The runners use `configs/module4_baselines.yaml` by default. CLI options confirmed by the entry points:

```powershell
python experiments/module4/train_classical_baselines.py --help
python experiments/module4/train_classical_baselines.py --config configs/module4_baselines.yaml --smoke-test --models mlp
python experiments/module4/benchmark_baselines.py --help
python experiments/module4/run_full_module4_experiment.py --help
```

The baseline-training smoke command trains one classical model for one epoch on a small synthetic dataset; it writes a checkpoint below `checkpoints/baselines/` and `results/logs/training_summary.json`. The benchmark CLI accepts `--config`, `--samples`, and `--fid`, and writes `results/logs/module4_baseline_benchmarks.json`. It may initialize LPIPS/Inception weights when metrics are requested.

The full runner supports `--smoke-test`, `--no-ablations`, `--no-fid`, and `--eval-samples`. Even with smoke settings, it runs image evaluation (including LPIPS) and should not be treated as a no-network or no-cost test. It writes CSV tables under `results/tables/` and JSON under `results/logs/`. **The current default config uses `module4_multiseed_results.json` for both the detailed multi-seed artifact and compatibility summary path; the latter write overwrites the former.** Full multi-seed and image-metric experiments have not been verified by the result snapshot in this README.

### Module 5 EPQD

```powershell
python experiments/module5/run_epqd_experiment.py --help
python experiments/module5/run_epqd_experiment.py --config configs/module5_epqd.yaml --device cpu --max-steps 1
```

The CLI accepts `--config`, `--device {cpu,cuda}`, and `--max-steps`. The bounded command still constructs and executes quantum circuits for each configured model/seed; it is a smoke run, not just configuration validation. The configured full run trains three grouping variants over three seeds for 15 epochs. It writes `results/logs/module5_epqd_synthetic.json` and checkpoints named by model and seed below `checkpoints/module5/`. The full experiment has not been run or scientifically validated here.

## Evaluation and compute accounting

[`src/evaluation/image_metrics.py`](src/evaluation/image_metrics.py) implements PSNR and SSIM and wraps LPIPS and FID; [`GenerationEvaluator`](src/evaluation/evaluator.py) combines image and parameter summaries. Runtime and parameter helpers are in [`computational_metrics.py`](src/evaluation/computational_metrics.py). LPIPS uses pretrained weights; FID uses Inception features, so metric execution can need model weights and compute/network resources.

The Module 4 profiler in [`flop_counter.py`](src/evaluation/flop_counter.py) hooks `torch.nn.Linear` and `torch.nn.Conv2d` layers and counts two operations per multiply-accumulate for one forward invocation. [`compute_cost.py`](src/evaluation/compute_cost.py) scales that partial count over the configured samples and epochs. These figures exclude biases as separate adds, other operators, backward passes, and quantum simulator work. They are not total model FLOPs or measured quantum cost. The configured kappa sensitivity sweep is recorded as `not_computed`; no quantum simulator cost model is implemented.

EPQD diagnostic and analysis helpers in [`epqd_diagnostics.py`](src/evaluation/epqd_diagnostics.py) and [`epqd_analysis.py`](src/evaluation/epqd_analysis.py) include entropy, bridge-zeroing, seam-disagreement, paired statistical tests, and gate-criteria utilities. Their presence does not mean the Module 5 runner has applied those diagnostics or evaluated Gate 2: the runner records synthetic-latent train/validation losses, parameters, and elapsed time only.

## Current limitations and research caveats

- Module 4's training data are seeded random latent tensors. Its benchmark image path can use a fallback autoencoder when no trained checkpoint exists; this is not evidence of Fashion-MNIST generation quality.
- Module 5 uses synthetic latent patches rather than a validated end-to-end image-denoising dataset workflow. It does not decode outputs into images or establish image-space denoising quality.
- The `noise_std` field in `configs/module5_epqd.yaml` is currently unused by the Module 5 runner. Its noising process is determined by the configured diffusion timestep and beta schedule.
- The Module 5 runner does not execute the configured Gate 2 criteria or the available EPQD diagnostics.
- Classical FLOP accounting excludes quantum simulator cost and other uncounted operations.
- No experimentally validated image-quality improvement, speedup, or quantum advantage is established by the checked-in code or this README.

There are no verified experiment result artifacts in the repository snapshot. Future results should include the exact configuration, code revision, dependency/Python versions, device/simulator, seeds, dataset provenance, command, and generated metrics/checkpoints, with synthetic and real-data results clearly separated.

## Troubleshooting

- **EPQD on a CPU-only machine:** use `--device cpu` for the Module 5 runner. It selects `default.qubit`; model constructors that choose their own default use `lightning.qubit`. CPU simulation may be slow for the larger circuits.
- **CUDA simulator unavailable:** check CUDA availability and the installed PennyLane Lightning GPU plugin/runtime. The model constructors fall back to `lightning.qubit` when CUDA is unavailable or GPU-device construction fails; the Module 5 CLI's CUDA path requests `lightning.gpu` explicitly and reports initialization errors.
- **Fashion-MNIST not found in tests:** the dataset tests do not download. Run the autoencoder or patch-export workflow with network access to populate `data/raw`, or use another verified local Fashion-MNIST installation at that path.
- **Dependency resolution for Torch:** the manifest pins CUDA-tagged Torch/Torchvision builds but has no package index configuration. Confirm that your package source can provide those exact requirements before installing; the repository does not specify alternate CPU pins.
- **LPIPS/FID resource errors:** these metrics may need pretrained model weights and can require network access on first use. FID also requires enough images for feature statistics.

## Contributing and license

No contribution guide or license file is present in the repository snapshot. Check with the project owner before redistributing or reusing the code.
