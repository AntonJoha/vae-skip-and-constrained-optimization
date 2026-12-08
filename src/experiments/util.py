import json
import logging
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(message)s",
    )
    import optuna.logging

    optuna.logging.set_verbosity(
        optuna.logging.INFO if verbose else optuna.logging.WARNING
    )


DATASET_PATH = Path(__file__).with_name("data").joinpath("shampoo_sales.csv")


@dataclass(slots=True)
class DataConfig:
    seq_len: int = 20
    batch_size: int = 32
    horizon: int = 1
    shampoo_code: bool = False
    reduced_dataset: float | None = None
    train_fraction: float = 0.6
    artifact_dir: str = "artifacts_dev/tdlgm"
    checkpoint_interval: int = 10
    early_stopping_patience: int = 25
    run_id: str | None = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    model_name: str = "tdlgm"


@dataclass(slots=True)
class BaselineConfig(DataConfig):
    input_dim: int = 1
    hidden_dim: int = 20
    latent_dim: int = 5
    output_dim: int = 1
    layers: int = 2

    learning_rate: float = 1e-3

    epochs: int = 80
    seed: int = 42
    device: str | None = None


@dataclass(slots=True)
class SeriesConfig(BaselineConfig):
    # Architecture overrides
    hidden_dim: int = 32
    latent_dim: int = 128
    tdlgm_layers: int = 4

    # Training overrides
    batch_size: int = 32
    learning_rate: float = 1e-3
    lr_lambda: float = 1e-4
    rho_lr: float = 1e-5
    rho: float = 2.0

    beta: float = 0.565
    alpha: float = 1e-2
    weight_decay: float = 1e-5
    rho_scaler: float = 1.02
    reduction_threshold: float = 0.95

    std: float = 0.2

    # Training/tuning
    tuning_trials: int = 30
    tuning_epochs: int = 20
    tune: bool = False

    # Misc
    verbose: bool = False
    baseline: bool = False
    use_old: bool = False
    attention: bool = False  ### KEPT HERE FOR BACKWARD COMPATIBILITY, SHOULD BE REMOVED
    skip_connection: bool = True
    upper: bool = False
    lower: bool = False
    basic: bool = False
    vrnn: bool = False
    reverse: bool = False
    vae_baseline: bool = False
    grad_diagnostics: bool = False
    scrabbled_y: bool = False
    inner_kl: bool = False
    range_bound: bool = False

    spread: float = 0.2
    lambda_min: float = 0.0
    lambda_max: float = 50
    set_lambda: float | None = None
    lambda_scaler: float = 1.0
    kl_warmup_epochs: int = 20
    vae_no_warmup: bool = False
    cyclical_kl: bool = False
    kl_cycle_epochs: int = 20
    kl_cycle_ratio: float = 0.5

    def __post_init__(self) -> None:
        if self.cyclical_kl:
            if not self.vae_baseline or self.baseline or self.vae_no_warmup:
                raise ValueError(
                    "cyclical_kl requires vae_baseline and is incompatible with "
                    "baseline and vae_no_warmup"
                )
            if self.kl_cycle_epochs < 2:
                raise ValueError("kl_cycle_epochs must be at least 2")
            if not 0 < self.kl_cycle_ratio <= 1:
                raise ValueError("kl_cycle_ratio must be in (0, 1]")


def checkpoint_payload(model: nn.Module, runtime: SeriesConfig) -> dict[str, object]:
    return {
        "config": asdict(runtime),
        "model_config": asdict(model.config),
        "model_class": f"{model.__class__.__module__}.{model.__class__.__name__}",
        "model_state_dict": model.state_dict(),
    }


def save_checkpoint(
    model: nn.Module, runtime: SeriesConfig, checkpoint_path: Path
) -> Path:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path = checkpoint_path.with_name(
        f"{checkpoint_path.name}_{runtime.run_id}.pt"
    )
    torch.save(checkpoint_payload(model, runtime), saved_path)
    return saved_path


def save_config(
    runtime: SeriesConfig, model: nn.Module, output_dir: Path, run_id: str
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / f"config_{run_id}.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "run_id": run_id,
                "config": asdict(runtime),
                "model_config": asdict(model.config),
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    return config_path


def checkpoint_filename(suffix: str) -> str:
    return f"checkpoint_epoch{suffix}"


def should_stop_training(initial_loss: float, current_loss: float) -> str | None:
    if not math.isfinite(current_loss):
        return "loss became non-finite"
    if current_loss >= 200* initial_loss:
        return "loss exceeded 200x the initial loss"
    return None


def load_checkpoint(
    checkpoint_path: Path, custom_horizon=None
) -> tuple[SeriesConfig, SeriesConfig, dict[str, torch.Tensor], str | None]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    runtime = SeriesConfig(**checkpoint["config"])
    model_config = SeriesConfig(**checkpoint["model_config"])
    if custom_horizon is not None:
        model_config= replace(model_config, horizon=custom_horizon)
        runtime = replace(runtime, horizon=custom_horizon)
    model_state = checkpoint["model_state_dict"]
    model_class = checkpoint.get("model_class")
    return runtime, model_config, model_state, model_class
