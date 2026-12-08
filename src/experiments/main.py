from __future__ import annotations

import argparse
import logging
import random
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import optuna
import torch
import torch.nn as nn
from optuna.exceptions import TrialPruned
from torch.optim import Adam
from torch.utils.data import DataLoader

from data.data import make_dataloaders
from experiments.util import (
    SeriesConfig,
    checkpoint_filename,
    configure_logging,
    save_checkpoint,
    save_config,
    should_stop_training,
)
from model import (
    VRNN,
    Lower_Model,
    RangeBound_Model,
    Reg_Model,
    Upper_Model,
    VAE_Baseline_Model,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log = logging.getLogger(__name__)

MODEL_FACTORIES = (
    (lambda runtime: runtime.vae_baseline, VAE_Baseline_Model),
    (lambda runtime: runtime.vrnn, VRNN),
    (lambda runtime: runtime.upper, Upper_Model),
    (lambda runtime: runtime.lower, Lower_Model),
    (lambda runtime: runtime.range_bound, RangeBound_Model),
)


def model_class_label(runtime: SeriesConfig) -> str:
    if runtime.upper:
        return "upper"
    if runtime.lower:
        return "lower"
    if runtime.range_bound:
        return "range"
    if runtime.vrnn:
        return "vrnn"
    if runtime.vae_baseline:
        return "vae_no_baseline" if runtime.vae_no_warmup else "vae"
    if runtime.baseline:
        return "baseline"
    return "regularizer"


def unpack_batch(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, y = batch
    mean, variance = x[0], x[1]
    if mean.ndim == 2:
        mean = mean.unsqueeze(-1)
    if variance.ndim == 2:
        variance = variance.unsqueeze(-1)
    if y.ndim == 2:
        y = y.unsqueeze(-1)

    return mean.to(device), variance.to(device), y.to(device)


def _to_python(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


@torch.no_grad()
def evaluate(model, loader: DataLoader) -> float:
    model.eval()
    losses = []
    total = 0.0
    count = 0
    for batch in loader:
        mean, variance, y = unpack_batch(batch)
        t_recon_loss, _ = model.compute_losses(mean, variance, y)
        total += float(t_recon_loss)
        count += 1
    model.train()
    return total/count if count > 0 else torch.inf # worst possible loss if no batches were evaluated


@torch.no_grad()
def evaluate_posterior(model, loader: DataLoader) -> float:
    model.eval()
    losses = []
    total = 0.0
    count = 0
    for batch in loader:
        mean, variance,  y = unpack_batch(batch)
        t_recon_loss_q, _ = model.compute_losses(
            mean,
            variance,
            y,
            prior=False,
        )
        total += float(t_recon_loss_q)
        count += 1
    model.train()
    return total/count if count > 0 else torch.inf # worst possible loss if no batches were evaluated


@torch.no_grad()
def evaluate_scrabbled(model, loader: DataLoader) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        mean, varianece, y = unpack_batch(batch)
        y_random = y[torch.randperm(y.size(0))]  # Scramble the target values
        t_recon_loss_q, _ = model.compute_scrambled_losses(
            mean,
            varianece,
            y,
            y_random,
            prior=False,
        )
        total += float(t_recon_loss_q)
        count += 1
    model.train()
    return total/count if count > 0 else torch.inf # worst possible loss if no batches were evaluated


@torch.no_grad()
def evaluate_wasserstein(model, loader: DataLoader) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        if random.random() < 0.9:
            continue  # Skip 90% of the batches to reduce computation
        mean, variance, y = unpack_batch(batch)
        t_wasserstein_loss = model.compute_wasserstein_distance(mean, variance, y)
        total += float(t_wasserstein_loss)
        count += 1
    model.train()
    return total/count if count > 0 else torch.inf # worst possible loss if no batches were evaluated


def evaluate_generalized_wasserstein(model, loader: DataLoader) -> float:
    model.eval()
    gsw_losses = []
    count = 1
    for batch in loader:
        if gsw_losses and random.random() < 0.9:
            continue  # Subsample only after evaluating at least one batch.
        mean, variance, y = unpack_batch(batch)
        loss = model.compute_generalized_sliced_wasserstein_distance(mean, variance, y)
        gsw_losses.append(float(loss.detach()))
        count += 1
    model.train()
    return torch.stack(gsw_losses).mean().item() if gsw_losses else 0.0


@torch.no_grad()
def evaluate_train_diagnostics(model, loader: DataLoader) -> tuple[float, float, torch.Tensor]:
    """Prior loss, posterior loss, and per-layer KL in a single pass over the
    loader, instead of three separate passes (evaluate + evaluate_posterior +
    evaluate_kl) that each re-run the model from scratch."""
    model.eval()
    prior_total = 0.0
    post_total = 0.0
    layered_kl_sum = None
    count = 0
    for batch in loader:
        mean, variance, y = unpack_batch(batch)
        prior_rec, post_rec, layered_kl = model.evaluate_train_diagnostics(mean, variance, y)
        prior_total += prior_rec
        post_total += post_rec
        layered_kl_sum = layered_kl if layered_kl_sum is None else layered_kl_sum + layered_kl
        count += 1
    model.train()
    if count == 0:
        return torch.inf, torch.inf, torch.inf
    return prior_total / count, post_total / count, layered_kl_sum / count


def build_runtime_model(runtime: SeriesConfig) -> tuple[nn.Module, Adam, Adam]:
    if runtime.inner_kl:
        raise ValueError("The inner_kl model is no longer supported.")
    for predicate, factory in MODEL_FACTORIES:
        if predicate(runtime):
            model = factory(runtime).to(device)
            break
    else:
        model = Reg_Model(runtime).to(device)

    log.info("Initializing model with Adam and lr = %.5f", runtime.learning_rate)

    inner_param = model.inner_parameters()
    inner_optimizer = None
    if inner_param is not None:
        inner_optimizer = Adam(model.inner_parameters(), lr=runtime.learning_rate*1000)

    middle_param = model.middle_parameters()
    middle_optimizer = None
    if middle_param is not None:
        middle_optimizer = Adam(model.middle_parameters(), lr=runtime.learning_rate)

    if runtime.verbose:
        log.info(
            "Parameters: %s",
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
    model.compile()
    return model, inner_optimizer, middle_optimizer


def _set_input_output_dim(runtime: SeriesConfig, loader: DataLoader) -> None:
    for batch in loader:
        mean, _, y = unpack_batch(batch)
        runtime.input_dim = mean.shape[-1]*2
        runtime.output_dim = y.shape[-1]
        break


def train_model(
    runtime: SeriesConfig,
    epochs: int | None = None,
    trial: optuna.Trial | None = None,
    save_to: Path | None = None,
) -> tuple[float, float]:
    torch.manual_seed(runtime.seed)
    runtime = replace(runtime, output_dim=runtime.horizon)

    train_loader, val_loader, test_loader = make_dataloaders(runtime)

    _set_input_output_dim(runtime, train_loader)

    model, inner_optimizer, middle_optimizer = build_runtime_model(runtime)

    train_epochs = runtime.epochs if epochs is None else epochs
    checkpoint_interval = max(1, runtime.checkpoint_interval)
    early_stopping_patience = 500000
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    before = evaluate(model, val_loader)
    best_val = before
    epochs_without_improvement = 0
    stopped_due_to_divergence = False
    if runtime.verbose:
        log.info("Validation loss before training: %.5f", before)

    if reason := should_stop_training(before, before):
        log.warning("Stopping before training because %s: %.5f", reason, before)
        if trial is not None:
            raise TrialPruned()
        return before, before, best_val


    if save_to is not None:
        config_path = save_config(runtime, model, save_to, timestamp)
        if runtime.verbose:
            log.info("Saved configuration to %s", config_path)


    model.train()
    for epoch in range(train_epochs):
        log.info("Starting epoch %03d/%03d", epoch + 1, train_epochs)
        print(f"[tuning] Model class: {model_class_label(runtime)} | epoch {epoch + 1}/{train_epochs}")

        # training portion

        epoch_losses = []
        model.set_epoch(epoch)

        for batch in train_loader:
            mean, variance, y = unpack_batch(batch)
            epoch_losses.append(
                model.train_step(mean, variance, y, middle_optimizer, inner_optimizer)
            )

        model.outer_train_step(train_loader)

        with torch.no_grad():
            val_loss = evaluate(model, val_loader)

        # logging portion

        if runtime.verbose:
            with torch.no_grad():
                mean_loss = sum(epoch_losses) / max(1, len(epoch_losses))
                #test_loss = evaluate(model, test_loader)
                test_loss = 0.0
                val_posterior = evaluate_posterior(model, val_loader)
                prior, post, layered_kl = evaluate_train_diagnostics(model, train_loader)
                log.info("========== Epoch %03d =========", epoch + 1)
                log.info(
                    " Train loss: %.5f: NLL on val set: %.5f, NLL on test set: %.5f, Posterior NLL on val: %.5f",
                    mean_loss,
                    val_loss,
                    test_loss,
                    val_posterior,
                )
                log.info(
                    " Posterior NLL on train: %.5f",
                    post,
                )
                log.info(" Prior NLL on train: %.5f", prior)
                log.info(" Layered KL per layer: %s", _to_python(layered_kl))
                if hasattr(model, "_layer_target"):
                    layer_target = model._layer_target(layered_kl)
                    log.info(" Layer budget per layer: %s", _to_python(layer_target))
                    log.info(
                        " Layer residual per layer: %s",
                        _to_python(layered_kl - layer_target),
                    )
                for attr in ("lambda_", "lambda_lower", "lambda_upper"):
                    if hasattr(model, attr):
                        log.info(
                            " %s per layer: %s", attr, _to_python(getattr(model, attr))
                        )

                if runtime.scrabbled_y:
                    scrabbled_val_loss = evaluate_scrabbled(model, val_loader)
                    scrabbled_train_loss = evaluate_scrabbled(model, train_loader)
                    log.info(
                        " Scrabbled NLL on train: %.5f, Scrabbled NLL on val: %.5f",
                        scrabbled_train_loss,
                        scrabbled_val_loss,
                    )
                    """
                    wasserstein_val_loss = evaluate_wasserstein(model, val_loader)
                    wasserstein_train_loss = evaluate_wasserstein(model, train_loader)
                    log.info(
                        " Wasserstein on train: %.5f, Wasserstein on val: %.5f",
                        wasserstein_train_loss,
                        wasserstein_val_loss,
                    )
                    """

            if runtime.grad_diagnostics:
                count = 10
                mean_t, variance_t,  y_t = None, None, None
                for batch in train_loader:
                    mean, variance, y = unpack_batch(batch)
                    if mean_t is None:
                        mean_t, variance_t, y_t = mean, variance, y
                    else:
                        mean_t = torch.cat((mean_t, mean), dim=0)
                        variance_t = torch.cat((variance_t, variance), dim=0)
                        y_t = torch.cat((y_t, y), dim=0)
                    count -= 1
                    if count <= 0:
                        break

                model.print_gradients(mean_t, variance_t, y_t)


           


        if reason := should_stop_training(before, val_loss):
            log.warning(
                "Stopping early at epoch %03d because %s: %.5f",
                epoch + 1,
                reason,
                val_loss,
            )
            if trial is not None:
                raise TrialPruned()
            stopped_due_to_divergence = True
            break

        if val_loss < best_val:

            best_val = val_loss
            epochs_without_improvement = 0
            if save_to is not None:
                saved_path = save_checkpoint(
                    model,
                    runtime,
                    save_to / checkpoint_filename("best"),
                )
                if runtime.verbose:
                    log.info("Saved checkpoint to %s", saved_path)
        else:
            epochs_without_improvement += 1

        if trial is not None:
            log.info(
                "Trial %d: Epoch %03d: Validation loss %.5f",
                trial.number,
                epoch + 1,
                val_loss,
            )
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise TrialPruned()

        if save_to is not None and (
            (epoch + 1) % checkpoint_interval == 0 or epoch + 1 == train_epochs
        ):
            checkpoint_path = save_to / checkpoint_filename(f"{epoch + 1:04d}")
            saved_path = save_checkpoint(model, runtime, checkpoint_path)
            if runtime.verbose:
                log.info("Saved checkpoint to %s", saved_path)

        if epochs_without_improvement >= early_stopping_patience and trial is None:
            if runtime.verbose:
                log.info(
                    "Early stopping after %d epochs without val NLL improvement.",
                    early_stopping_patience,
                )
            break

    after = evaluate(model, val_loader)
    if runtime.verbose:
        log.info("Validation loss after training: %.5f and before %.5f", after, before)
    if trial is None and after >= before:
        log.warning(
            "Validation loss did not improve: before=%.5f after=%.5f",
            before,
            after,
        )

    if save_to is not None and not stopped_due_to_divergence:
        saved_path = save_checkpoint(
            model,
            runtime,
            save_to / checkpoint_filename("final"),
        )
        if runtime.verbose:
            log.info("Saved checkpoint to %s", saved_path)
    return before, after, best_val


def tune_hyperparameters(base_runtime: SeriesConfig) -> SeriesConfig:
    def objective(trial: optuna.Trial) -> float:
        runtime = replace(
            base_runtime,
            hidden_dim=trial.suggest_categorical("hidden_dim", [16, 32, 64, 128]),
            layers=trial.suggest_int(
                "layers",
                2,
                6,
            ),
            batch_size=trial.suggest_categorical(
                "batch_size",
                [16, 32, 64, 128],
            ),
            learning_rate=trial.suggest_float(
                "learning_rate",
                1e-6,
                5e-3,
                log=True,
            ),
            rho=trial.suggest_float(
                "rho",
                1,
                5,
                log=True,
            ),
            reduction_threshold=trial.suggest_float(
                "reduction_threshold",
                0.8,
                0.99,
            ),
            weight_decay=trial.suggest_float(
                "weight_decay",
                1e-7,
                1e-2,
                log=True,
            ),
            beta=trial.suggest_float("beta", 1e-1, 10, log=True),
            kl_warmup_epochs=trial.suggest_int("kl_warmup_epochs", 0, 15),
            lambda_min=trial.suggest_categorical("lambda_min", [0.5, 1, 5]),
            skip_connection=trial.suggest_categorical("skip_connection", [True]),
            verbose=False,
        )
        if runtime.range_bound:
            runtime = replace(
                runtime,
                spread=trial.suggest_float("spread", 0.0, 0.5),
            )
        if runtime.cyclical_kl:
            runtime = replace(
                runtime,
                kl_cycle_epochs=trial.suggest_int("kl_cycle_epochs", 2, 15),
                kl_cycle_ratio=trial.suggest_float("kl_cycle_ratio", 0.1, 0.9),
            )
        runtime = replace(runtime, lr_lambda=runtime.learning_rate/10)
        runtime = replace(runtime, rho_lr=runtime.learning_rate/10)
        if runtime.vae_no_warmup:
            runtime = replace(runtime, kl_warmup_epochs=0)
        _, _, best = train_model(runtime, epochs=runtime.tuning_epochs, trial=trial)
        return best

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=base_runtime.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    if base_runtime.verbose:
        log.info(
            "Starting hyperparameter tuning: %d trials, %d epochs/trial",
            base_runtime.tuning_trials,
            base_runtime.tuning_epochs,
        )
    study.optimize(objective, n_trials=base_runtime.tuning_trials)

    log.info("Best hyperparameters: %s", study.best_trial.params)
    log.info("Best validation loss during tuning: %.5f", study.best_value)

    to_return = replace(base_runtime, **study.best_trial.params)
    to_return = replace(to_return, verbose=base_runtime.verbose)
    if to_return.vae_no_warmup:
        to_return = replace(to_return, kl_warmup_epochs=0)

    return to_return


def train(base_runtime: SeriesConfig) -> Path:
    torch.manual_seed(base_runtime.seed)
    if base_runtime.verbose:
        log.info(
            "Starting training with %s.", "tuning" if base_runtime.tune else "no tuning"
        )

    runtime = tune_hyperparameters(base_runtime) if base_runtime.tune else base_runtime
    if base_runtime.tune:
        runtime = replace(runtime, verbose=True)
        log.info("Using tuned hyperparameters for the final training run: %s", runtime)
    elif base_runtime.verbose:
        log.info("Skipping hyperparameter tuning.")

    artifact_dir = Path(base_runtime.artifact_dir)
    train_model(runtime, save_to=artifact_dir)
    return artifact_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train our model on time series data.")
    parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging."
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run baseline training instead of our model.",
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="Number of training epochs."
    )
    parser.add_argument("--horizon", type=int, default=10, help="Forecast horizon.")
    parser.add_argument(
        "--tune", action="store_true", help="Enable hyperparameter tuning."
    )
    parser.add_argument(
        "--skip_connection", action="store_true", help="Enable hyperparameter tuning."
    )
    parser.add_argument(
        "--upper", action="store_true", help="Enable the upper bound KL Model"
    )
    parser.add_argument(
        "--lower", action="store_true", help="Enable the lower bound KL Model"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.001, help="Fix the learning rate"
    )
    parser.add_argument(
        "--reduced_dataset", type=float, default=1.0, help="Reduce the used dataset"
    )
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--beta", type=float, default=1)
    parser.add_argument("--rho", type=float, default=2.0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--reverse", action="store_true", default=False)
    parser.add_argument("--vae_baseline", action="store_true", default=False)
    parser.add_argument("--grad_diagnostics", action="store_true", default=False)
    parser.add_argument("--inner_kl", action="store_true", default=False)
    parser.add_argument("--lr_lambda", type=float, default=1e-1)
    parser.add_argument("--rho_lr", type=float, default=1e-1)
    parser.add_argument("--scrabbled_y", action="store_true", default=False)
    parser.add_argument("--range_bound", action="store_true", default=False)
    parser.add_argument("--spread", type=float, default=0.2)
    parser.add_argument("--set_lambda", type=float, default=None)
    parser.add_argument("--lambda_scaler", type=float, default=0.1)
    parser.add_argument("--vae_no_warmup", action="store_true", default=False)
    parser.add_argument("--kl_warmup_epochs", type=int, default=15)
    parser.add_argument(
        "--cyclical_kl",
        action="store_true",
        help="Use cyclical KL annealing with --vae_baseline.",
    )
    parser.add_argument(
        "--kl_cycle_epochs",
        type=int,
        default=20,
        help="Epochs per KL cycle (at least 2; default: 20).",
    )
    parser.add_argument(
        "--kl_cycle_ratio",
        type=float,
        default=0.5,
        help="Fraction of each cycle spent ramping the KL weight (default: 0.5).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_runtime = SeriesConfig(**vars(args))

    configure_logging(args.verbose)
    log.info("Using %s for training", str(device))

    if args.baseline:
        from experiments.baseline import baseline_train

        baseline_train(base_runtime)
        return

    train(base_runtime)


if __name__ == "__main__":
    main()
