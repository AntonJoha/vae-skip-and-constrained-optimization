from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.data import make_dataloaders
from experiments.baseline import Baseline
from experiments.main import unpack_batch
from experiments.util import SeriesConfig, configure_logging, load_checkpoint
from model import (
    Lower_Model,
    RangeBound_Model,
    Reg_Model,
    Upper_Model,
    VAE_Baseline_Model,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger = logging.getLogger(__name__)

nll_loss = nn.GaussianNLLLoss(reduction="none")
mse_loss = nn.MSELoss(reduction="none")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved tDLGM checkpoint on the validation split."
    )
    parser.add_argument(
        "--checkpoint_path",
        type=Path,
        default=Path("artifacts/tdlgm/checkpoint_epochfinal_20260807-105536.pt"),
        help="Path to a saved checkpoint",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging output"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("artifacts/eval"),
        help="Directory to save evaluation results",
    )
    parser.add_argument(
        "--noise_std",
        type=float,
        nargs="+",
        default=[0.1 ,0.25, 0.5, 0.75,  1, 2, 5, 10 ],
        help="Standard deviations used for x and y perturbation metrics",
    )
    parser.add_argument(
        "--latent_future_samples",
        type=int,
        default=50,
        help="Number of future samples used for MI and density mismatch",
    )
    parser.add_argument(
        "--latent_z_samples",
        type=int,
        default=100,
        help="Number of latent samples used for MI, density mismatch, and coverage",
    )
    return parser.parse_args()

def nll_position(
    mean: torch.Tensor, y: torch.Tensor, logvar: torch.Tensor
) -> torch.Tensor:
    
    if mean.ndim == 2:
        mean = mean.unsqueeze(-1)
    if logvar.ndim == 2:
        logvar = logvar.unsqueeze(-1)
    if y.ndim == 2:
        y = y.unsqueeze(-1)

    if y.ndim +1 == mean.ndim:
        mean = mean.squeeze()
        logvar = logvar.squeeze()

    m = mean
    v = logvar.exp()

    loss = nll_loss(m,y,v)

    if loss.ndim == 1:
        return loss
    modified = loss.mean(dim=(0,2))
    return modified

def mse_position(mean: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if mean.ndim == 2:
        mean = mean.unsqueeze(-1)
    if y.ndim == 2:
        y = y.unsqueeze(-1)
    m = mean
    loss = mse_loss(m, y)
    if loss.ndim == 1:
        return loss
    return loss.mean(dim=(0, 2))


def evaluate_scrambled(model: nn.Module, loader: DataLoader):
    model.eval()
    model.to(device)
    losses = []
    for batch in loader:
        mean, variance, y = unpack_batch(batch)
        y_random = y[torch.randperm(y.size(0))]  # Scramble the target values
        t_recon_loss_q, _ = model.compute_scrambled_losses(
            mean,
                variance,
            y,
            y_random,
            prior=False,
        )
        losses.append(t_recon_loss_q)
    model.train()
    return sum(losses) / max(1, len(losses))


def _gaussian_kl(
    mean_a: torch.Tensor,
    logvar_a: torch.Tensor,
    mean_b: torch.Tensor,
    logvar_b: torch.Tensor,
) -> torch.Tensor:
    """Return the mean KL divergence between diagonal Gaussians."""
    variance_a = logvar_a.exp()
    variance_b = logvar_b.exp()
    kl = 0.5 * (
        logvar_b
        - logvar_a
        + (variance_a + (mean_a - mean_b).pow(2)) / variance_b
        - 1.0
    )
    return kl.reshape(kl.shape[0], -1).sum(dim=-1).mean()


def _symmetric_gaussian_kl(
    mean_a: torch.Tensor,
    logvar_a: torch.Tensor,
    mean_b: torch.Tensor,
    logvar_b: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * (
        _gaussian_kl(mean_a, logvar_a, mean_b, logvar_b)
        + _gaussian_kl(mean_b, logvar_b, mean_a, logvar_a)
    )


def _prediction_nll(
    mean: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:

    if mean.ndim + 1 == y.ndim and y.shape[-1] == 1:
        y = y.squeeze(-1)
    elif y.ndim + 1 == mean.ndim:
        mean = mean.squeeze()
        logvar = logvar.squeeze()

    return nll_loss(mean, y, logvar.exp()).reshape(mean.shape[0], -1).mean(dim=1)


@torch.no_grad()
def evaluate_baseline(
    model: nn.Module,
    loader: DataLoader,
    noise_stds: list[float],
) -> dict:
    model.eval()
    result = _empty_evaluation_result()
    for batch in loader:
        mean, _, y = unpack_batch(batch)
        pred_mean, pred_logvar = model(mean)
        _append_prediction_result(result, mean, pred_mean, pred_logvar, y)

        base_nll = _prediction_nll(pred_mean, pred_logvar, y)
        for sigma in noise_stds:
            noisy_mean = mean + sigma * torch.randn_like(mean)
            noisy_pred_mean, noisy_pred_logvar = model(noisy_mean)
            _append_robustness_result(
                result,
                sigma,
                base_nll,
                pred_mean,
                pred_logvar,
                noisy_pred_mean,
                noisy_pred_logvar,
                y,
            )
    result["scrambled_loss"] = None
    return _finish_evaluation_result(result)


def _empty_evaluation_result() -> dict:
    return {
        "x": [],
        "mean": [],
        "logvar": [],
        "y": [],
        "losses": [],
        "losses_position": [],
        "mse_losses": [],
        "mse_losses_position": [],
        "posterior_losses_position": [],
        "robustness": {},
        "posterior_usage": {},
    }


def _append_prediction_result(
    result: dict,
    x: torch.Tensor,
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    y: torch.Tensor,
) -> None:
    result["x"].append(x.detach().cpu())
    result["mean"].append(pred_mean.detach().cpu())
    result["logvar"].append(pred_logvar.detach().cpu())
    result["y"].append(y.detach().cpu())
    result["losses"].append(float(_prediction_nll(pred_mean, pred_logvar, y).mean()))
    result["losses_position"].append(nll_position(pred_mean, y, pred_logvar).cpu())
    if pred_mean.ndim + 1 == y.ndim and y.shape[-1] == 1:
        y = y.squeeze(-1)
    if y.ndim + 1 == pred_mean.ndim:
        pred_mean = pred_mean.squeeze()
    result["mse_losses"].append(float((pred_mean - y).pow(2).mean()))
    result["mse_losses_position"].append(mse_position(pred_mean, y).cpu())


def _append_robustness_result(
    result: dict,
    sigma: float,
    base_nll: torch.Tensor,
    base_mean: torch.Tensor,
    base_logvar: torch.Tensor,
    noisy_mean: torch.Tensor,
    noisy_logvar: torch.Tensor,
    y: torch.Tensor,
) -> None:
    key = str(sigma)
    metrics = result["robustness"].setdefault(
            key, {"losses_position": [], "nll": [], "nll_delta": [], "predictive_kl": [], "symmetric_predictive_kl": []}
    )
    nll = _prediction_nll(noisy_mean, noisy_logvar, y) 
    metrics["nll"].append(
            float(nll.mean())
    )
    metrics["nll_delta"].append(
        float((nll - base_nll).mean())
    )
    metrics["predictive_kl"].append(
        float(_gaussian_kl(base_mean, base_logvar, noisy_mean, noisy_logvar))
    )
    metrics["symmetric_predictive_kl"].append(
        float(
            _symmetric_gaussian_kl(
                base_mean, base_logvar, noisy_mean, noisy_logvar
            )
        )
    )
    metrics["losses_position"].append(nll_position(noisy_mean, y, noisy_logvar))


def _posterior_usage_result(
    model: nn.Module,
    mean: torch.Tensor,
    variance: torch.Tensor,
    y: torch.Tensor,
    sigma: float,
) -> float | None:
    if not hasattr(model, "get_latent_distribution"):
        return None
    _, posterior = model.get_latent_distribution(mean, variance, y[:, 0, :])
    noisy_y = y + sigma * torch.randn_like(y)
    _, noisy_posterior = model.get_latent_distribution(
        mean, variance, noisy_y[:, 0, :]
    )
    divergences = []
    for stats, noisy_stats in zip(posterior, noisy_posterior, strict=True):
        posterior_mean, posterior_logvar = stats.chunk(2, dim=-1)
        noisy_mean, noisy_logvar = noisy_stats.chunk(2, dim=-1)
        divergences.append(
            _symmetric_gaussian_kl(
                posterior_mean,
                posterior_logvar,
                noisy_mean,
                noisy_logvar,
            )
        )
    return float(torch.stack(divergences).mean())


def _finish_evaluation_result(result: dict) -> dict:
    def average(values):
        return sum(values) / max(1, len(values))
    
    result.pop("y")
    result.pop("mean")
    result.pop("logvar")
    result.pop("x")
    result["loss"] = average(result["losses"])
    result["loss_position"] = torch.stack(result["losses_position"]).mean(dim=0)
    result["mse_loss"] = average(result["mse_losses"])
    result["mse_loss_position"] = torch.stack(
        result["mse_losses_position"]
    ).mean(dim=0)
    result["losses_position"] = result["loss_position"]
    result["mse_losses_position"] = result["mse_loss_position"]
    for metrics in result["robustness"].values():
        for name, values in metrics.items():
            metrics[name] = average(values)
    for metrics in result["posterior_usage"].values():
        metrics["symmetric_posterior_kl"] = average(metrics["symmetric_posterior_kl"])
    return result


@torch.inference_mode()
def evaluate_tdlgm(
    model: nn.Module,
    loader: DataLoader,
    noise_stds: list[float],
    latent_future_samples: int,
    latent_z_samples: int,
) -> dict:
    logger.info("Evaluating tDLGM model...")

    model.eval()
    result = _empty_evaluation_result()
    result["posterior_mean"] = []
    result["posterior_logvar"] = []
    result["posterior_losses"] = []
    result["posterior_mse_losses"] = []
    result["prior_latents"] = []
    result["posterior_latents"] = []
    result["mutual_info"] = []
    result["density_mismatch"] = []
    result["coverage"] = []
    result["layered_kl"] = []
    count = 0
    print("Batches:", len(loader))
    for batch in loader:
        mean, variance, y = unpack_batch(batch)
        pred_mean, pred_logvar, prior_list, _ = model.latent_pass(
            mean, variance, y=None, prior=True
        )
        post_mean, post_logvar, post_prior_list, post_list = model.latent_pass(
            mean, variance, y, prior=False
        )
        _append_prediction_result(result, mean, pred_mean, pred_logvar, y)
        result["posterior_mean"].append(post_mean.cpu())
        result["posterior_logvar"].append(post_logvar.cpu())
        result["posterior_losses"].append(float(_prediction_nll(post_mean, post_logvar, y).mean()))
        posterior_y = y.squeeze(-1) if post_mean.ndim + 1 == y.ndim else y
        if posterior_y.ndim + 1 == post_mean.ndim:
            post_mean = post_mean.squeeze()
        result["posterior_mse_losses"].append(float((post_mean - posterior_y).pow(2).mean()))
        """
        result["prior_latents"].append(_split_layers(prior_list))
        result["posterior_latents"].append(
            {"prior": _split_layers(post_prior_list), "posterior": _split_layers(post_list)}
        )
        """

        result["layered_kl"].append(model.get_first_step_layered_kl(mean, variance, y).cpu())

        mi, dm, coverage = model.get_latent_metrics(
            mean, variance, y, latent_future_samples, latent_z_samples
        )
        result["mutual_info"].append(mi)
        result["density_mismatch"].append(dm)
        result["coverage"].append(coverage)
        
        base_nll = _prediction_nll(pred_mean, pred_logvar, y)
        for sigma in noise_stds:
            noisy_mean = mean + sigma * torch.randn_like(mean)
            noisy_pred_mean, noisy_pred_logvar = model(noisy_mean, variance)
            _append_robustness_result(
                result, sigma, base_nll, pred_mean, pred_logvar,
                noisy_pred_mean, noisy_pred_logvar, y
            )
            posterior_kl = _posterior_usage_result(model, mean, variance, y, sigma)
            if posterior_kl is not None:
                result["posterior_usage"].setdefault(
                    str(sigma), {"symmetric_posterior_kl": []}
                )["symmetric_posterior_kl"].append(posterior_kl)

    result["layered_first_step"] = torch.stack(result["layered_kl"]).mean(dim=0)
    result["mutual_info"] = sum(result["mutual_info"]) / max(1, len(result["mutual_info"]))
    result["density_mismatch"] = sum(result["density_mismatch"]) / max(
        1, len(result["density_mismatch"])
    )
    result["coverage"] = sum(
        coverage * x.size(0)
        for coverage, x in zip(result["coverage"], result["x"], strict=True)
    ) / max(1, sum(x.size(0) for x in result["x"]))
    result["posterior_loss"] = sum(result["posterior_losses"]) / max(
        1, len(result["posterior_losses"])
    )
    result["posterior_mse_loss"] = sum(result["posterior_mse_losses"]) / max(
        1, len(result["posterior_mse_losses"])
    )
    result["scrambled_loss"] = evaluate_scrambled(model, loader)
    result["posterior_losses_position"] = torch.stack([
        nll_position(
            mean.squeeze(-2) if mean.ndim == 4 else mean,
            y,
            logvar.squeeze(-2) if logvar.ndim == 4 else logvar,
        )
        for mean, logvar, y in zip(
            result["posterior_mean"], result["posterior_logvar"], result["y"],
            strict=True,
        )
    ]).mean(dim=0)
    return _finish_evaluation_result(result)


def _split_layers(layers: list) -> list:
    out = []
    for l in layers:
        for layer in l:
            mean, logvar = layer.chunk(2, dim=-1)
            out.append({"mean": mean.detach().cpu(), "logvar": logvar.detach().cpu()})
    return out


def remove_pytorch(results: dict) -> dict:
    def remove_tensors(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        elif isinstance(obj, dict):
            return {k: remove_tensors(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [remove_tensors(v) for v in obj]
        else:
            return obj

    return remove_tensors(results)


def _set_input_output_dim(runtime: SeriesConfig, loader: DataLoader) -> None:
    for x, y in loader:
        runtime.input_dim = x[0].shape[-1]
        runtime.output_dim = y.shape[-1]
        break


def benchmark_model(args, model_path: Path) -> dict:

    runtime, model_config, model_state, _model_class = load_checkpoint(model_path, 10)
    runtime.reduced_dataset = 1

    runtime = replace(runtime, output_dim=runtime.horizon)
    runtime = replace(runtime, batch_size=args.batch_size)
    print(runtime)

    _, _, test_loader = make_dataloaders(runtime)
    _set_input_output_dim(runtime, test_loader)

    res = None
    if runtime.model_name == "tdlgm":
        if runtime.upper:
            model = Upper_Model(model_config).to(device)
        elif runtime.vae_baseline:
            model = VAE_Baseline_Model(model_config).to(device)
        elif runtime.lower:
            model = Lower_Model(model_config).to(device)
        elif runtime.range_bound:
            model = RangeBound_Model(model_config).to(device)
        else:
            model = Reg_Model(model_config).to(device)

        model.load_state_dict(model_state)
        res = evaluate_tdlgm(
            model,
            test_loader,
            args.noise_std,
            args.latent_future_samples,
            args.latent_z_samples,
        )
    elif runtime.model_name == "baseline":
        model = Baseline(runtime).to(device)
        model.load_state_dict(model_state)
        res = evaluate_baseline(model, test_loader, args.noise_std)
    else:
        raise ValueError(f"Unsupported checkpoint model: {runtime.model_name}")

    print(
        f"Model: {runtime.model_name}, Checkpoint: {model_path}, Test Loss: {res['loss']:.5f}, NLL Position Loss: {res['loss_position']}, Test MSE Loss: {res['mse_loss']:.5f} MSE Position Loss: {res['mse_loss_position']}"
    )
    print("Scrambled Loss: ", res.get("scrambled_loss"))

    return remove_pytorch(res)


def save_results(output_dir: Path, checkpoint_path: Path, results: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"eval_results_{checkpoint_path.stem}_slim.pt"
    results["checkpoint_path"] = str(checkpoint_path)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    logger.info("Saved evaluation results to %s", output_file)


def main() -> None:
    args = parse_args()
    args.batch_size = 64
    configure_logging(args.verbose)
    res = benchmark_model(args, args.checkpoint_path)
    save_results(args.output_dir, args.checkpoint_path, res)


if __name__ == "__main__":
    main()
