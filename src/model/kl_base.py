import logging
import math
import numpy as np
import torch
from torch import nn
import random
from experiments.util import SeriesConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log = logging.getLogger(__name__)

TDLGMConfig = SeriesConfig


def _resolve_num_heads(hidden_dim: int) -> int:
    for candidate in (8, 4, 2, 1):
        if hidden_dim % candidate == 0 and hidden_dim // candidate >= 16:
            return candidate
    return 1


class SequenceRNNEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        layers: int,
        seq_len: int,  # unused, kept for compatibility
        dropout=0,
    ):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=layers,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        output, _ = self.rnn(x)
        return output


class SequenceAttentionEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        layers: int,
        seq_len: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=_resolve_num_heads(hidden_dim),
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        if x.size(1) > self.position_embedding.size(1):
            raise ValueError(
                "sequence length exceeds configured maximum: "
                f"{x.size(1)} > {self.position_embedding.size(1)}"
            )
        h = self.input_proj(x) + self.position_embedding[:, : x.size(1), :]
        h = self.encoder(h)
        return self.norm(h)


def _gaussian_kl(prior: torch.Tensor, posterior: torch.Tensor) -> torch.Tensor:
    p_mean, p_logvar = prior.chunk(2, dim=-1)
    q_mean, q_logvar = posterior.chunk(2, dim=-1)
    return 0.5 * (
        p_logvar
        - q_logvar
        + (q_logvar.exp() + (q_mean - p_mean).square()) / p_logvar.exp()
        - 1
    )


def _batch_gaussian_kl(prior_steps, posterior_steps) -> torch.Tensor | None:
    """Stack horizon/layer Gaussians and return per-step, per-layer mean KL.

    Returns None when the nested lists are ragged so the caller can fall back
    to the original loop. The reduction matches summing ``kl.sum(-1).mean()``
    over each zipped pair.
    """
    if not prior_steps or not posterior_steps:
        return None
    width = min(len(prior_steps[0]), len(posterior_steps[0]))
    if width == 0:
        return None
    if any(len(step) < width for step in prior_steps) or any(
        len(step) < width for step in posterior_steps
    ):
        return None
    try:
        prior = torch.stack(
            [torch.stack(list(step[:width]), dim=0) for step in prior_steps], dim=0
        )
        posterior = torch.stack(
            [torch.stack(list(step[:width]), dim=0) for step in posterior_steps],
            dim=0,
        )
    except RuntimeError:
        return None
    kl = _gaussian_kl(prior, posterior).sum(dim=-1)
    if kl.ndim < 3:
        return None
    return kl.flatten(start_dim=2).mean(dim=-1)


def _make_mlp(
    input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.LeakyReLU(),
    ]
    if dropout:
        layers.append(nn.Dropout(p=dropout))
    layers.extend(
        [
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
        ]
    )
    if dropout:
        layers.append(nn.Dropout(p=dropout))
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


class KLBaseModel(nn.Module):
    state_dropout = 0.1
    layer_dropout = 0.1
    logvar_clamp: tuple[float, float] | None = None
    combine_gaussians_mode = "product"
    posterior_reduce = "last"
    prior_reduce = "last"
    reverse_posterior_list = False

    def __init__(self, config: TDLGMConfig):
        super().__init__()
        self.config = config
        self.basic = getattr(config, "vae_baseline", False)
        self.epoch = 0
        self.posterior_state = SequenceRNNEncoder(
            input_dim=config.input_dim,
            hidden_dim=config.hidden_dim,
            layers=2,
            seq_len=config.seq_len + 1,
            dropout=self.state_dropout,
        )
        self.prior_state = SequenceRNNEncoder(
            input_dim=config.input_dim,
            hidden_dim=config.hidden_dim,
            layers=2,
            seq_len=config.seq_len,
            dropout=self.state_dropout,
        )
        self.to_output = nn.Linear(
            config.hidden_dim, 2 * config.output_dim
        )
        self.posterior_layers = self.make_layers(
            config.hidden_dim, config.hidden_dim, config.layers
        )
        self.prior_layers = self.make_layers(
            config.hidden_dim, config.hidden_dim, config.layers
        )
        self.skip_connection = config.skip_connection
        if self.skip_connection:
            log.info("Using skip connections with %d layers", config.layers)
            self.skip_weights = self.make_skips(config.layers)
        self.nllLoss = nn.GaussianNLLLoss()
        self.last_train_metrics = None
        self.lambda_ = 0.0
        self.lambda_lr = float(getattr(config, "lr_lambda", 1e-4))
        self.rho_lr = float(getattr(config, "rho_lr", 1e-5))
        self.kl_target = float(config.beta)
        self.kl_penalty = 1.0
        self.rho = float(getattr(config, "rho", 1.0))
        self.rho_scaler = float(getattr(config, "rho_scaler", 1.0))
        self.reduction_threshold = float(getattr(config, "reduction_threshold", 1.0))
        self.old_violation = torch.inf

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def make_skips(self, num_layers: int) -> nn.ParameterList:
        return nn.ParameterList(
            [nn.Parameter(torch.tensor(1.0)) for _ in range(num_layers)]
        )

    def make_layers(
        self, hidden_dim: int, output_dim: int, num_layers: int
    ) -> nn.ModuleList:
        return nn.ModuleList(
            [
                _make_mlp(
                    hidden_dim,
                    output_dim,
                    2 * output_dim,
                    dropout=self.layer_dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _to_output_shape(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), 1, self.config.output_dim)
        return x.squeeze(-1) if self.config.output_dim == 1 else x

    def _reparametrize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def _clamp_logvar(self, logvar: torch.Tensor) -> torch.Tensor:
        
        if self.logvar_clamp is None:
            return logvar
        lower, upper = self.logvar_clamp
        return torch.clamp(logvar, lower, upper)

    def _combine_gaussians(
        self,
        mean1: torch.Tensor,
        logvar1: torch.Tensor,
        mean2: torch.Tensor,
        logvar2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.combine_gaussian:
            return mean1, logvar1

        log_tau1, log_tau2 = -logvar1, -logvar2
        stacked_log_taus = torch.stack([log_tau1, log_tau2], dim=-1)
        log_tau_comb = torch.logsumexp(stacked_log_taus, dim=-1)
        combined_logvar = -log_tau_comb
        max_log_tau = torch.max(stacked_log_taus, dim=-1).values
        exp_diff1 = torch.exp(log_tau1 - max_log_tau)
        exp_diff2 = torch.exp(log_tau2 - max_log_tau)
        combined_mean = (mean1 * exp_diff1 + mean2 * exp_diff2) / (
            exp_diff1 + exp_diff2
        )
        return combined_mean, combined_logvar

    def _layer_budget_weights(self, layered_kl: torch.Tensor) -> torch.Tensor:
        num_layers = max(1, layered_kl.numel())
        weights = torch.arange(
            num_layers,
            0,
            -1,
            device=layered_kl.device,
            dtype=layered_kl.dtype,
        )
        return weights / weights.sum()

    def _layerwise_budget_target(self, layered_kl: torch.Tensor) -> torch.Tensor:
        # Same target for each layer. Allocate on the activation device; a CPU
        # zeros tensor plus .to(device) syncs the GPU every batch.
        return layered_kl.new_full(layered_kl.shape, self.kl_target)

    def _reduce_encoder_output(self, encoded: torch.Tensor) -> torch.Tensor:
        if self.posterior_reduce == "mean":
            return encoded.mean(dim=1)
        return encoded[:, -1, :]

    def _encode_state(self, encoder: nn.Module, x: torch.Tensor) -> torch.Tensor:
        encoded = encoder(x)
        if isinstance(encoded, tuple):
            encoded = encoded[0]
        return self._reduce_encoder_output(encoded)

    def _should_reverse_posterior(self) -> bool:
        return self.reverse_posterior_list and getattr(self.config, "reverse", False)


    
    def latent_pass(self, mean, variance, y, prior=False, teacher_forcing=False):
        mean_pred, logvar_pred = [], []
        prior_list, combined_posterior_list = [], []
        horizon = self.config.horizon
        for i in range(horizon):
            step_y = None if y is None else y[:, i, :]
            mean_p, logvar_p, prior_l, combined_posterior = self._latent_pass(
                mean, variance, step_y, prior=prior
            )
            mean_pred.append(mean_p)
            logvar_pred.append(logvar_p)
            prior_list.append(prior_l)
            combined_posterior_list.append(combined_posterior)

            if i + 1 == horizon:
                break

            if teacher_forcing:
                mean_p = y[:, i, :]
                variance_p = torch.zeros_like(mean_p)
            else:
                variance_p = logvar_p.exp()

            if mean_p.ndim == 2:
                mean_p = mean_p.unsqueeze(1)
            if variance_p.ndim == 2:
                variance_p = variance_p.unsqueeze(1)
            mean = torch.cat([mean[:, 1:, :], mean_p], dim=1)
            variance = torch.cat([variance[:, 1:, :], variance_p], dim=1)

        return (
            torch.stack(mean_pred, dim=1),
            torch.stack(logvar_pred, dim=1),
            prior_list,
            combined_posterior_list,
        )



    def _latent_pass(
            self, mean: torch.Tensor, variance: torch.Tensor, y: torch.Tensor | None = None, prior: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        posterior_list: list[torch.Tensor] = []
        combined_posterior_list: list[torch.Tensor] = []

        if y is not None and not prior:
            mean_var_pair = torch.cat([mean, variance], dim=-1)
            y_pair = torch.cat([y, torch.zeros_like(y)], dim=-1).unsqueeze(1)

            y_full = torch.cat([mean_var_pair, y_pair], dim=1)
            posterior = self._encode_state(self.posterior_state, y_full)
            for layer in self.posterior_layers:
                posterior = layer(posterior)
                q_mean, logvar = posterior.chunk(2, dim=-1)
                logvar = self._clamp_logvar(logvar)
                posterior = torch.cat([q_mean, logvar], dim=-1)
                posterior_list.append(posterior)
                posterior = self._reparametrize(q_mean, logvar)
            if self._should_reverse_posterior():
                posterior_list.reverse()
        elif y is not None and prior:
            # Prior forecasts do not use the posterior network. Consume the
            # same noise it used to sample so prior draws stay unchanged.
            for _ in self.posterior_layers:
                torch.randn(
                    mean.shape[0],
                    self.config.hidden_dim,
                    device=mean.device,
                    dtype=mean.dtype,
                )

        prior_state = self._encode_state(self.prior_state, torch.cat([mean, variance], dim=-1))
        prior_list: list[torch.Tensor] = []
        for i, layer in enumerate(self.prior_layers):
            old_state = prior_state
            prior_state = layer(prior_state)
            prior_list.append(prior_state)

            if prior:
                p_mean, logvar = prior_state.chunk(2, dim=-1)
                logvar = self._clamp_logvar(logvar)
                prior_state = self._reparametrize(p_mean, logvar)
            else:
                posterior = posterior_list[i]
                q_mean, q_logvar = posterior.chunk(2, dim=-1)
                p_mean, p_logvar = prior_state.chunk(2, dim=-1)
                q_logvar = self._clamp_logvar(q_logvar)
                p_logvar = self._clamp_logvar(p_logvar)
                c_mean, logvar = self._combine_gaussians(
                    q_mean, q_logvar, p_mean, p_logvar
                )
                logvar = self._clamp_logvar(logvar)
                combined_posterior_list.append(torch.cat([c_mean, logvar], dim=-1))
                prior_state = self._reparametrize(c_mean, logvar)

            if self.skip_connection:
                prior_state = prior_state + self.skip_weights[i] * old_state

        output = self.to_output(prior_state)
        pred_mean, logvar = output.chunk(2, dim=-1)
        logvar = self._clamp_logvar(logvar)
        pred_mean = self._to_output_shape(pred_mean)
        pred_logvar = self._to_output_shape(logvar)
        return pred_mean, pred_logvar, prior_list, combined_posterior_list



    def compute_wasserstein_distance_log(self, mean: torch.Tensor, variance: torch.Tensor, y: torch.Tensor, num_projections: int = 100) -> float:

        prior_samples, posterior_samples = self.get_latent_samples(mean, variance, y[:,0,:])
        wasserstein_loss = 0.0

        for _ in range(num_projections):
            projection = torch.randn(prior_samples[0].shape[-1], device=mean.device)
            projection /= torch.norm(projection)

            prior_proj = [torch.matmul(sample, projection) for sample in prior_samples]
            posterior_proj = [torch.matmul(sample, projection) for sample in posterior_samples]


            prior_proj_sorted = [torch.sort(proj)[0] for proj in prior_proj]
            posterior_proj_sorted = [torch.sort(proj)[0] for proj in posterior_proj]

            wass = sum(
                torch.mean((p - q) ** 2) for p, q in zip(prior_proj_sorted, posterior_proj_sorted, strict=False)
            )/num_projections
            wasserstein_loss += wass
        return wasserstein_loss



    def compute_wasserstein_distance(self, mean: torch.Tensor, variance: torch.Tensor, y: torch.Tensor, num_projections: int = 100) -> float:

        prior_samples, posterior_samples = self.get_latent_samples(mean, variance, y[:,0,:])
        wasserstein_loss = 0.0

        for _ in range(num_projections):
            projection = torch.randn(prior_samples[0].shape[-1], device=mean.device)
            projection /= torch.norm(projection)

            prior_proj = [torch.matmul(sample, projection) for sample in prior_samples]
            posterior_proj = [torch.matmul(sample, projection) for sample in posterior_samples]

            prior_proj_sorted = [torch.sort(proj)[0] for proj in prior_proj]
            posterior_proj_sorted = [torch.sort(proj)[0] for proj in posterior_proj]

            wass = sum(
                torch.mean((p - q) ** 2) for p, q in zip(prior_proj_sorted, posterior_proj_sorted, strict=False)
            )/num_projections
            if wass > 100:
                prior_proj = [torch.matmul(sample, projection) for sample in prior_samples]
                posterior_proj = [torch.matmul(sample, projection) for sample in posterior_samples]


                prior_proj_sorted = [torch.sort(proj)[0] for proj in prior_proj]
                posterior_proj_sorted = [torch.sort(proj)[0] for proj in posterior_proj]

                wass = sum(
                    torch.mean((p - q) ** 2) for p, q in zip(prior_proj_sorted, posterior_proj_sorted, strict=False)
                )/num_projections
                exit()

            wasserstein_loss += wass
        return wasserstein_loss

    def _gsw_distance(
        self,
        projection_fn: nn.Module,
        prior_samples: list[torch.Tensor],
        posterior_samples: list[torch.Tensor],
    ) -> torch.Tensor:
        total = torch.Tensor([0.0]).to(self.device)
        for _prior, _posterior in zip(prior_samples, posterior_samples, strict=False):
            prior = _prior.detach()
            posterior = _posterior.detach()
            prior_proj = torch.sort(projection_fn(prior).squeeze())[0]
            posterior_proj = torch.sort(projection_fn( posterior).squeeze())[0]
            total += torch.mean((prior_proj - posterior_proj) ** 2)
        return total

    def compute_generalized_sliced_wasserstein_distance(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
        y: torch.Tensor,
        num_projections: int = 100,
        num_steps: int = 50,
        lr: float = 1e-3,
    ) -> torch.Tensor:

        model = torch.nn.Linear(self.config.hidden_dim, 1, bias=False).to(self.device) ## we choose a linear model as g(,\theta)
        optimizer= torch.optim.Adam(model.parameters(), lr=lr)
        mean = mean.to(self.device)
        variance = variance.to(self.device)
        y = y.to(self.device)


        samples = []
        for _ in range(num_projections):
            samples.append(self.get_latent_samples(mean, variance, y[:,0,:]))
        

        prior_samples_layerwise = []
        posterior_samples_layerwise = []
        for prior_samples, posterior_samples in samples:
            for i in range(len(prior_samples)):
                if len(prior_samples_layerwise) <= i:
                    prior_samples_layerwise.append([])
                    posterior_samples_layerwise.append([])
                prior_samples_layerwise[i].append(prior_samples[i])
                posterior_samples_layerwise[i].append(posterior_samples[i])
        for i in range(len(prior_samples_layerwise)):
            prior_samples_layerwise[i] = torch.cat(prior_samples_layerwise[i], dim=0)
            posterior_samples_layerwise[i] = torch.cat(posterior_samples_layerwise[i], dim=0)


        for _ in range(num_steps):
            optimizer.zero_grad()
            loss = -self._gsw_distance(
                projection_fn=model, prior_samples=prior_samples_layerwise, posterior_samples=posterior_samples_layerwise
            )
            loss.backward()
            optimizer.step()
            model.weight.data /= torch.norm(model.weight.data)  # normalize the weight vector
        
        return self._gsw_distance(
                projection_fn=model, prior_samples=prior_samples_layerwise, posterior_samples=posterior_samples_layerwise)

    def get_latent_samples(
            self, mean: torch.Tensor, variance: torch.Tensor,  y: torch.Tensor
    ):
        
        old = self.logvar_clamp
        self.logvar_clamp = (-10,2)
        posterior_list: list[torch.Tensor] = []
        combined_posterior_list: list[torch.Tensor] = []

        mean_var_pair = torch.cat([mean, variance], dim=-1)
        y_pair = torch.cat([y, torch.zeros_like(y)], dim=-1).unsqueeze(1)

        y_full = torch.cat([ mean_var_pair, y_pair], dim=1)
        posterior = self._encode_state(self.posterior_state, y_full)

        if self.posterior_layers is None or len(self.posterior_layers) == 0:
            raise ValueError("Posterior layers are not defined or empty.")

        for layer in self.posterior_layers:
            posterior = layer(posterior)
            posterior_list.append(posterior)
            q_mean, q_logvar = posterior.chunk(2, dim=-1)
            logvar = self._clamp_logvar(q_logvar)
            posterior = self._reparametrize(q_mean, q_logvar)
        if self._should_reverse_posterior():
            posterior_list.reverse()

        prior_state = self._encode_state(self.prior_state, torch.cat([mean, variance], dim=-1))
        prior_list: list[torch.Tensor] = []
        for i, layer in enumerate(self.prior_layers):
            old_state = prior_state
            prior_state = layer(prior_state)
            p_mean, p_logvar = prior_state.chunk(2, dim=-1)
            logvar = self._clamp_logvar(p_logvar)
            prior_list.append(self._reparametrize(p_mean, p_logvar))

            posterior = posterior_list[i]
            q_mean, q_logvar = posterior.chunk(2, dim=-1)
            p_mean, p_logvar = prior_state.chunk(2, dim=-1)
            q_logvar = self._clamp_logvar(q_logvar)
            p_logvar = self._clamp_logvar(p_logvar)
            c_mean, c_logvar = self._combine_gaussians(
                q_mean, q_logvar, p_mean, p_logvar
            )
            logvar = self._clamp_logvar(logvar)
            prior_state = self._reparametrize(c_mean, c_logvar)
            combined_posterior_list.append(prior_state)

            if self.skip_connection:
                prior_state = prior_state + self.skip_weights[i] * old_state
        
        self.logvar_clamp = old
        return prior_list, combined_posterior_list


    def get_latent_distribution(
            self, mean: torch.Tensor, variance: torch.Tensor,  y: torch.Tensor
    ):
        
        old = self.logvar_clamp
        self.logvar_clamp = (-10,2)
        posterior_list: list[torch.Tensor] = []
        combined_posterior_list: list[torch.Tensor] = []

        mean_var_pair = torch.cat([mean, variance], dim=-1)
        y_pair = torch.cat([y, torch.zeros_like(y)], dim=-1).unsqueeze(1)

        y_full = torch.cat([ mean_var_pair, y_pair], dim=1)
        posterior = self._encode_state(self.posterior_state, y_full)

        if self.posterior_layers is None or len(self.posterior_layers) == 0:
            raise ValueError("Posterior layers are not defined or empty.")

        for layer in self.posterior_layers:
            posterior = layer(posterior)
            posterior_list.append(posterior)
            q_mean, q_logvar = posterior.chunk(2, dim=-1)
            logvar = self._clamp_logvar(q_logvar)
            posterior = self._reparametrize(q_mean, q_logvar)
        if self._should_reverse_posterior():
            posterior_list.reverse()

        prior_state = self._encode_state(self.prior_state, torch.cat([mean, variance], dim=-1))
        prior_list: list[torch.Tensor] = []
        for i, layer in enumerate(self.prior_layers):
            old_state = prior_state
            prior_state = layer(prior_state)
            p_mean, p_logvar = prior_state.chunk(2, dim=-1)
            logvar = self._clamp_logvar(p_logvar)
            prior_list.append(torch.cat([p_mean, p_logvar], dim=-1))

            posterior = posterior_list[i]
            q_mean, q_logvar = posterior.chunk(2, dim=-1)
            p_mean, p_logvar = prior_state.chunk(2, dim=-1)
            q_logvar = self._clamp_logvar(q_logvar)
            p_logvar = self._clamp_logvar(p_logvar)
            c_mean, c_logvar = self._combine_gaussians(
                q_mean, q_logvar, p_mean, p_logvar
            )
            logvar = self._clamp_logvar(logvar)
            prior_state = self._reparametrize(c_mean, c_logvar)
            combined_posterior_list.append(torch.cat([c_mean, c_logvar], dim=-1))

            if self.skip_connection:
                prior_state = prior_state + self.skip_weights[i] * old_state
        
        self.logvar_clamp = old
        return prior_list, combined_posterior_list

    
    

    def forward(self, mean: torch.Tensor, variance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, logvar, *_ = self.latent_pass(mean, variance, y=None, prior=True)
        return mean, logvar

    def _update_rho(self, violation: torch.Tensor) -> None:
        # Keep rho on device. .item() here used to sync the GPU every batch.
        magnitude = violation.detach().abs().mean()
        rho = self.rho
        if not torch.is_tensor(rho):
            rho = magnitude.new_tensor(float(rho))
        elif rho.device != magnitude.device or rho.dtype != magnitude.dtype:
            rho = rho.to(device=magnitude.device, dtype=magnitude.dtype)
        self.rho = torch.clamp(rho + self.rho_lr * magnitude, min=1e-8)

    def _kl_from_stats(
        self, prior_list: list[torch.Tensor], posterior_list: list[torch.Tensor]
    ) -> torch.Tensor:
        paired = [
            (p, q)
            for p, q in zip(prior_list, posterior_list, strict=False)
            if p and q
        ]
        if not paired:
            return torch.zeros((), device=self.device)
        per_step = _batch_gaussian_kl([p for p, _ in paired], [q for _, q in paired])
        if per_step is None:
            return self._kl_from_stats_loop(paired)
        return per_step.sum()

    def _kl_from_stats_loop(self, paired) -> torch.Tensor:
        kl_loss = None
        for prior_steps, posterior_steps in paired:
            for prior, posterior in zip(prior_steps, posterior_steps, strict=False):
                kl = _gaussian_kl(prior, posterior).sum(dim=-1).mean()
                kl_loss = kl if kl_loss is None else kl_loss + kl
        if kl_loss is None:
            return torch.zeros((), device=self.device)
        return kl_loss

    def _layered_kl(
        self,
        prior_list: list[torch.Tensor],
        combined_posterior_list: list[torch.Tensor],
    ) -> torch.Tensor:
        n_layers = len(prior_list[0])
        paired = [
            (p, q)
            for p, q in zip(prior_list, combined_posterior_list, strict=False)
            if p and q
        ]
        if not paired:
            return torch.zeros(n_layers, device=self.device)
        per_step = _batch_gaussian_kl([p for p, _ in paired], [q for _, q in paired])
        if per_step is None or per_step.shape[-1] != n_layers:
            return self._layered_kl_loop(prior_list, paired, n_layers)
        return per_step.sum(dim=0) / len(prior_list)

    def _layered_kl_loop(self, prior_list, paired, n_layers: int) -> torch.Tensor:
        kl_losses = torch.zeros(n_layers, device=self.device)
        scale = len(prior_list)
        for prior_steps, posterior_steps in paired:
            for count, (prior, posterior) in enumerate(
                zip(prior_steps, posterior_steps, strict=False)
            ):
                kl_losses[count] += _gaussian_kl(prior, posterior).sum(dim=-1).mean() / scale
        return kl_losses

    def _compute_losses(
        self,
        y: torch.Tensor,
        pred_mean: torch.Tensor,
        pred_logvar: torch.Tensor,
        prior_list: list[torch.Tensor] | None = None,
        combined_posterior_list: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_mean = pred_mean.squeeze() if pred_mean.ndim > 3 else pred_mean
        pred_logvar = pred_logvar.squeeze() if pred_logvar.ndim > 3 else pred_logvar
        y = y.squeeze() if y.ndim > 3 else y

        recon_loss = self.nllLoss(pred_mean, y, pred_logvar.exp())
        kl_loss = 0.0
        if prior_list is not None and combined_posterior_list is not None:
            kl_loss = self._kl_from_stats(prior_list, combined_posterior_list)
        return recon_loss, kl_loss

    @torch.no_grad()
    def compute_scrambled_losses(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
        y: torch.Tensor,
        y_random: torch.Tensor,
        prior: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_mean, pred_logvar, prior_list, combined_posterior_list = self.latent_pass(
            mean, variance, y_random, prior=prior
        )
        rec, kl = self._compute_losses(
            y,
            pred_mean,
            pred_logvar,
            prior_list=prior_list,
            combined_posterior_list=combined_posterior_list,
        )
        return rec, kl

    @torch.no_grad()
    def compute_losses(
            self, mean: torch.Tensor, variance:  torch.Tensor, y: torch.Tensor, prior: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_mean, pred_logvar, prior_list, combined_posterior_list = self.latent_pass(
            mean, variance, y, prior=prior
        )
        rec, kl = self._compute_losses(
            y,
            pred_mean,
            pred_logvar,
            prior_list=prior_list,
            combined_posterior_list=combined_posterior_list,
        )
        return rec, kl

    @torch.no_grad()
    def get_layered_kl(self, mean: torch.Tensor, variance: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        _, _, prior_list, combined_posterior_list = self.latent_pass(mean, variance, y, prior=False)
        return self._layered_kl(prior_list, combined_posterior_list).detach()

    @torch.no_grad()
    def get_first_step_layered_kl(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
        y: torch.Tensor,
        ) -> torch.Tensor:
        """
        Per-layer KL for the first forecast step only.

        Returns:
            Tensor of shape [num_layers].
        """
        _, _, prior_list, posterior_list = self._latent_pass(
            mean=mean,
            variance=variance,
            y=y[:, 0, :],
            prior=False,
        )

        kl_per_layer = []

        for prior, posterior in zip(
            prior_list,
            posterior_list,
            strict=True,
        ):
            p_mean, p_logvar = prior.chunk(2, dim=-1)
            q_mean, q_logvar = posterior.chunk(2, dim=-1)

            p_logvar = self._clamp_logvar(p_logvar)
            q_logvar = self._clamp_logvar(q_logvar)

            kl = 0.5 * (
                p_logvar
                - q_logvar
                + (
                    torch.exp(q_logvar)
                    + (q_mean - p_mean).pow(2)
                ) / torch.exp(p_logvar)
                - 1.0
            )

            # Sum latent dimensions, average batch examples.
            kl_per_layer.append(
                kl.sum(dim=-1).mean()
            )

        return torch.stack(kl_per_layer)

    @torch.no_grad()
    def get_y_samples(self, mean, variance, y, num_samples=10):
        samples = []
        for _ in range(num_samples):
            mean_pred, logvar_pred, _, _ = self.latent_pass(mean, variance, y, prior=False)
            samples.append(mean_pred)
        return samples





    @torch.no_grad()
    def get_mutual_info(
        self,
        mean,
        variance,
        y,
        num_futures=10,
        num_z_samples=1000,
    ):

        future_samples = self.get_y_samples(
            mean,
            variance,
            y,
            num_samples=num_futures,
        )
        _, posterior= self.get_latent_distribution(mean, variance, y[:, 0, :])

        gaussian_mixture = []

        total_prob = 0

        for s in future_samples:
            s = s.squeeze(-2) if s.ndim > 3 else s

            _, pos = self.get_latent_distribution(
                mean,
                variance,
                s[:, 0, :],
            )
            gaussian_mixture.append(pos)
        

        for i, p in enumerate(posterior):
            mean_p, logvar_p = p.chunk(2, dim=-1)

            sum_prob = 0
            for _ in range(num_z_samples):
                z = self._reparametrize(mean_p, logvar_p)
                all_log_probs = []
                for mix in gaussian_mixture:
                    mean, logvar = mix[i].chunk(2, dim=-1)
                    log_prob = (-0.5 * ((z - mean) ** 2) / torch.exp(logvar) - 0.5 * torch.log(2 * math.pi * torch.exp(logvar))).sum(dim=-1)
                    all_log_probs.append(log_prob)

                log_q_mix = torch.logsumexp(torch.stack(all_log_probs, dim=0), dim=0) - math.log(len(gaussian_mixture))
                log_q_z = (-0.5 * ((z - mean_p) ** 2) / torch.exp(logvar_p) - 0.5 * torch.log(2 * math.pi * torch.exp(logvar_p))).sum(dim=-1)
                sum_prob += (log_q_z - log_q_mix).mean().item()
            sum_prob /= num_z_samples
            total_prob += sum_prob
        total_prob /= len(posterior)
        return total_prob



    @torch.no_grad()
    def get_density_missmatch(self, mean, variance, y, num_futures=10, num_z_samples=1000):
        # todo, compute the density mismatch between the prior and posterior distributions


        future_samples = self.get_y_samples(
            mean,
            variance,
            y,
            num_samples=num_futures,
        )
        prior, _ = self.get_latent_distribution(mean, variance, y[:, 0, :])

        gaussian_mixture = []

        total_prob = 0

        for s in future_samples:
            s = s.squeeze(-2) if s.ndim > 3 else s

            _, pos = self.get_latent_distribution(
                mean,
                variance,
                s[:, 0, :],
            )
            gaussian_mixture.append(pos)
        


        for i, p in enumerate(prior):
            mean_p, logvar_p = p.chunk(2, dim=-1)

            sum_prob = 0
            for _ in range(num_z_samples):
                pos = random.choice(gaussian_mixture)
                g_mean, g_logvar = pos[i].chunk(2, dim=-1)
                z = self._reparametrize(g_mean, g_logvar)
                all_log_probs = []
                for mix in gaussian_mixture:
                    mean, logvar = mix[i].chunk(2, dim=-1)
                    log_prob = (-0.5 * ((z - mean) ** 2) / torch.exp(logvar) - 0.5 * torch.log(2 * math.pi * torch.exp(logvar))).sum(dim=-1)
                    all_log_probs.append(log_prob)
                log_q_mix = torch.logsumexp(torch.stack(all_log_probs, dim=0), dim=0) - math.log(len(gaussian_mixture))
                log_q_z = (-0.5 * ((z - mean_p) ** 2) / torch.exp(logvar_p) - 0.5 * torch.log(2 * math.pi * torch.exp(logvar_p))).sum(dim=-1)
                sum_prob += (log_q_mix - log_q_z).mean().item()
            sum_prob /= num_z_samples
            total_prob += sum_prob
        total_prob /= len(prior)
        return total_prob



    @torch.no_grad()
    def get_mean_logvar_diff(
            self, mean: torch.Tensor,variance: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, prior_list, combined_posterior_list = self.latent_pass(mean, variance, y, prior=False)
        mean_diffs = []
        logvar_diffs = []
        for prior, posterior in zip(prior_list, combined_posterior_list, strict=False):
            p_mean, p_logvar = prior.chunk(2, dim=-1)
            q_mean, q_logvar = posterior.chunk(2, dim=-1)
            mean_diff = (p_mean - q_mean).pow(2).sum(dim=-1).mean()
            logvar_diff = (
                (torch.sqrt(torch.exp(p_logvar)) - torch.sqrt(torch.exp(q_logvar)))
                .pow(2)
                .sum(dim=-1)
                .mean()
            )
            mean_diffs.append(mean_diff.item())
            logvar_diffs.append(logvar_diff.item())

        return torch.tensor(mean_diffs, device=mean.device), torch.tensor(logvar_diffs, device=mean.device)

    def _parameter_groups(self):
        groups = {
            "complete": list(self.parameters()),
            "posterior_encoder": list(self.posterior_state.parameters()),
            "posterior_layers": list(self.posterior_layers.parameters()),
            "prior_encoder": list(self.prior_state.parameters()),
            "prior_layers": list(self.prior_layers.parameters()),
            "output": list(self.to_output.parameters()),
        }
        if self.skip_connection:
            groups["skip_weights"] = list(self.skip_weights.parameters())
        return groups

    def _grad_norm(self, loss, parameters):
        parameters = [p for p in parameters if p.requires_grad]
        num_weights = sum(p.numel() for p in parameters)
        if num_weights == 0:
            return 0.0
        grads = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        squared_norm = 0.0
        for grad in grads:
            if grad is not None:
                squared_norm += grad.detach().pow(2).sum()
        squared_norm = np.float64(squared_norm)
        return (np.sqrt(squared_norm) / num_weights**0.5).item()

    def inner_parameters(self) -> list[torch.nn.Parameter] | None:
        return list(self.prior_state.parameters()) + list(
            self.prior_layers.parameters()
        )

    def middle_parameters(self) -> list[torch.nn.Parameter] | None:
        if self.skip_connection:
            return list(self.posterior_state.parameters()) + list(
                self.posterior_layers.parameters()
            ) + list(self.to_output.parameters()) + list(self.skip_weights.parameters())
        else:
            return list(self.posterior_state.parameters()) + list(
                self.posterior_layers.parameters()
            ) + list(self.to_output.parameters())

    def gradient_diagnostics(self, losses):
        groups = self._parameter_groups()
        result = {}
        for loss_name, loss in losses.items():
            result[loss_name] = {}
            for group_name, parameters in groups.items():
                result[loss_name][group_name] = self._grad_norm(loss, parameters)
        return result

    def gradient_cosine_similarity(self, loss1, loss2):

        groups = self._parameter_groups()
        result = {}
        for group_name, parameters in groups.items():
            result[group_name] = self._gradient_cosine(loss1, loss2, parameters)
        return result

    def _gradient_cosine(self, loss1, loss2, parameters):
        parameters = [p for p in parameters if p.requires_grad]
        grads1 = torch.autograd.grad(
            loss1,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        grads2 = torch.autograd.grad(
            loss2,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        dot_product = 0.0
        norm1 = 0.0
        norm2 = 0.0
        for g1, g2 in zip(grads1, grads2, strict=False):
            if g1 is not None and g2 is not None:
                dot_product += (g1 * g2).sum()
                norm1 += (g1**2).sum()
                norm2 += (g2**2).sum()
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return (dot_product / (torch.sqrt(norm1) * torch.sqrt(norm2))).item()
