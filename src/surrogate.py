"""
Physics-Guided Multiscale Bayesian Surrogate (Heteroscedastic Deep Ensemble)
with Full Correlated Spatial + Geological-Similarity GP Posterior Covariance.

Provides:
  1. DeepEnsembleSurrogate: predicts marginal prior mean mu_i and total std sigma_i.
  2. build_prior_covariance: constructs spatially & geologically correlated prior
     covariance Sigma_0 (including rock-level petrophysical shift variance) so
     macroscopic uncertainty propagation is properly calibrated.
  3. condition_gp_posterior: exact Schur-complement Gaussian conditioning returning
     both posterior mean mu_post and full posterior covariance Sigma_post.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


class HeteroscedasticMLP(nn.Module):
    """Single ensemble member predicting (mu, log_var) of local log-permeability."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.05) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x)
        h = self.act(h + self.block1(h))
        out = self.head(h)
        mu = out[:, 0]
        log_var = torch.clamp(out[:, 1], min=-5.0, max=4.0)
        return mu, log_var


class DeepEnsembleSurrogate:
    """
    Deep Ensemble of Heteroscedastic MLPs trained with Beta-NLL.
    Decomposes local sub-volume uncertainty into aleatoric and epistemic variance.
    """

    def __init__(
        self,
        in_dim: int,
        n_members: int = 5,
        hidden_dim: int = 64,
        lr: float = 2.5e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.in_dim = in_dim
        self.n_members = n_members
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.models: List[HeteroscedasticMLP] = []
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.calib_scale: float = 1.0

    def _standardize_x(self, x: np.ndarray) -> np.ndarray:
        assert self.x_mean is not None and self.x_std is not None
        return (x - self.x_mean) / self.x_std

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 160,
        batch_size: int = 256,
        verbose: bool = False,
    ) -> List[float]:
        """
        Train ensemble members with bootstrap resampling & Beta-NLL.
        If out-of-fold validation rocks (x_val, y_val) are provided, perform
        rock-level conformal/RMS variance recalibration so unseen-rock 90% CIs
        are accurately calibrated.
        """
        x_train = np.asarray(x_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.float32)

        self.x_mean = x_train.mean(axis=0, keepdims=True)
        self.x_std = np.maximum(x_train.std(axis=0, keepdims=True), 1e-6)
        self.y_mean = float(y_train.mean())
        self.y_std = float(max(y_train.std(), 1e-6))

        xn = self._standardize_x(x_train)
        yn = (y_train - self.y_mean) / self.y_std

        n_samples = xn.shape[0]
        rng = np.random.default_rng(self.seed)
        self.models = []
        final_losses: List[float] = []

        for m in range(self.n_members):
            torch.manual_seed(self.seed + 101 * m)
            model = HeteroscedasticMLP(self.in_dim, hidden_dim=self.hidden_dim).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
            xm = torch.tensor(xn[boot_idx], dtype=torch.float32, device=self.device)
            ym = torch.tensor(yn[boot_idx], dtype=torch.float32, device=self.device)

            model.train()
            last_loss = 0.0
            for _ in range(epochs):
                perm = torch.randperm(n_samples, device=self.device)
                epoch_loss = 0.0
                n_batches = 0
                for start in range(0, n_samples, batch_size):
                    idx = perm[start : start + batch_size]
                    xb, yb = xm[idx], ym[idx]
                    mu, log_var = model(xb)
                    var = torch.exp(log_var)
                    nll = 0.5 * (log_var + ((yb - mu) ** 2) / var)
                    loss = torch.mean((var.detach() ** 0.5) * nll)

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()

                    epoch_loss += float(loss.item())
                    n_batches += 1
                scheduler.step()
                last_loss = epoch_loss / max(n_batches, 1)

            model.eval()
            self.models.append(model)
            final_losses.append(last_loss)
            if verbose:
                print(f"  [Ensemble member {m + 1}/{self.n_members}] final beta-NLL: {last_loss:.4f}")

        # Rock-level out-of-fold conformal 90% quantile recalibration for reliable unseen-rock UQ
        if x_val is not None and y_val is not None and len(y_val) > 0:
            mu_c, std_c, _, _ = self.predict(x_val, apply_calib=False)
            abs_z = np.abs(np.asarray(y_val, dtype=np.float64) - mu_c) / np.maximum(std_c, 1e-6)
            q90_scale = float(np.percentile(abs_z, 90.0) / 1.64485)
            rms_scale = float(np.sqrt(np.mean(abs_z ** 2)))
            self.calib_scale = float(np.clip(max(q90_scale, rms_scale), 1.0, 3.5))
        else:
            mu_tr, std_tr, _, _ = self.predict(x_train, apply_calib=False)
            z_scores = (y_train - mu_tr) / np.maximum(std_tr, 1e-6)
            self.calib_scale = float(np.clip(np.sqrt(np.mean(z_scores ** 2)), 1.0, 2.5))
        return final_losses

    @torch.no_grad()
    def predict(
        self, x: np.ndarray, apply_calib: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict (mean, total_std, epistemic_std, aleatoric_std) of local log-permeability."""
        xn = self._standardize_x(np.asarray(x, dtype=np.float32))
        xt = torch.tensor(xn, dtype=torch.float32, device=self.device)

        mus = []
        vars_aleatoric = []
        for model in self.models:
            model.eval()
            mu_n, log_var_n = model(xt)
            mu = mu_n.cpu().numpy() * self.y_std + self.y_mean
            var = np.exp(log_var_n.cpu().numpy()) * (self.y_std ** 2)
            mus.append(mu)
            vars_aleatoric.append(var)

        mus_arr = np.stack(mus, axis=0)
        vars_arr = np.stack(vars_aleatoric, axis=0)

        mean = np.mean(mus_arr, axis=0)
        epistemic_var = np.var(mus_arr, axis=0)
        aleatoric_var = np.mean(vars_arr, axis=0)
        scale = self.calib_scale if apply_calib else 1.0
        total_var = (scale ** 2) * (epistemic_var + aleatoric_var)

        return (
            mean.astype(np.float64),
            np.sqrt(np.maximum(total_var, 1e-10)).astype(np.float64),
            np.sqrt(np.maximum(epistemic_var, 1e-10)).astype(np.float64),
            np.sqrt(np.maximum(aleatoric_var, 1e-10)).astype(np.float64),
        )


def build_prior_covariance(
    prior_std: np.ndarray,
    coords: np.ndarray,
    features: np.ndarray,
    spatial_lengthscale: float = 1.5,
    feature_lengthscale: float = 2.0,
    spatial_corr_weight: float = 0.52,
    rock_shift_corr: float = 0.24,
    jitter: float = 1e-5,
) -> np.ndarray:
    """
    Build a physically grounded, positive-definite prior covariance matrix Sigma_0
    over all N sub-volumes of a digital rock:
      R_ij = (1 - w_s - w_r) * delta_ij
           + w_s * exp(-0.5 * ||c_i - c_j||^2 / l_c^2 - 0.5 * ||f_i - f_j||^2 / (d * l_f^2))
           + w_r  (rock-wide petrophysical / cementation shift correlation)
      Sigma_0 = diag(sigma) @ R @ diag(sigma)
    """
    n = prior_std.shape[0]
    f_std = np.maximum(features.std(axis=0, keepdims=True), 1e-6)
    fn = (features - features.mean(axis=0, keepdims=True)) / f_std

    dist_c2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    dist_f2 = np.sum((fn[:, None, :] - fn[None, :, :]) ** 2, axis=-1) / fn.shape[1]

    k_local = np.exp(
        -0.5 * dist_c2 / (spatial_lengthscale ** 2) - 0.5 * dist_f2 / (feature_lengthscale ** 2)
    )
    nugget = max(1.0 - spatial_corr_weight - rock_shift_corr, 0.05)
    corr = nugget * np.eye(n, dtype=np.float64) + spatial_corr_weight * k_local + rock_shift_corr

    # Normalize diagonal to 1 cleanly
    d_inv = 1.0 / np.sqrt(np.diag(corr))
    corr = corr * (d_inv[:, None] * d_inv[None, :])

    sigma_0 = (prior_std[:, None] * prior_std[None, :]) * corr
    sigma_0[np.diag_indices(n)] += jitter
    return sigma_0


def condition_gp_posterior(
    prior_mu: np.ndarray,
    sigma_0: np.ndarray,
    observed_indices: List[int],
    observed_values: np.ndarray,
    obs_noise_var: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Gaussian Process posterior conditioning returning (mu_post, Sigma_post).
    """
    if len(observed_indices) == 0:
        return prior_mu.copy(), sigma_0.copy()

    obs_idx = np.asarray(observed_indices, dtype=np.int64)
    obs_vals = np.asarray(observed_values, dtype=np.float64)

    cov_all_obs = sigma_0[:, obs_idx]
    cov_obs_obs = sigma_0[np.ix_(obs_idx, obs_idx)].copy()
    cov_obs_obs[np.diag_indices_from(cov_obs_obs)] += obs_noise_var

    residual = obs_vals - prior_mu[obs_idx]
    alpha = np.linalg.solve(cov_obs_obs, residual)
    post_mu = prior_mu + cov_all_obs @ alpha

    v = np.linalg.solve(cov_obs_obs, cov_all_obs.T)
    post_cov = sigma_0 - cov_all_obs @ v
    # Symmetrize & add tiny jitter for stable Cholesky sampling
    post_cov = 0.5 * (post_cov + post_cov.T)
    post_cov[np.diag_indices_from(post_cov)] += 1e-6

    # Keep exact Bayesian Schur-complement posterior mean (no overwrite!)
    # so noisy observations (obs_noise_var > 0) receive proper Bayesian shrinkage.
    return post_mu, post_cov
