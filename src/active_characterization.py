"""
Active Multiscale Characterization & Cost-Aware Decision Engine.

Implements 6 sub-volume acquisition strategies:
  1. random           : Uniform random sub-volume scanning
  2. porosity_greedy  : Highest LR porosity per unit cost
  3. uncertainty_only : Highest posterior marginal variance per unit cost (pure AL)
  4. sensitivity_only : Highest expected flow adjoint sensitivity per unit cost (no UQ/GP leverage)
  5. pg_voi_mean      : Strong Single-Solve Mean-Field PG-VoI (M=1 adjoint at posterior mean,
                        full correlated GP covariance & cost normalization)
  6. pg_voi           : Full Monte Carlo Correlated GP-Adjoint PG-VoI (upper-bound VoI score):
                        alpha(i) = (1/c_i) * E_s[ (s^T Sigma_post[:, i])^2 / (Sigma_post[i,i] + sigma_obs^2) ]

Uses deterministic zlib.crc32 seeding (reproducible across processes/platforms),
exact Schur-complement noisy GP conditioning, unified stopping criterion, and
support for both block-budget and cumulative-cost caps.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .physics_solver import MultiscaleDarcySolver3D
from .surrogate import build_prior_covariance, condition_gp_posterior


def deterministic_seed(base_seed: int, *tags: str) -> int:
    """Process-independent deterministic 32-bit seed (replaces salted Python hash())."""
    payload = "|".join(str(t) for t in tags).encode("utf-8")
    return (int(base_seed) + zlib.crc32(payload)) & 0xFFFFFFFF


@dataclass
class StepRecord:
    """Snapshot of macroscopic permeability estimate and decision state at step t."""

    step: int
    budget_fraction: float
    total_cost: float
    scanned_cell: Optional[int]
    k_pred_mean: float
    k_pred_median: float
    k_ci_low: float
    k_ci_high: float
    log10_std: float
    rel_err: float
    log10_err: float
    ci_covered: bool
    max_acquisition: float
    stopped_by_criterion: bool = False


@dataclass
class RunResult:
    """Full trajectory and summary metrics for a single rock, strategy, and repeat."""

    rock_id: str
    strategy: str
    k_true: float
    grid_shape: Tuple[int, int, int]
    steps: List[StepRecord] = field(default_factory=list)
    scanned_order: List[int] = field(default_factory=list)
    stop_budget_fraction: float = 1.0
    stop_rel_err: float = 0.0

    def summary_metrics(self, tol_override: Optional[float] = None) -> Dict[str, float]:
        budgets = np.array([s.budget_fraction for s in self.steps], dtype=np.float64)
        rel_errs = np.array([s.rel_err for s in self.steps], dtype=np.float64)
        log_errs = np.array([s.log10_err for s in self.steps], dtype=np.float64)
        covs = np.array([float(s.ci_covered) for s in self.steps], dtype=np.float64)

        max_b = max(float(budgets[-1]), 1e-9)
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        auebc_rel = float(trapz_fn(rel_errs, budgets) / max_b)
        auebc_log = float(trapz_fn(log_errs, budgets) / max_b)

        def budget_to_threshold(thr: float) -> float:
            for i in range(len(rel_errs)):
                if rel_errs[i] <= thr and np.all(rel_errs[i:] <= thr * 1.25):
                    return float(budgets[i])
            return float(budgets[-1])

        def err_at_budget(target_b: float) -> float:
            idx = int(np.argmin(np.abs(budgets - target_b)))
            return float(rel_errs[idx])

        # Unified stopping evaluation from trajectory steps
        if tol_override is not None:
            stop_b, stop_e = float(budgets[-1]), float(rel_errs[-1])
            for st in self.steps[1:]:
                if st.log10_std <= tol_override:
                    stop_b = float(st.budget_fraction)
                    stop_e = float(st.rel_err)
                    break
        else:
            stop_b = float(self.stop_budget_fraction)
            stop_e = float(self.stop_rel_err)

        return {
            "auebc_rel": auebc_rel,
            "auebc_log10": auebc_log,
            "err_at_05pct": err_at_budget(0.05),
            "err_at_10pct": err_at_budget(0.10),
            "err_at_20pct": err_at_budget(0.20),
            "err_at_30pct": err_at_budget(0.30),
            "budget_at_10pct_err": budget_to_threshold(0.10),
            "budget_at_05pct_err": budget_to_threshold(0.05),
            "ci90_coverage": float(np.mean(covs)),
            "stop_budget": stop_b,
            "stop_rel_err": stop_e,
        }


class ActiveCharacterizationEngine:
    """Sequential fine-scale sub-volume selection loop with unified deterministic UQ."""

    def __init__(
        self,
        solver: MultiscaleDarcySolver3D,
        mc_samples: int = 12,
        use_spatial_gp: bool = True,
        tol_log10_std: float = 0.035,
        obs_noise_var: float = 1e-4,
        seed: int = 2026,
    ) -> None:
        self.solver = solver
        self.mc_samples = mc_samples
        self.use_spatial_gp = use_spatial_gp
        self.tol_log10_std = tol_log10_std
        self.obs_noise_var = obs_noise_var
        self.seed = seed

    def _evaluate_macro_posterior(
        self,
        post_mu: np.ndarray,
        post_cov: np.ndarray,
        grid_shape: Tuple[int, int, int],
        rng: np.random.Generator,
        sens_mode: str = "mc",  # "none", "mean_only", or "mc"
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Draw correlated posterior realizations z ~ N(post_mu, post_cov) via Cholesky
        and propagate through the 3D heterogeneous Darcy FVM solver.
          - sens_mode == "mc": compute exact adjoint s^(m) for all M draws
          - sens_mode == "mean_only": compute exact adjoint s(mu) ONLY on draw 0 (M=1 adjoint!)
          - sens_mode == "none": forward solves only
        """
        n = post_mu.shape[0]
        jitter = 1e-6
        chol = None
        for _ in range(5):
            try:
                chol = np.linalg.cholesky(post_cov + jitter * np.eye(n))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if chol is None:
            eigvals, eigvecs = np.linalg.eigh(post_cov)
            chol = eigvecs * np.sqrt(np.maximum(eigvals, 1e-8))[None, :]

        log_keffs = np.empty(self.mc_samples, dtype=np.float64)
        if sens_mode == "mc":
            sens_mat = np.empty((self.mc_samples, n), dtype=np.float64)
        elif sens_mode == "mean_only":
            sens_mat = np.empty((1, n), dtype=np.float64)
        else:
            sens_mat = None

        eps = rng.standard_normal((n, max(self.mc_samples - 1, 0)))
        draws = post_mu[:, None] + chol @ eps if self.mc_samples > 1 else np.empty((n, 0))

        for s in range(self.mc_samples):
            z_sample = post_mu if s == 0 else draws[:, s - 1]
            # Wide float64 overflow guard ([-30, 30] never clips realistic rock permeability)
            k_3d = np.exp(np.clip(z_sample, -30.0, 30.0)).reshape(grid_shape)
            need_s = (sens_mode == "mc") or (sens_mode == "mean_only" and s == 0)
            sol = self.solver.solve(k_3d, compute_sensitivity=need_s)
            log_keffs[s] = np.log(max(sol.k_eff, 1e-30))
            if need_s and sens_mat is not None:
                sens_mat[s] = sol.sensitivity_log.ravel()

        return log_keffs, sens_mat

    def run(
        self,
        rock_id: str,
        grid_shape: Tuple[int, int, int],
        prior_mu: np.ndarray,
        prior_std: np.ndarray,
        true_log_k: np.ndarray,
        lr_features: np.ndarray,
        lr_porosity: np.ndarray,
        scan_costs: np.ndarray,
        strategy: str = "pg_voi",
        max_budget_fraction: float = 0.35,
        max_total_cost: Optional[float] = None,
        k_true: Optional[float] = None,
        repeat_id: int = 0,
    ) -> RunResult:
        """Execute sequential active sub-volume scanning under block or cumulative cost cap."""
        n_cells = int(np.prod(grid_shape))
        max_steps = (
            n_cells
            if max_total_cost is not None
            else max(1, int(round(max_budget_fraction * n_cells)))
        )

        if k_true is None:
            k_true = self.solver.solve(
                np.exp(true_log_k).reshape(grid_shape), compute_sensitivity=False
            ).k_eff

        coords = np.stack(
            np.meshgrid(
                np.arange(grid_shape[0], dtype=np.float64),
                np.arange(grid_shape[1], dtype=np.float64),
                np.arange(grid_shape[2], dtype=np.float64),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)

        if self.use_spatial_gp:
            sigma_0 = build_prior_covariance(prior_std=prior_std, coords=coords, features=lr_features)
        else:
            sigma_0 = np.diag(np.maximum(prior_std ** 2, 1e-8))

        post_mu = prior_mu.copy()
        post_cov = sigma_0.copy()
        observed: List[int] = []
        unobserved_mask = np.ones(n_cells, dtype=bool)

        # Deterministic per-(rock, strategy, repeat) RNG
        rng = np.random.default_rng(
            deterministic_seed(self.seed, rock_id, strategy, f"rep{repeat_id}")
        )

        result = RunResult(
            rock_id=rock_id,
            strategy=strategy,
            k_true=float(k_true),
            grid_shape=grid_shape,
        )
        stopped_recorded = False
        total_cost = 0.0

        if strategy in ("pg_voi", "pg_voi_nocost", "sensitivity_only"):
            sens_mode = "mc"
        elif strategy == "pg_voi_mean":
            sens_mode = "mean_only"
        else:
            sens_mode = "none"

        for step in range(max_steps + 1):
            log_keffs, sens_mat = self._evaluate_macro_posterior(
                post_mu, post_cov, grid_shape, rng, sens_mode=sens_mode
            )
            keff_samples = np.exp(log_keffs)
            log_k_mean = float(np.mean(log_keffs))
            k_median = float(np.exp(log_k_mean))
            k_mean = float(np.mean(keff_samples))
            log_k_std = float(np.std(log_keffs, ddof=1)) if len(log_keffs) > 1 else 0.0
            k_ci_low = float(np.exp(log_k_mean - 1.64485 * log_k_std))
            k_ci_high = float(np.exp(log_k_mean + 1.64485 * log_k_std))
            log10_std = log_k_std / np.log(10.0)

            rel_err = abs(k_median - k_true) / max(k_true, 1e-30)
            log10_err = abs(np.log10(max(k_median, 1e-30)) - np.log10(max(k_true, 1e-30)))
            ci_covered = bool(k_ci_low <= k_true <= k_ci_high)

            post_var_diag = np.maximum(np.diag(post_cov), 1e-10)
            max_voi = 0.0
            voi_scores = None
            if sens_mat is not None:
                s_cov = sens_mat @ post_cov
                expected_var_red = np.mean(s_cov ** 2, axis=0) / (post_var_diag + self.obs_noise_var)
                voi_scores = expected_var_red / np.maximum(scan_costs, 1e-6)
                voi_scores[~unobserved_mask] = -np.inf
                max_voi = float(np.max(voi_scores)) if np.any(unobserved_mask) else 0.0

            # Unified stopping criterion: posterior macroscopic SD_10 <= tol_log10_std
            stop_now = step > 0 and (log10_std <= self.tol_log10_std)
            if stop_now and not stopped_recorded:
                result.stop_budget_fraction = step / n_cells
                result.stop_rel_err = rel_err
                stopped_recorded = True

            result.steps.append(
                StepRecord(
                    step=step,
                    budget_fraction=step / n_cells,
                    total_cost=total_cost,
                    scanned_cell=observed[-1] if observed else None,
                    k_pred_mean=k_mean,
                    k_pred_median=k_median,
                    k_ci_low=k_ci_low,
                    k_ci_high=k_ci_high,
                    log10_std=log10_std,
                    rel_err=float(rel_err),
                    log10_err=float(log10_err),
                    ci_covered=ci_covered,
                    max_acquisition=max_voi,
                    stopped_by_criterion=stop_now,
                )
            )

            if step == max_steps or not np.any(unobserved_mask):
                break
            if max_total_cost is not None:
                feasible_mask = unobserved_mask & (total_cost + scan_costs <= max_total_cost + 1e-12)
                if not np.any(feasible_mask):
                    break
            else:
                feasible_mask = unobserved_mask

            if strategy in ("pg_voi", "pg_voi_mean"):
                assert voi_scores is not None
                scores = voi_scores.copy()
                scores[~feasible_mask] = -np.inf
            elif strategy == "pg_voi_nocost":
                assert voi_scores is not None
                scores = voi_scores * np.maximum(scan_costs, 1e-6)
                scores[~feasible_mask] = -np.inf
            elif strategy == "uncertainty_only":
                scores = post_var_diag / np.maximum(scan_costs, 1e-6)
                scores[~feasible_mask] = -np.inf
            elif strategy == "sensitivity_only":
                assert sens_mat is not None
                scores = np.mean(sens_mat ** 2, axis=0) / np.maximum(scan_costs, 1e-6)
                scores[~feasible_mask] = -np.inf
            elif strategy == "porosity_greedy":
                scores = lr_porosity / np.maximum(scan_costs, 1e-6)
                scores[~feasible_mask] = -np.inf
            elif strategy == "random":
                scores = rng.random(n_cells)
                scores[~feasible_mask] = -np.inf
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            next_cell = int(np.argmax(scores))
            observed.append(next_cell)
            unobserved_mask[next_cell] = False
            total_cost += float(scan_costs[next_cell])

            post_mu, post_cov = condition_gp_posterior(
                prior_mu=prior_mu,
                sigma_0=sigma_0,
                observed_indices=observed,
                observed_values=true_log_k[observed],
                obs_noise_var=self.obs_noise_var,
            )

        result.scanned_order = observed
        if not stopped_recorded:
            result.stop_budget_fraction = result.steps[-1].budget_fraction
            result.stop_rel_err = result.steps[-1].rel_err
        return result
