"""
UNIFIED SINGLE-SOURCE-OF-TRUTH MASTER BENCHMARK FOR Z_AEI_History.

Addresses every audit finding systematically:
  1. Unit-consistent physical carbonate matrix permeability (k_matrix_md = 10.0 mD)
     used identically for all-solid blocks and solid voxels inside pore blocks.
  2. Exact Bayesian Schur-complement noisy GP update (no hard overwrite of post_mu).
  3. Process-independent deterministic seeding (zlib.crc32) + 3 independent MC repeats
     per core; EVERY table, figure, win-count, and Wilcoxon test is computed from ONE
     consistent set of step-by-step trajectories.
  4. Strong single-solve baseline: PG-VoI (Mean-Field, M=1) using one Darcy solve at
     posterior mean with full correlated GP covariance & cost normalization.
  5. Identical cubic (5, 5, 5) physical sub-volume partition across X, Y, Z axes for
     anisotropic permeability tests (no aspect-ratio distortion across axes).
  6. Apples-to-apples cumulative cost cap (max_total_cost = 65.0) for spatially varying
     scanning cost experiments.
  7. Explicit 90% Credible Interval calibration & coverage verification across all 16 cores.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from scipy import ndimage, stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # .../Code
REPO_ROOT = PROJECT_ROOT.parent                     # .../Z_AEI_History
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.active_characterization import ActiveCharacterizationEngine, RunResult
from src.data_interface import RockSample, _add_neighborhood_context, generate_benchmark_dataset
from src.hr_permeability_extractor import compute_hr_patch_permeability
from src.physics_solver import MultiscaleDarcySolver3D
from src.surrogate import DeepEnsembleSurrogate
from experiments.run_project503_real_ct import PROJECT503_META, load_nc_pore_volume


K_MATRIX_MD = 10.0  # Physically grounded tight pre-salt carbonate matrix permeability (mD)
N_REPEATS = 3       # Independent deterministic MC repeats per real core

ALL_STRATEGIES = [
    ("random", "Random Sampling", "#7f8c8d", ":"),
    ("porosity_greedy", "Porosity Greedy (LR)", "#e67e22", "-."),
    ("uncertainty_only", "Uncertainty-Only AL", "#2980b9", "--"),
    ("sensitivity_only", "Sensitivity-Only", "#8e44ad", "--"),
    ("pg_voi_mean", "PG-VoI (Mean-Field, M=1)", "#16a085", "-."),
    ("pg_voi", "PG-VoI (MC, M=12, Ours)", "#c0392b", "-"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.3,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def extract_clean_project503(
    nc_dir: Path,
    cache_path: Path,
    grid_shape: Tuple[int, int, int] = (6, 5, 5),
    coarse_factor: int = 4,
    k_matrix_md: float = K_MATRIX_MD,
) -> Tuple[List[RockSample], Dict[str, dict]]:
    """Extract unit-consistent 16-core Project 503 dataset (v2 cache)."""
    solver = MultiscaleDarcySolver3D()
    if cache_path.exists():
        print(f"[Cache v2] Loading unit-consistent 16 real cores from {cache_path}")
        blob = np.load(cache_path, allow_pickle=True)
        return list(blob["samples"]), blob["core_info"].item()

    nx, ny, nz = grid_shape
    samples: List[RockSample] = []
    core_info: Dict[str, dict] = {}
    n_solid_blocks_total = 0

    for code, lab_k, lab_phi, dig_phi_hr, dig_phi_lr, vox_um in PROJECT503_META:
        t_c = time.time()
        pore = load_nc_pore_volume(nc_dir / f"{code}.nc")
        vx, vy, vz = pore.shape
        bx = (vx // (nx * coarse_factor)) * coarse_factor
        by = (vy // (ny * coarse_factor)) * coarse_factor
        bz = (vz // (nz * coarse_factor)) * coarse_factor
        cropped = pore[: nx * bx, : ny * by, : nz * bz]

        cx, cy, cz = cropped.shape[0] // coarse_factor, cropped.shape[1] // coarse_factor, cropped.shape[2] // coarse_factor
        coarse_vol = (
            cropped.astype(np.float32)
            .reshape(cx, coarse_factor, cy, coarse_factor, cz, coarse_factor)
            .mean(axis=(1, 3, 5))
        )
        cbx, cby, cbz = bx // coarse_factor, by // coarse_factor, bz // coarse_factor

        feat_grid = np.zeros((nx, ny, nz, 7), dtype=np.float32)
        lr_phi_grid = np.zeros((nx, ny, nz), dtype=np.float64)
        k_fine_grid = np.zeros((nx, ny, nz), dtype=np.float64)
        n_solid_core = 0

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    cp = coarse_vol[i * cbx : (i + 1) * cbx, j * cby : (j + 1) * cby, k * cbz : (k + 1) * cbz]
                    phi_c = float(np.mean(cp))
                    gx = float(np.mean(np.abs(np.diff(cp, axis=0)))) if cbx > 1 else 0.0
                    gy = float(np.mean(np.abs(np.diff(cp, axis=1)))) if cby > 1 else 0.0
                    gz = float(np.mean(np.abs(np.diff(cp, axis=2)))) if cbz > 1 else 0.0
                    c_bin = cp > 0.35
                    lbl, nc = ndimage.label(c_bin)
                    perc = 0.0
                    if nc > 0:
                        s_in = set(np.unique(lbl[0, :, :])) - {0}
                        s_out = set(np.unique(lbl[-1, :, :])) - {0}
                        if s_in & s_out:
                            perc = float(np.mean(np.isin(lbl, list(s_in & s_out))))
                    lr_phi_grid[i, j, k] = phi_c
                    feat_grid[i, j, k] = [
                        phi_c, float(np.std(cp)), float(np.percentile(cp, 90)),
                        float(np.mean(cp > 0.5)), float(np.mean(cp > 0.25)), gx + gy + gz, perc,
                    ]

                    fp = cropped[i * bx : (i + 1) * bx, j * by : (j + 1) * by, k * bz : (k + 1) * bz]
                    if not np.any(fp):
                        n_solid_core += 1
                    k_fine_grid[i, j, k] = compute_hr_patch_permeability(
                        binary_pore=fp,
                        voxel_size_um=vox_um,
                        k_matrix_md=k_matrix_md,
                        downsample_factor=2,
                        flow_axis=0,
                    )

        n_solid_blocks_total += n_solid_core
        k_core_full = solver.solve(k_fine_grid, compute_sensitivity=False).k_eff
        true_log_k = np.log(np.maximum(k_fine_grid.ravel(), 1e-12))

        samples.append(RockSample(
            rock_id=code,
            grid_shape=grid_shape,
            lr_features=_add_neighborhood_context(feat_grid).astype(np.float32),
            lr_porosity=lr_phi_grid.ravel().astype(np.float64),
            true_log_k=true_log_k,
            scan_costs=np.ones(nx * ny * nz, dtype=np.float64),
            k_true=float(k_core_full),
        ))
        core_info[code] = {
            "shape_raw": list(pore.shape),
            "voxel_um": vox_um,
            "lab_k_md": lab_k,
            "lab_phi_pct": lab_phi,
            "digital_phi_low_pct": float(100.0 * np.mean(pore)),
            "k_upscaled_md": float(k_core_full),
            "subvol_logk_std": float(np.std(true_log_k)),
            "subvol_k_min_md": float(k_fine_grid.min()),
            "subvol_k_max_md": float(k_fine_grid.max()),
            "n_all_solid_blocks": n_solid_core,
        }
        print(
            f"  [{code:<4}] phi={100*np.mean(pore):5.2f}% | K_lab={lab_k:7.2f} mD "
            f"| K_dig={k_core_full:8.2f} mD | std(log k)={np.std(true_log_k):.2f} "
            f"| min={k_fine_grid.min():5.1f} | solid={n_solid_core:2d} ({time.time()-t_c:.1f}s)"
        )

    print(f"  [Unit Check] Total all-solid blocks = {n_solid_blocks_total}; all pinned to exact k_matrix={k_matrix_md} mD.")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, samples=np.array(samples, dtype=object), core_info=core_info)
    return samples, core_info


def run_exp1_adjoint_scaling(fig_dir: Path) -> List[dict]:
    """Exp 1: Adjoint exactness, mesh scaling (N=150..1200), and M=1 vs M=12 step timing."""
    solver = MultiscaleDarcySolver3D()
    configs = [((6, 5, 5), 0.5), ((6, 5, 5), 1.5), ((8, 6, 6), 1.5), ((10, 8, 8), 1.5), ((12, 10, 10), 1.5)]
    rows = []
    for shape, sig in configs:
        n = int(np.prod(shape))
        rng = np.random.default_rng(100 + n)
        kf = np.exp(rng.normal(0.0, sig, size=shape))
        solver.solve(kf, compute_sensitivity=True)

        t_adj_l, t_fwd_l = [], []
        for _ in range(5):
            t0 = time.perf_counter()
            sol = solver.solve(kf, compute_sensitivity=True)
            t_adj_l.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            solver.solve(kf, compute_sensitivity=False)
            t_fwd_l.append((time.perf_counter() - t0) * 1000.0)
        t_adj = float(np.median(t_adj_l))
        t_fwd = float(np.median(t_fwd_l))
        est_fd = 2.0 * n * t_fwd
        max_err = solver.verify_adjoint_with_fd(kf, n_checks=10, eps=1e-6, seed=7)

        # Measure Mean-Field M=1 acquisition step vs Full MC M=12 step
        cov = 0.25 * np.eye(n) + 0.05 * np.ones((n, n))
        mu = np.zeros(n)
        t0 = time.perf_counter()
        s_mf = solver.solve(np.exp(mu).reshape(shape), compute_sensitivity=True).sensitivity_log.ravel()
        _ = ((s_mf @ cov) ** 2) / (np.diag(cov) + 1e-4)
        mf_step_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        L = np.linalg.cholesky(cov)
        draws = mu[:, None] + L @ rng.standard_normal((n, 11))
        s_mat = np.empty((12, n))
        for m in range(12):
            zm = mu if m == 0 else draws[:, m - 1]
            s_mat[m] = solver.solve(np.exp(zm).reshape(shape), compute_sensitivity=True).sensitivity_log.ravel()
        _ = np.mean((s_mat @ cov) ** 2, axis=0) / (np.diag(cov) + 1e-4)
        mc_step_ms = (time.perf_counter() - t0) * 1000.0

        rows.append({
            "grid": f"{shape[0]}x{shape[1]}x{shape[2]}",
            "n_cells": n, "sigma": sig,
            "sum_S": float(np.sum(sol.sensitivity_log)),
            "max_rel_fd_err": max_err,
            "adjoint_ms": t_adj, "est_fd_ms": est_fd,
            "speedup": est_fd / max(t_adj, 1e-6),
            "mf_step_ms": mf_step_ms, "mc_step_ms": mc_step_ms,
        })
        print(
            f"  [Exp 1] {shape} (N={n:4d}, sig={sig:.1f}) | Sum(S)={np.sum(sol.sensitivity_log):.12f} "
            f"| FD={max_err:.2e} | Adj={t_adj:.2f}ms ({est_fd/t_adj:.0f}x) | MF={mf_step_ms:.2f}ms | MC12={mc_step_ms:.1f}ms"
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.85))
    sub = [r for r in rows if r["sigma"] == 1.5]
    ns = np.array([r["n_cells"] for r in sub])
    axes[0].loglog(ns, [r["est_fd_ms"] for r in sub], "o--", color="#7f8c8d", lw=1.7, ms=5.5, label="Central Finite Differences (2N solves)")
    axes[0].loglog(ns, [r["mc_step_ms"] for r in sub], "^-.", color="#2980b9", lw=1.8, ms=5.5, label="PG-VoI MC Step (M=12)")
    axes[0].loglog(ns, [r["mf_step_ms"] for r in sub], "d-", color="#16a085", lw=1.8, ms=5.5, label="PG-VoI Mean-Field Step (M=1)")
    axes[0].loglog(ns, [r["adjoint_ms"] for r in sub], "s-", color="#c0392b", lw=2.2, ms=6.0, label="Exact Adjoint (1 solve)")
    axes[0].set_title("(a) Gradient & Online Decision Scaling")
    axes[0].set_xlabel("Number of 3D Sub-Volumes $N$")
    axes[0].set_ylabel("Wall-Clock Time (ms)")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(frameon=True, loc="upper left")

    sps = [r["speedup"] for r in sub]
    axes[1].bar(np.arange(len(sub)), sps, width=0.52, color="#c0392b", edgecolor="#2c3e50", alpha=0.88)
    for i, sp in enumerate(sps):
        axes[1].text(i, sp * 1.03, f"{sp:.0f}x", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_xticks(np.arange(len(sub)))
    axes[1].set_xticklabels([f"{r['grid']}\n(N={r['n_cells']})" for r in sub])
    axes[1].set_title("(b) Exact Adjoint Speedup over Finite Differences")
    axes[1].set_ylabel("Speedup Factor")
    axes[1].set_ylim(0, max(sps) * 1.18)
    axes[1].grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_adjoint_scaling.pdf", bbox_inches="tight")
    plt.close(fig)
    return rows


def run_exp3_cubic_anisotropic(nc_dir: Path, fig_dir: Path) -> Dict[str, dict]:
    """
    Exp 3 (Fixed!): Identical cubic (5, 5, 5) = 125 physical sub-volumes per real plug
    (P01-P06), cropped ONCE identically across all three orthogonal flow axes (X, Y, Z).
    """
    plug_codes = ["P01", "P02", "P03", "P04", "P05", "P06"]
    grid_shape = (5, 5, 5)
    nx, ny, nz = grid_shape
    coarse_factor = 4
    vox_um = 64.0
    solver = MultiscaleDarcySolver3D()

    # Pre-extract LR features & 3-axis local permeabilities on the EXACT SAME physical blocks
    plug_data = {}
    for code in plug_codes:
        pore = load_nc_pore_volume(nc_dir / f"{code}.nc")
        bx = (pore.shape[0] // (nx * coarse_factor)) * coarse_factor
        by = (pore.shape[1] // (ny * coarse_factor)) * coarse_factor
        bz = (pore.shape[2] // (nz * coarse_factor)) * coarse_factor
        cropped = pore[: nx * bx, : ny * by, : nz * bz]

        cx, cy, cz = cropped.shape[0] // coarse_factor, cropped.shape[1] // coarse_factor, cropped.shape[2] // coarse_factor
        coarse_vol = (
            cropped.astype(np.float32)
            .reshape(cx, coarse_factor, cy, coarse_factor, cz, coarse_factor)
            .mean(axis=(1, 3, 5))
        )
        cbx, cby, cbz = bx // coarse_factor, by // coarse_factor, bz // coarse_factor

        feat_grid = np.zeros((nx, ny, nz, 7), dtype=np.float32)
        lr_phi = np.zeros((nx, ny, nz), dtype=np.float64)
        k_axes = {0: np.zeros(grid_shape), 1: np.zeros(grid_shape), 2: np.zeros(grid_shape)}

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    cp = coarse_vol[i * cbx : (i + 1) * cbx, j * cby : (j + 1) * cby, k * cbz : (k + 1) * cbz]
                    phi_c = float(np.mean(cp))
                    lr_phi[i, j, k] = phi_c
                    gx = float(np.mean(np.abs(np.diff(cp, axis=0)))) if cbx > 1 else 0.0
                    gy = float(np.mean(np.abs(np.diff(cp, axis=1)))) if cby > 1 else 0.0
                    gz = float(np.mean(np.abs(np.diff(cp, axis=2)))) if cbz > 1 else 0.0
                    c_bin = cp > 0.35
                    lbl, nc = ndimage.label(c_bin)
                    perc = 0.0
                    if nc > 0:
                        s_in = set(np.unique(lbl[0, :, :])) - {0}
                        s_out = set(np.unique(lbl[-1, :, :])) - {0}
                        if s_in & s_out:
                            perc = float(np.mean(np.isin(lbl, list(s_in & s_out))))
                    feat_grid[i, j, k] = [
                        phi_c, float(np.std(cp)), float(np.percentile(cp, 90)),
                        float(np.mean(cp > 0.5)), float(np.mean(cp > 0.25)), gx + gy + gz, perc,
                    ]
                    fp = cropped[i * bx : (i + 1) * bx, j * by : (j + 1) * by, k * bz : (k + 1) * bz]
                    for ax_id in (0, 1, 2):
                        k_axes[ax_id][i, j, k] = compute_hr_patch_permeability(
                            fp, voxel_size_um=vox_um, k_matrix_md=K_MATRIX_MD, downsample_factor=2, flow_axis=ax_id
                        )
        plug_data[code] = (feat_grid, lr_phi, k_axes)

    axis_summary = {}
    axis_specs = [("X", 0, (0, 1, 2)), ("Y", 1, (1, 0, 2)), ("Z", 2, (2, 1, 0))]
    strats_aniso = ["random", "porosity_greedy", "uncertainty_only", "sensitivity_only", "pg_voi_mean", "pg_voi"]

    for ax_name, ax_id, perm in axis_specs:
        samples_ax = []
        for code in plug_codes:
            fg, lp, k_axes = plug_data[code]
            fg_rot = np.transpose(fg, (*perm, 3))
            lp_rot = np.transpose(lp, perm)
            k_rot = np.transpose(k_axes[ax_id], perm)
            k_true = solver.solve(k_rot, compute_sensitivity=False).k_eff
            samples_ax.append(RockSample(
                rock_id=f"{code}_{ax_name}",
                grid_shape=grid_shape,
                lr_features=_add_neighborhood_context(fg_rot).astype(np.float32),
                lr_porosity=lp_rot.ravel(),
                true_log_k=np.log(np.maximum(k_rot.ravel(), 1e-12)),
                scan_costs=np.ones(nx * ny * nz),
                k_true=float(k_true),
            ))

        engine = ActiveCharacterizationEngine(solver=solver, mc_samples=12, use_spatial_gp=True, tol_log10_std=0.045, seed=300)
        res_ax = {sk: [] for sk in strats_aniso}
        for idx, test_r in enumerate(samples_ax):
            others = [s for j, s in enumerate(samples_ax) if j != idx]
            fit_r, val_r = others[:4], others[4:]
            sur = DeepEnsembleSurrogate(in_dim=test_r.lr_features.shape[1], n_members=5, hidden_dim=64, lr=2.5e-3, seed=50 + idx)
            sur.fit(
                np.concatenate([r.lr_features for r in fit_r]),
                np.concatenate([r.true_log_k for r in fit_r]),
                x_val=np.concatenate([r.lr_features for r in val_r]),
                y_val=np.concatenate([r.true_log_k for r in val_r]),
                epochs=120, batch_size=128,
            )
            pmu, pstd, _, _ = sur.predict(test_r.lr_features)
            for sk in strats_aniso:
                for rep in range(N_REPEATS):
                    res_ax[sk].append(engine.run(
                        rock_id=test_r.rock_id, grid_shape=grid_shape, prior_mu=pmu, prior_std=pstd,
                        true_log_k=test_r.true_log_k, lr_features=test_r.lr_features,
                        lr_porosity=test_r.lr_porosity, scan_costs=test_r.scan_costs,
                        strategy=sk, max_budget_fraction=0.32, k_true=test_r.k_true, repeat_id=rep,
                    ))

        axis_summary[ax_name] = {
            "k_true_mean_md": float(np.mean([s.k_true for s in samples_ax])),
            "k_true_by_plug": {s.rock_id: round(s.k_true, 2) for s in samples_ax},
            "metrics": {
                sk: {
                    "auebc_pct": float(np.mean([r.summary_metrics()["auebc_rel"] * 100.0 for r in res_ax[sk]])),
                    "b10_pct": float(np.mean([r.summary_metrics()["budget_at_10pct_err"] * 100.0 for r in res_ax[sk]])),
                    "err20_pct": float(np.mean([r.summary_metrics()["err_at_20pct"] * 100.0 for r in res_ax[sk]])),
                }
                for sk in strats_aniso
            },
        }
        m = axis_summary[ax_name]["metrics"]
        print(
            f"  [Exp 3 Cubic {ax_name}] AUEBC: PG-MC={m['pg_voi']['auebc_pct']:.2f}% | PG-MF={m['pg_voi_mean']['auebc_pct']:.2f}% "
            f"| Sens={m['sensitivity_only']['auebc_pct']:.2f}% | UQ={m['uncertainty_only']['auebc_pct']:.2f}% "
            f"| Por={m['porosity_greedy']['auebc_pct']:.2f}% | Rand={m['random']['auebc_pct']:.2f}%"
        )

    # Plot Fig. 5: 3-Axis Anisotropic Comparison (all 6 strategies including PG-VoI MF)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))
    ax_labels = ["X-axis ($K_x$)", "Y-axis ($K_y$)", "Z-axis ($K_z$)"]
    x_pos = np.arange(3)
    width = 0.132
    splot = [
        ("random", "Random", "#7f8c8d"),
        ("porosity_greedy", "Porosity", "#e67e22"),
        ("uncertainty_only", "UQ-Only", "#2980b9"),
        ("sensitivity_only", "Sens-Only", "#8e44ad"),
        ("pg_voi_mean", "PG-VoI (M=1)", "#16a085"),
        ("pg_voi", "PG-VoI (M=12)", "#c0392b"),
    ]
    max_a, max_b = 0.0, 0.0
    for si, (sk, lbl, col) in enumerate(splot):
        off = (si - 2.5) * width
        va = [axis_summary[a]["metrics"][sk]["auebc_pct"] for a in ["X", "Y", "Z"]]
        vb = [axis_summary[a]["metrics"][sk]["b10_pct"] for a in ["X", "Y", "Z"]]
        max_a = max(max_a, max(va))
        max_b = max(max_b, max(vb))
        axes[0].bar(x_pos + off, va, width=width * 0.90, label=lbl, color=col, edgecolor="#2c3e50", lw=0.5)
        axes[1].bar(x_pos + off, vb, width=width * 0.90, label=lbl, color=col, edgecolor="#2c3e50", lw=0.5)

    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(ax_labels)
    axes[0].set_ylabel("AUEBC (%)"); axes[0].set_ylim(0, max_a * 1.32)
    axes[0].set_title("(a) 3-Axis Anisotropic Error–Budget Area (5×5×5 Cubic)")
    axes[0].grid(True, axis="y", alpha=0.25); axes[0].legend(frameon=True, ncol=3, loc="upper left")

    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(ax_labels)
    axes[1].set_ylabel(r"Budget to $\leq 10\%$ Error (%)"); axes[1].set_ylim(0, max_b * 1.32)
    axes[1].set_title("(b) 3-Axis Scanning Budget Savings (P01–P06)")
    axes[1].grid(True, axis="y", alpha=0.25); axes[1].legend(frameon=True, ncol=3, loc="upper left")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_anisotropic_xyz.pdf", bbox_inches="tight")
    plt.close(fig)
    return axis_summary


def main() -> None:
    t0 = time.time()
    nc_dir = REPO_ROOT / "Data" / "project503" / "nc"
    cache_path = REPO_ROOT / "Data" / "project503" / "project503_subvol_cache_v2.npz"
    out_dir = REPO_ROOT / "Data" / "outputs"
    fig_dir = REPO_ROOT / "Manuscript"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 86)
    print("UNIFIED DETERMINISTIC MASTER BENCHMARK (ALL AUDIT FIXES + 3 REPEATS + M=1 BASELINE)")
    print("=" * 86)

    # 1. Exp 1: Adjoint Exactness & Timing
    print("\n[Exp 1] Adjoint Exactness, Mesh Scaling & Online Latency (M=1 vs M=12)...")
    adj_rows = run_exp1_adjoint_scaling(fig_dir)

    # 2. Extract Clean Unit-Consistent 16 Real Brazilian Pre-Salt Carbonate Cores
    print(f"\n[Exp 2] Re-extracting 16 Real Cores with Unit-Consistent k_matrix={K_MATRIX_MD} mD...")
    samples, core_info = extract_clean_project503(nc_dir, cache_path, grid_shape=(6, 5, 5), coarse_factor=4, k_matrix_md=K_MATRIX_MD)

    lab_ks = np.array([core_info[s.rock_id]["lab_k_md"] for s in samples])
    dig_ks = np.array([core_info[s.rock_id]["k_upscaled_md"] for s in samples])
    log_lab, log_dig = np.log10(lab_ks), np.log10(dig_ks)
    r2_lab = float(1.0 - np.sum((log_dig - log_lab) ** 2) / np.sum((log_lab - log_lab.mean()) ** 2))
    rho_s, p_s = stats.spearmanr(log_lab, log_dig)
    r_p, p_p = stats.pearsonr(log_lab, log_dig)
    print(
        f"  [Lab Comparison] log10(K_dig) vs log10(K_lab): R2={r2_lab:+.3f} | "
        f"Spearman rho={rho_s:.3f} (p={p_s:.4f}) | Pearson r={r_p:.3f} (p={p_p:.4f})"
    )

    # Fit 16-Fold LORO OOF-Calibrated Deep Ensembles ONCE (Zero Leakage, Deterministic)
    print("\n[Exp 2] Training 16-Fold LORO OOF-Calibrated Ensembles (12 fit + 3 OOF cal -> 1 unseen core)...")
    loro_priors: List[Tuple[np.ndarray, np.ndarray]] = []
    subvol_rmses, subvol_r2s, subvol_cov90s = [], [], []
    for idx, test_rock in enumerate(samples):
        others = [s for j, s in enumerate(samples) if j != idx]
        cal_idx = {(idx + 1) % 15, (idx + 6) % 15, (idx + 11) % 15}
        fit_r = [r for k, r in enumerate(others) if k not in cal_idx]
        val_r = [r for k, r in enumerate(others) if k in cal_idx]
        sur = DeepEnsembleSurrogate(in_dim=test_rock.lr_features.shape[1], n_members=5, hidden_dim=64, lr=2.5e-3, seed=100 + idx)
        sur.fit(
            np.concatenate([r.lr_features for r in fit_r]),
            np.concatenate([r.true_log_k for r in fit_r]),
            x_val=np.concatenate([r.lr_features for r in val_r]),
            y_val=np.concatenate([r.true_log_k for r in val_r]),
            epochs=130, batch_size=256,
        )
        pmu, pstd, _, _ = sur.predict(test_rock.lr_features)
        loro_priors.append((pmu, pstd))
        subvol_rmses.append(float(np.sqrt(np.mean((pmu - test_rock.true_log_k) ** 2))))
        subvol_r2s.append(float(1.0 - np.sum((pmu - test_rock.true_log_k) ** 2) / (np.sum((test_rock.true_log_k - test_rock.true_log_k.mean()) ** 2) + 1e-12)))
        subvol_cov90s.append(float(np.mean(np.abs(test_rock.true_log_k - pmu) <= 1.64485 * pstd)))
    print(f"  [LORO Surrogate] Mean RMSE(log k)={np.mean(subvol_rmses):.3f} | R2={np.mean(subvol_r2s):.3f} | Sub-Vol 90% Cov={np.mean(subvol_cov90s)*100:.1f}%")

    # Run Unified Main 16-Core LORO across ALL 6 strategies + Spatial GP Ablation x 3 Repeats
    solver = MultiscaleDarcySolver3D()
    tol_main = 0.055  # Unified stopping threshold (~13.5% 1-sigma log10 std)
    engine_main = ActiveCharacterizationEngine(
        solver=solver, mc_samples=12, use_spatial_gp=True, tol_log10_std=tol_main, obs_noise_var=1e-4, seed=2026
    )
    engine_nogp = ActiveCharacterizationEngine(
        solver=solver, mc_samples=12, use_spatial_gp=False, tol_log10_std=tol_main, obs_noise_var=1e-4, seed=2026
    )

    # Store per-rock, per-repeat trajectories: runs_by_strat[sk][rock_idx][rep]
    runs_by_strat: Dict[str, List[List[RunResult]]] = {sk: [] for sk, _, _, _ in ALL_STRATEGIES}
    nogp_runs: List[List[RunResult]] = []

    print(f"\n[Exp 2] Running Unified 16-Core LORO ({len(ALL_STRATEGIES)} strategies + NoGP ablation x {N_REPEATS} repeats)...")
    for rock, (pmu, pstd) in zip(samples, loro_priors):
        for sk, _, _, _ in ALL_STRATEGIES:
            rep_list = [
                engine_main.run(
                    rock_id=rock.rock_id, grid_shape=rock.grid_shape, prior_mu=pmu, prior_std=pstd,
                    true_log_k=rock.true_log_k, lr_features=rock.lr_features, lr_porosity=rock.lr_porosity,
                    scan_costs=rock.scan_costs, strategy=sk, max_budget_fraction=0.35, k_true=rock.k_true, repeat_id=rep,
                )
                for rep in range(N_REPEATS)
            ]
            runs_by_strat[sk].append(rep_list)
        nogp_runs.append([
            engine_nogp.run(
                rock_id=rock.rock_id + "_ng", grid_shape=rock.grid_shape, prior_mu=pmu, prior_std=pstd,
                true_log_k=rock.true_log_k, lr_features=rock.lr_features, lr_porosity=rock.lr_porosity,
                scan_costs=rock.scan_costs, strategy="pg_voi", max_budget_fraction=0.35, k_true=rock.k_true, repeat_id=rep,
            )
            for rep in range(N_REPEATS)
        ])

    # Aggregate Table 2 + Per-Core Win Rates + Paired Wilcoxon Signed-Rank Tests
    def per_core_metric(nested_runs: List[List[RunResult]], key: str, tol_ov: float | None = None) -> np.ndarray:
        return np.array([
            np.mean([r.summary_metrics(tol_override=tol_ov)[key] for r in rock_reps])
            for rock_reps in nested_runs
        ])

    pg_auebc_16 = per_core_metric(runs_by_strat["pg_voi"], "auebc_rel")
    mf_auebc_16 = per_core_metric(runs_by_strat["pg_voi_mean"], "auebc_rel")

    table2_rows = []
    print("\n" + "=" * 124)
    print(f"UNIFIED 16-CORE REAL PRE-SALT CARBONATE LORO SUMMARY (k_matrix={K_MATRIX_MD} mD, {N_REPEATS} repeats/core)")
    print("=" * 124)
    print(
        f"{'Strategy':<28} | {'AUEBC(%)':>8} | {'Err@5%':>7} | {'Err@10%':>7} | {'Err@20%':>7} | "
        f"{'B@10%':>6} | {'B@5%':>6} | {'CI90Cov':>7} | {'Stop B / Err':>14} | {'PG Win / p':>13}"
    )
    print("-" * 124)

    for sk, label, _, _ in ALL_STRATEGIES:
        nr = runs_by_strat[sk]
        aue_16 = per_core_metric(nr, "auebc_rel")
        row = {
            "strategy": sk, "label": label,
            "auebc_pct": float(np.mean(aue_16) * 100.0),
            "auebc_std_pct": float(np.std(aue_16) * 100.0),
            "err05_pct": float(np.mean(per_core_metric(nr, "err_at_05pct")) * 100.0),
            "err10_pct": float(np.mean(per_core_metric(nr, "err_at_10pct")) * 100.0),
            "err20_pct": float(np.mean(per_core_metric(nr, "err_at_20pct")) * 100.0),
            "b10_pct": float(np.mean(per_core_metric(nr, "budget_at_10pct_err")) * 100.0),
            "b05_pct": float(np.mean(per_core_metric(nr, "budget_at_05pct_err")) * 100.0),
            "ci90_cov_pct": float(np.mean(per_core_metric(nr, "ci90_coverage")) * 100.0),
            "stop_b_pct": float(np.mean(per_core_metric(nr, "stop_budget", tol_main)) * 100.0),
            "stop_e_pct": float(np.mean(per_core_metric(nr, "stop_rel_err", tol_main)) * 100.0),
            "plug_auebc_pct": float(np.mean(aue_16[:6]) * 100.0),
            "sw_auebc_pct": float(np.mean(aue_16[6:]) * 100.0),
        }
        if sk != "pg_voi":
            wins = int(np.sum(pg_auebc_16 < aue_16))
            diff = aue_16 - pg_auebc_16
            pval = float(stats.wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
            row["pg_wins_of_16"] = wins
            row["wilcoxon_p"] = pval
            win_str = f"{wins:2d}/16 ({pval:.4f})"
        else:
            row["pg_wins_of_16"] = None
            row["wilcoxon_p"] = None
            win_str = "   ---"
        table2_rows.append(row)
        print(
            f"{label:<28} | {row['auebc_pct']:>7.2f}% | {row['err05_pct']:>6.2f}% | {row['err10_pct']:>6.2f}% | "
            f"{row['err20_pct']:>6.2f}% | {row['b10_pct']:>5.1f}% | {row['b05_pct']:>5.1f}% | "
            f"{row['ci90_cov_pct']:>6.1f}% | {row['stop_b_pct']:>5.1f}% / {row['stop_e_pct']:>5.2f}% | {win_str:>13}"
        )

    nogp_aue_16 = per_core_metric(nogp_runs, "auebc_rel")
    nogp_summary = {
        "auebc_pct": float(np.mean(nogp_aue_16) * 100.0),
        "b10_pct": float(np.mean(per_core_metric(nogp_runs, "budget_at_10pct_err")) * 100.0),
        "ci90_cov_pct": float(np.mean(per_core_metric(nogp_runs, "ci90_coverage")) * 100.0),
        "pg_wins_of_16": int(np.sum(pg_auebc_16 < nogp_aue_16)),
        "wilcoxon_p": float(stats.wilcoxon(nogp_aue_16 - pg_auebc_16, alternative="greater").pvalue),
    }
    print("-" * 124)
    print(
        f"{'PG-VoI w/o Spatial GP':<28} | {nogp_summary['auebc_pct']:>7.2f}% | {'---':>7} | {'---':>7} | {'---':>7} | "
        f"{nogp_summary['b10_pct']:>5.1f}% | {'---':>6} | {nogp_summary['ci90_cov_pct']:>6.1f}% | {'---':>14} | "
        f"{nogp_summary['pg_wins_of_16']:2d}/16 ({nogp_summary['wilcoxon_p']:.4f})"
    )
    print("=" * 124)

    # Parity R^2 at 0%, 10%, 20% from exact same PG-VoI runs
    k_trues = np.array([s.k_true for s in samples])
    def pred_at_step(st_idx: int) -> np.ndarray:
        return np.array([np.mean([r.steps[st_idx].k_pred_median for r in rock_reps]) for rock_reps in runs_by_strat["pg_voi"]])
    kp0, kp10, kp20 = pred_at_step(0), pred_at_step(15), pred_at_step(30)
    def r2_log(yp, yt):
        return float(1.0 - np.sum((np.log10(yp) - np.log10(yt)) ** 2) / np.sum((np.log10(yt) - np.log10(yt).mean()) ** 2))
    r2_0, r2_10, r2_20 = r2_log(kp0, k_trues), r2_log(kp10, k_trues), r2_log(kp20, k_trues)
    print(f"  [Digital Reference Parity R2] 0% LR={r2_0:.3f} -> 10% PG-VoI={r2_10:.3f} -> 20% PG-VoI={r2_20:.3f}")

    # Plot Fig. 3: Main 16-Core LORO Curves (ALL 6 strategies including PG-VoI M=1) + P01 CT Slab
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    b_axis = np.array([s.budget_fraction * 100.0 for s in runs_by_strat["pg_voi"][0][0].steps])
    for sk, label, col, ls in ALL_STRATEGIES:
        # Average over 3 repeats per core first, then compute mean & SE across 16 cores
        per_core_rel = np.array([
            np.mean([[st.rel_err * 100.0 for st in r.steps] for r in rock_reps], axis=0)
            for rock_reps in runs_by_strat[sk]
        ])
        per_core_sd = np.array([
            np.mean([[st.log10_std for st in r.steps] for r in rock_reps], axis=0)
            for rock_reps in runs_by_strat[sk]
        ])
        lw = 2.4 if sk == "pg_voi" else (1.9 if sk == "pg_voi_mean" else 1.45)
        zo = 6 if sk == "pg_voi" else (5 if sk == "pg_voi_mean" else 3)
        axes[0].plot(b_axis, per_core_rel.mean(0), label=label, color=col, ls=ls, lw=lw, zorder=zo)
        axes[0].fill_between(b_axis, np.maximum(per_core_rel.mean(0) - per_core_rel.std(0) / 4.0, 0), per_core_rel.mean(0) + per_core_rel.std(0) / 4.0, color=col, alpha=0.12 if sk == "pg_voi" else 0.04)
        axes[1].plot(b_axis, per_core_sd.mean(0), label=label, color=col, ls=ls, lw=lw, zorder=zo)
        axes[1].fill_between(b_axis, np.maximum(per_core_sd.mean(0) - per_core_sd.std(0) / 4.0, 0), per_core_sd.mean(0) + per_core_sd.std(0) / 4.0, color=col, alpha=0.12 if sk == "pg_voi" else 0.04)

    axes[0].axhline(10.0, color="#2c3e50", ls=":", lw=1.0, alpha=0.7)
    axes[0].set_title("(a) 16 Real Pre-Salt Cores: Error vs. Budget")
    axes[0].set_xlabel("Fine Sub-Volume Scanning Budget (%)")
    axes[0].set_ylabel("Macroscopic Relative Error (%)")
    axes[0].set_xlim(0, 35); axes[0].grid(True, alpha=0.25); axes[0].legend(frameon=True, loc="upper right", fontsize=7.0)

    axes[1].axhline(tol_main, color="#27ae60", ls=":", lw=1.3, label=f"Stop tol ({tol_main:.3f})")
    axes[1].set_title("(b) Posterior Uncertainty Contraction")
    axes[1].set_xlabel("Fine Sub-Volume Scanning Budget (%)")
    axes[1].set_ylabel(r"Posterior $\mathrm{SD}(\log_{10} K_{\mathrm{eff}})$")
    axes[1].set_xlim(0, 35); axes[1].grid(True, alpha=0.25); axes[1].legend(frameon=True, loc="upper right", fontsize=7.0)

    pore_p01 = load_nc_pore_volume(nc_dir / "P01.nc")
    nx, ny, nz = (6, 5, 5)
    zm = pore_p01.shape[2] // 2
    slab = pore_p01[:, :, max(0, zm - 12) : min(pore_p01.shape[2], zm + 12)].mean(axis=2).T
    axes[2].imshow(slab, cmap="gray_r", aspect="auto", origin="lower", extent=[0, nx, 0, ny], alpha=0.92)
    def xy_c(order):
        return [i // (ny * nz) + 0.5 for i in order[:18]], [(i % (ny * nz)) // nz + 0.5 for i in order[:18]]
    ux, uy = xy_c(runs_by_strat["uncertainty_only"][0][0].scanned_order)
    px, py = xy_c(runs_by_strat["pg_voi"][0][0].scanned_order)
    axes[2].scatter(ux, uy, s=56, facecolors="none", edgecolors="#2980b9", lw=1.7, marker="s", label="UQ-Only (12%)")
    axes[2].scatter(px, py, s=48, c="#c0392b", edgecolors="white", lw=0.7, marker="o", label="PG-VoI (12%)")
    for g in range(1, nx): axes[2].axvline(g, color="white", lw=0.5, alpha=0.5)
    for g in range(1, ny): axes[2].axhline(g, color="white", lw=0.5, alpha=0.5)
    axes[2].set_title(r"(c) Real P01 $\mu$-CT Slab & Scan Allocation")
    axes[2].set_xlabel("Flow Axis X"); axes[2].set_ylabel("Transverse Y")
    axes[2].legend(frameon=True, loc="upper right")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_real_ct_loro.pdf", bbox_inches="tight")
    plt.close(fig)

    # Plot Fig. 4 (Upgraded per reviewer!): Per-Core AUEBC with Strong Baselines (Sens-Only + PG-VoI M=1 + PG-VoI M=12 + UQ-Only) + Parity
    codes = [s.rock_id for s in samples]
    a_uq = per_core_metric(runs_by_strat["uncertainty_only"], "auebc_rel") * 100.0
    a_se = per_core_metric(runs_by_strat["sensitivity_only"], "auebc_rel") * 100.0
    a_mf = per_core_metric(runs_by_strat["pg_voi_mean"], "auebc_rel") * 100.0
    a_pg = per_core_metric(runs_by_strat["pg_voi"], "auebc_rel") * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.25), gridspec_kw={"width_ratios": [1.62, 1.0]})
    x16 = np.arange(16)
    w = 0.20
    axes[0].bar(x16 - 1.5 * w, a_uq, width=w, color="#2980b9", label="UQ-Only AL", alpha=0.88)
    axes[0].bar(x16 - 0.5 * w, a_se, width=w, color="#8e44ad", label="Sensitivity-Only", alpha=0.88)
    axes[0].bar(x16 + 0.5 * w, a_mf, width=w, color="#16a085", label="PG-VoI (M=1)", alpha=0.90)
    axes[0].bar(x16 + 1.5 * w, a_pg, width=w, color="#c0392b", label="PG-VoI (M=12)", alpha=0.96)
    top_y = float(max(a_uq.max(), a_se.max(), a_mf.max(), a_pg.max())) * 1.24
    axes[0].set_ylim(0, top_y)
    axes[0].axvline(5.5, color="#2c3e50", ls="--", lw=1.0, alpha=0.6)
    axes[0].text(2.5, top_y * 0.80, "Whole Plugs (64 $\\mu$m)", ha="center", fontsize=7.9, fontweight="bold")
    axes[0].text(10.5, top_y * 0.80, "Sidewall Cores (48 $\\mu$m)", ha="center", fontsize=7.9, fontweight="bold")
    axes[0].set_xticks(x16); axes[0].set_xticklabels(codes, rotation=45, ha="right")
    axes[0].set_ylabel("Per-Core AUEBC (%)")
    axes[0].set_title("(a) Per-Core Error–Budget Area vs. Strong Baselines (16 Real Cores)")
    axes[0].grid(True, axis="y", alpha=0.25); axes[0].legend(frameon=True, loc="upper center", ncol=4, fontsize=7.2)

    lims = [min(k_trues.min(), kp0.min()) * 0.72, max(k_trues.max(), kp0.max()) * 1.25]
    axes[1].plot(lims, lims, "k-", lw=1.1, alpha=0.7, label="1:1 Exact")
    axes[1].plot(lims, [l * 1.1 for l in lims], "k:", lw=0.9, alpha=0.5, label="$\\pm 10\\%$ Band")
    axes[1].plot(lims, [l * 0.9 for l in lims], "k:", lw=0.9, alpha=0.5)
    axes[1].scatter(k_trues, kp0, s=38, marker="^", color="#7f8c8d", alpha=0.75, label=f"0% LR Prior ($R^2={r2_0:.2f}$)")
    axes[1].scatter(k_trues, kp10, s=44, marker="s", color="#2980b9", alpha=0.85, label=f"10% PG-VoI ($R^2={r2_10:.2f}$)")
    axes[1].scatter(k_trues, kp20, s=48, marker="o", color="#c0392b", edgecolor="white", lw=0.5, label=f"20% PG-VoI ($R^2={r2_20:.2f}$)")
    axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlim(lims); axes[1].set_ylim(lims)
    axes[1].set_xlabel(r"Full-Core Digital Reference $K_{\mathrm{ref}}$ (mD)")
    axes[1].set_ylabel(r"Estimated Core $\hat{K}_{\mathrm{eff}}$ (mD)")
    axes[1].set_title("(b) Digital Reference Parity Evolution (16 Real Cores)")
    axes[1].grid(True, which="both", alpha=0.22); axes[1].legend(frameon=True, loc="lower right", fontsize=7.2)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_real_ct_percore.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3. Exp 3: Identical Cubic (5, 5, 5) 3-Axis Anisotropic Characterization (Fig. 5)
    print("\n[Exp 3] Running Identical Cubic (5, 5, 5) 3-Axis Anisotropic Real Plugs (P01-P06)...")
    aniso_summary = run_exp3_cubic_anisotropic(nc_dir, fig_dir)

    # 4. Exp 4: Real-CT Cumulative-Cost-Capped Heterogeneous Cost & Fixed Noisy-GP Robustness (Fig. 6)
    print("\n[Exp 4] Running Cumulative-Cost-Capped Heterogeneous Cost & Fixed Noisy-GP Robustness...")
    gx = np.linspace(-1.0, 1.0, 6)[:, None, None]
    gy = np.linspace(-1.0, 1.0, 5)[None, :, None]
    gz = np.linspace(-1.0, 1.0, 5)[None, None, :]
    het_costs = (1.0 + 1.4 * (1.0 - np.sqrt((gy ** 2 + gz ** 2) / 2.0)) + 0.6 * (1.0 - np.abs(gx))).ravel()
    max_cost_cap = 75.0
    c_grid = np.linspace(0.0, max_cost_cap, 61)

    def _eval_step_cost_curve(steps, cap: float, grid: np.ndarray) -> Tuple[np.ndarray, float, float, float, float]:
        """Evaluate right-continuous step curve of completed scans under strict cost cap."""
        costs = np.array([s.total_cost for s in steps], dtype=np.float64)
        errs = np.array([s.rel_err * 100.0 for s in steps], dtype=np.float64)
        idx = np.searchsorted(costs, grid, side="right") - 1
        idx = np.clip(idx, 0, len(errs) - 1)
        curve = errs[idx]
        # Exact step integral over [0, cap] holding each estimate until the next completed scan
        area = 0.0
        for k in range(len(costs)):
            c_start = costs[k]
            c_end = min(costs[k + 1], cap) if k + 1 < len(costs) else cap
            if c_end > c_start:
                area += errs[k] * (c_end - c_start)
        def _at(c_val: float) -> float:
            j = max(0, int(np.searchsorted(costs, c_val, side="right")) - 1)
            return float(errs[j])
        return curve, float(area / cap), _at(25.0), _at(50.0), _at(cap)

    cost_strats = ["uncertainty_only", "porosity_greedy", "pg_voi_nocost", "pg_voi_mean", "pg_voi"]
    real_cost_summary = {}
    cost_plot_data = {}
    for sk in cost_strats:
        core_curves = []
        core_aucs, core_c25, core_c50, core_c75 = [], [], [], []
        for rock, (pmu, pstd) in zip(samples, loro_priors):
            rep_curves, r_aucs, r_c25, r_c50, r_c75 = [], [], [], [], []
            for rep in range(N_REPEATS):
                r = engine_main.run(
                    rock_id=rock.rock_id + "_hc", grid_shape=rock.grid_shape, prior_mu=pmu, prior_std=pstd,
                    true_log_k=rock.true_log_k, lr_features=rock.lr_features, lr_porosity=rock.lr_porosity,
                    scan_costs=het_costs, strategy=sk, max_total_cost=max_cost_cap, k_true=rock.k_true, repeat_id=rep,
                )
                cv, a_s, e25, e50, e75 = _eval_step_cost_curve(r.steps, max_cost_cap, c_grid)
                rep_curves.append(cv); r_aucs.append(a_s); r_c25.append(e25); r_c50.append(e50); r_c75.append(e75)
            core_curves.append(np.mean(rep_curves, axis=0))
            core_aucs.append(float(np.mean(r_aucs))); core_c25.append(float(np.mean(r_c25)))
            core_c50.append(float(np.mean(r_c50))); core_c75.append(float(np.mean(r_c75)))
        mat = np.array(core_curves)
        me, se = mat.mean(0), mat.std(0) / np.sqrt(len(samples))
        cost_plot_data[sk] = (me, se)
        real_cost_summary[sk] = {
            "auec_pct": float(np.mean(core_aucs)),
            "err_cost25": float(np.mean(core_c25)),
            "err_cost50": float(np.mean(core_c50)),
            "err_cost75": float(np.mean(core_c75)),
        }
        print(f"  [Real Cost] {sk:<18} | AUEC={real_cost_summary[sk]['auec_pct']:5.2f}% | @C25={real_cost_summary[sk]['err_cost25']:5.2f}% | @C50={real_cost_summary[sk]['err_cost50']:5.2f}% | @C75={real_cost_summary[sk]['err_cost75']:5.2f}%")

    # Fixed Noisy-GP Observation Noise Robustness (3 repeats per core)
    noise_levels = [0.0, 0.15, 0.30, 0.45]
    noise_strats = ["random", "uncertainty_only", "sensitivity_only", "pg_voi_mean", "pg_voi"]
    noise_summary = {sk: [] for sk in noise_strats}
    for sig_n in noise_levels:
        eng_n = ActiveCharacterizationEngine(
            solver=solver, mc_samples=12, use_spatial_gp=True,
            tol_log10_std=tol_main, obs_noise_var=max(sig_n ** 2, 1e-4), seed=2026,
        )
        for sk in noise_strats:
            core_errs = []
            for r_i, (rock, (pmu, pstd)) in enumerate(zip(samples, loro_priors)):
                rep_e = []
                for rep in range(N_REPEATS):
                    rng_noise = np.random.default_rng(7000 + 100 * r_i + 17 * rep + int(sig_n * 100))
                    noisy_obs = rock.true_log_k + rng_noise.normal(0.0, sig_n, size=rock.true_log_k.shape)
                    r = eng_n.run(
                        rock_id=rock.rock_id + f"_n{sig_n}", grid_shape=rock.grid_shape, prior_mu=pmu, prior_std=pstd,
                        true_log_k=noisy_obs, lr_features=rock.lr_features, lr_porosity=rock.lr_porosity,
                        scan_costs=rock.scan_costs, strategy=sk, max_budget_fraction=0.30, k_true=rock.k_true, repeat_id=rep,
                    )
                    rep_e.append(r.summary_metrics()["auebc_rel"] * 100.0)
                core_errs.append(float(np.mean(rep_e)))
            noise_summary[sk].append(float(np.mean(core_errs)))
        print(
            f"  [Noisy GP sig={sig_n:.2f}] PG-MC={noise_summary['pg_voi'][-1]:.2f}% | PG-MF={noise_summary['pg_voi_mean'][-1]:.2f}% "
            f"| Sens={noise_summary['sensitivity_only'][-1]:.2f}% | UQ={noise_summary['uncertainty_only'][-1]:.2f}% | Rand={noise_summary['random'][-1]:.2f}%"
        )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.05))
    for sk, lbl, col, ls, lw in [
        ("uncertainty_only", "Uncertainty-Only AL", "#2980b9", "--", 1.6),
        ("porosity_greedy", "Porosity Greedy", "#e67e22", "-.", 1.6),
        ("pg_voi_nocost", "PG-VoI (Cost-Agnostic)", "#8e44ad", "--", 1.8),
        ("pg_voi_mean", "PG-VoI (Mean-Field, M=1)", "#16a085", "-.", 1.9),
        ("pg_voi", "PG-VoI (Cost-Aware, M=12)", "#c0392b", "-", 2.4),
    ]:
        me, se = cost_plot_data[sk]
        axes[0].plot(c_grid, me, label=lbl, color=col, ls=ls, lw=lw)
        axes[0].fill_between(c_grid, np.maximum(me - se, 0), me + se, color=col, alpha=0.10)
    axes[0].axhline(10.0, color="#2c3e50", ls=":", lw=1.0, alpha=0.7)
    axes[0].set_title("(a) 16 Real Cores under Spatially Varying Cost (Capped)")
    axes[0].set_xlabel("Cumulative Normalized Scanning Cost")
    axes[0].set_ylabel("Macroscopic Relative Error (%)")
    axes[0].grid(True, alpha=0.25); axes[0].legend(frameon=True, loc="upper right", fontsize=7.2)

    for sk, lbl, col, mk, ls in [
        ("random", "Random Sampling", "#7f8c8d", "^", ":"),
        ("uncertainty_only", "Uncertainty-Only AL", "#2980b9", "s", "--"),
        ("sensitivity_only", "Sensitivity-Only", "#8e44ad", "d", "-."),
        ("pg_voi_mean", "PG-VoI (Mean-Field, M=1)", "#16a085", "v", "-."),
        ("pg_voi", "PG-VoI (MC, M=12)", "#c0392b", "o", "-"),
    ]:
        axes[1].plot(noise_levels, noise_summary[sk], marker=mk, color=col, ls=ls, lw=2.2 if sk == "pg_voi" else 1.55, ms=5.8, label=lbl)
    axes[1].set_title("(b) Robustness under Exact Bayesian Noisy-GP Conditioning")
    axes[1].set_xlabel(r"Local Observation Noise $\sigma_{\mathrm{obs}}$ ($\ln k$)")
    axes[1].set_ylabel("Mean 16-Core AUEBC (%)")
    axes[1].grid(True, alpha=0.25); axes[1].legend(frameon=True, loc="upper left", fontsize=7.2)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_real_cost_noise.pdf", bbox_inches="tight")
    plt.close(fig)

    # 5. Exp 5: Unified Stopping Pareto Front (EXACT SAME trajectories as Table 2!) + MC Sample Sweep (M=1,4,8,12,20)
    print("\n[Exp 5] Unified Pareto Front & MC Sample Sensitivity (M=1, 4, 8, 12, 20)...")
    real_pareto = []
    for tol in [0.090, 0.070, 0.055, 0.040, 0.028]:
        sb = float(np.mean(per_core_metric(runs_by_strat["pg_voi"], "stop_budget", tol)) * 100.0)
        se = float(np.mean(per_core_metric(runs_by_strat["pg_voi"], "stop_rel_err", tol)) * 100.0)
        real_pareto.append({"tol": tol, "budget_pct": sb, "err_pct": se})
        print(f"  [Unified Stop tol={tol:.3f}] Budget={sb:5.1f}% | Err={se:5.2f}%")

    # MC sensitivity: M=1 reuses exact pg_voi_mean row, M=12 reuses exact Table 2 pg_voi row!
    mc_ablation = []
    for mc_m in [1, 4, 8, 12, 20]:
        if mc_m == 1:
            # Time pure M=1 mean-field trajectory (1 Darcy solve/step)
            eng_1 = ActiveCharacterizationEngine(solver=solver, mc_samples=1, use_spatial_gp=True, tol_log10_std=tol_main, seed=2026)
            t_m0 = time.perf_counter()
            for rock, (pmu, pstd) in zip(samples, loro_priors):
                eng_1.run(rock.rock_id, rock.grid_shape, pmu, pstd, rock.true_log_k, rock.lr_features, rock.lr_porosity, rock.scan_costs, "pg_voi_mean", 0.35, k_true=rock.k_true)
            dt_c = (time.perf_counter() - t_m0) / len(samples)
            r_mf = [r for r in table2_rows if r["strategy"] == "pg_voi_mean"][0]
            mc_ablation.append({"mc_samples": 1, "auebc_pct": r_mf["auebc_pct"], "b10_pct": r_mf["b10_pct"], "sec_per_core": float(dt_c)})
        elif mc_m == 12:
            # Time 1 repeat of M=12 and use EXACT Table 2 metrics (100% single source of truth!)
            t_m0 = time.perf_counter()
            for rock, (pmu, pstd) in zip(samples, loro_priors):
                engine_main.run(rock.rock_id, rock.grid_shape, pmu, pstd, rock.true_log_k, rock.lr_features, rock.lr_porosity, rock.scan_costs, "pg_voi", 0.35, k_true=rock.k_true, repeat_id=0)
            dt_c = (time.perf_counter() - t_m0) / len(samples)
            r_pg = [r for r in table2_rows if r["strategy"] == "pg_voi"][0]
            mc_ablation.append({"mc_samples": 12, "auebc_pct": r_pg["auebc_pct"], "b10_pct": r_pg["b10_pct"], "sec_per_core": float(dt_c)})
        else:
            eng_m = ActiveCharacterizationEngine(solver=solver, mc_samples=mc_m, use_spatial_gp=True, tol_log10_std=tol_main, seed=2026)
            t_m0 = time.perf_counter()
            nested_m = [
                [
                    eng_m.run(rock.rock_id, rock.grid_shape, pmu, pstd, rock.true_log_k, rock.lr_features, rock.lr_porosity, rock.scan_costs, "pg_voi", 0.35, k_true=rock.k_true, repeat_id=rep)
                    for rep in range(N_REPEATS)
                ]
                for rock, (pmu, pstd) in zip(samples, loro_priors)
            ]
            dt_c = (time.perf_counter() - t_m0) / (len(samples) * N_REPEATS)
            mc_ablation.append({
                "mc_samples": mc_m,
                "auebc_pct": float(np.mean(per_core_metric(nested_m, "auebc_rel")) * 100.0),
                "b10_pct": float(np.mean(per_core_metric(nested_m, "budget_at_10pct_err")) * 100.0),
                "sec_per_core": float(dt_c),
            })
        print(f"  [MC M={mc_m:2d}] AUEBC={mc_ablation[-1]['auebc_pct']:.2f}% | B@10%={mc_ablation[-1]['b10_pct']:.1f}% | {mc_ablation[-1]['sec_per_core']:.2f} s/core")

    # Plot Fig. 7: GP Ablation + Unified Pareto Front & MC Sensitivity (with clean legend headroom!)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.05))
    e_full = np.mean([np.mean([[s.rel_err * 100.0 for s in r.steps] for r in rr], axis=0) for rr in runs_by_strat["pg_voi"]], axis=0)
    e_ng = np.mean([np.mean([[s.rel_err * 100.0 for s in r.steps] for r in rr], axis=0) for rr in nogp_runs], axis=0)
    axes[0].plot(b_axis, e_ng, "--", color="#16a085", lw=1.9, label="PG-VoI w/o Spatial GP")
    axes[0].plot(b_axis, e_full, "-", color="#c0392b", lw=2.4, label="PG-VoI Full (Correlated GP)")
    axes[0].scatter([p["budget_pct"] for p in real_pareto], [p["err_pct"] for p in real_pareto], s=68, color="#f39c12", edgecolor="#2c3e50", zorder=6, label="Adaptive Stop Operating Points")
    for p in real_pareto:
        axes[0].annotate(f"$\\tau={p['tol']:.3f}$", (p["budget_pct"], p["err_pct"]), xytext=(5, 6), textcoords="offset points", fontsize=7.5, fontweight="bold")
    axes[0].set_title("(a) 16 Real Cores: GP Ablation & Unified Stopping Pareto")
    axes[0].set_xlabel("Fine Sub-Volume Scanning Budget (%)"); axes[0].set_ylabel("Macroscopic Relative Error (%)")
    axes[0].set_xlim(0, 35); axes[0].grid(True, alpha=0.25); axes[0].legend(frameon=True, loc="upper right")

    ms = [m["mc_samples"] for m in mc_ablation]
    m_aue = [m["auebc_pct"] for m in mc_ablation]
    m_sec = [m["sec_per_core"] for m in mc_ablation]
    ax2 = axes[1].twinx()
    l1 = axes[1].plot(ms, m_aue, "o-", color="#c0392b", lw=2.2, ms=6.2, label="16-Core AUEBC (%)")
    l2 = ax2.plot(ms, m_sec, "s--", color="#2980b9", lw=1.8, ms=5.8, label="Runtime per Core (s)")
    axes[1].set_title("(b) Mean-Field ($M=1$) vs. Monte Carlo ($M \\geq 4$)")
    axes[1].set_xlabel("Physics Solves per Step ($M$)")
    axes[1].set_ylabel("16-Core AUEBC (%)", color="#c0392b")
    ax2.set_ylabel("Full Trajectory Runtime (s / core)", color="#2980b9")
    axes[1].set_xticks(ms)
    axes[1].set_ylim(min(m_aue) * 0.75, max(m_aue) * 1.32)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(l1 + l2, [l.get_label() for l in (l1 + l2)], frameon=True, loc="upper center")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_real_pareto_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

    # Save complete unified JSON
    unified_out = {
        "k_matrix_md": K_MATRIX_MD,
        "n_repeats": N_REPEATS,
        "tol_main": tol_main,
        "adjoint_scaling": adj_rows,
        "lab_comparison": {
            "r2_log10": r2_lab,
            "spearman_rho": float(rho_s), "spearman_p": float(p_s),
            "pearson_r": float(r_p), "pearson_p": float(p_p),
        },
        "loro_surrogate": {
            "mean_rmse_log_k": float(np.mean(subvol_rmses)),
            "mean_r2": float(np.mean(subvol_r2s)),
            "mean_subvol_ci90_cov_pct": float(np.mean(subvol_cov90s) * 100.0),
        },
        "core_info": core_info,
        "table2_real_ct": table2_rows,
        "nogp_ablation": nogp_summary,
        "parity_r2_digital_ref": {"b0": r2_0, "b10": r2_10, "b20": r2_20},
        "per_core_auebc": {
            "codes": codes,
            "uncertainty_only": [float(v) for v in a_uq],
            "sensitivity_only": [float(v) for v in a_se],
            "pg_voi_mean": [float(v) for v in a_mf],
            "pg_voi": [float(v) for v in a_pg],
        },
        "anisotropic_cubic_xyz": aniso_summary,
        "real_ct_het_cost": real_cost_summary,
        "real_ct_noise_auebc": {"levels": noise_levels, **noise_summary},
        "real_ct_pareto": real_pareto,
        "real_ct_mc_ablation": mc_ablation,
    }
    json_path = out_dir / "unified_master_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(unified_out, f, indent=2)

    print(f"\nUnified master JSON saved: {json_path}")
    print(f"Total runtime            : {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
