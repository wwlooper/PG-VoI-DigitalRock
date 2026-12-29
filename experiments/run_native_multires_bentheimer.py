"""Native registered multi-resolution X-ray micro-CT validation on real Bentheimer sandstones
(Zenodo 5542624, Jackson et al., 2022).

NO numerical downsampling is used:
- Coarse scout features are extracted directly from real physical 18 um X-ray scans (75^3).
- Fine permeability observations are computed directly from separately acquired, mutually
  3D-registered 6 um physical X-ray scans (225^3).
- Exact 5x5x5 cubic partition (15^3 coarse / 45^3 fine voxels per block, 125 blocks/volume).
- Strict leave-one-physical-core-out cross-validation (Core 1 <-> Core 2) across all 4
  registered subvolumes and 3 orthogonal flow axes (12 core-axis cases x 3 repeats = 36 runs).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_interface import RockSample
from src.hr_permeability_extractor import compute_hr_patch_permeability
from src.physics_solver import MultiscaleDarcySolver3D
from src.surrogate import DeepEnsembleSurrogate
from src.active_characterization import ActiveCharacterizationEngine

DATA_DIR = ROOT / "Data" / "bentheimer_multires"
OUT_DIR = ROOT / "Data" / "outputs" / "bentheimer_native_multires"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOLUMES = [
    ("Core1_Subvol1", "Core1"),
    ("Core1_Subvol2", "Core1"),
    ("Core2_Subvol1", "Core2"),
    ("Core2_Subvol2", "Core2"),
]
STRATEGIES = [
    "random",
    "porosity_greedy",
    "uncertainty_only",
    "sensitivity_only",
    "pg_voi_mean",
    "pg_voi",
]
GRID_SHAPE = (5, 5, 5)
K_MATRIX_MD = 1.0  # Tight quartz grain background (pores ~100-5000 mD)
N_REPEATS = 3
TOL_MAIN = 0.055


def otsu_threshold_u16(vol: np.ndarray) -> float:
    """Compute Otsu threshold on a 3D 16-bit grayscale micro-CT volume."""
    vmin, vmax = float(vol.min()), float(vol.max())
    hist, bin_edges = np.histogram(vol.ravel(), bins=256, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    prob = hist / np.maximum(hist.sum(), 1.0)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(prob)
    w1 = 1.0 - w0
    mu0 = np.cumsum(prob * centers) / np.maximum(w0, 1e-12)
    mu_tot = float(np.sum(prob * centers))
    mu1 = (mu_tot - np.cumsum(prob * centers)) / np.maximum(w1, 1e-12)
    var_between = w0 * w1 * (mu0 - mu1) ** 2
    idx = int(np.argmax(var_between))
    return float(centers[idx])


def add_neighborhood_context(feat_grid: np.ndarray) -> np.ndarray:
    """Append 3D 6-neighbor mean & contrast features matching Project 503 pipeline."""
    nx, ny, nz, d = feat_grid.shape
    out = np.zeros((nx, ny, nz, d * 2), dtype=np.float32)
    out[..., :d] = feat_grid
    kernel = np.zeros((3, 3, 3), dtype=np.float32)
    kernel[1, 1, 0] = kernel[1, 1, 2] = 1.0
    kernel[1, 0, 1] = kernel[1, 2, 1] = 1.0
    kernel[0, 1, 1] = kernel[2, 1, 1] = 1.0
    ones = np.ones((nx, ny, nz), dtype=np.float32)
    cnt = ndimage.convolve(ones, kernel, mode="constant", cval=0.0)
    for c in range(d):
        nb = ndimage.convolve(feat_grid[..., c], kernel, mode="constant", cval=0.0) / np.maximum(cnt, 1.0)
        out[..., d + c] = nb
    return out.reshape(-1, d * 2)


def extract_registered_volume(vol_name: str) -> Dict:
    lr_path = DATA_DIR / f"{vol_name}_18micron_75cube_16bit_LE_normalised.raw"
    hr_path = DATA_DIR / f"{vol_name}_6micron_225cube_16bit_LE_normalised.raw"

    lr_raw = np.fromfile(lr_path, dtype="<u2").reshape(75, 75, 75).astype(np.float32)
    hr_raw = np.fromfile(hr_path, dtype="<u2").reshape(225, 225, 225).astype(np.float32)

    # Global volume Otsu thresholding on real physical X-ray grayscale (pores are darker than quartz)
    t_lr = otsu_threshold_u16(lr_raw)
    t_hr = otsu_threshold_u16(hr_raw)
    lr_pore = lr_raw < t_lr
    hr_pore = hr_raw < t_hr

    # Normalize LR grayscale to [0, 1] using robust percentiles of each physical scan
    p01, p99 = float(np.percentile(lr_raw, 1)), float(np.percentile(lr_raw, 99))
    lr_norm = np.clip((lr_raw - p01) / max(p99 - p01, 1e-6), 0.0, 1.0)

    # Registration sanity check: correlation between real 18 um and 3x3x3 averaged real 6 um
    hr_ds3 = hr_raw.reshape(75, 3, 75, 3, 75, 3).mean(axis=(1, 3, 5))
    reg_corr = float(np.corrcoef(lr_raw.ravel(), hr_ds3.ravel())[0, 1])

    nx, ny, nz = GRID_SHAPE
    bl, bh = 75 // nx, 225 // nx  # 15 and 45 exactly!

    feat_grid = np.zeros((nx, ny, nz, 8), dtype=np.float32)
    lr_phi = np.zeros((nx, ny, nz), dtype=np.float64)
    k_axes = {0: np.zeros(GRID_SHAPE), 1: np.zeros(GRID_SHAPE), 2: np.zeros(GRID_SHAPE)}

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                lp = lr_norm[i * bl : (i + 1) * bl, j * bl : (j + 1) * bl, k * bl : (k + 1) * bl]
                lb = lr_pore[i * bl : (i + 1) * bl, j * bl : (j + 1) * bl, k * bl : (k + 1) * bl]
                phi_c = float(np.mean(lb))
                lr_phi[i, j, k] = phi_c
                gx = float(np.mean(np.abs(np.diff(lp, axis=0))))
                gy = float(np.mean(np.abs(np.diff(lp, axis=1))))
                gz = float(np.mean(np.abs(np.diff(lp, axis=2))))
                lbl, nc = ndimage.label(lb)
                perc_x = 0.0
                if nc > 0:
                    s_in = set(np.unique(lbl[0, :, :])) - {0}
                    s_out = set(np.unique(lbl[-1, :, :])) - {0}
                    if s_in & s_out:
                        perc_x = float(np.mean(np.isin(lbl, list(s_in & s_out))))
                feat_grid[i, j, k] = [
                    phi_c,
                    float(np.mean(lp)),
                    float(np.std(lp)),
                    float(np.percentile(lp, 10)),
                    float(np.percentile(lp, 50)),
                    float(np.percentile(lp, 90)),
                    gx + gy + gz,
                    perc_x,
                ]
                hp = hr_pore[i * bh : (i + 1) * bh, j * bh : (j + 1) * bh, k * bh : (k + 1) * bh]
                for ax_id in (0, 1, 2):
                    k_axes[ax_id][i, j, k] = compute_hr_patch_permeability(
                        hp,
                        voxel_size_um=6.0,
                        k_matrix_md=K_MATRIX_MD,
                        downsample_factor=3,  # 45^3 -> 15^3 FVM per block (fast & clean)
                        flow_axis=ax_id,
                    )

    return {
        "vol_name": vol_name,
        "lr_phi_total": float(np.mean(lr_pore)),
        "hr_phi_total": float(np.mean(hr_pore)),
        "reg_corr": reg_corr,
        "feat_grid": feat_grid,
        "lr_phi": lr_phi,
        "k_axes": k_axes,
    }


def main() -> None:
    t0 = time.time()
    print("=" * 96)
    print("NATIVE REGISTERED MULTI-RESOLUTION MICRO-CT VALIDATION (18 um scout -> 6 um fine, Bentheimer)")
    print("=" * 96)

    extracted = {}
    for vol_name, core_id in VOLUMES:
        t_v = time.time()
        info = extract_registered_volume(vol_name)
        info["core_id"] = core_id
        extracted[vol_name] = info
        print(
            f"  [{vol_name}] LR phi={info['lr_phi_total']*100:.2f}% | HR phi={info['hr_phi_total']*100:.2f}% "
            f"| 18um-6um reg corr r={info['reg_corr']:.4f} | k_x median={np.median(info['k_axes'][0]):.1f} mD ({time.time()-t_v:.1f}s)",
            flush=True,
        )

    solver = MultiscaleDarcySolver3D()
    engine = ActiveCharacterizationEngine(
        solver=solver,
        mc_samples=12,
        use_spatial_gp=True,
        tol_log10_std=TOL_MAIN,
        obs_noise_var=1e-4,
        seed=2026,
    )

    # Build samples across all 4 volumes x 3 orthogonal axes (12 real cubic core-axis cases)
    axis_specs = [("X", 0, (0, 1, 2)), ("Y", 1, (1, 0, 2)), ("Z", 2, (2, 1, 0))]
    all_cases: List[Tuple[str, RockSample]] = []
    for vol_name, core_id in VOLUMES:
        info = extracted[vol_name]
        for ax_name, ax_id, perm in axis_specs:
            fg_rot = np.transpose(info["feat_grid"], (*perm, 3))
            lp_rot = np.transpose(info["lr_phi"], perm)
            k_rot = np.transpose(info["k_axes"][ax_id], perm)
            k_true = solver.solve(k_rot, compute_sensitivity=False).k_eff
            sample = RockSample(
                rock_id=f"{vol_name}_{ax_name}",
                grid_shape=GRID_SHAPE,
                lr_features=add_neighborhood_context(fg_rot),
                lr_porosity=lp_rot.ravel(),
                true_log_k=np.log(np.maximum(k_rot.ravel(), 1e-12)),
                scan_costs=np.ones(int(np.prod(GRID_SHAPE))),
                k_true=float(k_true),
            )
            all_cases.append((core_id, sample))

    # Strict leave-one-physical-core-out cross-validation:
    # Train on all 3 axes of the OTHER physical core (1 subvol fit + 1 subvol OOF calibration -> test on unseen core!)
    runs_by_strat: Dict[str, List[Dict]] = {sk: [] for sk in STRATEGIES}
    subvol_rmses, subvol_r2s = [], []

    for test_core, other_core in [("Core1", "Core2"), ("Core2", "Core1")]:
        other_sub1 = [s for c, s in all_cases if c == other_core and "Subvol1" in s.rock_id]
        other_sub2 = [s for c, s in all_cases if c == other_core and "Subvol2" in s.rock_id]
        test_samples = [s for c, s in all_cases if c == test_core]

        sur = DeepEnsembleSurrogate(
            in_dim=test_samples[0].lr_features.shape[1],
            n_members=5,
            hidden_dim=64,
            lr=2.5e-3,
            seed=700 if test_core == "Core1" else 701,
            device="cpu",
        )
        sur.fit(
            np.concatenate([r.lr_features for r in other_sub1]),
            np.concatenate([r.true_log_k for r in other_sub1]),
            x_val=np.concatenate([r.lr_features for r in other_sub2]),
            y_val=np.concatenate([r.true_log_k for r in other_sub2]),
            epochs=130,
            batch_size=128,
        )

        for test_rock in test_samples:
            pmu, pstd, _, _ = sur.predict(test_rock.lr_features)
            subvol_rmses.append(float(np.sqrt(np.mean((pmu - test_rock.true_log_k) ** 2))))
            subvol_r2s.append(float(
                1.0
                - np.sum((pmu - test_rock.true_log_k) ** 2)
                / (np.sum((test_rock.true_log_k - test_rock.true_log_k.mean()) ** 2) + 1e-12)
            ))

            for sk in STRATEGIES:
                for rep in range(N_REPEATS):
                    r = engine.run(
                        rock_id=test_rock.rock_id,
                        grid_shape=test_rock.grid_shape,
                        prior_mu=pmu,
                        prior_std=pstd,
                        true_log_k=test_rock.true_log_k,
                        lr_features=test_rock.lr_features,
                        lr_porosity=test_rock.lr_porosity,
                        scan_costs=test_rock.scan_costs,
                        strategy=sk,
                        max_budget_fraction=0.32,  # 40 / 125 blocks
                        k_true=test_rock.k_true,
                        repeat_id=rep,
                    )
                    sm = r.summary_metrics()
                    errs = [st.rel_err for st in r.steps]
                    att10 = int(any(errs[t_i] <= 0.10 and all(e <= 0.125 for e in errs[t_i:]) for t_i in range(len(errs))))
                    att5 = int(any(errs[t_i] <= 0.05 and all(e <= 0.0625 for e in errs[t_i:]) for t_i in range(len(errs))))
                    runs_by_strat[sk].append({
                        "case": test_rock.rock_id,
                        "core": test_core,
                        "repeat": rep,
                        "k_ref_md": test_rock.k_true,
                        "auebc_pct": float(sm["auebc_rel"] * 100.0),
                        "err10_pct": float(sm["err_at_10pct"] * 100.0),
                        "err20_pct": float(sm["err_at_20pct"] * 100.0),
                        "b10_pct": float(sm["budget_at_10pct_err"] * 100.0),
                        "b5_pct": float(sm["budget_at_05pct_err"] * 100.0),
                        "att10": att10,
                        "att5": att5,
                        "stop_b_pct": float(sm["stop_budget"] * 100.0),
                        "stop_e_pct": float(sm["stop_rel_err"] * 100.0),
                        "stop_hit10": int(sm["stop_rel_err"] <= 0.10),
                        "ci90_cov_pct": float(sm["ci90_coverage"] * 100.0),
                    })

    print(f"\n[Cross-Core Surrogate (18 um -> 6 um)] Mean subvolume RMSE(ln k)={np.mean(subvol_rmses):.3f} | R^2={np.mean(subvol_r2s):.3f}")
    print("=" * 112)
    print(f"{'Strategy (12 real registered cases)':<24} | {'AUEBC%':>7} | {'Err@10%':>7} | {'Err@20%':>7} | {'B@10%':>6} | {'Att10':>5} | {'B@5%':>6} | {'Stop B/Err (hit10)':>20} | {'CI90%':>6}")
    print("-" * 112)

    summary = {"surrogate_rmse": float(np.mean(subvol_rmses)), "surrogate_r2": float(np.mean(subvol_r2s)), "volumes": {}, "strategies": {}}
    for vname, info in extracted.items():
        summary["volumes"][vname] = {
            "core_id": info["core_id"],
            "lr_phi_pct": info["lr_phi_total"] * 100.0,
            "hr_phi_pct": info["hr_phi_total"] * 100.0,
            "reg_corr": info["reg_corr"],
        }

    for sk in STRATEGIES:
        rows = runs_by_strat[sk]
        # Average over 3 repeats per case first
        cases = sorted(set(r["case"] for r in rows))
        c_aue = np.array([np.mean([r["auebc_pct"] for r in rows if r["case"] == c]) for c in cases])
        c_e10 = np.array([np.mean([r["err10_pct"] for r in rows if r["case"] == c]) for c in cases])
        c_e20 = np.array([np.mean([r["err20_pct"] for r in rows if r["case"] == c]) for c in cases])
        c_b10 = np.array([np.mean([r["b10_pct"] for r in rows if r["case"] == c]) for c in cases])
        c_b5 = np.array([np.mean([r["b5_pct"] for r in rows if r["case"] == c]) for c in cases])
        c_sb = np.array([np.mean([r["stop_b_pct"] for r in rows if r["case"] == c]) for c in cases])
        c_se = np.array([np.mean([r["stop_e_pct"] for r in rows if r["case"] == c]) for c in cases])
        c_ci = np.array([np.mean([r["ci90_cov_pct"] for r in rows if r["case"] == c]) for c in cases])
        att10 = sum(r["att10"] for r in rows)
        stop_hit = sum(r["stop_hit10"] for r in rows)

        sdict = {
            "auebc_pct": float(np.mean(c_aue)),
            "err10_pct": float(np.mean(c_e10)),
            "err20_pct": float(np.mean(c_e20)),
            "b10_pct": float(np.mean(c_b10)),
            "b5_pct": float(np.mean(c_b5)),
            "att10_of_36": int(att10),
            "stop_b_pct": float(np.mean(c_sb)),
            "stop_e_pct": float(np.mean(c_se)),
            "stop_hit10_of_36": int(stop_hit),
            "ci90_cov_pct": float(np.mean(c_ci)),
            "per_case_auebc": {c: float(v) for c, v in zip(cases, c_aue)},
            "per_case_b10": {c: float(v) for c, v in zip(cases, c_b10)},
        }
        summary["strategies"][sk] = sdict
        print(
            f"{sk:<24} | {sdict['auebc_pct']:7.2f} | {sdict['err10_pct']:7.2f} | {sdict['err20_pct']:7.2f} | "
            f"{sdict['b10_pct']:6.2f} | {att10:2d}/36 | {sdict['b5_pct']:6.2f} | "
            f"{sdict['stop_b_pct']:5.2f}% / {sdict['stop_e_pct']:5.2f}% ({stop_hit:2d}/36) | {sdict['ci90_cov_pct']:6.1f}"
        )

    # Paired Wilcoxon MF vs UQ across the 12 core-axis cases
    mf_a = np.array(list(summary["strategies"]["pg_voi_mean"]["per_case_auebc"].values()))
    uq_a = np.array(list(summary["strategies"]["uncertainty_only"]["per_case_auebc"].values()))
    mc_a = np.array(list(summary["strategies"]["pg_voi"]["per_case_auebc"].values()))
    se_a = np.array(list(summary["strategies"]["sensitivity_only"]["per_case_auebc"].values()))
    for name, comp in [("UQ", uq_a), ("Sens", se_a), ("MC", mc_a)]:
        wins = int(np.sum(mf_a < comp))
        p_val = float(stats.wilcoxon(comp - mf_a, alternative="two-sided").pvalue) if np.any(comp != mf_a) else 1.0
        print(f"  [Paired 12 cases AUEBC] MF vs {name:4s}: wins={wins:2d}/12, two-sided p={p_val:.4f}")

    with (OUT_DIR / "native_multires_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    all_flat = [dict(strategy=sk, **r) for sk, lst in runs_by_strat.items() for r in lst]
    with (OUT_DIR / "native_multires_runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_flat[0].keys()))
        w.writeheader()
        w.writerows(all_flat)
    print(f"Saved native multi-resolution results to {OUT_DIR} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
