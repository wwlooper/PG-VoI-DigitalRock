"""Controlled training-set size sensitivity study on fixed 16 real Project 503 cores
and fixed 6x5x5 grid (X-axis flow). Isolates training-set size N_train in {2, 4, 6, 8, 10, 12}
while holding test cores, 3 OOF calibration cores, grid, GP, and solver strictly fixed."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.surrogate import DeepEnsembleSurrogate
from src.physics_solver import MultiscaleDarcySolver3D
from src.active_characterization import ActiveCharacterizationEngine

CACHE_PATH = ROOT / "Data" / "project503" / "project503_subvol_cache_v2.npz"
OUT_DIR = ROOT / "Data" / "outputs" / "train_size_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_SIZES = [2, 4, 6, 8, 10, 12]
STRATEGIES = ["uncertainty_only", "sensitivity_only", "pg_voi_mean", "pg_voi"]
N_REPEATS = 3
TOL_MAIN = 0.055


def _run_fold_task(args: Tuple[int, int]) -> Dict:
    import torch
    torch.set_num_threads(1)

    n_train, idx = args
    samples = np.load(CACHE_PATH, allow_pickle=True)["samples"].tolist()
    test_rock = samples[idx]
    others = [s for j, s in enumerate(samples) if j != idx]
    cal_idx = {(idx + 1) % 15, (idx + 6) % 15, (idx + 11) % 15}
    fit_pool = [r for k, r in enumerate(others) if k not in cal_idx]
    val_r = [r for k, r in enumerate(others) if k in cal_idx]

    # Deterministic nested subset of size n_train preserving plug/sidewall mix via stride-permutation
    # Use deterministic permutation seeded by fold index so nested subsets are unbiased and strictly nested
    rng_sub = np.random.default_rng(5000 + idx)
    perm = rng_sub.permutation(len(fit_pool))
    fit_r = [fit_pool[p] for p in perm[:n_train]]

    sur = DeepEnsembleSurrogate(
        in_dim=test_rock.lr_features.shape[1],
        n_members=5,
        hidden_dim=64,
        lr=2.5e-3,
        seed=100 + idx,
        device="cpu",
    )
    sur.fit(
        np.concatenate([r.lr_features for r in fit_r]),
        np.concatenate([r.true_log_k for r in fit_r]),
        x_val=np.concatenate([r.lr_features for r in val_r]),
        y_val=np.concatenate([r.true_log_k for r in val_r]),
        epochs=130,
        batch_size=min(256, max(64, n_train * 150 // 4)),
    )
    pmu, pstd, epi, ale = sur.predict(test_rock.lr_features)

    rmse_sub = float(np.sqrt(np.mean((pmu - test_rock.true_log_k) ** 2)))
    r2_sub = float(
        1.0
        - np.sum((pmu - test_rock.true_log_k) ** 2)
        / (np.sum((test_rock.true_log_k - test_rock.true_log_k.mean()) ** 2) + 1e-12)
    )
    mean_pstd = float(np.mean(pstd))
    mean_epi = float(np.mean(epi))

    solver = MultiscaleDarcySolver3D()
    engine = ActiveCharacterizationEngine(
        solver=solver,
        mc_samples=12,
        use_spatial_gp=True,
        tol_log10_std=TOL_MAIN,
        obs_noise_var=1e-4,
        seed=2026,
    )

    strat_out = {}
    sd10_0_list = []
    for sk in STRATEGIES:
        rep_metrics = []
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
                max_budget_fraction=0.35,
                k_true=test_rock.k_true,
                repeat_id=rep,
            )
            sm = r.summary_metrics()
            # Check exact attainment of retrospective B@10%
            errs = [st.rel_err for st in r.steps]
            attained = 0
            for t_i in range(len(errs)):
                if errs[t_i] <= 0.10 and all(e <= 0.125 for e in errs[t_i:]):
                    attained = 1
                    break
            rep_metrics.append({
                "auebc_pct": float(sm["auebc_rel"] * 100.0),
                "b10_pct": float(sm["budget_at_10pct_err"] * 100.0),
                "err10_pct": float(sm["err_at_10pct"] * 100.0),
                "attained": attained,
                "sd10_0": float(r.steps[0].log10_std),
            })
            if sk == "pg_voi_mean":
                sd10_0_list.append(float(r.steps[0].log10_std))
        strat_out[sk] = rep_metrics

    return {
        "n_train": n_train,
        "core_idx": idx,
        "core": test_rock.rock_id,
        "rmse_sub": rmse_sub,
        "r2_sub": r2_sub,
        "mean_pstd": mean_pstd,
        "mean_epi": mean_epi,
        "calib_scale": float(sur.calib_scale),
        "sd10_0": float(np.mean(sd10_0_list)),
        "strategies": strat_out,
    }


def main() -> None:
    t0 = time.time()
    tasks = [(nt, idx) for nt in TRAIN_SIZES for idx in range(16)]
    print(f"Launching {len(tasks)} fold evaluations across N_train={TRAIN_SIZES}...", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_run_fold_task, tasks):
            results.append(res)
            if len(results) % 16 == 0:
                print(f"  Completed {len(results)}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    by_nt: Dict[int, List[Dict]] = {nt: [] for nt in TRAIN_SIZES}
    for r in results:
        by_nt[r["n_train"]].append(r)
    for nt in TRAIN_SIZES:
        by_nt[nt].sort(key=lambda x: x["core_idx"])

    summary_rows = []
    print("\n" + "=" * 116)
    print(f"{'N_tr':>4} | {'RMSE':>5} | {'pStd':>5} | {'SD10_0':>6} | {'UQ AUEBC':>8} | {'Sens AUEBC':>10} | {'MF AUEBC':>8} | {'MC AUEBC':>8} | {'MF B10':>6} | {'MC B10':>6} | {'MC<MF(AUE)':>10} | {'p_2s(AUE)':>9}")
    print("-" * 116)

    raw_rows = []
    for nt in TRAIN_SIZES:
        grp = by_nt[nt]
        rmse = float(np.mean([g["rmse_sub"] for g in grp]))
        r2 = float(np.mean([g["r2_sub"] for g in grp]))
        pstd = float(np.mean([g["mean_pstd"] for g in grp]))
        sd10 = float(np.mean([g["sd10_0"] for g in grp]))

        core_aue = {sk: np.array([np.mean([m["auebc_pct"] for m in g["strategies"][sk]]) for g in grp]) for sk in STRATEGIES}
        core_b10 = {sk: np.array([np.mean([m["b10_pct"] for m in g["strategies"][sk]]) for g in grp]) for sk in STRATEGIES}
        att_cnt = {sk: int(sum(m["attained"] for g in grp for m in g["strategies"][sk])) for sk in STRATEGIES}

        diff_aue = core_aue["pg_voi_mean"] - core_aue["pg_voi"]  # >0 means MC better than MF
        mc_wins_aue = int(np.sum(core_aue["pg_voi"] < core_aue["pg_voi_mean"]))
        p_aue = float(stats.wilcoxon(diff_aue, alternative="two-sided").pvalue) if np.any(diff_aue != 0) else 1.0

        diff_b10 = core_b10["pg_voi_mean"] - core_b10["pg_voi"]
        mc_wins_b10 = int(np.sum(core_b10["pg_voi"] < core_b10["pg_voi_mean"]))
        nz_b10 = diff_b10[diff_b10 != 0]
        p_b10 = float(stats.wilcoxon(nz_b10, alternative="two-sided").pvalue) if len(nz_b10) > 0 else 1.0

        row = {
            "n_train": nt,
            "subvol_rmse": rmse,
            "subvol_r2": r2,
            "mean_prior_std": pstd,
            "mean_sd10_0": sd10,
            "uq_auebc_pct": float(np.mean(core_aue["uncertainty_only"])),
            "sens_auebc_pct": float(np.mean(core_aue["sensitivity_only"])),
            "mf_auebc_pct": float(np.mean(core_aue["pg_voi_mean"])),
            "mc_auebc_pct": float(np.mean(core_aue["pg_voi"])),
            "mf_med_auebc_pct": float(np.median(core_aue["pg_voi_mean"])),
            "mc_med_auebc_pct": float(np.median(core_aue["pg_voi"])),
            "uq_b10_pct": float(np.mean(core_b10["uncertainty_only"])),
            "sens_b10_pct": float(np.mean(core_b10["sensitivity_only"])),
            "mf_b10_pct": float(np.mean(core_b10["pg_voi_mean"])),
            "mc_b10_pct": float(np.mean(core_b10["pg_voi"])),
            "mf_att_of_48": att_cnt["pg_voi_mean"],
            "mc_att_of_48": att_cnt["pg_voi"],
            "uq_att_of_48": att_cnt["uncertainty_only"],
            "mc_wins_aue_of_16": mc_wins_aue,
            "p_2s_aue_mc_vs_mf": p_aue,
            "mc_wins_b10_of_16": mc_wins_b10,
            "p_2s_b10_mc_vs_mf": p_b10,
        }
        summary_rows.append(row)
        print(
            f"{nt:4d} | {rmse:5.3f} | {pstd:5.3f} | {sd10:6.4f} | "
            f"{row['uq_auebc_pct']:8.2f} | {row['sens_auebc_pct']:10.2f} | "
            f"{row['mf_auebc_pct']:8.2f} | {row['mc_auebc_pct']:8.2f} | "
            f"{row['mf_b10_pct']:6.2f} | {row['mc_b10_pct']:6.2f} | "
            f"{mc_wins_aue:2d}/16      | {p_aue:9.4f}"
        )

        for g in grp:
            for sk in STRATEGIES:
                for rep_i, m in enumerate(g["strategies"][sk]):
                    raw_rows.append({
                        "n_train": nt, "core": g["core"], "strategy": sk, "repeat": rep_i,
                        **m, "rmse_sub": g["rmse_sub"], "mean_pstd": g["mean_pstd"],
                    })

    print("=" * 116)
    with (OUT_DIR / "train_size_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    with (OUT_DIR / "train_size_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (OUT_DIR / "train_size_runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)
    print(f"Saved outputs to {OUT_DIR} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
