"""Diagnose spatial heterogeneity, low-permeability layer structure, and captured 3D
reference flow sensitivity on the four physically registered Bentheimer sandstone pairs."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from run_native_multires_bentheimer import (
    VOLUMES,
    STRATEGIES,
    GRID_SHAPE,
    N_REPEATS,
    TOL_MAIN,
    extract_registered_volume,
    add_neighborhood_context,
)
from src.data_interface import RockSample
from src.physics_solver import MultiscaleDarcySolver3D
from src.surrogate import DeepEnsembleSurrogate
from src.active_characterization import ActiveCharacterizationEngine


def main() -> None:
    extracted = {}
    for vol_name, core_id in VOLUMES:
        info = extract_registered_volume(vol_name)
        info["core_id"] = core_id
        extracted[vol_name] = info

    solver = MultiscaleDarcySolver3D()
    print("=== VOLUME HETEROGENEITY & SLICE PROFILE (5x5x5 blocks) ===")
    for vol_name, core_id in VOLUMES:
        info = extracted[vol_name]
        kx = info["k_axes"][0]
        ky = info["k_axes"][1]
        kz = info["k_axes"][2]
        logk = np.log(np.maximum(kx, 1e-12))
        print(f"\n[{vol_name}] HR_phi={info['hr_phi_total']*100:.2f}% | LR_phi={info['lr_phi_total']*100:.2f}% | std(ln k_x)={np.std(logk):.3f} | min/med/max k_x={kx.min():.2f}/{np.median(kx):.1f}/{kx.max():.1f} mD")
        for ax_idx, ax_lbl in [(0, "X-slices"), (1, "Y-slices"), (2, "Z-slices")]:
            meds = [float(np.median(np.take(kx, s, axis=ax_idx))) for s in range(5)]
            gmeans = [float(np.exp(np.mean(np.log(np.maximum(np.take(kx, s, axis=ax_idx), 1e-12))))) for s in range(5)]
            print(f"  {ax_lbl} geom-mean k_x (mD): {[round(v, 1) for v in gmeans]} | median: {[round(v, 1) for v in meds]}")

    axis_specs = [("X", 0, (0, 1, 2)), ("Y", 1, (1, 0, 2)), ("Z", 2, (2, 1, 0))]
    all_cases = []
    ref_sens_map = {}
    for vol_name, core_id in VOLUMES:
        info = extracted[vol_name]
        for ax_name, ax_id, perm in axis_specs:
            fg_rot = np.transpose(info["feat_grid"], (*perm, 3))
            lp_rot = np.transpose(info["lr_phi"], perm)
            k_rot = np.transpose(info["k_axes"][ax_id], perm)
            res = solver.solve(k_rot, compute_sensitivity=True)
            s_ref = res.sensitivity_log.ravel()
            top13_share = float(np.sum(np.sort(s_ref)[-13:]))
            eff_n = float(1.0 / np.sum(s_ref ** 2))
            case_id = f"{vol_name}_{ax_name}"
            ref_sens_map[case_id] = (s_ref, top13_share, eff_n, k_rot.ravel())
            sample = RockSample(
                rock_id=case_id,
                grid_shape=GRID_SHAPE,
                lr_features=add_neighborhood_context(fg_rot),
                lr_porosity=lp_rot.ravel(),
                true_log_k=np.log(np.maximum(k_rot.ravel(), 1e-12)),
                scan_costs=np.ones(int(np.prod(GRID_SHAPE))),
                k_true=float(res.k_eff),
            )
            all_cases.append((core_id, sample))

    print("\n=== REFERENCE SENSITIVITY CONCENTRATION (Top-13 share & Effective #Blocks = 1/sum(S^2)) ===")
    for cid, (s_ref, t13, en, k_flat) in ref_sens_map.items():
        low_k_mask = k_flat < np.percentile(k_flat, 20)
        low_k_sens = float(np.sum(s_ref[low_k_mask]))
        print(f"  {cid:<16} | Top13 S_ref={t13*100:5.1f}% | N_eff={en:5.1f}/125 | Bottom-20% k blocks hold S_ref={low_k_sens*100:5.1f}%")

    # Replay exact models to measure captured S_ref in first 13 scans
    engine = ActiveCharacterizationEngine(
        solver=solver,
        mc_samples=12,
        use_spatial_gp=True,
        tol_log10_std=TOL_MAIN,
        obs_noise_var=1e-4,
        seed=2026,
    )
    cap_stats = {sk: {"Core1": [], "Core2": [], "Core2_Subvol2": [], "Core2_Subvol2_X": []} for sk in ["pg_voi_mean", "pg_voi", "uncertainty_only", "sensitivity_only", "porosity_greedy"]}
    lowk_hits = {sk: {"Core1": [], "Core2": [], "Core2_Subvol2": [], "Core2_Subvol2_X": []} for sk in cap_stats}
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
            s_ref, _, _, k_flat = ref_sens_map[test_rock.rock_id]
            low_k_mask = k_flat < np.percentile(k_flat, 20)
            for sk in cap_stats:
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
                        max_budget_fraction=0.104,  # 13 blocks
                        k_true=test_rock.k_true,
                        repeat_id=rep,
                    )
                    sel = [st.scanned_cell for st in r.steps[1:14] if st.scanned_cell is not None]
                    cap = float(np.sum(s_ref[sel]))
                    lkh = float(np.mean(low_k_mask[sel]))
                    cap_stats[sk][test_core].append(cap)
                    lowk_hits[sk][test_core].append(lkh)
                    if "Core2_Subvol2" in test_rock.rock_id:
                        cap_stats[sk]["Core2_Subvol2"].append(cap)
                        lowk_hits[sk]["Core2_Subvol2"].append(lkh)
                    if test_rock.rock_id == "Core2_Subvol2_X":
                        cap_stats[sk]["Core2_Subvol2_X"].append(cap)
                        lowk_hits[sk]["Core2_Subvol2_X"].append(lkh)

    print("\n=== CAPTURED 3D S_ref IN FIRST 13 SCANS (10.4% BUDGET) & BOTTOM-20% k SHARE ===")
    for sk in cap_stats:
        c1 = np.mean(cap_stats[sk]["Core1"]) * 100
        c2 = np.mean(cap_stats[sk]["Core2"]) * 100
        c2s2 = np.mean(cap_stats[sk]["Core2_Subvol2"]) * 100
        c2s2x = np.mean(cap_stats[sk]["Core2_Subvol2_X"]) * 100
        l1 = np.mean(lowk_hits[sk]["Core1"]) * 100
        l2 = np.mean(lowk_hits[sk]["Core2"]) * 100
        l2s2 = np.mean(lowk_hits[sk]["Core2_Subvol2"]) * 100
        l2s2x = np.mean(lowk_hits[sk]["Core2_Subvol2_X"]) * 100
        print(f"  {sk:<18} | Captured S_ref: C1={c1:5.1f}%, C2={c2:5.1f}%, C2S2={c2s2:5.1f}%, C2S2_X={c2s2x:5.1f}% | Low-k scans: C1={l1:4.1f}%, C2={l2:4.1f}%, C2S2={l2s2:4.1f}%, C2S2_X={l2s2x:4.1f}%")


if __name__ == "__main__":
    main()
