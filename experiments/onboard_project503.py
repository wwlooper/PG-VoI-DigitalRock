"""
Real Data Onboarding Script for Digital Rocks Portal Project 503
(Scientific Data 2024: Multi-resolution X-ray micro-CT images of Brazilian pre-salt carbonates,
 DOI: 10.17612/xr50-s717, https://www.digitalrocksportal.org/projects/503).

Usage:
  1. Download the registered LR and HR segmented/grayscale 3D volumes + lab permeability table
     into `data/project503/` with a `manifest.csv` containing columns:
       rock_id, lr_path, hr_subvol_k_npy, lab_permeability_md, nx, ny, nz
  2. Run:
       D:\Conda\envs\pytorch311\python.exe experiments\onboard_project503.py
  3. Performs strict Leave-One-Rock-Out (LORO) cross-validation across all 16 real carbonate rocks.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.active_characterization import ActiveCharacterizationEngine
from src.data_interface import RockSample, load_real_ct_volume, partition_ct_to_subvolumes
from src.physics_solver import MultiscaleDarcySolver3D
from src.surrogate import DeepEnsembleSurrogate


def load_project503_manifest(manifest_csv: Path) -> List[RockSample]:
    """Load real rock samples specified in manifest.csv."""
    samples: List[RockSample] = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grid_shape = (int(row["nx"]), int(row["ny"]), int(row["nz"]))
            lr_vol = load_real_ct_volume(manifest_csv.parent / row["lr_path"])
            lr_features, lr_porosity = partition_ct_to_subvolumes(lr_vol, grid_shape=grid_shape)

            # Local HR sub-volume permeability labels (precomputed via LBM/Stokes on HR patches)
            hr_k_3d = np.load(manifest_csv.parent / row["hr_subvol_k_npy"])
            true_log_k = np.log(np.maximum(hr_k_3d.ravel(), 1e-12))

            samples.append(
                RockSample(
                    rock_id=row["rock_id"],
                    grid_shape=grid_shape,
                    lr_features=lr_features,
                    lr_porosity=lr_porosity,
                    true_log_k=true_log_k,
                    scan_costs=np.ones(int(np.prod(grid_shape)), dtype=np.float64),
                    k_true=float(row["lab_permeability_md"]),
                )
            )
    return samples


def run_leave_one_rock_out(samples: List[RockSample]) -> None:
    """Strict Leave-One-Rock-Out validation preventing sub-volume data leakage."""
    solver = MultiscaleDarcySolver3D()
    engine = ActiveCharacterizationEngine(solver=solver, mc_samples=12)

    for i, test_rock in enumerate(samples):
        train_rocks = [r for j, r in enumerate(samples) if j != i]
        x_tr = np.concatenate([r.lr_features for r in train_rocks], axis=0)
        y_tr = np.concatenate([r.true_log_k for r in train_rocks], axis=0)

        surrogate = DeepEnsembleSurrogate(in_dim=x_tr.shape[1], n_members=5, seed=42 + i)
        surrogate.fit(x_tr, y_tr, epochs=150)

        prior_mu, prior_std, _, _ = surrogate.predict(test_rock.lr_features)
        res = engine.run(
            rock_id=test_rock.rock_id,
            grid_shape=test_rock.grid_shape,
            prior_mu=prior_mu,
            prior_std=prior_std,
            true_log_k=test_rock.true_log_k,
            lr_features=test_rock.lr_features,
            lr_porosity=test_rock.lr_porosity,
            scan_costs=test_rock.scan_costs,
            strategy="pg_voi",
            max_budget_fraction=0.35,
            k_true=test_rock.k_true,
        )
        m = res.summary_metrics()
        print(
            f"[LORO {i+1:02d}/{len(samples):02d}] {test_rock.rock_id} | "
            f"Err@10%={m['err_at_10pct']*100:.2f}% | Err@20%={m['err_at_20pct']*100:.2f}% | "
            f"Stop={m['stop_budget']*100:.1f}% (Err={m['stop_rel_err']*100:.2f}%)"
        )


def main() -> None:
    manifest_csv = PROJECT_ROOT / "data" / "project503" / "manifest.csv"
    if not manifest_csv.exists():
        print(f"[Info] Project 503 manifest not found at: {manifest_csv}")
        print("Next steps to run on real Brazilian pre-salt carbonate CT data:")
        print("  1. Download Project 503 from https://www.digitalrocksportal.org/projects/503 (DOI: 10.17612/xr50-s717)")
        print("  2. Place paired LR/HR volumes in data/project503/ and create manifest.csv")
        print("  3. Re-run this script for strict Leave-One-Rock-Out validation.")
        return

    samples = load_project503_manifest(manifest_csv)
    print(f"Loaded {len(samples)} real Project 503 carbonate rocks.")
    run_leave_one_rock_out(samples)


if __name__ == "__main__":
    main()
