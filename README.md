# PG-VoI: Physics-Informed Active Multiscale Learning for Digital Rock Permeability Estimation

Official reference implementation for:

> **Physics-informed active multiscale learning for digital rock permeability estimation under limited imaging budgets**  
> Wei Wu, Longyuan Wu

## Overview

`PG-VoI` (Physics-Guided Value of Information) is a closed-loop active characterization framework for estimating effective permeability in heterogeneous digital rocks under finite X-ray micro-CT imaging budgets. It integrates:

1. **Exact Discrete Darcy Adjoint (`src/physics_solver.py`)**: A 3D heterogeneous two-point flux finite-volume Darcy solver computing exact normalized log-permeability sensitivities $S_i = \partial \log K_{\mathrm{eff}} / \partial z_i \ge 0$ ($\sum_{i=1}^N S_i \equiv 1$) for all $N$ subvolumes from a single forward solve via the Envelope Theorem.
2. **Calibrated Residual Deep Ensemble & Spatial Gaussian Process (`src/surrogate.py`)**: A $\beta$-NLL residual deep ensemble with out-of-fold rock-level calibration coupled to a spatially and feature-correlated Gaussian process posterior.
3. **Physics-Guided Value-of-Information Acquisition & Adaptive Stopping (`src/active_characterization.py`)**: Cost-aware mean-field (`pg_voi_mean`) and Monte Carlo (`pg_voi`) acquisition rules grounded in two-sided nonlinear variance reduction bounds, together with posterior spread ($\mathrm{SD}_{10}$) adaptive stopping and strict cumulative cost caps.
4. **Local Micro-CT Permeability Extractor (`src/hr_permeability_extractor.py`)**: Distance-transform Hagen--Poiseuille Darcy FVM permeability extraction for revealed 3D micro-CT subvolumes.

## Repository Structure

```text
PG-VoI-DigitalRock/
├── src/
│   ├── __init__.py
│   ├── physics_solver.py              # 3D Darcy FVM & Envelope-Theorem exact discrete adjoint
│   ├── hr_permeability_extractor.py   # Subvolume 3D pore-space permeability solver
│   ├── surrogate.py                   # Calibrated residual deep ensemble & spatial GP conditioning
│   ├── active_characterization.py     # PG-VoI (MF/MC) & baseline acquisition/stopping engine
│   └── data_interface.py              # Data containers and synthetic/real benchmark loaders
├── experiments/
│   ├── onboard_project503.py          # Preprocessing for Digital Rocks Portal Project 503
│   ├── run_carbonate_benchmark.py     # 16-core carbonate LORO, cost-cap, noise, and Pareto suite
│   ├── run_train_size_sensitivity.py  # Controlled training-size sensitivity sweep (N_train = 2..12)
│   ├── run_native_multires_bentheimer.py # Physically registered 18 um -> 6 um Bentheimer validation
│   └── analyze_bentheimer_layer_mechanism.py # Spatial sensitivity & low-permeability band diagnostic
├── verify_installation.py             # Fast (< 2 s) standalone physics & layered-medium test
├── requirements.txt
└── LICENSE
```

## Installation & Quick Verification

```bash
pip install -r requirements.txt
python verify_installation.py
```

`verify_installation.py` runs without external datasets and verifies both unit sensitivity conservation ($|\sum_i S_i - 1| < 10^{-12}$, finite-difference agreement) and the analytical layered-medium flow-direction priority reversal ($R_\perp = q^2 r^2$, $R_\parallel = q^2/r^2$).

## Public Micro-CT Datasets

- **Brazilian Pre-Salt Carbonate Cores (16 cores)**: Download NetCDF micro-CT volumes from [Digital Rocks Portal Project 503](https://www.digitalrocksportal.org/projects/503) (Vidal et al., *Scientific Data*, 2024) and place them under `Data/project503/nc/`.
- **Physically Registered Multi-Resolution Bentheimer Sandstones (18 µm & 6 µm pairs)**: Download registered raw volumes from [Zenodo Record 5542624](https://zenodo.org/records/5542624) (Jackson et al., 2021) and place them under `Data/bentheimer_multires/`.

## Running Full Benchmarks

```bash
# 16-core Brazilian pre-salt carbonate benchmark
python experiments/run_carbonate_benchmark.py

# Controlled training-set size sweep
python experiments/run_train_size_sensitivity.py

# Native physically registered 18 um -> 6 um Bentheimer sandstone validation
python experiments/run_native_multires_bentheimer.py
python experiments/analyze_bentheimer_layer_mechanism.py
```

## License

This project is released under the MIT License. See `LICENSE` for details.

## Contact

Wei Wu — School of Mathematical Sciences, University of Electronic Science and Technology of China (`wuwei837037@163.com`).
