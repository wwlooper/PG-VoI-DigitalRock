"""
High-Resolution / Fine-Scale 3D Binary CT Sub-Volume Permeability Extractor.

Computes voxel-scale effective permeability k_local (in mD) for any 3D segmented
binary micro-CT sub-volume (1 = pore, 0 = solid matrix) using Distance-Transform
Hagen-Poiseuille heterogeneous Darcy FVM upscaling:
  - Resolved pore voxels receive local hydraulic conductance
        k_pore = ((max(r_edt, 0.5) * voxel_size_um)^2 / 8) * 1013.25  [mD],
    where 1 um^2 = 1013.25 mD and r_edt is the 3D Euclidean distance transform.
  - Unresolved microporous solid-matrix voxels receive a unified physical matrix
    permeability k_matrix_md (in mD), applied identically to both all-solid blocks
    and solid voxels within pore-containing blocks (zero unit inconsistency).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from scipy import ndimage

from .data_interface import load_real_ct_volume
from .physics_solver import MultiscaleDarcySolver3D


UM2_TO_MD = 1013.25  # 1 um^2 = 1.01325 Darcy = 1013.25 mD


def compute_hr_patch_permeability(
    binary_pore: np.ndarray,
    voxel_size_um: float = 48.0,
    k_matrix_md: float = 10.0,
    downsample_factor: int = 1,
    flow_axis: int = 0,
) -> float:
    """
    Compute effective permeability (in mD) along flow_axis in {0, 1, 2}
    of a single 3D binary micro-CT sub-volume (1/True = pore, 0/False = solid).

    Parameters
    ----------
    binary_pore : np.ndarray
        3D binary array (True/1 for pore space, False/0 for solid matrix).
    voxel_size_um : float
        Physical voxel edge length in micrometers.
    k_matrix_md : float
        Uniform microporous solid-matrix background permeability in mD,
        used consistently for all solid voxels and all-solid sub-volumes.
    downsample_factor : int
        Integer geometric-mean coarsening factor (>= 1) for fast FVM upscaling.
    flow_axis : int
        Macroscopic pressure-drop axis: 0 (X), 1 (Y), or 2 (Z).
    """
    pore = np.asarray(binary_pore) > 0
    if pore.ndim != 3:
        raise ValueError(f"Expected 3D binary array, got shape {pore.shape}")
    if k_matrix_md <= 0.0:
        raise ValueError(f"k_matrix_md must be positive, got {k_matrix_md}")

    # Consistent physical value for all-solid blocks (identical to solid voxels below)
    if not np.any(pore):
        return float(k_matrix_md)

    dist_vox = ndimage.distance_transform_edt(pore).astype(np.float64)
    k_pore_md = (((np.maximum(dist_vox, 0.5) * float(voxel_size_um)) ** 2) / 8.0) * UM2_TO_MD
    k_vox = np.where(pore, np.maximum(k_pore_md, k_matrix_md), float(k_matrix_md))

    if downsample_factor > 1:
        f = int(downsample_factor)
        nx, ny, nz = (s // f for s in k_vox.shape)
        cropped = k_vox[: nx * f, : ny * f, : nz * f]
        log_k = np.log(np.maximum(cropped, 1e-12))
        log_k = log_k.reshape(nx, f, ny, f, nz, f).mean(axis=(1, 3, 5))
        k_vox = np.exp(log_k)

    # Rotate requested flow_axis to axis 0 for the FVM solver
    if flow_axis == 1:
        k_vox = np.transpose(k_vox, (1, 0, 2))
    elif flow_axis == 2:
        k_vox = np.transpose(k_vox, (2, 1, 0))
    elif flow_axis != 0:
        raise ValueError(f"flow_axis must be 0, 1, or 2; got {flow_axis}")

    solver = MultiscaleDarcySolver3D(spacing=(1.0, 1.0, 1.0), k_min=1e-12)
    sol = solver.solve(k_vox, compute_sensitivity=False)
    return float(sol.k_eff)


def extract_hr_permeability_grid(
    hr_volume_path: str | Path,
    grid_shape: Tuple[int, int, int],
    output_npy_path: str | Path,
    voxel_size_um: float = 7.0,
    k_matrix_md: float = 10.0,
    pore_value: int = 0,
    downsample_factor: int = 2,
    raw_shape: Tuple[int, int, int] | None = None,
    raw_dtype: str = "uint8",
) -> np.ndarray:
    """
    Partition a full registered 3D segmented CT volume into grid_shape=(Nx, Ny, Nz)
    sub-volumes, compute local effective permeability k_i (in mD) for every block,
    and save the resulting 3D array to output_npy_path.
    """
    vol = load_real_ct_volume(hr_volume_path, raw_shape=raw_shape, raw_dtype=raw_dtype)
    nx, ny, nz = grid_shape
    vx, vy, vz = vol.shape
    bx, by, bz = vx // nx, vy // ny, vz // nz
    if min(bx, by, bz) < 4:
        raise ValueError(f"CT volume {vol.shape} too small for grid_shape {grid_shape}")

    k_grid = np.zeros(grid_shape, dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                patch = vol[
                    i * bx : (i + 1) * bx,
                    j * by : (j + 1) * by,
                    k * bz : (k + 1) * bz,
                ]
                binary_pore = patch == pore_value
                k_grid[i, j, k] = compute_hr_patch_permeability(
                    binary_pore=binary_pore,
                    voxel_size_um=voxel_size_um,
                    k_matrix_md=k_matrix_md,
                    downsample_factor=downsample_factor,
                )

    out_p = Path(output_npy_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, k_grid)
    return k_grid
