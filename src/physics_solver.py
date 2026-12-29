"""
3D Finite-Volume Heterogeneous Multiscale Permeability Solver
with Exact Discrete Adjoint Sensitivity (Envelope Theorem)
and Reusable 3D Porous Media Morphological Feature Extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


@dataclass
class FlowSolution:
    """Result of a 3D heterogeneous Darcy-Brinkman FVM solve."""

    k_eff: float
    pressure: np.ndarray  # shape (Nx, Ny, Nz)
    sensitivity_log: np.ndarray  # d(log K_eff) / d(log k_i), shape (Nx, Ny, Nz), sums to 1
    sensitivity_linear: np.ndarray  # d(K_eff) / d(k_i), shape (Nx, Ny, Nz)
    dissipation_energy: float


class MultiscaleDarcySolver3D:
    """
    3D Two-Point Flux Approximation (TPFA) Finite-Volume solver for
    steady-state incompressible single-phase flow:
        -div( (k(x) / mu) * grad(p) ) = 0
    with p = delta_p on inlet (axis=0, index=0), p = 0 on outlet (axis=0, index=Nx-1),
    and no-flow Neumann conditions on lateral boundaries.

    Computes exact discrete adjoint sensitivity d(log K_eff)/d(log k_i)
    directly from the forward pressure solution via the Envelope Theorem
    at O(N) extra cost (zero additional linear solves).
    """

    def __init__(
        self,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        viscosity: float = 1.0,
        delta_p: float = 1.0,
        k_min: float = 1e-12,
    ) -> None:
        self.dx, self.dy, self.dz = spacing
        self.mu = float(viscosity)
        self.delta_p = float(delta_p)
        self.k_min = float(k_min)

    def solve(self, k_field: np.ndarray, compute_sensitivity: bool = True) -> FlowSolution:
        """
        Solve for 3D pressure field, macroscopic effective permeability K_eff,
        and exact discrete adjoint sensitivity d(log K_eff) / d(log k_i).
        """
        k = np.asarray(k_field, dtype=np.float64)
        if k.ndim != 3:
            raise ValueError(f"Expected 3D k_field, got shape {k.shape}")
        k = np.maximum(k, self.k_min)
        nx, ny, nz = k.shape
        n_cells = nx * ny * nz

        dx, dy, dz = self.dx, self.dy, self.dz
        # Geometric factors A / d
        gx = (dy * dz) / dx
        gy = (dx * dz) / dy
        gz = (dx * dy) / dz

        cell_ids = np.arange(n_cells, dtype=np.int32).reshape(nx, ny, nz)

        rows = []
        cols = []
        vals = []
        diag = np.zeros(n_cells, dtype=np.float64)
        rhs = np.zeros(n_cells, dtype=np.float64)

        # Helper to add internal faces along an axis
        def add_internal_faces(
            id_a: np.ndarray,
            id_b: np.ndarray,
            k_a: np.ndarray,
            k_b: np.ndarray,
            geom: float,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            denom = k_a + k_b
            trans = (2.0 * k_a * k_b / denom) * (geom / self.mu)
            ia = id_a.ravel()
            ib = id_b.ravel()
            t = trans.ravel()

            rows.append(ia)
            cols.append(ib)
            vals.append(-t)

            rows.append(ib)
            cols.append(ia)
            vals.append(-t)

            np.add.at(diag, ia, t)
            np.add.at(diag, ib, t)
            return ia, ib, k_a.ravel(), k_b.ravel()

        # Internal X faces
        x_faces = None
        if nx > 1:
            x_faces = add_internal_faces(
                cell_ids[:-1, :, :], cell_ids[1:, :, :], k[:-1, :, :], k[1:, :, :], gx
            )

        # Internal Y faces
        y_faces = None
        if ny > 1:
            y_faces = add_internal_faces(
                cell_ids[:, :-1, :], cell_ids[:, 1:, :], k[:, :-1, :], k[:, 1:, :], gy
            )

        # Internal Z faces
        z_faces = None
        if nz > 1:
            z_faces = add_internal_faces(
                cell_ids[:, :, :-1], cell_ids[:, :, 1:], k[:, :, :-1], k[:, :, 1:], gz
            )

        # Inlet Dirichlet boundary (i = 0, half-cell distance dx/2)
        in_ids = cell_ids[0, :, :].ravel()
        k_in = k[0, :, :].ravel()
        t_in = (2.0 * k_in) * (gx / self.mu)
        np.add.at(diag, in_ids, t_in)
        np.add.at(rhs, in_ids, t_in * self.delta_p)

        # Outlet Dirichlet boundary (i = nx - 1, p = 0)
        out_ids = cell_ids[-1, :, :].ravel()
        k_out = k[-1, :, :].ravel()
        t_out = (2.0 * k_out) * (gx / self.mu)
        np.add.at(diag, out_ids, t_out)

        # Assemble sparse SPD matrix
        all_ids = np.arange(n_cells, dtype=np.int32)
        rows.append(all_ids)
        cols.append(all_ids)
        vals.append(diag)

        mat = sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_cells, n_cells),
        ).tocsc()

        p_flat = spsolve(mat, rhs)
        p = p_flat.reshape(nx, ny, nz)

        # Total viscous dissipation power E = sum_e T_e * (dp_e)^2 = Q * delta_p
        # Also equals sum_in T_in * (delta_p - p_in) * delta_p
        flux_in = np.sum(t_in * (self.delta_p - p_flat[in_ids]))
        energy = float(flux_in * self.delta_p)

        length_x = nx * dx
        area_yz = (ny * dy) * (nz * dz)
        scale_factor = (self.mu * length_x) / (area_yz * (self.delta_p ** 2))
        k_eff = float(scale_factor * energy)

        if not compute_sensitivity:
            zeros = np.zeros_like(k)
            return FlowSolution(
                k_eff=k_eff,
                pressure=p,
                sensitivity_log=zeros,
                sensitivity_linear=zeros,
                dissipation_energy=energy,
            )

        # Exact discrete adjoint derivative via Envelope Theorem:
        # dE / dk_a = sum_{e incident to a} (dT_e / dk_a) * (dp_e)^2
        dE_dk = np.zeros(n_cells, dtype=np.float64)

        def accumulate_face_sensitivity(
            faces: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
            geom: float,
        ) -> None:
            if faces is None:
                return
            ia, ib, ka, kb = faces
            dp2 = (p_flat[ia] - p_flat[ib]) ** 2
            denom2 = (ka + kb) ** 2
            coeff = (2.0 * geom / self.mu) * dp2 / denom2
            np.add.at(dE_dk, ia, coeff * (kb ** 2))
            np.add.at(dE_dk, ib, coeff * (ka ** 2))

        accumulate_face_sensitivity(x_faces, gx)
        accumulate_face_sensitivity(y_faces, gy)
        accumulate_face_sensitivity(z_faces, gz)

        # Boundary face derivatives: dT_bc / dk = 2 * gx / mu
        dt_bc_dk = 2.0 * gx / self.mu
        np.add.at(dE_dk, in_ids, dt_bc_dk * ((self.delta_p - p_flat[in_ids]) ** 2))
        np.add.at(dE_dk, out_ids, dt_bc_dk * (p_flat[out_ids] ** 2))

        dKeff_dk = (scale_factor * dE_dk).reshape(nx, ny, nz)
        sens_log = (k * dKeff_dk) / max(k_eff, 1e-30)

        return FlowSolution(
            k_eff=k_eff,
            pressure=p,
            sensitivity_log=sens_log,
            sensitivity_linear=dKeff_dk,
            dissipation_energy=energy,
        )

    def verify_adjoint_with_fd(
        self,
        k_field: np.ndarray,
        n_checks: int = 12,
        eps: float = 1e-6,
        seed: int = 42,
    ) -> float:
        """
        Verify exact discrete adjoint sensitivity against central finite differences
        in log-permeability space. Returns maximum relative error.
        """
        sol = self.solve(k_field, compute_sensitivity=True)
        rng = np.random.default_rng(seed)
        flat_k = np.asarray(k_field, dtype=np.float64).ravel()
        flat_s = sol.sensitivity_log.ravel()
        indices = rng.choice(flat_k.size, size=min(n_checks, flat_k.size), replace=False)

        max_rel_err = 0.0
        for idx in indices:
            k_plus = flat_k.copy()
            k_minus = flat_k.copy()
            k_plus[idx] = flat_k[idx] * np.exp(eps)
            k_minus[idx] = flat_k[idx] * np.exp(-eps)

            keff_p = self.solve(k_plus.reshape(k_field.shape), compute_sensitivity=False).k_eff
            keff_m = self.solve(k_minus.reshape(k_field.shape), compute_sensitivity=False).k_eff
            fd_grad = (np.log(keff_p) - np.log(keff_m)) / (2.0 * eps)

            denom = max(abs(fd_grad), abs(flat_s[idx]), 1e-12)
            rel_err = abs(flat_s[idx] - fd_grad) / denom
            max_rel_err = max(max_rel_err, float(rel_err))
        return max_rel_err


def extract_subvolume_morphology(binary_pore: np.ndarray) -> Dict[str, float]:
    """
    Reusable 3D porous media morphological & topological descriptor extractor
    (shared foundation for both digital rocks and porous membranes).

    Parameters
    ----------
    binary_pore : np.ndarray
        3D boolean/binary array where 1 (True) denotes pore space and 0 denotes solid.
    """
    pore = np.asarray(binary_pore) > 0
    if pore.ndim != 3:
        raise ValueError(f"Expected 3D binary array, got shape {pore.shape}")

    porosity = float(np.mean(pore))

    # Specific surface area proxy via 6-neighbor solid-pore interface transitions
    sx = np.mean(pore[:-1, :, :] != pore[1:, :, :]) if pore.shape[0] > 1 else 0.0
    sy = np.mean(pore[:, :-1, :] != pore[:, 1:, :]) if pore.shape[1] > 1 else 0.0
    sz = np.mean(pore[:, :, :-1] != pore[:, :, 1:]) if pore.shape[2] > 1 else 0.0
    specific_surface = float(sx + sy + sz)

    # Distance transform for pore-radius / throat proxy
    if porosity > 0.0 and porosity < 1.0:
        dist = ndimage.distance_transform_edt(pore)
        pore_dist = dist[pore]
        mean_radius = float(np.mean(pore_dist))
        p90_radius = float(np.percentile(pore_dist, 90))
    else:
        mean_radius = float(min(pore.shape) / 2.0) if porosity == 1.0 else 0.0
        p90_radius = mean_radius

    # Percolating (spanning) pore fraction along axis 0
    labeled, n_comp = ndimage.label(pore)
    if n_comp > 0:
        inlet_labels = set(np.unique(labeled[0, :, :])) - {0}
        outlet_labels = set(np.unique(labeled[-1, :, :])) - {0}
        spanning = inlet_labels.intersection(outlet_labels)
        if spanning:
            percolating_mask = np.isin(labeled, list(spanning))
            percolating_porosity = float(np.mean(percolating_mask))
        else:
            percolating_porosity = 0.0
    else:
        percolating_porosity = 0.0

    # Kozeny-Carman geometric proxy: phi^3 / (S_v^2 + eps)
    kc_proxy = float((porosity ** 3) / (specific_surface ** 2 + 1e-6))

    return {
        "porosity": porosity,
        "specific_surface": specific_surface,
        "mean_pore_radius": mean_radius,
        "p90_pore_radius": p90_radius,
        "percolating_porosity": percolating_porosity,
        "kozeny_carman_proxy": kc_proxy,
        "n_components": float(n_comp),
    }
