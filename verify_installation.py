"""Standalone quick verification of the PG-VoI core physics engine.

Runs without external micro-CT data in < 2 seconds to verify:
1. Exact discrete Darcy adjoint conservation (sum_i S_i = 1) and agreement with finite differences.
2. Flow-direction priority reversal in a 5x5x5 layered porous medium (R_perp = q^2 r^2, R_par = q^2 / r^2).
"""
from __future__ import annotations

import numpy as np
from src.physics_solver import MultiscaleDarcySolver3D


def main() -> None:
    solver = MultiscaleDarcySolver3D()

    # 1. Heterogeneous 3D random field adjoint exactness & unit conservation
    rng = np.random.default_rng(42)
    k_field = np.exp(rng.normal(loc=2.0, scale=1.2, size=(6, 5, 5)))
    sol = solver.solve(k_field, compute_sensitivity=True)
    sens = sol.sensitivity_log
    sum_err = abs(float(np.sum(sens)) - 1.0)

    # Check central finite difference on a sample block
    eps = 1e-6
    z = np.log(k_field)
    z_p, z_m = z.copy(), z.copy()
    z_p[2, 2, 2] += eps
    z_m[2, 2, 2] -= eps
    fd = (np.log(solver.solve(np.exp(z_p), False).k_eff) - np.log(solver.solve(np.exp(z_m), False).k_eff)) / (2 * eps)
    rel_fd_err = abs(fd - sens[2, 2, 2]) / abs(fd)

    print(f"[1] 3D Darcy Adjoint Check (6x5x5): K_eff={sol.k_eff:.4f} | |sum(S)-1|={sum_err:.2e} | Rel FD err={rel_fd_err:.2e}")
    assert sum_err < 1e-12
    assert rel_fd_err < 1e-6

    # 2. Layered porous medium flow-direction priority reversal (r=10, q=2)
    r, q = 10.0, 2.0
    k_b, k_l = 100.0, 100.0 / r
    sig_b, sig_l = 0.1, 0.1 * q

    # Normal to layer (middle X-slice is low-k)
    k_perp = np.full((5, 5, 5), k_b)
    k_perp[2, :, :] = k_l
    s_perp = solver.solve(k_perp, compute_sensitivity=True).sensitivity_log
    share_perp = float(np.sum(s_perp[2, :, :]))
    ratio_perp = float((s_perp[2, 2, 2] ** 2 * sig_l ** 2) / (s_perp[0, 2, 2] ** 2 * sig_b ** 2))

    # Parallel to layer (middle Y-slice is low-k, flow along X)
    k_par = np.full((5, 5, 5), k_b)
    k_par[:, 2, :] = k_l
    s_par = solver.solve(k_par, compute_sensitivity=True).sensitivity_log
    share_par = float(np.sum(s_par[:, 2, :]))
    ratio_par = float((s_par[2, 2, 2] ** 2 * sig_l ** 2) / (s_par[2, 0, 2] ** 2 * sig_b ** 2))

    print(f"[2] Layered Medium (r={r:.0f}, q={q:.0f}):")
    print(f"    Across layer  -> layer S share={share_perp*100:.2f}% (analytic {r/(r+4)*100:.2f}%), VoI ratio={ratio_perp:.2f} (analytic {q**2*r**2:.2f})")
    print(f"    Along layer   -> layer S share={share_par*100:.2f}% (analytic {1/(1+4*r)*100:.2f}%), VoI ratio={ratio_par:.4f} (analytic {q**2/r**2:.4f})")
    assert abs(ratio_perp - q**2 * r**2) < 1e-6
    assert abs(ratio_par - q**2 / r**2) < 1e-6
    print("All PG-VoI core physics checks passed.")


if __name__ == "__main__":
    main()
