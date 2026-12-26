"""Numerical counterexample to a proposed loop-stability sufficient condition.

The E-CoRe draft suggests that bounding the spectral norm of an injection
matrix W_inj below one is enough to control drift in the looped residual
stream.  That cannot hold in general: the loop Jacobian also contains the
residual path, the gated update, attention/FFN weights and their derivatives.
A bound on one factor of a product does not bound the product.

This script records two tiny, exact, reproducible examples.  It is a logical
audit, not an empirical claim about any published model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _rmsnorm(h: np.ndarray, gamma: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    return gamma * h / np.sqrt(np.mean(h**2) + eps)


def run_audit() -> dict:
    eps = 1e-6
    g = 0.5
    # ------------------------------------------------------------------
    # Example 1: linear loop, injection B has norm 0.5 < 1.
    # T(h) = (1-g) h + g (A h + B u), u = 0.5 e1.
    # ------------------------------------------------------------------
    A = np.diag([2.0, 0.2])
    B = 0.5 * np.eye(2)
    u = np.array([0.5, 0.0])
    J = (1.0 - g) * np.eye(2) + g * A
    h = np.zeros(2)
    norms = []
    for _ in range(20):
        h = (1.0 - g) * h + g * (A @ h + B @ u)
        norms.append(float(np.linalg.norm(h)))
    linear = {
        "gate_g": g,
        "gated_residual_scale_1_minus_g": 1.0 - g,
        "injection_B_spectral_norm": float(np.linalg.norm(B, 2)),
        "other_path_A_spectral_norm": float(np.linalg.norm(A, 2)),
        "loop_jacobian_eigenvalues": [
            float(x.real) for x in np.linalg.eigvals(J)
        ],
        "loop_jacobian_spectral_radius": float(
            max(abs(np.linalg.eigvals(J)))
        ),
        "bounded_forcing_norm": float(np.linalg.norm(B @ u)),
        "iteration_norms_first_5": norms[:5],
        "iteration_norms_last_5": norms[-5:],
        "note": (
            "With the same g and B, replacing A by 0.5*I gives "
            f"rho={float(max(abs(np.linalg.eigvals((1-g)*np.eye(2)+g*0.5*np.eye(2))))):.2f}; "
            "the bound must control the composed loop map, not just B."
        ),
        "contraction_if_A_is_0.5I": float(
            max(abs(np.linalg.eigvals((1 - g) * np.eye(2) + g * 0.5 * np.eye(2))))
        ),
    }

    # ------------------------------------------------------------------
    # Example 2: keep an RMSNorm inside F and use a finite-difference
    # Jacobian at h=(1,0).  A has a large tangent gain; RMSNorm does not
    # make the loop a contraction.
    # ------------------------------------------------------------------
    A2 = np.array([[0.0, 0.0], [0.0, 10.0]])
    B2 = 0.5 * np.eye(2)
    h0 = np.array([1.0, 0.0])

    def T(hv: np.ndarray) -> np.ndarray:
        return (1.0 - g) * hv + g * (A2 @ _rmsnorm(hv) + B2 @ np.zeros(2))

    jac = np.zeros((2, 2))
    for i in range(2):
        e = np.zeros(2)
        e[i] = eps
        jac[:, i] = (T(h0 + e) - T(h0 - e)) / (2 * eps)
    rms_example = {
        "gate_g": g,
        "injection_B_spectral_norm": float(np.linalg.norm(B2, 2)),
        "point": h0.tolist(),
        "finite_difference_jacobian": jac.tolist(),
        "jacobian_spectral_norm": float(np.linalg.norm(jac, 2)),
        "note": (
            "RMSNorm bounds the magnitude of its output but its tangent "
            "Jacobian and the following weights can still amplify tangent "
            "perturbations.  The 10 is an illustrative FFN/attention gain."
        ),
    }
    return {"linear_example": linear, "rmsnorm_example": rms_example}


def main() -> None:
    out = Path("results/spectral_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = run_audit()
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
