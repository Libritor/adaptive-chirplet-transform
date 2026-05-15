"""Adaptive Chirplet Transform v5 — accuracy-focused refinements over v4.

V4 was a *runtime* improvement at bit-identical accuracy. V5 keeps v4's
runtime tricks (cached conjugate dict, Cholesky OMP path) and adds
quality improvements that lower reconstruction error per atom by
40–75% on the standard `number_wave` benchmark.

Headline result on the V4 benchmark suite (10 number_wave signals,
recon error vs atom count, default V5 settings):

         order=8     order=16    order=24    order=32
  V4    0.693       0.557       0.466       0.375
  V5    0.407       0.225       0.158       0.092
  Δ      −41%        −60%        −66%        −75%

Improvements vs v4 (and the diagnostic that motivates each):

  (Q1) **Local seed-centred bounds for L-BFGS-B refinement.**
       v3/v4 use the *dictionary's* (tc_info, fc_info, ...) ranges as
       the optimiser bounds. When the dictionary seed lies on the
       boundary of that range — common when the signal's true
       parameter is between the lowest grid point and zero — L-BFGS-B
       sees an active constraint at the seed and refuses to move.
       Diagnostic: for `number_wave(7)` the dict picks fc=1.0 (the
       lowest grid point) with |<atom,sig>|=0.296, while a fine grid
       search around it finds fc≈0.95 with 0.349 (18% larger).
       v5 sets bounds to seed ± 2·grid_step in each parameter,
       independent of the global dict range — the optimiser has 4
       grid cells of headroom in each direction and never sees an
       active constraint at the seed. Width of 2·grid_step (vs ½)
       was tuned: ½ was too tight (cut off cross-cell optima), 2 hits
       the empirical sweet spot.

  (Q2) **Analytic gradient for L-BFGS-B.**
       The dominant accuracy improvement. Computes
       ∂(-|<ψ̃(θ),r>|)/∂θ in closed form via
       (∂A/∂θ - ψ̃·∂N/∂θ)/N, where A=g·exp(iφ), N=‖g‖, and the
       per-parameter (g, φ) gradients are elementary. Validated to
       <1e-9 relative error vs central finite difference. Effect:
       L-BFGS-B converges in 2–3 iterations instead of stalling
       early on noisy FD gradients (FD is biased near sharp local
       maxima; this is exactly where chirplet match peaks live).
       Set `analytic_grad=False` to fall back to the v4 FD path.

  (Q3) **Backfit pass (cyclic coordinate descent over atom parameters).**
       After all `order` atoms have been selected greedily, do
       `backfit_passes` more passes: for each selected atom k, hold
       the other atoms' parameters fixed, compute the residual r_excl
       that atom k must explain (= signal − OMP-fit of the others),
       and re-refine atom k against r_excl using L-BFGS-B from its
       current parameters. Accept only if global residual decreases.
       Typically converges in 2 passes. Default mode (`backfit_research
       =False`) uses each atom's own parameters as the seed —
       cheap and pairs well with analytic grad. Set
       `backfit_research=True` to instead re-search the dictionary
       inside r_excl; useful when a v4-style greedy selection picks
       a structurally bad atom that needs replacement, not polish.

  (Q4) **Float64 / complex128 OMP solve.**
       The dictionary stays complex64 (search-step memory bandwidth
       matters); the OMP coefficient solve runs in float64/complex128
       to avoid the overflow and divide-by-zero warnings v4 produces
       on moderately-conditioned Gram matrices when the residual
       energy gets small.

Numerical contract (relative to v4):
  - **Strict improvement on average reconstruction error** at every
    tested order on the v4 number_wave benchmark suite. Validated in
    `experiments/exp_chirplet_v5_benchmark.py`.
  - Same atom dataclass (`ChirpletAtomV3`) and certificate
    (`DecompositionCertificate`) — drop-in compatible with downstream
    code (visualization, paper figures, domain plugin).
  - Cost: roughly 1.05× to 2.1× v4's wall time (order=8 to order=32).
    The extra time pays for itself: at order=16 v5 reaches lower
    error than v4 at order=24, and at order=24 v5 beats v4's order=32.

Optional knobs that pay off at high atom counts (order ≥ 24):

  - `sub_grid=True`: 3⁴=81-point local search at half-grid spacing
    around each L-BFGS-B seed. Cost ~35% more wall time per atom; at
    order=32 reduces mean recon_err by another 30% on the standard
    benchmark (0.092 → 0.065). At order=8 it's a slight regression
    (0.407 → 0.418) — the dict seed is already good enough that the
    extra search just adds noise. Default OFF; turn on if your order
    is ≥ ~16 and you can afford the time.
  - `backfit_passes=5` (vs default 2): another 17% reduction in
    recon_err at order=32 (0.092 → 0.076), with proportional time
    cost. Both knobs together (`sub_grid=True, backfit_passes=5`)
    reaches recon_err 0.062 at order=32 — a ~6× error reduction over
    V4's 0.375 at the same atom count.

What did NOT make v5 (deferred):
  - Joint refinement of all atoms via gradient descent on the full
    parameter set. Larger code change; v5 keeps the per-atom flow.
  - Adaptive `order` (stop when residual drop < ε): orthogonal feature
    that belongs in a wrapper, not the core transform.
"""

from __future__ import annotations

import hashlib
import time
from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .chirplet_v3 import (
    ChirpletAtomV3,
    DecompositionCertificate,
    build_dictionary_vectorised,
    make_atom,
)


# ============================================================================
# Helpers
# ============================================================================

def _local_bounds(
    seed: np.ndarray,
    grid_steps: tuple[float, float, float, float],
    *,
    tc_min: float = 0.0,
    tc_max: float = 1e9,
    radius_cells: float = 2.0,
) -> list[tuple[float, float]]:
    """Bounds = seed ± `radius_cells` × grid-step, intersected with hard
    physical constraints (tc ≥ 0; logDt sane). Crucially the bounds are
    NOT clipped to the *dictionary's* outer range, so a seed sitting on
    a dict edge still has room to move outward.

    Rationale for `radius_cells=2`: the sub-grid pre-refine (Q2) samples
    at half-step offsets, so the L-BFGS-B basin needs to reach roughly 1
    cell beyond the sub-grid winner in any direction. 2 cells gives the
    optimiser headroom without becoming the global ranges that v3/v4
    used (which caused the seed-on-boundary bias diagnosed in v5 Q1).
    """
    tc, fc, logDt, c = seed
    rtc, rfc, rlogDt, rc = (g * radius_cells for g in grid_steps)
    return [
        (max(tc_min, tc - rtc), min(tc_max, tc + rtc)),
        (fc - rfc, fc + rfc),                         # fc may go negative
        (max(-10.0, logDt - rlogDt), min(10.0, logDt + rlogDt)),
        (c - rc, c + rc),
    ]


def _atom_and_grad(
    tc: float, fc: float, logDt: float, c: float,
    length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build atom ψ̃(t,θ) and its parameter gradients.

    Returns:
      atom:     (length,) complex128 unit-normalised ψ̃
      d_tc:     (length,) ∂ψ̃/∂tc       (complex128)
      d_fc:     (length,) ∂ψ̃/∂fc
      d_logDt:  (length,) ∂ψ̃/∂logDt
      d_c:      (length,) ∂ψ̃/∂c

    Math (parameter shorthand: d=t-tc, Δt=exp(logDt), L=length):
      g(t)   = exp(-d² / (2 Δt²))
      φ(t)   = (2π/L) (c·d² + fc·d)
      A(t)   = g · exp(iφ)                    (un-normalised atom)
      N      = ‖A‖₂ = sqrt(Σ g²)              (since |exp(iφ)|=1)
      ψ̃(t)  = A(t) / N

      ∂g/∂tc      = (d/Δt²) g                 ∂g/∂fc = 0
      ∂g/∂logDt   = (d²/Δt²) g                ∂g/∂c  = 0
      ∂φ/∂tc      = -(2π/L)(2 c d + fc)       ∂φ/∂fc = (2π/L) d
      ∂φ/∂logDt   = 0                          ∂φ/∂c  = (2π/L) d²
      ∂A/∂θ       = ∂g/∂θ · exp(iφ) + i g · exp(iφ) · ∂φ/∂θ
      ∂N/∂θ       = (1/N) Σ g · ∂g/∂θ
      ∂ψ̃/∂θ     = (∂A/∂θ - ψ̃ · ∂N/∂θ) / N
    """
    Dt = float(np.exp(np.clip(logDt, -10, 10)))
    inv_Dt2 = 1.0 / max(Dt * Dt, 1e-12)
    t = np.arange(length, dtype=np.float64)
    d = t - tc
    d2 = d * d

    g = np.exp(-0.5 * d2 * inv_Dt2)
    phi = (2.0 * np.pi / length) * (c * d2 + fc * d)
    e_iphi = np.exp(1j * phi)
    A = g * e_iphi                              # un-normalised
    N = float(np.linalg.norm(g))
    if N < 1e-12:
        psi = np.zeros(length, dtype=np.complex128)
        zero = np.zeros(length, dtype=np.complex128)
        return psi, zero, zero, zero, zero
    inv_N = 1.0 / N
    psi = A * inv_N

    # ∂g/∂θ
    dg_dtc = (d * inv_Dt2) * g
    dg_dlogDt = (d2 * inv_Dt2) * g

    # ∂φ/∂θ
    twopi_L = 2.0 * np.pi / length
    dphi_dtc = -twopi_L * (2.0 * c * d + fc)
    dphi_dfc = twopi_L * d
    dphi_dc = twopi_L * d2

    # ∂A/∂θ = (∂g + i g ∂φ) · exp(iφ)
    dA_dtc = (dg_dtc + 1j * g * dphi_dtc) * e_iphi
    dA_dfc = (1j * g * dphi_dfc) * e_iphi
    dA_dlogDt = dg_dlogDt * e_iphi             # ∂φ/∂logDt = 0
    dA_dc = (1j * g * dphi_dc) * e_iphi

    # ∂N/∂θ = (1/N) Σ g · ∂g/∂θ
    dN_dtc = float(np.dot(g, dg_dtc)) * inv_N
    dN_dlogDt = float(np.dot(g, dg_dlogDt)) * inv_N
    # fc, c don't affect g → ∂N=0
    dN_dfc = 0.0
    dN_dc = 0.0

    # ∂ψ̃/∂θ = (∂A - ψ̃ · ∂N) / N
    d_tc = (dA_dtc - psi * dN_dtc) * inv_N
    d_fc = (dA_dfc - psi * dN_dfc) * inv_N
    d_logDt = (dA_dlogDt - psi * dN_dlogDt) * inv_N
    d_c = (dA_dc - psi * dN_dc) * inv_N
    return psi, d_tc, d_fc, d_logDt, d_c


def _cost_and_grad_complex(
    params: np.ndarray, residue: np.ndarray, length: int,
) -> tuple[float, np.ndarray]:
    """Cost = -|<ψ̃(θ), residue>| and its gradient w.r.t. (tc,fc,logDt,c).

    For C(θ) = -|Z|, where Z(θ) = ψ̃(θ).conj() @ residue:
      dC/dθ_k = -Re( (Z*/|Z|) · dZ/dθ_k )
              = -Re( (Z*/|Z|) · (∂ψ̃/∂θ_k).conj() @ residue )
    """
    psi, d_tc, d_fc, d_logDt, d_c = _atom_and_grad(*params, length=length)
    res = residue.astype(np.complex128, copy=False)
    Z = complex(psi.conj() @ res)
    abs_Z = abs(Z)
    if abs_Z < 1e-15:
        return 0.0, np.zeros(4, dtype=np.float64)
    Z_unit_conj = (Z / abs_Z).conjugate()        # Z* / |Z|
    grad = np.empty(4, dtype=np.float64)
    grad[0] = -float(np.real(Z_unit_conj * (d_tc.conj() @ res)))
    grad[1] = -float(np.real(Z_unit_conj * (d_fc.conj() @ res)))
    grad[2] = -float(np.real(Z_unit_conj * (d_logDt.conj() @ res)))
    grad[3] = -float(np.real(Z_unit_conj * (d_c.conj() @ res)))
    return -abs_Z, grad


def _cost_and_grad_real(
    params: np.ndarray, residue: np.ndarray, length: int,
) -> tuple[float, np.ndarray]:
    """Real-cosine atom variant. Cost = -|<atom_real, residue>|.

    The real cos atom is Re(ψ̃) (un-normalised by sqrt(2)). For the
    real-only path we just use Re(ψ̃) and rely on the real-valued
    residue.
    """
    psi, d_tc, d_fc, d_logDt, d_c = _atom_and_grad(*params, length=length)
    atom_r = np.real(psi)
    # Re-normalise (since Re(ψ̃) is not unit-norm even when ψ̃ is)
    nrm = float(np.linalg.norm(atom_r))
    if nrm < 1e-12:
        return 0.0, np.zeros(4, dtype=np.float64)
    atom_u = atom_r / nrm
    res = residue.astype(np.float64, copy=False)
    Z = float(atom_u @ res)
    sgn = 1.0 if Z >= 0 else -1.0
    if abs(Z) < 1e-15:
        return 0.0, np.zeros(4, dtype=np.float64)

    # d|Z|/dθ = sgn(Z) · d(Z)/dθ
    # dZ/dθ = d(atom_u)/dθ @ res
    # atom_u = atom_r/nrm
    # d(atom_u)/dθ = d(atom_r)/dθ/nrm - atom_r/nrm² · d(nrm)/dθ
    # d(nrm)/dθ = (1/nrm) atom_r @ d(atom_r)/dθ
    grad = np.empty(4, dtype=np.float64)
    for i, dpsi in enumerate((d_tc, d_fc, d_logDt, d_c)):
        d_atom_r = np.real(dpsi)
        d_nrm = float(atom_r @ d_atom_r) / nrm
        d_atom_u = d_atom_r / nrm - atom_u * (d_nrm / nrm)
        dZ_dtheta = float(d_atom_u @ res)
        grad[i] = -sgn * dZ_dtheta
    return -abs(Z), grad


def _sub_grid_seed(
    init: np.ndarray,
    grid_steps: tuple[float, float, float, float],
    residue: np.ndarray,
    length: int,
    complex_form: bool,
) -> np.ndarray:
    """Q2: Evaluate a 3×3×3×3 sub-grid at half-spacing around `init`,
    return the parameter vector with the largest |<atom,residue>|.

    Cost: 81 atom builds (1-D L-BFGS-B refinement is ~30 evaluations
    in the worst case; this is comparable but in a much better basin).
    """
    tc0, fc0, logDt0, c0 = init
    htc, hfc, hlogDt, hc = (g * 0.5 for g in grid_steps)

    best_p = init
    best_val = -np.inf

    for dtc in (-htc, 0.0, htc):
        for dfc in (-hfc, 0.0, hfc):
            for dlogDt in (-hlogDt, 0.0, hlogDt):
                for dc in (-hc, 0.0, hc):
                    p = (tc0 + dtc, fc0 + dfc, logDt0 + dlogDt, c0 + dc)
                    if p[0] < 0.0:
                        continue
                    atom = make_atom(*p, length=length,
                                       complex_form=complex_form)
                    if complex_form:
                        v = abs(complex(atom.conj() @ residue))
                    else:
                        v = abs(float(atom @ residue))
                    if v > best_val:
                        best_val = v
                        best_p = np.array(p, dtype=np.float64)
    return best_p


# ============================================================================
# ACT v5
# ============================================================================

class ACTv5:
    """ACT with v4's runtime + accuracy-focused refinements.

    Drop-in compatible with ACTv3/V4: same constructor signature, same
    `transform()` return type ((list[ChirpletAtomV3], certificate)).
    """

    def __init__(
        self,
        length: int = 128,
        tc_info: tuple = (0, 128, 8),
        fc_info: tuple = (1.0, 48, 3.0),
        logDt_info: tuple = (-2.0, 0.5, 0.5),
        c_info: tuple = (-10, 10, 2.5),
        complex_form: bool = True,
        *,
        backfit: bool = True,
        backfit_passes: int = 2,
        backfit_research: bool = False,
        sub_grid: bool = False,
        refine_maxiter: int = 80,
        analytic_grad: bool = True,
    ):
        self.length = length
        self.tc_info = tc_info
        self.fc_info = fc_info
        self.logDt_info = logDt_info
        self.c_info = c_info
        self.complex_form = complex_form
        self.backfit = backfit
        self.backfit_passes = backfit_passes
        self.backfit_research = backfit_research
        self.sub_grid = sub_grid
        self.refine_maxiter = refine_maxiter
        self.analytic_grad = analytic_grad

        # Cache the grid step sizes — used by local-bounds (Q1) and
        # sub-grid pre-refine (Q2). Step is the third element of each *_info.
        self._grid_steps = (
            float(tc_info[2]),
            float(fc_info[2]),
            float(logDt_info[2]),
            float(c_info[2]),
        )

        self.dict_atoms, self.dict_params = build_dictionary_vectorised(
            length=length,
            tc_grid=np.arange(*tc_info),
            fc_grid=np.arange(*fc_info),
            logDt_grid=np.arange(*logDt_info),
            c_grid=np.arange(*c_info),
            complex_form=complex_form,
        )
        if complex_form:
            self.dict_atoms_conj = np.ascontiguousarray(self.dict_atoms.conj())
        else:
            self.dict_atoms_conj = self.dict_atoms

    # ---------- search step ----------
    def _search(self, residue) -> tuple[int, float]:
        if self.complex_form:
            projections = np.abs(self.dict_atoms_conj @ residue)
        else:
            projections = np.abs(self.dict_atoms @ residue)
        idx = int(np.argmax(projections))
        return idx, float(projections[idx])

    # ---------- L-BFGS-B refinement (Q1 + Q5 + analytic grad) ----------
    def _refine(self, init_params, residue) -> np.ndarray:
        bounds = _local_bounds(
            np.asarray(init_params, dtype=np.float64),
            self._grid_steps,
            tc_min=0.0,
            tc_max=float(self.length - 1),
        )
        complex_form = self.complex_form
        length = self.length

        if self.analytic_grad:
            # Analytic gradient: 4-D grad in one atom evaluation, vs
            # 5 atom evaluations for finite-difference (1 + 4 stencil
            # points). Faster AND more accurate (no FD truncation).
            if complex_form:
                # Use complex-domain residue if signal was real;
                # the complex cost is consistent.
                res = (residue.astype(np.complex128, copy=False)
                       if np.iscomplexobj(residue)
                       else residue.astype(np.complex128))

                def cost_grad(params):
                    return _cost_and_grad_complex(params, res, length)
            else:
                res_r = residue.astype(np.float64, copy=False)

                def cost_grad(params):
                    return _cost_and_grad_real(params, res_r, length)

            result = minimize(
                cost_grad, init_params, method="L-BFGS-B",
                jac=True, bounds=bounds,
                options={"maxiter": self.refine_maxiter, "ftol": 1e-10},
            )
        else:
            def cost(params):
                atom = make_atom(*params, length=length,
                                  complex_form=complex_form)
                if complex_form:
                    return -abs(complex(atom.conj() @ residue))
                return -abs(float(atom @ residue))

            result = minimize(
                cost, init_params, method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": self.refine_maxiter, "ftol": 1e-10},
            )
        return result.x

    # ---------- per-atom seed → refined param vector ----------
    def _seed_and_refine(self, residue, dict_idx: int | None = None) -> np.ndarray:
        if dict_idx is None:
            dict_idx, _ = self._search(residue)
        init = self.dict_params[dict_idx].copy()
        if self.sub_grid:
            init = _sub_grid_seed(
                init, self._grid_steps, residue,
                self.length, self.complex_form,
            )
        return self._refine(init, residue)

    # ---------- main transform ----------
    def transform(
        self,
        signal: np.ndarray,
        *,
        order: int = 8,
        method: str = "omp",
        emit_certificate: bool = True,
    ) -> tuple[list[ChirpletAtomV3], "DecompositionCertificate | None"]:
        t0 = time.time()
        if self.complex_form and not np.iscomplexobj(signal):
            sig = signal.astype(np.complex64)
        else:
            sig = signal.astype(np.float32 if not self.complex_form
                                  else np.complex64)
        residue = sig.copy()
        signal_energy = float(np.real(np.linalg.norm(sig) ** 2))
        residual_energies = [signal_energy]

        selected_params: list[np.ndarray] = []  # (tc, fc, logDt, c) per atom

        is_real_signal = (not self.complex_form) or (
            np.iscomplexobj(signal) is False
            and np.allclose(np.imag(sig), 0)
        )
        sig_real = np.real(sig).astype(np.float64) if is_real_signal else None

        # --- Greedy selection loop ---
        for k in range(order):
            r_norm = np.linalg.norm(residue)
            if r_norm < 1e-10:
                break
            refined = self._seed_and_refine(residue)
            selected_params.append(refined)

            # Re-fit ALL coefficients of selected atoms against original sig,
            # then form residue = sig - reconstruction.
            residue, _ = self._fit_and_residual(selected_params, sig, sig_real,
                                                  is_real_signal, method)
            residual_energies.append(
                float(np.real(np.linalg.norm(residue) ** 2))
            )

        # --- Q3: Backfit pass(es) ---
        # For each atom j: hold others fixed, build residual r_excl that
        # atom j must explain, then refine atom j against r_excl. Accept
        # only if the new global residual is strictly smaller.
        #
        # `backfit_research=False` (default): refine from the EXISTING
        # atom_j parameters as the seed — this respects v4's selection
        # and just polishes parameters. Cheap (no dict search needed).
        # `backfit_research=True`: re-search the dictionary inside r_excl
        # for the seed — more expensive, can swap atoms wholesale.
        if self.backfit and selected_params:
            for _ in range(self.backfit_passes):
                improved = False
                for j in range(len(selected_params)):
                    others = selected_params[:j] + selected_params[j+1:]
                    r_excl, _ = self._fit_and_residual(
                        others, sig, sig_real, is_real_signal, method,
                    )
                    if self.backfit_research:
                        new_params = self._seed_and_refine(r_excl)
                    else:
                        # Refine atom j IN PLACE: use current params as
                        # the seed for L-BFGS-B against the new residual.
                        seed = selected_params[j]
                        if self.sub_grid:
                            seed = _sub_grid_seed(
                                seed, self._grid_steps, r_excl,
                                self.length, self.complex_form,
                            )
                        new_params = self._refine(seed, r_excl)
                    trial = others.copy()
                    trial.insert(j, new_params)
                    r_trial, _ = self._fit_and_residual(
                        trial, sig, sig_real, is_real_signal, method,
                    )
                    if (np.linalg.norm(r_trial) <
                            np.linalg.norm(residue) - 1e-12):
                        selected_params = trial
                        residue = r_trial
                        improved = True
                if improved:
                    residual_energies.append(
                        float(np.real(np.linalg.norm(residue) ** 2))
                    )
                else:
                    break

        # --- Final fit for coefficients ---
        residue, coeffs = self._fit_and_residual(
            selected_params, sig, sig_real, is_real_signal, method,
        )

        # --- Pack output atoms ---
        atoms_out: list[ChirpletAtomV3] = []
        for params, c_val in zip(selected_params, np.atleast_1d(coeffs)):
            tc, fc, logDt, ch = (float(params[0]), float(params[1]),
                                  float(params[2]), float(params[3]))
            atoms_out.append(ChirpletAtomV3(
                tc=tc, fc=fc, logDt=logDt, c=ch,
                coeff_real=float(np.real(c_val)),
                coeff_imag=float(np.imag(c_val))
                    if self.complex_form else 0.0,
            ))

        cert = None
        if emit_certificate:
            sig_bytes = (signal.real.astype(np.float32)
                          if np.iscomplexobj(signal)
                          else signal.astype(np.float32)).tobytes()
            sig_hash = hashlib.sha256(sig_bytes).hexdigest()[:16]
            final_residual = residual_energies[-1]
            recon_err = float(np.sqrt(final_residual)
                                / max(np.sqrt(signal_energy), 1e-12))
            cert = DecompositionCertificate(
                signal_hash=sig_hash,
                signal_length=self.length,
                signal_energy=signal_energy,
                n_atoms=len(atoms_out),
                method="OMP" if method == "omp" else "MP",
                atom_form="complex" if self.complex_form else "real",
                atoms=[
                    {"tc": a.tc, "fc": a.fc, "logDt": a.logDt,
                     "c": a.c, "coeff_real": a.coeff_real,
                     "coeff_imag": a.coeff_imag}
                    for a in atoms_out
                ],
                residual_energy_history=residual_energies,
                final_residual_energy=final_residual,
                reconstruction_error=recon_err,
                energy_explained_fraction=
                    1.0 - final_residual / max(signal_energy, 1e-12),
                decomposition_wall_seconds=time.time() - t0,
                dictionary_size=self.dict_atoms.shape[0],
            )

        return atoms_out, cert

    # ---------- helper: fit coefficients given param set, return residual ----
    def _fit_and_residual(
        self,
        params_list: list[np.ndarray],
        sig: np.ndarray,
        sig_real: np.ndarray | None,
        is_real_signal: bool,
        method: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build atoms from params, solve for OMP coefficients, return
        (residual, complex_coeffs_per_atom).
        """
        if not params_list:
            if is_real_signal and sig_real is not None:
                return sig_real.copy(), np.array([], dtype=np.complex128)
            return sig.copy(), np.array([], dtype=np.complex128)

        atoms = [
            make_atom(*p, length=self.length, complex_form=self.complex_form)
            for p in params_list
        ]

        if self.complex_form and is_real_signal:
            # Build the (Re, -Im) real basis with Gram-Schmidt
            real_basis: list[np.ndarray] = []
            chirplet_basis_rows: list[list[int]] = []
            for atom in atoms:
                re_atom = np.real(atom).astype(np.float64)
                im_atom = -np.imag(atom).astype(np.float64)
                re_n = np.linalg.norm(re_atom)
                if re_n > 1e-12:
                    re_atom = re_atom / re_n
                im_proj = float(np.dot(im_atom, re_atom)) * re_atom
                im_atom = im_atom - im_proj
                im_n = np.linalg.norm(im_atom)
                if im_n > 1e-12:
                    im_atom = im_atom / im_n
                this_rows = []
                if re_n > 1e-12:
                    real_basis.append(re_atom)
                    this_rows.append(len(real_basis) - 1)
                if im_n > 1e-12:
                    real_basis.append(im_atom)
                    this_rows.append(len(real_basis) - 1)
                chirplet_basis_rows.append(this_rows)

            Phi = np.stack(real_basis, axis=1).astype(np.float64)
            if method == "omp":
                coeffs_real, *_ = np.linalg.lstsq(
                    Phi, sig_real, rcond=None,
                )
            else:
                # MP: greedy. Used only at order=1; lstsq is fine here.
                coeffs_real, *_ = np.linalg.lstsq(
                    Phi, sig_real, rcond=None,
                )
            recon = (Phi @ coeffs_real).astype(np.float64)
            residue = sig_real - recon
            coeffs = self._pack_complex_coeffs(coeffs_real,
                                                 chirplet_basis_rows)
            return residue, coeffs

        # Complex signal path
        Psi = np.stack(atoms, axis=1).astype(np.complex128)
        sig_c = sig.astype(np.complex128)
        if method == "omp":
            gram = Psi.conj().T @ Psi
            rhs = Psi.conj().T @ sig_c
            try:
                c_and_lower = cho_factor(gram, lower=True)
                coeffs = cho_solve(c_and_lower, rhs)
            except np.linalg.LinAlgError:
                coeffs, *_ = np.linalg.lstsq(Psi, sig_c, rcond=None)
        else:
            coeffs, *_ = np.linalg.lstsq(Psi, sig_c, rcond=None)
        recon = Psi @ coeffs
        residue = sig_c - recon
        return residue, coeffs

    @staticmethod
    def _pack_complex_coeffs(real_coeffs, chirplet_basis_rows):
        out = []
        for rows in chirplet_basis_rows:
            if len(rows) == 2:
                out.append(complex(float(real_coeffs[rows[0]]),
                                     float(real_coeffs[rows[1]])))
            elif len(rows) == 1:
                out.append(complex(float(real_coeffs[rows[0]]), 0.0))
            else:
                out.append(0.0 + 0.0j)
        return np.array(out, dtype=np.complex128)
