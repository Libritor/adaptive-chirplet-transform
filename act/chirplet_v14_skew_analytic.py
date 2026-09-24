"""ACTv14Skew -- the skew-normal chirplet with a closed-form analytic gradient.

``ACTv13Skew`` introduced the smooth skew-normal envelope

    psi(t) = N * exp(-d^2 / (2 Dt^2)) * (1 + erf(a d / (sqrt(2) Dt)))
               * exp(i (2pi/L) (c d^2 + fc d)),      d = t - tc

but refined it with a *numerical* gradient (correct by construction, slow)
and built its dictionary over a skew grid (five times the symmetric
dictionary). Its own docstring names the two things that would make it a
flagship-grade engine: a closed-form analytic gradient with a Newton polish,
and the diagonal seeding that lets ``ACTv9Asym`` pay for a v7-sized
dictionary. v14 is exactly those two things, and nothing else:

* **Analytic gradient.** With ``s = a d / (sqrt(2) Dt)``, ``g = exp(-d^2/2Dt^2)``,
  ``tau = 1 + erf(s)`` and ``eps(s) = (2/sqrt(pi)) exp(-s^2)`` (the derivative
  of ``erf``), the envelope ``env = g tau`` has

      d env/d tc    = tau * g d/Dt^2   -  g eps a/(sqrt(2) Dt)
      d env/d logDt = tau * g d^2/Dt^2 -  g eps s
      d env/d skew  = g eps d/(sqrt(2) Dt)

  and the phase derivatives are the classical ones. The normalised atom's
  gradient follows the v5/v9 chain rule ``dpsi = (dA - psi dN)/N`` and the
  cost ``-|<psi, r>|`` the v9 formula. ``tests/test_chirplet_v14_skew_analytic.py``
  checks every component against central finite differences.
* **Newton polish** -- one Newton step on a finite-difference Hessian of
  the analytic gradient, accepted only if it lowers the cost (the v7/v9
  recipe, reused from ``chirplet_v9_asym``).
* **Diagonal seeding** (default on) -- the dictionary is built at
  ``skew = 0`` only, so it is the *symmetric* dictionary (v7-sized; the same
  1584 atoms as ``ACTv9Asym``'s diagonal seed); the analytic refine then
  moves ``skew`` off zero. *Seeded symmetric, refined skew.*

The atom is ``chirplet_v13_skew.skew_make_atom`` unchanged, so at ``skew == 0``
v14 is the classical Gaussian x quadratic chirplet (F0) bit-for-bit, and any
v13 decomposition is a valid v14 decomposition.

VALIDATION STATUS (2026-09-11, ``examples/muse_eeg_skew_replication.py``:
157 held-out consumer-EEG epochs, 18 Muse recordings, 3 participants, orders
8-32, paired Wilcoxon against the symmetric flagship F0; every engine on the
same real-signal OMP path). The gradient is exact (finite-difference gated in
the tests) and it is load-bearing: the SAME atom on the SAME 7920-atom
dictionary is 12-17% worse and 3.5-4.6x slower when refined numerically (v13,
after its refine fix) than analytically. Diagonal-seeded, the skew atom TIES
the asymmetric Gaussian ``ACTv9Asym`` at equal dictionary (|diff| < 0.8%,
p >= 0.18 at every order), so the synthetic-bank claim "skew beats asym at
matched parameter count" did NOT replicate at equal seeds. Seeding the skew
grid (``diagonal_seed=False``) is what wins: 6.5/8.4/8.7/9.0% lower error than
F0 at orders 8/16/24/32 (p < 1e-8, 72-92% of epochs improved), 3.0-5.2% lower
than the asymmetric atom seeded on ITS full width grid (p <= 0.015) at
0.86-0.90x that engine's wall time, and ~1.4x F0's. It passes five of the
six points of the discovery pipeline's held-out bar and fails the sixth (the
worst single epoch regressed 16.9% / 35.3% vs F0 at orders 16 / 24, over the
15% clause), so it is reported as an improvement, not certified as a bar win.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

from .chirplet_v3 import ChirpletAtomV3, DecompositionCertificate
from .chirplet_v9_asym import _asym_newton_candidate
from .chirplet_v13_skew import FD_EPS, SKEW_PARAM_NAMES, skew_make_atom

_N_PARAMS = 5
_TWO_OVER_SQRT_PI = 2.0 / np.sqrt(np.pi)
_SQRT2 = np.sqrt(2.0)


# ===========================================================================
# Atom + analytic gradient
# ===========================================================================
def skew_atom_and_grad(tc: float, fc: float, logDt: float, skew: float, c: float,
                       length: int):
    """Unit-norm skew-normal chirplet ``psi`` and ``d psi / d theta`` for
    ``theta = (tc, fc, logDt, skew, c)``, all complex128.

    Same clipping as ``skew_make_atom`` (``logDt`` to [-10, 10], ``skew`` to
    [-8, 8]); inside the refine bounds those clips are inactive, so the
    gradient is the true derivative of the atom the dictionary and the OMP
    fit use.
    """
    L = float(np.clip(logDt, -10.0, 10.0))
    Dt = max(float(np.exp(L)), 1e-6)
    a = float(np.clip(skew, -8.0, 8.0))
    t = np.arange(length, dtype=np.float64)
    d = t - float(tc)
    d2 = d * d
    inv_Dt = 1.0 / Dt
    inv_Dt2 = inv_Dt * inv_Dt

    g = np.exp(-0.5 * d2 * inv_Dt2)
    s = a * d * inv_Dt / _SQRT2
    tau = 1.0 + erf(s)
    eps = _TWO_OVER_SQRT_PI * np.exp(-s * s)          # d tau / d s
    env = g * tau

    twopi_L = 2.0 * np.pi / length
    phi = twopi_L * (c * d2 + fc * d)
    e_iphi = np.exp(1j * phi)
    A = env * e_iphi
    N = float(np.linalg.norm(env))
    if N < 1e-12:
        z = np.zeros(length, dtype=np.complex128)
        return z, z, z, z, z, z
    inv_N = 1.0 / N
    psi = A * inv_N

    # envelope derivatives
    dg_dtc = g * d * inv_Dt2
    dg_dL = g * d2 * inv_Dt2
    denv_dtc = tau * dg_dtc - g * eps * (a * inv_Dt / _SQRT2)
    denv_dL = tau * dg_dL - g * eps * s
    denv_da = g * eps * (d * inv_Dt / _SQRT2)
    # phase derivatives
    dphi_dtc = -twopi_L * (2.0 * c * d + fc)
    dphi_dfc = twopi_L * d
    dphi_dc = twopi_L * d2
    # dA = (d env + i env d phi) e^{i phi}
    dA_dtc = (denv_dtc + 1j * env * dphi_dtc) * e_iphi
    dA_dfc = (1j * env * dphi_dfc) * e_iphi
    dA_dL = denv_dL * e_iphi
    dA_da = denv_da * e_iphi
    dA_dc = (1j * env * dphi_dc) * e_iphi
    # dN = (env . d env) / N   (fc and c leave the envelope alone)
    dN_dtc = float(np.dot(env, denv_dtc)) * inv_N
    dN_dL = float(np.dot(env, denv_dL)) * inv_N
    dN_da = float(np.dot(env, denv_da)) * inv_N
    # dpsi = (dA - psi dN) / N
    d_tc = (dA_dtc - psi * dN_dtc) * inv_N
    d_fc = dA_dfc * inv_N
    d_L = (dA_dL - psi * dN_dL) * inv_N
    d_a = (dA_da - psi * dN_da) * inv_N
    d_c = dA_dc * inv_N
    return psi, d_tc, d_fc, d_L, d_a, d_c


def skew_cost_and_grad(params, residue, length):
    """Cost ``-|<psi, residue>|`` and its analytic 5-gradient (v9 chain):
    ``dC/dtheta_k = -Re( conj(Z/|Z|) * conj(dpsi_k) . residue )``."""
    psi, *grads = skew_atom_and_grad(*params, length=length)
    res = residue.astype(np.complex128, copy=False)
    Z = complex(psi.conj() @ res)
    abs_Z = abs(Z)
    if abs_Z < 1e-15:
        return 0.0, np.zeros(_N_PARAMS, dtype=np.float64)
    u = (Z / abs_Z).conjugate()
    grad = np.empty(_N_PARAMS, dtype=np.float64)
    for i, dpsi in enumerate(grads):
        grad[i] = -float(np.real(u * (dpsi.conj() @ res)))
    return -abs_Z, grad


# ===========================================================================
# ACTv14Skew -- v13's pipeline with the flagship engine
# ===========================================================================
class ACTv14Skew:
    """Skew-normal chirplet transform: analytic-gradient L-BFGS-B refine,
    Newton polish, cyclic backfit, and diagonal seeding.

    Knobs mirror ``ACTv9Asym``:
      analytic_grad -- analytic-gradient refine (else the v13 FD path)
      newton        -- post-hoc Newton polish (FD Hessian of the analytic
                       gradient, accepted only when it lowers the cost)
      backfit       -- cyclic coordinate-descent backfit pass(es)
      diagonal_seed -- build the dictionary at skew == 0 only (the symmetric
                       dictionary, v7-sized); the refine moves skew off zero
                       within +-2 skew-grid cells. Off, the dictionary is
                       v13's full skew grid.

    Grid ``*_info`` tuples are ``(start, stop, step)`` for ``numpy.arange``.
    """

    def __init__(
        self,
        length: int = 512,
        tc_info: tuple = (0, 512, 48),
        fc_info: tuple = (1.0, 80.0, 9.0),
        logDt_info: tuple = (1.5, 6.0, 1.2),
        skew_info: tuple = (-4.0, 4.01, 2.0),
        c_info: tuple = (-12.0, 12.0, 7.0),
        *,
        analytic_grad: bool = True,
        newton: bool = True,
        backfit: bool = True,
        backfit_passes: int = 2,
        refine_maxiter: int = 80,
        newton_max_step_cells: float = 0.5,
        diagonal_seed: bool = True,
        fd_eps: float | None = None,
    ) -> None:
        self.length = int(length)
        self.analytic_grad = analytic_grad
        # finite-difference step of the numerical path (analytic_grad=False); the library
        # default is chirplet_v13_skew.FD_EPS, the smallest step above the float32 floor
        self.fd_eps = float(FD_EPS if fd_eps is None else fd_eps)
        self.newton = newton
        self.backfit = backfit
        self.backfit_passes = backfit_passes
        self.refine_maxiter = refine_maxiter
        self.newton_max_step_cells = newton_max_step_cells
        self.diagonal_seed = diagonal_seed
        self._infos = (tc_info, fc_info, logDt_info, skew_info, c_info)
        self._grid_steps = tuple(float(info[2]) for info in self._infos)
        self._newton_attempts = 0
        self._newton_accepts = 0
        self.dict_atoms, self.dict_params = self._build_dictionary()
        self.dict_atoms_conj = np.ascontiguousarray(self.dict_atoms.conj())

    # ---- dictionary -------------------------------------------------------
    def _build_dictionary(self):
        tc_i, fc_i, L_i, a_i, c_i = self._infos
        grids = [np.arange(*tc_i), np.arange(*fc_i), np.arange(*L_i),
                 (np.zeros(1) if self.diagonal_seed else np.arange(*a_i)),
                 np.arange(*c_i)]
        mesh = np.meshgrid(*grids, indexing="ij")
        params = np.stack([m.ravel() for m in mesh], axis=1).astype(np.float64)
        atoms = np.empty((params.shape[0], self.length), dtype=np.complex64)
        for i in range(params.shape[0]):
            atoms[i] = skew_make_atom(*params[i], length=self.length)
        norms = np.linalg.norm(atoms, axis=1)
        keep = norms > 1e-12
        return atoms[keep], params[keep]

    # ---- search -----------------------------------------------------------
    def _search(self, residue):
        return int(np.argmax(np.abs(self.dict_atoms_conj @ residue)))

    # ---- refine bounds (seed +- 2 grid cells; hard clamps) ----------------
    def _bounds(self, seed):
        rad = [2.0 * s for s in self._grid_steps]
        return [
            (max(0.0, seed[0] - rad[0]), min(self.length - 1, seed[0] + rad[0])),
            (seed[1] - rad[1], seed[1] + rad[1]),
            (max(-10.0, seed[2] - rad[2]), min(10.0, seed[2] + rad[2])),
            (max(-8.0, seed[3] - rad[3]), min(8.0, seed[3] + rad[3])),
            (seed[4] - rad[4], seed[4] + rad[4]),
        ]

    # ---- refine: L-BFGS-B (analytic jac) + Newton polish ------------------
    def _refine(self, seed, residue):
        length = self.length
        res_c = residue.astype(np.complex128, copy=False)
        bounds = self._bounds(seed)
        if self.analytic_grad:
            def fg(p):
                return skew_cost_and_grad(p, res_c, length)
            out = minimize(fg, np.asarray(seed, dtype=np.float64), jac=True,
                           method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": self.refine_maxiter, "ftol": 1e-10})
        else:
            # the v13 numerical path, with its float64 cost and a finite-difference step
            # above the float32 atom's noise floor (see chirplet_v13_skew.FD_EPS)
            def cost(p):
                atom = skew_make_atom(*p, length=length).astype(np.complex128)
                return -abs(complex(atom.conj() @ res_c))
            out = minimize(cost, np.asarray(seed, dtype=np.float64),
                           method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": self.refine_maxiter, "ftol": 1e-10,
                                    "eps": self.fd_eps})
        params = np.asarray(out.x, dtype=np.float64)
        if self.newton:
            self._newton_attempts += 1
            cand = _asym_newton_candidate(
                params, lambda p: skew_cost_and_grad(p, res_c, length),
                self._grid_steps, max_step_cells=self.newton_max_step_cells)
            if cand is not None:
                lo = np.array([b[0] for b in bounds])
                hi = np.array([b[1] for b in bounds])
                cand = np.clip(cand, lo, hi)
                c_new, _ = skew_cost_and_grad(cand, res_c, length)
                c_old, _ = skew_cost_and_grad(params, res_c, length)
                if c_new < c_old:
                    params = cand
                    self._newton_accepts += 1
        return params

    def newton_acceptance_rate(self) -> float:
        return (self._newton_accepts / self._newton_attempts
                if self._newton_attempts else 0.0)

    # ---- real-signal OMP residual (Re,-Im basis; identical to v13) --------
    def _fit_residual(self, params_list, sig_real):
        if not params_list:
            return sig_real.copy()
        basis = []
        for p in params_list:
            atom = skew_make_atom(*p, length=self.length)
            re_atom = np.real(atom).astype(np.float64)
            im_atom = -np.imag(atom).astype(np.float64)
            re_n = np.linalg.norm(re_atom)
            if re_n > 1e-12:
                re_atom = re_atom / re_n
            im_atom = im_atom - float(np.dot(im_atom, re_atom)) * re_atom
            im_n = np.linalg.norm(im_atom)
            if im_n > 1e-12:
                im_atom = im_atom / im_n
            if re_n > 1e-12:
                basis.append(re_atom)
            if im_n > 1e-12:
                basis.append(im_atom)
        if not basis:
            return sig_real.copy()
        Phi = np.stack(basis, axis=1).astype(np.float64)
        coeffs, *_ = np.linalg.lstsq(Phi, sig_real, rcond=None)
        return sig_real - (Phi @ coeffs).astype(np.float64)

    # ---- transform (v13's loop, unchanged) --------------------------------
    def transform(self, signal, *, order=8, method="omp", emit_certificate=True):
        """Decompose ``signal`` into ``order`` skew-normal chirplet atoms.

        Returns ``(atoms, certificate)`` exactly as ``ACTv13Skew.transform``;
        the certificate's ``atom_form`` names the engine.
        """
        t0 = time.time()
        sig = signal.astype(np.complex64)
        sig_real = np.real(sig).astype(np.float64)
        signal_energy = float(np.real(np.linalg.norm(sig) ** 2))
        residue = sig.copy()
        residual_energies = [signal_energy]
        selected: list[np.ndarray] = []

        for _ in range(order):
            if np.linalg.norm(residue) < 1e-10:
                break
            seed = self.dict_params[self._search(residue)].copy()
            selected.append(self._refine(seed, residue))
            r_real = self._fit_residual(selected, sig_real)
            residue = r_real.astype(np.complex64)
            residual_energies.append(float(np.real(np.linalg.norm(residue) ** 2)))

        if self.backfit and selected:
            for _ in range(self.backfit_passes):
                improved = False
                for j in range(len(selected)):
                    others = selected[:j] + selected[j + 1:]
                    r_excl = self._fit_residual(others, sig_real)
                    new_p = self._refine(selected[j], r_excl.astype(np.complex64))
                    trial = others.copy()
                    trial.insert(j, new_p)
                    r_trial = self._fit_residual(trial, sig_real)
                    if np.linalg.norm(r_trial) < np.linalg.norm(residue) - 1e-12:
                        selected = trial
                        residue = r_trial.astype(np.complex64)
                        improved = True
                if not improved:
                    break

        r_real = self._fit_residual(selected, sig_real)
        final_residual = float(np.real(np.linalg.norm(r_real) ** 2))
        residual_energies.append(final_residual)
        recon_err = float(np.sqrt(final_residual)
                          / max(np.sqrt(signal_energy), 1e-12))

        atoms_out = [
            ChirpletAtomV3(tc=float(p[0]), fc=float(p[1]), logDt=float(p[2]),
                           c=float(p[4]), coeff_real=0.0, coeff_imag=0.0)
            for p in selected
        ]
        cert = None
        if emit_certificate:
            sig_hash = hashlib.sha256(
                signal.astype(np.float32).tobytes()).hexdigest()[:16]
            cert = DecompositionCertificate(
                signal_hash=sig_hash, signal_length=self.length,
                signal_energy=signal_energy, n_atoms=len(atoms_out),
                method="OMP",
                atom_form=("skew_gaussian_complex_analytic_diag"
                           if self.diagonal_seed else "skew_gaussian_complex_analytic"),
                atoms=[{k: float(v) for k, v in zip(SKEW_PARAM_NAMES, p)}
                       for p in selected],
                residual_energy_history=residual_energies,
                final_residual_energy=final_residual,
                reconstruction_error=recon_err,
                energy_explained_fraction=1.0 - final_residual
                / max(signal_energy, 1e-12),
                decomposition_wall_seconds=time.time() - t0,
                dictionary_size=self.dict_atoms.shape[0],
            )
        return atoms_out, cert


__all__ = ["ACTv14Skew", "skew_atom_and_grad", "skew_cost_and_grad"]
