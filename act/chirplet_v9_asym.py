"""ACTv9-asym -- the asymmetric-Gaussian chirplet, promoted to flagship grade.

The FunSearch finale (`CHIRPLET_FAMILY_NOTES.md`). Stages A-D found that an
**asymmetric-Gaussian envelope** -- a Gaussian with separate left/right
widths -- reconstructs real EEG/EMG 3-7% better than Mann & Haykin's
symmetric Gaussian, but it was scored *without* the V5-V8 refinement
engine (FD-refined L-BFGS-B, no Newton polish) and with an oversized
5-D dictionary that inflated its wall time.

This module removes both handicaps. The asymmetric atom

    psi(t) = N * exp(-d^2 / (2 Dt(d)^2)) * exp(i*(2pi/L)*(c*d^2 + fc*d))
    d = t - tc,   Dt(d) = Dt_l for d < 0 else Dt_r

gets a **closed-form analytic gradient** (so L-BFGS-B converges from a
coarse seed -- the dictionary collapses, fixing the wall time) and a
**Newton polish** (numerical Hessian of the analytic gradient, the
dimension-generic V7 recipe). `ACTv9Asym` is therefore an
ACTv7/ACTv8-grade transform for the 5-parameter asymmetric family,
letting the asymmetric advantage be measured on equal engine footing
with `ACTv8` (`experiments/exp_chirplet_v9_asym_vs_v8.py`).

Parameter order throughout: (tc, fc, logDt_l, logDt_r, c).
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
from scipy.optimize import minimize

from .chirplet_v3 import ChirpletAtomV3, DecompositionCertificate

ASYM_PARAM_NAMES = ("tc", "fc", "logDt_l", "logDt_r", "c")
_N_PARAMS = 5


# ===========================================================================
# Atom + analytic gradient
# ===========================================================================
def asym_make_atom(
    tc: float, fc: float, logDt_l: float, logDt_r: float, c: float,
    *, length: int, complex_form: bool = True,
) -> np.ndarray:
    """Unit-norm asymmetric-Gaussian x quadratic-phase chirplet atom."""
    Dt_l = float(np.exp(np.clip(logDt_l, -10, 10)))
    Dt_r = float(np.exp(np.clip(logDt_r, -10, 10)))
    inv_Dtl2 = 1.0 / max(Dt_l * Dt_l, 1e-12)
    inv_Dtr2 = 1.0 / max(Dt_r * Dt_r, 1e-12)
    t = np.arange(length, dtype=np.float64)
    d = t - tc
    inv_Dt2 = np.where(d < 0.0, inv_Dtl2, inv_Dtr2)
    g = np.exp(-0.5 * d * d * inv_Dt2)
    phase = 2.0 * np.pi * (c * d * d + fc * d) / length
    atom = g * (np.exp(1j * phase) if complex_form else np.cos(phase))
    nrm = np.linalg.norm(atom)
    if nrm > 1e-12:
        atom = atom / nrm
    return atom.astype(np.complex64 if complex_form else np.float32)


def _asym_atom_and_grad(
    tc: float, fc: float, logDt_l: float, logDt_r: float, c: float,
    length: int,
):
    """Atom psi and its 5 parameter gradients (complex128).

    Mirrors `chirplet_v5._atom_and_grad` with a piecewise-Gaussian
    envelope: Dt(d) switches at d=0, so logDt_l affects only the d<0
    half and logDt_r only the d>=0 half. The switch is a measure-zero
    boundary -- gradients hold away from d=0, which L-BFGS-B tolerates.
    """
    Dt_l = float(np.exp(np.clip(logDt_l, -10, 10)))
    Dt_r = float(np.exp(np.clip(logDt_r, -10, 10)))
    inv_Dtl2 = 1.0 / max(Dt_l * Dt_l, 1e-12)
    inv_Dtr2 = 1.0 / max(Dt_r * Dt_r, 1e-12)
    t = np.arange(length, dtype=np.float64)
    d = t - tc
    d2 = d * d
    left = d < 0.0
    inv_Dt2 = np.where(left, inv_Dtl2, inv_Dtr2)

    g = np.exp(-0.5 * d2 * inv_Dt2)
    twopi_L = 2.0 * np.pi / length
    phi = twopi_L * (c * d2 + fc * d)
    e_iphi = np.exp(1j * phi)
    A = g * e_iphi
    N = float(np.linalg.norm(g))
    if N < 1e-12:
        z = np.zeros(length, dtype=np.complex128)
        return z, z, z, z, z, z
    inv_N = 1.0 / N
    psi = A * inv_N

    # envelope derivatives
    dg_dtc = (d * inv_Dt2) * g
    dg_dlogDt_l = np.where(left, (d2 * inv_Dtl2) * g, 0.0)
    dg_dlogDt_r = np.where(left, 0.0, (d2 * inv_Dtr2) * g)
    # phase derivatives
    dphi_dtc = -twopi_L * (2.0 * c * d + fc)
    dphi_dfc = twopi_L * d
    dphi_dc = twopi_L * d2
    # dA = (dg + i g dphi) e^{iphi}
    dA_dtc = (dg_dtc + 1j * g * dphi_dtc) * e_iphi
    dA_dfc = (1j * g * dphi_dfc) * e_iphi
    dA_dlogDt_l = dg_dlogDt_l * e_iphi
    dA_dlogDt_r = dg_dlogDt_r * e_iphi
    dA_dc = (1j * g * dphi_dc) * e_iphi
    # dN = (1/N) sum g dg   (fc, c leave g unchanged -> dN = 0)
    dN_dtc = float(np.dot(g, dg_dtc)) * inv_N
    dN_dlogDt_l = float(np.dot(g, dg_dlogDt_l)) * inv_N
    dN_dlogDt_r = float(np.dot(g, dg_dlogDt_r)) * inv_N
    # dpsi = (dA - psi dN) / N
    d_tc = (dA_dtc - psi * dN_dtc) * inv_N
    d_fc = dA_dfc * inv_N
    d_logDt_l = (dA_dlogDt_l - psi * dN_dlogDt_l) * inv_N
    d_logDt_r = (dA_dlogDt_r - psi * dN_dlogDt_r) * inv_N
    d_c = dA_dc * inv_N
    return psi, d_tc, d_fc, d_logDt_l, d_logDt_r, d_c


def _asym_cost_and_grad(params, residue, length):
    """Cost = -|<psi, residue>| and its analytic gradient (5-vector).

    Same chain as `chirplet_v5._cost_and_grad_complex`:
      dC/dtheta_k = -Re( (Z*/|Z|) * (dpsi/dtheta_k).conj() @ residue ).
    """
    psi, *grads = _asym_atom_and_grad(*params, length=length)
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


def _asym_numerical_hessian(grad_fn, params, eps=1e-4):
    """Symmetrised forward-difference Hessian (dimension-generic, V7 recipe)."""
    n = params.shape[0]
    H = np.empty((n, n), dtype=np.float64)
    _, g0 = grad_fn(params)
    for j in range(n):
        pp = params.copy()
        pp[j] += eps
        _, gp = grad_fn(pp)
        H[:, j] = (gp - g0) / eps
    return 0.5 * (H + H.T)


def _asym_newton_candidate(params, grad_fn, grid_steps, *, eps=1e-4,
                           max_step_cells=0.5):
    """One Newton step (5-param generalisation of `chirplet_v7._newton_candidate`)."""
    cost0, grad0 = grad_fn(params)
    if abs(cost0) < 1e-15:
        return None
    H = _asym_numerical_hessian(grad_fn, params, eps=eps)
    H_reg = H + 1e-8 * np.eye(_N_PARAMS)
    cond = float(np.linalg.cond(H_reg))
    if not np.isfinite(cond) or cond > 1e8:
        return None
    try:
        delta = np.linalg.solve(H_reg, grad0)
    except np.linalg.LinAlgError:
        return None
    max_steps = np.array([g * max_step_cells for g in grid_steps],
                         dtype=np.float64)
    too_big = np.abs(delta) > max_steps
    if np.any(too_big):
        delta = delta * float(np.min(max_steps[too_big]
                                     / np.abs(delta[too_big])))
    new_params = params - delta
    cost_new, _ = grad_fn(new_params)
    return new_params if cost_new <= cost0 else None


# ===========================================================================
# ACTv9Asym -- flagship-grade transform for the asymmetric-Gaussian family
# ===========================================================================
class ACTv9Asym:
    """Asymmetric-Gaussian chirplet transform with the V5-V8 refinement engine.

    Knobs mirror the ACTv5/v7 series:
      analytic_grad -- analytic-gradient L-BFGS-B refine (else FD)
      newton        -- post-hoc Newton polish (V7-style numerical Hessian)
      backfit       -- cyclic coordinate-descent backfit pass(es)
      diagonal_seed -- build the dictionary on logDt_l == logDt_r only
                       (symmetric-Gaussian seeds); the analytic-gradient
                       refine then splits the two widths apart. This
                       collapses the 5-D dictionary to F0's 4-D size, so
                       wall time falls to ~F0's while keeping most of the
                       asymmetric accuracy -- the optimisation that makes
                       ACTv9Asym competitive on cost, not just accuracy.
    """

    def __init__(
        self,
        length: int = 512,
        tc_info: tuple = (0, 512, 48),
        fc_info: tuple = (1.0, 80.0, 9.0),
        logDt_l_info: tuple = (1.5, 6.0, 1.2),
        logDt_r_info: tuple = (1.5, 6.0, 1.2),
        c_info: tuple = (-12.0, 12.0, 7.0),
        *,
        analytic_grad: bool = True,
        newton: bool = True,
        backfit: bool = True,
        backfit_passes: int = 2,
        refine_maxiter: int = 80,
        newton_max_step_cells: float = 0.5,
        diagonal_seed: bool = False,
    ) -> None:
        self.length = int(length)
        self.analytic_grad = analytic_grad
        self.newton = newton
        self.backfit = backfit
        self.backfit_passes = backfit_passes
        self.refine_maxiter = refine_maxiter
        self.newton_max_step_cells = newton_max_step_cells
        self.diagonal_seed = diagonal_seed
        self._infos = (tc_info, fc_info, logDt_l_info, logDt_r_info, c_info)
        self._grid_steps = tuple(float(info[2]) for info in self._infos)
        self._newton_attempts = 0
        self._newton_accepts = 0
        self.dict_atoms, self.dict_params = self._build_dictionary()
        self.dict_atoms_conj = np.ascontiguousarray(self.dict_atoms.conj())

    # ---- dictionary -------------------------------------------------------
    def _build_dictionary(self):
        if self.diagonal_seed:
            # symmetric seeds (logDt_l == logDt_r); the analytic-gradient
            # refine splits the two widths. Dictionary collapses to F0's
            # 4-D size -- logDt_r_info is unused here.
            tc_g, fc_g, logDt_g, c_g = (
                np.arange(*self._infos[i]) for i in (0, 1, 2, 4))
            mesh = np.meshgrid(tc_g, fc_g, logDt_g, c_g, indexing="ij")
            tc_f, fc_f, logDt_f, c_f = (m.ravel() for m in mesh)
            params = np.stack([tc_f, fc_f, logDt_f, logDt_f, c_f],
                              axis=1).astype(np.float64)
        else:
            grids = [np.arange(*info) for info in self._infos]
            mesh = np.meshgrid(*grids, indexing="ij")
            params = np.stack([m.ravel() for m in mesh],
                              axis=1).astype(np.float64)
        atoms = np.empty((params.shape[0], self.length), dtype=np.complex64)
        for i in range(params.shape[0]):
            atoms[i] = asym_make_atom(*params[i], length=self.length)
        norms = np.linalg.norm(atoms, axis=1)
        keep = norms > 1e-12
        return atoms[keep], params[keep]

    # ---- search -----------------------------------------------------------
    def _search(self, residue):
        return int(np.argmax(np.abs(self.dict_atoms_conj @ residue)))

    # ---- refine bounds (seed +- 2 grid cells, hard logDt clamp) -----------
    def _bounds(self, seed):
        rad = [2.0 * s for s in self._grid_steps]
        return [
            (max(0.0, seed[0] - rad[0]), min(self.length - 1, seed[0] + rad[0])),
            (seed[1] - rad[1], seed[1] + rad[1]),
            (max(-10.0, seed[2] - rad[2]), min(10.0, seed[2] + rad[2])),
            (max(-10.0, seed[3] - rad[3]), min(10.0, seed[3] + rad[3])),
            (seed[4] - rad[4], seed[4] + rad[4]),
        ]

    # ---- L-BFGS-B refine --------------------------------------------------
    def _refine(self, init, residue):
        length = self.length
        if self.analytic_grad:
            res = (residue.astype(np.complex128, copy=False)
                   if np.iscomplexobj(residue)
                   else residue.astype(np.complex128))

            def cost_grad(p):
                return _asym_cost_and_grad(p, res, length)

            result = minimize(cost_grad, init, method="L-BFGS-B", jac=True,
                              bounds=self._bounds(init),
                              options={"maxiter": self.refine_maxiter,
                                       "ftol": 1e-10})
        else:
            def cost(p):
                atom = asym_make_atom(*p, length=length)
                return -abs(complex(atom.conj() @ residue))

            result = minimize(cost, init, method="L-BFGS-B",
                              bounds=self._bounds(init),
                              options={"maxiter": self.refine_maxiter,
                                       "ftol": 1e-10})
        return result.x

    # ---- OMP coefficient solve (real-signal (Re,-Im) basis; cf. ACTv5) ----
    def _fit_residual(self, params_list, sig_real):
        if not params_list:
            return sig_real.copy()
        basis = []
        for p in params_list:
            atom = asym_make_atom(*p, length=self.length)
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

    # ---- transform --------------------------------------------------------
    def transform(self, signal, *, order=8, method="omp",
                  emit_certificate=True):
        t0 = time.time()
        sig = signal.astype(np.complex64)
        sig_real = np.real(sig).astype(np.float64)
        signal_energy = float(np.real(np.linalg.norm(sig) ** 2))
        residue = sig.copy()
        residual_energies = [signal_energy]
        selected: list[np.ndarray] = []

        # greedy selection
        for _ in range(order):
            if np.linalg.norm(residue) < 1e-10:
                break
            seed = self.dict_params[self._search(residue)].copy()
            selected.append(self._refine(seed, residue))
            residue = self._fit_residual(selected, sig_real)
            residual_energies.append(float(np.real(np.linalg.norm(residue) ** 2)))

        # backfit
        if self.backfit and selected:
            for _ in range(self.backfit_passes):
                improved = False
                for j in range(len(selected)):
                    others = selected[:j] + selected[j + 1:]
                    r_excl = self._fit_residual(others, sig_real)
                    new_p = self._refine(selected[j], r_excl)
                    trial = others.copy()
                    trial.insert(j, new_p)
                    r_trial = self._fit_residual(trial, sig_real)
                    if np.linalg.norm(r_trial) < np.linalg.norm(residue) - 1e-12:
                        selected, residue = trial, r_trial
                        improved = True
                if not improved:
                    break

        # post-hoc Newton polish (gated by the global residual)
        if self.newton and self.analytic_grad and selected:
            length = self.length
            residual_norm = float(np.linalg.norm(residue))
            for j in range(len(selected)):
                others = selected[:j] + selected[j + 1:]
                r_excl = self._fit_residual(others, sig_real).astype(np.complex128)

                def grad_fn(p, _r=r_excl):
                    return _asym_cost_and_grad(p, _r, length)

                self._newton_attempts += 1
                cand = _asym_newton_candidate(
                    selected[j], grad_fn, self._grid_steps,
                    max_step_cells=self.newton_max_step_cells)
                if cand is None:
                    continue
                trial = others.copy()
                trial.insert(j, cand)
                r_trial = self._fit_residual(trial, sig_real)
                if np.linalg.norm(r_trial) < residual_norm - 1e-12:
                    selected, residue = trial, r_trial
                    residual_norm = float(np.linalg.norm(residue))
                    self._newton_accepts += 1

        residue = self._fit_residual(selected, sig_real)
        final_residual = float(np.real(np.linalg.norm(residue) ** 2))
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
                method="OMP", atom_form="asym_gaussian_complex",
                atoms=[{"tc": a.tc, "fc": a.fc, "logDt_l": float(p[2]),
                        "logDt_r": float(p[3]), "c": a.c}
                       for a, p in zip(atoms_out, selected)],
                residual_energy_history=residual_energies,
                final_residual_energy=final_residual,
                reconstruction_error=recon_err,
                energy_explained_fraction=1.0 - final_residual
                / max(signal_energy, 1e-12),
                decomposition_wall_seconds=time.time() - t0,
                dictionary_size=self.dict_atoms.shape[0],
            )
        return atoms_out, cert
