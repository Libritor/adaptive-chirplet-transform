"""ACTv10 -- 6-parameter chirplet: asymmetric Gaussian + logarithmic phase.

This is the empirical 6-parameter flagship: on the FunSearch held-out
validation (`CHIRPLET_FAMILY_NOTES.md` Table D), `asym_gaussian x
logarithmic` reconstructs held-out EEG +6.6% and EMG +7.1% better than
the Mann-Haykin F0 -- the strongest mean improvement of any family --
but failed the strict ship-bar on wall time (>2x F0) and a handful of
>15% per-epoch regressions. This module rebuilds that family with the
full V5-V8 engine (analytic-gradient L-BFGS-B + backfit) and a
diagonal-seeding option that holds the dictionary at the baseline
4-D size.

Phase law:

    phi(d) = (2pi/L) * (c*d^2 + fc*d + klog*d*log(1+|d|)),   d = t - tc

The log1p(|d|) growth gives an instantaneous frequency that drifts
sub-linearly far from the centre and quasi-linearly near it -- a
fatter-tailed alternative to the quadratic chirp. Parameter order:

    (tc, fc, logDt_l, logDt_r, c, klog)
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
from scipy.optimize import minimize

from .chirplet_v3 import ChirpletAtomV3, DecompositionCertificate

LOG_PARAM_NAMES = ("tc", "fc", "logDt_l", "logDt_r", "c", "klog")
_N_PARAMS = 6


def log_make_atom(
    tc: float, fc: float, logDt_l: float, logDt_r: float,
    c: float, klog: float,
    *, length: int, complex_form: bool = True,
) -> np.ndarray:
    """Unit-norm asymmetric-Gaussian x logarithmic-phase chirplet atom."""
    Dt_l = float(np.exp(np.clip(logDt_l, -10, 10)))
    Dt_r = float(np.exp(np.clip(logDt_r, -10, 10)))
    inv_Dtl2 = 1.0 / max(Dt_l * Dt_l, 1e-12)
    inv_Dtr2 = 1.0 / max(Dt_r * Dt_r, 1e-12)
    t = np.arange(length, dtype=np.float64)
    d = t - tc
    inv_Dt2 = np.where(d < 0.0, inv_Dtl2, inv_Dtr2)
    g = np.exp(-0.5 * d * d * inv_Dt2)
    phase = (2.0 * np.pi
             * (c * d * d + fc * d + klog * d * np.log1p(np.abs(d)))
             / length)
    atom = g * (np.exp(1j * phase) if complex_form else np.cos(phase))
    nrm = np.linalg.norm(atom)
    if nrm > 1e-12:
        atom = atom / nrm
    return atom.astype(np.complex64 if complex_form else np.float32)


def _log_atom_and_grad(
    tc: float, fc: float, logDt_l: float, logDt_r: float,
    c: float, klog: float, length: int,
):
    """Atom psi and its 6 parameter gradients (complex128).

    Logarithmic phase term contributes only through the phase channel;
    the envelope derivatives are identical to v9. The phase derivative
    with respect to tc carries the chain-rule term through the
    sub-linear log1p(|d|) factor.
    """
    Dt_l = float(np.exp(np.clip(logDt_l, -10, 10)))
    Dt_r = float(np.exp(np.clip(logDt_r, -10, 10)))
    inv_Dtl2 = 1.0 / max(Dt_l * Dt_l, 1e-12)
    inv_Dtr2 = 1.0 / max(Dt_r * Dt_r, 1e-12)
    t = np.arange(length, dtype=np.float64)
    d = t - tc
    d2 = d * d
    abs_d = np.abs(d)
    log1p_abs = np.log1p(abs_d)
    sign_d = np.sign(d)
    left = d < 0.0
    inv_Dt2 = np.where(left, inv_Dtl2, inv_Dtr2)

    g = np.exp(-0.5 * d2 * inv_Dt2)
    twopi_L = 2.0 * np.pi / length
    phi = twopi_L * (c * d2 + fc * d + klog * d * log1p_abs)
    e_iphi = np.exp(1j * phi)
    A = g * e_iphi
    N = float(np.linalg.norm(g))
    if N < 1e-12:
        z = np.zeros(length, dtype=np.complex128)
        return z, z, z, z, z, z, z
    inv_N = 1.0 / N
    psi = A * inv_N

    # envelope derivatives (unchanged from v9 -- g is independent of c, klog)
    dg_dtc = (d * inv_Dt2) * g
    dg_dlogDt_l = np.where(left, (d2 * inv_Dtl2) * g, 0.0)
    dg_dlogDt_r = np.where(left, 0.0, (d2 * inv_Dtr2) * g)

    # phase derivatives
    # f(d) = c*d^2 + fc*d + klog*d*log1p(|d|), d = t - tc
    # df/dd = 2c*d + fc + klog*(log1p(|d|) + d*sign(d)/(1+|d|))
    df_dd = (2.0 * c * d + fc
             + klog * (log1p_abs + d * sign_d / (1.0 + abs_d)))
    dphi_dtc = -twopi_L * df_dd
    dphi_dfc = twopi_L * d
    dphi_dc = twopi_L * d2
    dphi_dklog = twopi_L * d * log1p_abs

    # dA = (dg + i g dphi) e^{iphi}
    dA_dtc = (dg_dtc + 1j * g * dphi_dtc) * e_iphi
    dA_dfc = (1j * g * dphi_dfc) * e_iphi
    dA_dlogDt_l = dg_dlogDt_l * e_iphi
    dA_dlogDt_r = dg_dlogDt_r * e_iphi
    dA_dc = (1j * g * dphi_dc) * e_iphi
    dA_dklog = (1j * g * dphi_dklog) * e_iphi

    dN_dtc = float(np.dot(g, dg_dtc)) * inv_N
    dN_dlogDt_l = float(np.dot(g, dg_dlogDt_l)) * inv_N
    dN_dlogDt_r = float(np.dot(g, dg_dlogDt_r)) * inv_N

    d_tc = (dA_dtc - psi * dN_dtc) * inv_N
    d_fc = dA_dfc * inv_N
    d_logDt_l = (dA_dlogDt_l - psi * dN_dlogDt_l) * inv_N
    d_logDt_r = (dA_dlogDt_r - psi * dN_dlogDt_r) * inv_N
    d_c = dA_dc * inv_N
    d_klog = dA_dklog * inv_N
    return psi, d_tc, d_fc, d_logDt_l, d_logDt_r, d_c, d_klog


def _log_cost_and_grad(params, residue, length):
    psi, *grads = _log_atom_and_grad(*params, length=length)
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


class ACTv10AsymLog:
    """6-parameter asym-Gaussian x logarithmic-phase chirplet transform.

    Engine mirrors ACTv9Asym (analytic-gradient L-BFGS-B + backfit).
    Parameter order: (tc, fc, logDt_l, logDt_r, c, klog).
    """

    def __init__(
        self,
        length: int = 512,
        tc_info: tuple = (0, 512, 48),
        fc_info: tuple = (1.0, 80.0, 9.0),
        logDt_l_info: tuple = (1.5, 6.0, 1.2),
        logDt_r_info: tuple = (1.5, 6.0, 1.2),
        c_info: tuple = (-12.0, 12.0, 7.0),
        klog_info: tuple = (-2.0, 2.0, 1.0),
        *,
        analytic_grad: bool = True,
        backfit: bool = True,
        backfit_passes: int = 2,
        refine_maxiter: int = 80,
        diagonal_seed: bool = False,
    ) -> None:
        self.length = int(length)
        self.analytic_grad = analytic_grad
        self.backfit = backfit
        self.backfit_passes = backfit_passes
        self.refine_maxiter = refine_maxiter
        self.diagonal_seed = diagonal_seed
        self._infos = (tc_info, fc_info, logDt_l_info, logDt_r_info,
                       c_info, klog_info)
        self._grid_steps = tuple(float(info[2]) for info in self._infos)
        self.dict_atoms, self.dict_params = self._build_dictionary()
        self.dict_atoms_conj = np.ascontiguousarray(self.dict_atoms.conj())

    def _build_dictionary(self):
        if self.diagonal_seed:
            # logDt_l == logDt_r AND klog == 0 at seed time. Refine
            # splits widths and grows klog.
            tc_g, fc_g, logDt_g, c_g = (
                np.arange(*self._infos[i]) for i in (0, 1, 2, 4))
            mesh = np.meshgrid(tc_g, fc_g, logDt_g, c_g, indexing="ij")
            tc_f, fc_f, logDt_f, c_f = (m.ravel() for m in mesh)
            params = np.stack(
                [tc_f, fc_f, logDt_f, logDt_f, c_f, np.zeros_like(c_f)],
                axis=1).astype(np.float64)
        else:
            grids = [np.arange(*info) for info in self._infos]
            mesh = np.meshgrid(*grids, indexing="ij")
            params = np.stack([m.ravel() for m in mesh],
                              axis=1).astype(np.float64)
        atoms = np.empty((params.shape[0], self.length), dtype=np.complex64)
        for i in range(params.shape[0]):
            atoms[i] = log_make_atom(*params[i], length=self.length)
        norms = np.linalg.norm(atoms, axis=1)
        keep = norms > 1e-12
        return atoms[keep], params[keep]

    def _search(self, residue):
        return int(np.argmax(np.abs(self.dict_atoms_conj @ residue)))

    def _bounds(self, seed):
        rad = [2.0 * s for s in self._grid_steps]
        return [
            (max(0.0, seed[0] - rad[0]), min(self.length - 1, seed[0] + rad[0])),
            (seed[1] - rad[1], seed[1] + rad[1]),
            (max(-10.0, seed[2] - rad[2]), min(10.0, seed[2] + rad[2])),
            (max(-10.0, seed[3] - rad[3]), min(10.0, seed[3] + rad[3])),
            (seed[4] - rad[4], seed[4] + rad[4]),
            (seed[5] - rad[5], seed[5] + rad[5]),
        ]

    def _refine(self, init, residue):
        length = self.length
        if self.analytic_grad:
            res = residue.astype(np.complex128, copy=False)

            def cost_grad(p):
                return _log_cost_and_grad(p, res, length)

            result = minimize(cost_grad, init, method="L-BFGS-B", jac=True,
                              bounds=self._bounds(init),
                              options={"maxiter": self.refine_maxiter,
                                       "ftol": 1e-10})
        else:
            def cost(p):
                atom = log_make_atom(*p, length=length)
                return -abs(complex(atom.conj() @ residue))
            result = minimize(cost, init, method="L-BFGS-B",
                              bounds=self._bounds(init),
                              options={"maxiter": self.refine_maxiter,
                                       "ftol": 1e-10})
        return result.x

    def _fit_residual(self, params_list, sig_real):
        if not params_list:
            return sig_real.copy()
        basis = []
        for p in params_list:
            atom = log_make_atom(*p, length=self.length)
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

    def transform(self, signal, *, order=8, method="omp",
                  emit_certificate=True):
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
            residue = self._fit_residual(selected, sig_real)
            residual_energies.append(float(np.real(np.linalg.norm(residue) ** 2)))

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
                method="OMP", atom_form="asym_gaussian_log_complex",
                atoms=[{"tc": float(p[0]), "fc": float(p[1]),
                        "logDt_l": float(p[2]), "logDt_r": float(p[3]),
                        "c": float(p[4]), "klog": float(p[5])}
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
