"""ACTv13-skew -- the skew-normal-Gaussian chirplet (experimental).

Discovered by a multi-model LLM-guided family search (Anthropic Claude Fable 5
and Google Gemini as the proposer/reasoner; the OpenAI leg was quota-blocked at
run time), extending the closed 30-family grammar of the ACT paper
(``paper/chirplet_funsearch`` in the research repo) with new envelope primitives.

Where ``ACTv9Asym`` splits the Gaussian into two *hard* half-widths (a kink at
the centre), this atom uses a **smooth skew-normal envelope** -- a Gaussian
multiplied by a soft one-sided taper ``1 + erf(a d / (sqrt(2) Dt))`` -- so the
onset/decay asymmetry is continuous rather than piecewise:

    psi(t) = N * exp(-d^2 / (2 Dt^2)) * (1 + erf(a d / (sqrt(2) Dt)))
               * exp(i (2pi/L) (c d^2 + fc d))
    d = t - tc

Parameter order: (tc, fc, logDt, skew, c) -- five parameters, the same count as
``ACTv9Asym``. At ``skew == 0`` the taper is identically 1 and the atom reduces
exactly to the Mann-Haykin symmetric Gaussian x quadratic chirplet (F0), so this
family is a strict superset of the classical atom.

VALIDATION STATUS (read before citing). On a controlled **synthetic** burst
bank (mixed symmetric / fast-rise-slow-decay / heavy-tail / nonlinear-chirp
bursts) the skew-normal envelope reconstructs **better than the asymmetric
Gaussian at matched parameter count**, across every phase law tested
(+2% to +9% lower reconstruction error at order 16; +9.5% with a logarithmic
phase). That is an exact, reproducible measurement -- but it is NOT yet
confirmed on the real held-out EEG that the ``ACTv9Asym`` result rests on. Treat
ACTv13Skew as an experimental *candidate* atom pending a real-EEG replication
with the paper's Wilcoxon protocol, not a validated successor to v9-v12.

Engineering note: refinement here is bound-constrained L-BFGS-B with a
*numerical* gradient (correct by construction; only ``skew_make_atom`` is
needed). The closed-form analytic gradient + Newton polish live in
``chirplet_v14_skew_analytic.ACTv14Skew`` (same atom, flagship engine).

FIX (2026-09-11). The first release of this module never refined an atom:
the cost was computed from the complex64 atom and scipy's default finite-
difference step (1e-8) sits below float32's noise floor, so L-BFGS-B saw a
noise gradient and returned every dictionary seed unchanged -- the
transform was silently a raw-dictionary decomposition. ``_refine`` now uses
a float64 cost and ``FD_EPS = 1e-6``; ``tests/test_chirplet_v13_skew.py``
pins that a refine moves off its seed and lowers the cost. Any v13 number
produced before this fix measured un-refined seeds, not the atom.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

from .chirplet_v3 import ChirpletAtomV3, DecompositionCertificate

SKEW_PARAM_NAMES = ("tc", "fc", "logDt", "skew", "c")
_N_PARAMS = 5
FD_EPS = 1e-6      # finite-difference step for the numerical refine (see ACTv13Skew._refine)


# ===========================================================================
# Atom
# ===========================================================================
def skew_make_atom(
    tc: float, fc: float, logDt: float, skew: float, c: float,
    *, length: int, complex_form: bool = True,
) -> np.ndarray:
    """Unit-norm skew-normal-Gaussian x quadratic-phase chirplet atom.

    ``skew == 0`` gives the symmetric Gaussian x quadratic atom (F0) exactly.
    """
    Dt = float(np.exp(np.clip(logDt, -10, 10)))
    Dt = max(Dt, 1e-6)
    a = float(np.clip(skew, -8.0, 8.0))
    t = np.arange(length, dtype=np.float64)
    d = t - tc
    g = np.exp(-0.5 * (d / Dt) ** 2)
    taper = 1.0 + erf(a * d / (np.sqrt(2.0) * Dt))          # in [0, 2]; ==1 at a=0
    env = g * taper
    phase = 2.0 * np.pi * (c * d * d + fc * d) / length
    atom = env * (np.exp(1j * phase) if complex_form else np.cos(phase))
    nrm = np.linalg.norm(atom)
    if nrm > 1e-12:
        atom = atom / nrm
    return atom.astype(np.complex64 if complex_form else np.float32)


# ===========================================================================
# ACTv13Skew -- greedy OMP + L-BFGS-B refine + backfit (ACTv5-grade engine)
# ===========================================================================
class ACTv13Skew:
    """Skew-normal-Gaussian chirplet transform.

    Mirrors the ACTv5/ACTv9Asym pipeline (dictionary scan -> greedy OMP ->
    bound-constrained refine -> coordinate backfit) for the 5-parameter
    skew-normal family. Real signals are decomposed on the (Re, -Im) basis of
    each complex atom, exactly as ``ACTv9Asym``.

    Grid ``*_info`` tuples are ``(start, stop, step)`` for ``numpy.arange`` --
    the same convention as the rest of the package.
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
        backfit: bool = True,
        backfit_passes: int = 2,
        refine_maxiter: int = 80,
    ) -> None:
        self.length = int(length)
        self.backfit = backfit
        self.backfit_passes = backfit_passes
        self.refine_maxiter = refine_maxiter
        self.FD_EPS = FD_EPS
        self._infos = (tc_info, fc_info, logDt_info, skew_info, c_info)
        self._grid_steps = tuple(float(info[2]) for info in self._infos)
        self.dict_atoms, self.dict_params = self._build_dictionary()
        self.dict_atoms_conj = np.ascontiguousarray(self.dict_atoms.conj())

    # ---- dictionary -------------------------------------------------------
    def _build_dictionary(self):
        grids = [np.arange(*info) for info in self._infos]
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

    # ---- refine bounds (seed +- 2 grid cells; hard logDt clamp) -----------
    def _bounds(self, seed):
        rad = [2.0 * s for s in self._grid_steps]
        return [
            (max(0.0, seed[0] - rad[0]), min(self.length - 1, seed[0] + rad[0])),
            (seed[1] - rad[1], seed[1] + rad[1]),
            (max(-10.0, seed[2] - rad[2]), min(10.0, seed[2] + rad[2])),
            (max(-8.0, seed[3] - rad[3]), min(8.0, seed[3] + rad[3])),
            (seed[4] - rad[4], seed[4] + rad[4]),
        ]

    # ---- L-BFGS-B refine (numerical gradient; needs only skew_make_atom) ---
    def _refine(self, seed, residue):
        length = self.length
        res_c = residue.astype(np.complex128, copy=False)

        def cost(p):
            atom = skew_make_atom(*p, length=length).astype(np.complex128)
            return -abs(complex(atom.conj() @ res_c))

        # FD_EPS matters. ``skew_make_atom`` returns a complex64 atom, so the cost carries
        # ~1e-7 relative noise; scipy's default finite-difference step (1e-8) is below
        # that floor, the gradient it estimates is noise, and L-BFGS-B terminates at the
        # seed after two iterations -- which is exactly what shipped in the first v13
        # release: no atom ever left its dictionary seed (tests/test_chirplet_v13_skew.py
        # ``test_numerical_refine_actually_refines`` pins the fix). 1e-6 sits safely above
        # the float32 floor and below the parameter scales.
        res = minimize(cost, np.asarray(seed, dtype=np.float64), method="L-BFGS-B",
                       bounds=self._bounds(seed),
                       options={"maxiter": self.refine_maxiter, "ftol": 1e-10,
                                "eps": self.FD_EPS})
        return res.x

    # ---- real-signal OMP residual (Re,-Im basis, cf. ACTv9Asym) -----------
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

    # ---- transform --------------------------------------------------------
    def transform(self, signal, *, order=8, method="omp",
                  emit_certificate=True):
        """Decompose `signal` into `order` skew-normal chirplet atoms.

        Returns ``(atoms, certificate)`` -- a list of :class:`ChirpletAtomV3`
        (its ``logDt`` field carries the single skew-normal log-duration) and a
        :class:`DecompositionCertificate` whose per-atom records also carry the
        ``skew`` parameter.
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
                method="OMP", atom_form="skew_gaussian_complex",
                atoms=[{"tc": float(p[0]), "fc": float(p[1]),
                        "logDt": float(p[2]), "skew": float(p[3]),
                        "c": float(p[4])} for p in selected],
                residual_energy_history=residual_energies,
                final_residual_energy=final_residual,
                reconstruction_error=recon_err,
                energy_explained_fraction=1.0 - final_residual
                / max(signal_energy, 1e-12),
                decomposition_wall_seconds=time.time() - t0,
                dictionary_size=self.dict_atoms.shape[0],
            )
        return atoms_out, cert
