"""Tests for ACTv13Skew -- the experimental skew-normal-Gaussian chirplet.

Validates: at skew==0 the atom reduces exactly to the symmetric Gaussian x
quadratic atom (F0); atoms are unit-norm and finite across the skew range; the
transform runs through the OMP pipeline and reduces the residual monotonically;
and the skew parameter is exercised (non-zero) on a time-asymmetric burst.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from act import ACTv13Skew, skew_make_atom
from act.chirplet_v3 import make_atom as v3_make_atom


def _asym_burst(n=512, tc=256, rise=12.0, decay=60.0, f0=0.10, chirp=3e-4):
    t = np.arange(n, dtype=float)
    d = t - tc
    width = np.where(d < 0, rise, decay)
    x = np.exp(-0.5 * (d / width) ** 2) * np.cos(2 * np.pi * (f0 * d + chirp * d * d))
    return (x / np.linalg.norm(x)).astype(np.float64)


def test_skew_zero_reduces_to_f0():
    """skew==0 must be the classical Gaussian x quadratic atom, bit-for-bit."""
    for tc, fc, logDt, c in [(200, 20.0, 3.0, 5.0), (300, 8.0, 4.0, -6.0)]:
        a = skew_make_atom(tc, fc, logDt, 0.0, c, length=512)
        g = v3_make_atom(tc, fc, logDt, c, length=512)
        diff = float(np.max(np.abs(a.astype(np.complex128) - g.astype(np.complex128))))
        assert diff < 1e-6, f"skew=0 atom deviates from F0 by {diff}"


def test_atoms_unit_norm_and_finite():
    for skew in (-6.0, -1.0, 0.0, 1.0, 6.0):
        a = skew_make_atom(256, 15.0, 3.5, skew, 4.0, length=512)
        assert np.all(np.isfinite(a.astype(np.complex128)))
        assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5


def test_transform_runs_and_reduces_residual():
    x = _asym_burst()
    act = ACTv13Skew(length=len(x), backfit_passes=1, refine_maxiter=40)
    atoms, cert = act.transform(x, order=4)
    assert len(atoms) == 4
    hist = cert.residual_energy_history
    assert hist[-1] <= hist[0] + 1e-9, "residual energy must not grow"
    assert 0.0 <= cert.reconstruction_error <= 1.0
    assert cert.energy_explained_fraction > 0.3


def test_skew_parameter_is_used():
    """On a time-asymmetric burst at least one selected atom uses a non-zero skew."""
    x = _asym_burst(rise=8.0, decay=70.0)
    act = ACTv13Skew(length=len(x), backfit_passes=1, refine_maxiter=50)
    _, cert = act.transform(x, order=3)
    assert any(abs(a["skew"]) > 1e-3 for a in cert.atoms), \
        "skew stayed ~0 on a strongly asymmetric burst"


def test_numerical_refine_actually_refines():
    """REGRESSION. The first v13 release computed its refine cost from a complex64 atom
    and left scipy's finite-difference step at the default 1e-8 -- below float32's noise
    floor -- so L-BFGS-B saw a noise gradient and returned every seed UNCHANGED. The
    transform was silently a raw-dictionary decomposition. The refine must move off a
    dictionary seed and lower the cost by a margin no noise gradient could produce."""
    x = _asym_burst(rise=12.0, decay=60.0, f0=0.12, chirp=0.0)
    res = x.astype(np.complex64)
    act = ACTv13Skew(length=len(x))
    seed = act.dict_params[act._search(res)].copy()
    refined = act._refine(seed, res)
    c_seed = -abs(complex(skew_make_atom(*seed, length=len(x)).conj() @ res))
    c_ref = -abs(complex(skew_make_atom(*refined, length=len(x)).conj() @ res))
    assert float(np.max(np.abs(refined - seed))) > 1e-3, "refine returned the seed unchanged"
    assert c_ref < c_seed - 0.05, f"refine barely moved the cost: {c_seed:.4f} -> {c_ref:.4f}"


if __name__ == "__main__":
    test_skew_zero_reduces_to_f0()
    test_numerical_refine_actually_refines()
    test_atoms_unit_norm_and_finite()
    test_transform_runs_and_reduces_residual()
    test_skew_parameter_is_used()
    print("all ACTv13Skew tests passed")
