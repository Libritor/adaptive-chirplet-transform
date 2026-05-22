"""Tests for ACTv9Asym — the asymmetric-Gaussian flagship.

Validates: it imports and runs through the OMP pipeline; it explains most of a
clean burst's energy; diagonal seeding (default) yields valid atoms; and on a
time-asymmetric burst it reconstructs at least as well as the symmetric ACTv7.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from act import ACTv9Asym, ACTv7


def _asym_burst(n=512, tc=256, rise=12.0, decay=60.0, f0=0.12):
    t = np.arange(n, dtype=float)
    d = t - tc
    width = np.where(d < 0, rise, decay)
    x = np.exp(-0.5 * (d / width) ** 2) * np.cos(2 * np.pi * f0 * d)
    return (x / np.linalg.norm(x)).astype(np.float64)


def test_runs_and_explains_energy():
    x = _asym_burst()
    atoms, cert = ACTv9Asym(length=len(x)).transform(x, order=4)
    assert len(atoms) == 4
    assert 0.0 <= cert.energy_explained_fraction <= 1.0 + 1e-9
    assert cert.energy_explained_fraction > 0.8        # captures most of the burst


def test_diagonal_seed_default_and_off():
    x = _asym_burst()
    for diag in (True, False):
        atoms, cert = ACTv9Asym(length=len(x), diagonal_seed=diag).transform(x, order=3)
        assert len(atoms) == 3
        assert np.isfinite(cert.final_residual_energy)


def test_at_least_as_good_as_symmetric_on_asymmetric_burst():
    x = _asym_burst()
    _, a = ACTv9Asym(length=len(x)).transform(x, order=4)
    _, s = ACTv7(length=len(x),
                 fc_info=(1.0, 200.0, 4.0),
                 logDt_info=(1.5, 6.0, 0.5),
                 c_info=(-12.0, 12.0, 4.0)).transform(x, order=4)
    # asymmetric atom should not be worse than the symmetric flagship here
    assert a.final_residual_energy <= s.final_residual_energy * 1.05
