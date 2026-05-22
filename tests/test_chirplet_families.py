"""Smoke tests for the V10-V12 asymmetric chirplet families.

Each family must import, build a diagonal-seeded dictionary at the
symmetric (4-D) size, decompose a signal, and emit a certificate whose
energy-explained fraction is in [0, 1] and non-decreasing in order. The
families reduce to the symmetric/quadratic atom at their seed, so on a
plain Gaussian-windowed quadratic chirp they should explain most of the
energy in a few atoms.
"""

import numpy as np
import pytest

from act import (
    ACTv10AsymCubic,
    ACTv10AsymLog,
    ACTv11AsymLogAsymChirp,
    ACTv12FullAsym,
)

LENGTH = 160


def _chirp(length=LENGTH):
    t = np.arange(length, dtype=np.float64)
    env = np.exp(-0.5 * ((t - 0.45 * length) / (0.18 * length)) ** 2)
    x = env * np.cos(2 * np.pi * (0.04 * t + 0.0004 * t * t))
    return x / (np.std(x) + 1e-12)


def _build(cls):
    common = dict(
        length=LENGTH,
        tc_info=(0, LENGTH, LENGTH // 16),
        fc_info=(1.0, 24.0, 3.0),
        logDt_l_info=(2.0, 4.5, 1.0),
        logDt_r_info=(2.0, 4.5, 1.0),
        diagonal_seed=True,
        backfit_passes=1,
    )
    if cls is ACTv10AsymCubic:
        return cls(c_info=(-8.0, 8.0, 4.0), c3_info=(-0.05, 0.05, 0.025), **common)
    if cls is ACTv10AsymLog:
        return cls(c_info=(-8.0, 8.0, 4.0), klog_info=(-2.0, 2.0, 1.0), **common)
    if cls is ACTv11AsymLogAsymChirp:
        return cls(c_l_info=(-8.0, 8.0, 4.0), c_r_info=(-8.0, 8.0, 4.0),
                   klog_info=(-2.0, 2.0, 1.0), **common)
    if cls is ACTv12FullAsym:
        return cls(c_l_info=(-8.0, 8.0, 4.0), c_r_info=(-8.0, 8.0, 4.0),
                   klog_l_info=(-2.0, 2.0, 1.0), klog_r_info=(-2.0, 2.0, 1.0),
                   **common)
    raise AssertionError(cls)


@pytest.mark.parametrize("cls", [
    ACTv10AsymCubic, ACTv10AsymLog, ACTv11AsymLogAsymChirp, ACTv12FullAsym,
])
def test_family_decomposes(cls):
    x = _chirp()
    act = _build(cls)
    atoms, cert = act.transform(x, order=4, emit_certificate=True)
    assert len(atoms) >= 1
    assert 0.0 <= cert.energy_explained_fraction <= 1.0 + 1e-9
    # a few flexible atoms should explain most of a clean chirp
    assert cert.energy_explained_fraction > 0.8
    # residual energy history is non-increasing across the greedy sweep
    hist = cert.residual_energy_history
    assert all(hist[i + 1] <= hist[i] + 1e-9 for i in range(len(hist) - 1))


@pytest.mark.parametrize("cls", [
    ACTv10AsymCubic, ACTv10AsymLog, ACTv11AsymLogAsymChirp, ACTv12FullAsym,
])
def test_diagonal_seed_keeps_symmetric_dict_size(cls):
    """diagonal_seed builds only the tc x fc x logDt x c grid (4-D),
    so the extra phase/width axes do not inflate the dictionary."""
    act = _build(cls)
    tc = len(np.arange(0, LENGTH, LENGTH // 16))
    fc = len(np.arange(1.0, 24.0, 3.0))
    ld = len(np.arange(2.0, 4.5, 1.0))
    c = len(np.arange(-8.0, 8.0, 4.0))
    assert act.dict_atoms.shape[0] <= tc * fc * ld * c
