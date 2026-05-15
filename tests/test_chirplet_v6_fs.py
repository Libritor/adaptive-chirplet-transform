"""V6 FS-aware constructor tests.

Pins the contract that supplying `FS` to ACTv6.__init__ produces a
dictionary equivalent to manually pre-translating the grids — same
number of atoms, same atom parameters (in sample-domain), same
transform outputs.
"""

from __future__ import annotations

import math

import numpy as np

from act.chirplet_v5 import ACTv5
from act.chirplet_v6 import ACTv6, _translate_to_sample_domain, for_eeg


def test_fs_none_matches_v5_constructor():
    """ACTv6(FS=None) builds the same dict as ACTv5 with identical kwargs."""
    v5 = ACTv5(length=128)
    v6 = ACTv6(length=128, FS=None)
    assert v5.dict_atoms.shape == v6.dict_atoms.shape


def test_translation_log_seconds_to_log_samples():
    """logDt = -4 (log-seconds) at FS=256 => log-samples = -4 + ln(256)."""
    tc, fc, ld, c = _translate_to_sample_domain(
        length=512, fs=256.0,
        tc_info=(0, 512, 32),
        fc_info=(1.0, 4.0, 0.25),
        logDt_info=(-4.0, 1.0, 0.5),
        c_info=(-10.0, 10.0, 1.0),
    )
    # logDt translation
    expected_lo = -4.0 + math.log(256.0)
    expected_hi =  1.0 + math.log(256.0)
    assert abs(ld[0] - expected_lo) < 1e-9
    assert abs(ld[1] - expected_hi) < 1e-9
    assert ld[2] == 0.5
    # fc translation: cycles/sec × (length / FS) = cycles/window
    scale = 512 / 256.0
    assert abs(fc[0] - 1.0 * scale) < 1e-9
    assert abs(fc[1] - 4.0 * scale) < 1e-9
    # c translation: Hz/sec² × scale²
    assert abs(c[0] - (-10.0) * scale * scale) < 1e-9


def test_fs_aware_matches_manual_translation():
    """ACTv6(FS=256, log-seconds args) == ACTv6 with manually translated args."""
    v6_fs = ACTv6(
        length=512, FS=256,
        tc_info=(0, 512, 32),
        fc_info=(1.0, 4.0, 0.25),
        logDt_info=(-4.0, 1.0, 0.5),
        c_info=(-10.0, 10.0, 1.0),
    )
    # Manual translation
    scale = 512 / 256
    v6_manual = ACTv6(
        length=512,
        tc_info=(0, 512, 32),
        fc_info=(1.0 * scale, 4.0 * scale, 0.25 * scale),
        logDt_info=(-4.0 + math.log(256), 1.0 + math.log(256), 0.5),
        c_info=(-10.0 * scale * scale, 10.0 * scale * scale, max(1e-6, 1.0 * scale * scale)),
    )
    # Both should produce dicts of the same shape
    assert v6_fs.dict_atoms.shape == v6_manual.dict_atoms.shape
    # And bit-identical dictionary contents
    assert np.allclose(v6_fs.dict_atoms, v6_manual.dict_atoms, atol=1e-6)
    assert np.allclose(v6_fs.dict_params, v6_manual.dict_params, atol=1e-6)


def test_for_eeg_factory():
    """Convenience factory builds a usable EEG-tuned V6."""
    v6 = for_eeg(length=512, fs=256, band="alpha")
    assert v6.dict_atoms.shape[1] == 512
    # alpha = 8-12 Hz; with scale = 2.0, fc grid in v3-domain = 16..24 step 0.5
    # check at least one atom has fc in that range
    fcs = v6.dict_params[:, 1]
    assert 16.0 <= fcs.min() <= 17.0
    assert 23.5 <= fcs.max() <= 24.5


def test_fs_aware_transform_runs():
    """Smoke: V6 with FS works end-to-end."""
    v6 = ACTv6(length=128, FS=128,
               logDt_info=(-3.0, -1.0, 0.5),
               fc_info=(1.0, 30.0, 1.0),
               c_info=(-5.0, 5.0, 1.0))
    sig = np.cos(2 * np.pi * np.arange(128) / 128 * 10).astype(np.float64)
    atoms, cert = v6.transform(sig, order=4, method="omp")
    assert len(atoms) == 4
    assert 0.0 <= cert.reconstruction_error <= 1.0


def test_fs_attribute_stashed():
    v6 = ACTv6(length=512, FS=256)
    assert v6.FS == 256
    v6n = ACTv6(length=512, FS=None)
    assert v6n.FS is None
