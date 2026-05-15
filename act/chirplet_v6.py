"""Adaptive Chirplet Transform v6 — V5's accuracy + V4.1 search-step shortcut + FS-aware constructor.

V5 (`src/axuniv/chirplet_v5.py`) lowered reconstruction error by 41-75% vs V4
by adding (Q1) local seed-centred L-BFGS-B bounds, (Q2) closed-form analytic
gradients, (Q3) cyclic-coordinate-descent backfit, and (Q4) float64 OMP solve.
It kept V4's runtime path otherwise.

V4.1 (`src/axuniv/chirplet_v4_1.py`) added (P6) the |z|² argmax shortcut in
`_search`: skips the per-element sqrt over the ~10k dictionary entries by
taking argmax over |Z|² instead of |Z|. Bit-identical output to V4 because
sqrt is monotonic on non-negatives.

V6 stacks V4.1's P6 on top of V5 and adds **FS-aware constructor**:

  (Q5) **Optional FS argument.** V3/V4/V5 treat all grid parameters in
       sample units. logDt_info is then in log-samples, fc_info is in
       cycles-per-window-length, c_info is normalised by length. This is
       a footgun for users porting upstream code — upstream's
       `logDt_info=(-4, 1, 0.5)` is log-seconds, fc is Hz, c is Hz/sec².
       When `FS` is supplied to V6, the constructor accepts grids in
       physical units (seconds, Hz, Hz/sec²) and converts them to the
       sample-domain values that the inner math actually uses. This
       makes one-liners like `ACTv6(length=512, FS=256, logDt_info=
       (-4, 1, 0.5), fc_info=(1, 4, 0.25))` work directly — matching
       upstream's parameterisation.

The accuracy/runtime improvements are orthogonal:
  - V5's Q1-Q4 all live in `_refine` and post-processing.
  - V4.1's P6 lives in `_search`.
  - V6's Q5 (FS-aware constructor) is a parameter-translation layer,
    affects only initialisation. Once the dictionary is built, the inner
    math is identical regardless of whether FS was supplied.

Measured contract:
  - **Quality**: identical to V5 when dictionaries match.
  - **Speed**: V6 = V5 + V4.1's search-step micro-opt. Synthetic
    benchmarks show ~5-7% search shortcut savings; on real biosignals
    the saving compresses to noise.
  - **Ergonomics**: with `FS`, V6 stops being a footgun for users
    coming from upstream's seconds/Hz convention.
"""

from __future__ import annotations

import math

import numpy as np

from .chirplet_v5 import ACTv5


def _translate_to_sample_domain(
    length: int,
    fs: float,
    tc_info: tuple,
    fc_info: tuple,
    logDt_info: tuple,
    c_info: tuple,
) -> tuple[tuple, tuple, tuple, tuple]:
    """Convert upstream-style (seconds / Hz / Hz·s⁻² / log-seconds) grids
    into V3/V4/V5's sample-domain conventions.

    The inner math V3 uses (preserved unchanged through V6):
      Dt_samples = exp(logDt)                # logDt in log-samples
      phase = (2π/length) * (c * d² + fc * d) # d = (t - tc) in samples
                                              # fc in cycles-per-length
                                              # c in cycles-per-length per sample
      tc in samples

    Upstream's atom (act.py):
      tc_sec   = tc_in_arg / FS                 # tc_info given in samples
      Dt_sec   = exp(logDt)                     # logDt in log-seconds
      t_sec    = arange(length) / FS            # t in seconds
      d_sec    = t_sec - tc_sec
      phase    = 2π * (c * d_sec² + fc * d_sec) # fc in cycles/sec = Hz
                                                  # c in Hz/sec²

    To reconcile: V3's `length` plays upstream's `FS` role (both
    multiply the inner `d` to convert sample distance to a normalised
    distance), but V3 normalises by length while upstream normalises by FS.
    Translation:
      logDt_v3  = logDt_upstream + ln(FS)             # log-samples
      fc_v3     = fc_upstream  * (length / FS)        # cycles-per-window
      c_v3      = c_upstream   * (length / FS)²       # cycles-per-window per sample

    tc_info stays in samples in both worlds (upstream divides by FS at
    atom-build time; V3 uses sample indices directly — but the supplied
    tc grid values are the same numeric range).
    """
    ln_fs = float(math.log(fs))
    scale = float(length) / float(fs)
    logDt_v3 = (logDt_info[0] + ln_fs, logDt_info[1] + ln_fs, logDt_info[2])
    fc_v3 = (fc_info[0] * scale, fc_info[1] * scale, fc_info[2] * scale)
    c_v3 = (c_info[0] * scale * scale, c_info[1] * scale * scale,
            max(1e-6, c_info[2] * scale * scale))
    # tc_info unchanged — both implementations index by samples in tc.
    return tc_info, fc_v3, logDt_v3, c_v3


class ACTv6(ACTv5):
    """ACTv5 with V4.1's |z|² argmax shortcut + optional FS-aware constructor.

    Drop-in compatible with ACTv5 when ``FS=None`` (the default). When
    ``FS`` is provided, the (tc, fc, logDt, c) grids are interpreted in
    *physical units* — seconds, Hz, Hz/s², log-seconds — matching
    upstream Nishant ACT and most published chirplet literature. The
    constructor translates internally to V3/V4/V5's sample-domain
    convention so the inner math is unchanged.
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
        FS: float | None = None,
        **v5_kwargs,
    ):
        if FS is not None:
            tc_info, fc_info, logDt_info, c_info = _translate_to_sample_domain(
                length=length, fs=float(FS),
                tc_info=tc_info, fc_info=fc_info,
                logDt_info=logDt_info, c_info=c_info,
            )
        super().__init__(
            length=length,
            tc_info=tc_info,
            fc_info=fc_info,
            logDt_info=logDt_info,
            c_info=c_info,
            complex_form=complex_form,
            **v5_kwargs,
        )
        # Stash the FS so users / tests can inspect what was actually used
        self.FS = FS

    def _search(self, residue) -> tuple[int, float]:
        if self.complex_form:
            # V4.1 P6: argmax over |z|² avoids the per-atom sqrt.
            proj = self.dict_atoms_conj @ residue          # complex
            abs2 = proj.real * proj.real + proj.imag * proj.imag
            idx = int(np.argmax(abs2))
            match = float(np.sqrt(abs2[idx]))
        else:
            proj = self.dict_atoms @ residue               # real
            abs2 = proj * proj
            idx = int(np.argmax(abs2))
            match = float(np.sqrt(abs2[idx]))
        return idx, match


# Convenience factory functions for the most common scenarios.
def for_eeg(
    length: int,
    fs: float = 256,
    band: str | None = None,
    **kwargs,
) -> ACTv6:
    """Pre-configured V6 for EEG band decomposition.

    Args:
      length: number of samples per epoch.
      fs: sample rate Hz. Defaults to 256 (Muse, OpenBCI standard).
      band: one of "delta" (1-4 Hz), "theta" (4-8 Hz), "alpha" (8-12 Hz),
            "beta" (13-30 Hz), "gamma" (30-45 Hz), or None for the full
            (1-45 Hz) band.
      kwargs: forwarded to ACTv6 (e.g. backfit_passes).

    Returns:
      ACTv6 instance with logDt_info=(-4, 1, 0.5) (log-seconds, gives
      Dt range 18 ms..2.7 s — appropriate for EEG bursts), per-band fc
      grid, and c_info=(-10, 10, 1.0) Hz/sec².
    """
    band_to_fc = {
        "delta": (1.0, 4.0, 0.25),
        "theta": (4.0, 8.0, 0.25),
        "alpha": (8.0, 12.0, 0.25),
        "beta":  (13.0, 30.0, 0.5),
        "gamma": (30.0, 45.0, 0.5),
        None:    (1.0, 45.0, 0.5),
    }
    fc_info = band_to_fc.get(band, band_to_fc[None])
    return ACTv6(
        length=length,
        FS=fs,
        tc_info=(0, length, max(1, length // 16)),
        fc_info=fc_info,
        logDt_info=(-4.0, 1.0, 0.5),
        c_info=(-10.0, 10.0, 1.0),
        **kwargs,
    )
