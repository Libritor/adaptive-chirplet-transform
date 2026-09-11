"""Adaptive Chirplet Transform (ACT).

A self-contained implementation of the Adaptive Chirplet Transform and its
refinements, from the original real-valued matching-pursuit prototype through
to the asymmetric-Gaussian flagship ``ACTv9Asym`` and the analytic skew-normal
``ACTv14Skew``.

Version lineage
---------------
* ``chirplet``        v1   -- real cosine chirplets, matching pursuit.
* ``chirplet_v3``     v3   -- complex Gaussian chirplets, orthogonal matching
                              pursuit, decomposition certificates, vectorised
                              dictionary construction.
* ``chirplet_v4``     v4   -- Cholesky-based OMP solve.
* ``chirplet_v4_1``   v4.1 -- ``|z|**2`` argmax search shortcut.
* ``chirplet_v5``     v5   -- analytic-gradient L-BFGS-B off-grid refinement,
                              local seed-centred bounds, coordinate backfit.
* ``chirplet_v6``     v6   -- v5 + the v4.1 search shortcut + an FS-aware
                              constructor accepting physical-unit grids.
* ``chirplet_v7``     v7   -- v6 + a Newton sub-pixel refinement post-pass.
* ``chirplet_v9_asym`` v9  -- **asymmetric-Gaussian** atom (separate left/right
                              log-durations) with analytic gradient + Newton
                              polish and *diagonal seeding*: seeded symmetric,
                              refined asymmetric, so it costs a v7-sized
                              dictionary but reconstructs strictly better.
* ``chirplet_v10_asym_cubic`` / ``..._log`` v10 -- asymmetric envelope with a
                              **cubic** or **logarithmic** phase law (6 params).
* ``chirplet_v11_asym_log_asymchirp`` v11 -- asymmetric envelope + log phase +
                              asymmetric (piecewise) chirp rate (7 params).
* ``chirplet_v12_full_asym`` v12 -- fully asymmetric envelope and phase
                              (8 params). v10--v12 are higher rungs of the
                              family ladder; on gravitational-wave strain the
                              best family is source-dependent (an asymmetric
                              *envelope* for the GW190521 merger, a higher-order
                              *phase* for the GW150914 inspiral) -- see
                              ``examples/gw_family_comparison.py``.
* ``chirplet_v13_skew`` v13 -- **EXPERIMENTAL.** A smooth **skew-normal**
                              Gaussian envelope (5 params: tc, fc, logDt, skew,
                              c) -- a continuous onset/decay asymmetry, vs
                              v9's hard two-width kink. Discovered by a
                              multi-model LLM-guided family search (Claude
                              Fable 5 + Gemini as proposer). On a *synthetic*
                              burst bank it beats the asymmetric Gaussian at
                              matched parameter count for every phase law
                              (+2--9.5% lower reconstruction error); real-EEG
                              confirmation with the paper's protocol is pending,
                              so treat it as a candidate atom, not a validated
                              successor to v9--v12.
* ``chirplet_v14_skew_analytic`` v14 -- the skew-normal atom with the
                              flagship engine: closed-form analytic gradient
                              (finite-difference gated), Newton polish, and
                              diagonal seeding (seeded symmetric at skew=0,
                              refined skew; v7-sized dictionary). Same atom as
                              v13. On 157 held-out real-EEG epochs the
                              analytic gradient is load-bearing (same atom and
                              dictionary: 12-17% better and ~4x faster than the
                              numerical refine); diagonal-seeded it ties
                              ``ACTv9Asym``; seeded on the full skew grid
                              (``diagonal_seed=False``) it reconstructs best in
                              the lineage (-8% vs F0, -5% vs the asymmetric
                              atom on its own full grid) -- see README,
                              "Real-EEG replication of the skew atom".

For the best accuracy at the symmetric dictionary's cost use :class:`ACTv9Asym`
(diagonal seeding on by default); for the best reconstruction on real EEG at
~1.4x that cost use ``ACTv14Skew(diagonal_seed=False)``. :class:`ACTv7` remains
a solid symmetric-atom default. See the README for usage and the
gravitational-wave example.
"""

from .chirplet import ACT, ChirpletAnalyzer, ChirpletAtom, number_wave
from .chirplet_v3 import (
    ACTv3,
    ChirpletAtomV3,
    DecompositionCertificate,
    build_dictionary_vectorised,
    make_atom,
)
from .chirplet_v4 import ACTv4
from .chirplet_v4_1 import ACTv41
from .chirplet_v5 import ACTv5
from .chirplet_v6 import ACTv6, for_eeg
from .chirplet_v7 import ACTv7, for_eeg_v7
from .chirplet_v9_asym import ACTv9Asym
from .chirplet_v10_asym_cubic import ACTv10AsymCubic
from .chirplet_v10_asym_log import ACTv10AsymLog
from .chirplet_v11_asym_log_asymchirp import ACTv11AsymLogAsymChirp
from .chirplet_v12_full_asym import ACTv12FullAsym
from .chirplet_v13_skew import ACTv13Skew, skew_make_atom
from .chirplet_v14_skew_analytic import ACTv14Skew, skew_atom_and_grad, skew_cost_and_grad

__version__ = "14.0"

__all__ = [
    "ACT",
    "ChirpletAnalyzer",
    "ChirpletAtom",
    "number_wave",
    "ACTv3",
    "ChirpletAtomV3",
    "DecompositionCertificate",
    "build_dictionary_vectorised",
    "make_atom",
    "ACTv4",
    "ACTv41",
    "ACTv5",
    "ACTv6",
    "ACTv7",
    "ACTv9Asym",
    "ACTv10AsymCubic",
    "ACTv10AsymLog",
    "ACTv11AsymLogAsymChirp",
    "ACTv12FullAsym",
    "ACTv13Skew",
    "skew_make_atom",
    "ACTv14Skew",
    "skew_atom_and_grad",
    "skew_cost_and_grad",
    "for_eeg",
    "for_eeg_v7",
]
