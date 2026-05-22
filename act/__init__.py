"""Adaptive Chirplet Transform (ACT).

A self-contained implementation of the Adaptive Chirplet Transform and its
refinements, from the original real-valued matching-pursuit prototype through
to the asymmetric-Gaussian flagship ``ACTv9Asym``.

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

For the best accuracy at equal cost use :class:`ACTv9Asym` (diagonal seeding on
by default). :class:`ACTv7` remains a solid symmetric-atom default. See the
README for usage and the gravitational-wave example.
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

__version__ = "9.0"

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
    "for_eeg",
    "for_eeg_v7",
]
