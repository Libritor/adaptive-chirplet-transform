"""ACT v4.1 — micro-optimisation on top of v4.

Same model + accuracy as v4 (and therefore v3). One additional change:

  (P6) **argmax on |z|² instead of |z|.** v4's `_search` computes
       ``np.abs(self.dict_atoms_conj @ residue)`` — a per-atom sqrt over
       ~10k entries. Since argmax(|z|) = argmax(|z|²) (sqrt is monotonic
       on non-negatives), we drop the sqrt:

           proj = dict_atoms_conj @ residue
           abs2 = proj.real * proj.real + proj.imag * proj.imag
           idx = argmax(abs2)
           match = sqrt(abs2[idx])

       Saves N_atoms - 1 sqrts per search call (≈ 10239 ops) at the
       cost of three element-wise array passes (real², imag², sum) vs
       v4's one fused ``np.abs`` ufunc. The trade-off is workload-
       dependent.

Measured impact:

  - Synthetic ``number_wave`` benchmark, order=16, OMP, 30 reps:
    V4.1 = 1.07× over V4, 1.08× over V3. Recon-err divergence: 0.0.

  - Real-data benchmark, 126 biosignal windows (Muse EEG + EMG), OMP
    orders 8 and 16: V4.1 = 1.00× over V4 (aggregate), within timing
    noise. The sqrt cost is dominated by the matmul on the typical
    workload here. Recon-err divergence vs V4 across 252 paired
    decompositions: 0.0.

Verdict: V4.1 is a clean correctness-preserving micro-optimisation. It
helps measurably on tight synthetic benchmarks and is neutral on noisy
real biosignals. Bit-identical to V4 / V3 in output.

Everything else inherits from :class:`ACTv4` unchanged — same OMP path,
same L-BFGS-B refinement, same dictionary build.
"""

from __future__ import annotations

import numpy as np

from .chirplet_v4 import ACTv4


class ACTv41(ACTv4):
    """ACTv4 with the |z|² argmax shortcut in the search step."""

    def _search(self, residue) -> tuple[int, float]:
        if self.complex_form:
            # |<atom, residue>|² = (Re·Re + Im·Im); skip sqrt for argmax.
            proj = self.dict_atoms_conj @ residue   # (n_atoms,) complex
            abs2 = proj.real * proj.real + proj.imag * proj.imag
            idx = int(np.argmax(abs2))
            match = float(np.sqrt(abs2[idx]))
        else:
            # Real-only path: residue is real; projection is real.
            proj = self.dict_atoms @ residue
            abs2 = proj * proj
            idx = int(np.argmax(abs2))
            match = float(np.sqrt(abs2[idx]))
        return idx, match
