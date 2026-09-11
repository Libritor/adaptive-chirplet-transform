# Adaptive Chirplet Transform

A self-contained Python implementation of the **Adaptive Chirplet Transform
(ACT)** together with a chain of refinements that improve off-grid accuracy
and runtime.

The chirplet transform generalises Gabor and wavelet atoms with a *chirp-rate*
parameter, which makes it well suited to non-stationary, frequency-evolving
signals — EEG and other biosignals, radar returns, and gravitational-wave
chirps. This package decomposes a signal into a sum of Gaussian chirplet
atoms, each described by four continuous parameters: centre time `tc`, centre
frequency `fc`, log-duration `logDt`, and chirp rate `c`.

## Version lineage

The improvements accumulate — each version is a (near-)strict superset of the
previous one in reconstruction accuracy. **`ACTv9Asym` is the recommended
default for best accuracy at the symmetric dictionary's cost**; on real EEG,
**`ACTv14Skew(diagonal_seed=False)` reconstructs best in the lineage** at about
1.4× that cost (see *Real-EEG replication of the skew atom*); `ACTv7` remains a
solid symmetric-atom default.

| Module | Version | What it adds |
|---|---|---|
| `chirplet.py` | v1 | Real cosine chirplets, matching pursuit. |
| `chirplet_v3.py` | v3 | Complex Gaussian chirplets, orthogonal matching pursuit (OMP), vectorised dictionary construction, decomposition certificates. |
| `chirplet_v4.py` | v4 | Cholesky-based OMP least-squares solve. |
| `chirplet_v4_1.py` | v4.1 | `|z|^2` argmax search shortcut (skips a per-atom `sqrt` over the dictionary). |
| `chirplet_v5.py` | v5 | **Analytic-gradient** off-grid refinement (L-BFGS-B), seed-centred local bounds, cyclic-coordinate backfit, float64 OMP solve. |
| `chirplet_v6.py` | v6 | v5 + the v4.1 search shortcut + an **FS-aware constructor** that accepts dictionary grids in physical units (seconds, Hz, Hz/s²). |
| `chirplet_v7.py` | v7 | v6 + a **Newton sub-pixel refinement** post-pass — one Newton step on a finite-difference Hessian of the analytic gradient, accepted only if it strictly lowers the residual. |
| `chirplet_v9_asym.py` | v9 | **Asymmetric-Gaussian atom** — separate left/right log-durations (5 params) with a closed-form analytic gradient and Newton polish. **Diagonal seeding** builds the dictionary only on the symmetric diagonal (so it is the same size as v7's) and lets the gradient split the two widths apart during refinement: *seeded symmetric, refined asymmetric*. On held-out EEG it reconstructs **strictly better than the symmetric flagship at equal wall time** (≈ +4–5% lower error at every atom order). Discovered by an LLM-guided family search over `(envelope, phase)` atoms. |
| `chirplet_v10_asym_cubic.py` / `chirplet_v10_asym_log.py` | v10 | Asymmetric envelope with a **cubic** or **logarithmic** phase law (6 params) — for chirps whose chirp rate itself evolves. |
| `chirplet_v11_asym_log_asymchirp.py` | v11 | Asymmetric envelope + log phase + **asymmetric (piecewise) chirp rate** (7 params). |
| `chirplet_v12_full_asym.py` | v12 | **Fully asymmetric** envelope and phase (8 params) — the top rung of the family ladder. |
| `chirplet_v13_skew.py` | v13 | **Skew-normal Gaussian envelope** (5 params: `tc, fc, logDt, skew, c`). A *smooth* onset/decay asymmetry — `Gaussian × (1+erf(skew·d/√2·Dt))` — rather than v9's hard two-width kink; reduces exactly to F0 at `skew=0`. Numerical-gradient reference engine (its refine was a no-op in the first release — fixed; see the note below). |
| `chirplet_v14_skew_analytic.py` | v14 | **The skew-normal atom with the flagship engine** — closed-form analytic gradient (finite-difference gated), Newton polish, and diagonal seeding (seeded symmetric at `skew=0`, refined skew; v7-sized dictionary). Same atom as v13, so `skew=0` is still F0 bit-for-bit. `diagonal_seed=False` seeds the full skew grid (5× the dictionary) and is the best reconstruction in the lineage on real EEG — see *Real-EEG replication of the skew atom*. |

> **Note on the asymmetric atom.** Real bursts (EEG spindles, GW chirps) are
> often slightly asymmetric in time; a single Gaussian width over- or
> under-fits one flank. `ACTv9Asym` fits both flanks while paying only the
> symmetric dictionary's cost, which is why it is the efficiency winner of the
> lineage. A reconstruction gain is a reconstruction gain — whether it helps a
> given downstream task is application-dependent.

> **Note on the skew-normal atom (v13 → v14).** The atom was discovered by a
> *multi-model LLM-guided family search* — Anthropic Claude Fable 5 and Google
> Gemini acting as the proposer/reasoner — extending the paper's closed
> 30-family grammar with new envelope primitives, on a controlled *synthetic*
> burst bank. Two things were wrong with the first `ACTv13Skew` release and
> both are now fixed and measured: its numerical refine never moved an atom off
> its dictionary seed (scipy's default finite-difference step is below the
> float32 atom's noise floor — `test_numerical_refine_actually_refines` pins the
> fix), and it had no analytic gradient. `ACTv14Skew` adds the analytic
> gradient, Newton polish and diagonal seeding, and the section below reports
> what the atom actually does on real held-out EEG. The short version: the
> gradient is load-bearing, the skew atom ties the asymmetric Gaussian at equal
> seeds, and seeding the skew grid is what makes it the best engine here.

## Real-EEG replication of the skew atom

`examples/muse_eeg_skew_replication.py` is the promotion gate the v13 note asked
for. It takes a directory of Muse CSV recordings (Muse-2 / Muse-S, four raw
channels, 256 Hz nominal), cuts 512-sample epochs that pass a timestamp-
contiguity and ADC-rail gate (Bluetooth packet loss varies per recording), and
runs every engine on the *same* real-signal OMP path, same grids, same orders,
with a paired Wilcoxon test against the symmetric flagship F0 (`ACTv7`). The
protocol and decision rule were fixed before the first run and are in the
script's docstring; the committed record is
`examples/muse_eeg_skew_replication_results.json`. Run on 2026-09-11: **157
held-out epochs from 18 recordings of 3 participants** (private data, reported
by content hash; the script re-runs on any Muse CSV directory).

Mean reconstruction error per epoch (relative residual norm, lower is better)
and mean wall seconds, at the headline order 16:

| Engine | dictionary | error | vs F0 | vs `ACTv9Asym` | wall |
|---|---|---|---|---|---|
| F0 `ACTv7` (matched grids) | 1584 | 0.620 | — | +2.4% | 1.15 s |
| `ACTv9Asym` (diagonal seed) | 1584 | 0.608 | −2.4% (p = 7e−12) | — | 1.41 s |
| `ACTv9Asym(diagonal_seed=False)` | 6336 | 0.603 | −3.0% (p = 3e−11) | −0.6% | 1.84 s |
| `ACTv13Skew` (numerical gradient, fixed) | 7920 | 0.624 | +1.7% (p = 0.85) | +4.7% | 6.76 s |
| `ACTv14Skew` (diagonal seed) | 1584 | 0.607 | −2.2% (p = 2e−11) | +0.4% (p = 0.88) | 1.44 s |
| `ACTv14Skew(diagonal_seed=False)` | 7920 | **0.563** | **−8.4%** (p = 3e−17) | **−5.7%** (p = 5e−5) | 1.62 s |

Across orders 8 / 16 / 24 / 32 the full-grid `ACTv14Skew` is 6.5 / 8.4 / 8.7 /
9.0 % below F0 (72–92 % of epochs improved) and 5.0 / 5.2 / 4.4 / 3.0 % below
the asymmetric atom seeded on *its* full width grid (p ≤ 0.015), at 0.86–0.90×
that engine's wall time.

What the numbers say, in order of confidence:

1. **The analytic gradient is load-bearing.** Same atom, same 7920-atom
   dictionary: refined numerically (v13) the error is 12–17 % higher than
   refined analytically (v14), at 3.5–4.6× the wall time. (The pre-fix v13,
   which never refined, was 20–35 % *worse than F0*.)
2. **At equal seeds the skew atom ties the asymmetric Gaussian.** Diagonal-
   seeded `ACTv14Skew` vs `ACTv9Asym`: |difference| < 0.8 %, p ≥ 0.18 at every
   order. The synthetic-bank claim that skew beats asym at matched parameter
   count did **not** replicate at equal dictionary.
3. **Seeding the skew grid is what wins.** Full-grid `ACTv14Skew` beats every
   engine in the lineage at every order, including the asymmetric atom on its
   own full grid, and is faster than that one.
4. **Not a certified bar win.** Against the discovery pipeline's six-point
   held-out acceptance bar (≥3 % mean gain at every order, ≥70 % of epochs
   improved, no epoch regressed >15 %, Wilcoxon p < 0.01, wall ≤ 2× F0, positive
   at all orders) the full-grid `ACTv14Skew` passes five points and fails one:
   the worst single epoch regressed 16.9 % / 35.3 % vs F0 at orders 16 / 24. No
   engine in the lineage passes the bar on this data (`ACTv9Asym` fails the 3 %
   and no-regression clauses too), so the result is reported as an improvement
   with a stated failure mode, not as a validated successor.

Reproduce on your own recordings:

```bash
python examples/muse_eeg_skew_replication.py --data /path/to/muse_csvs          # full protocol
python examples/muse_eeg_skew_replication.py --data /path/to/muse_csvs --quick  # smoke run
python examples/skew_chirplet_v14.py                                            # one burst, four engines
```

## Install

```bash
pip install -e .
# for the gravitational-wave example (adds h5py, matplotlib, gwosc):
pip install -e ".[examples]"
```

Core requirements are only `numpy` and `scipy`.

## Quick start

```python
import numpy as np
from act import ACTv7

# a short up-chirp: 40 Hz sweeping up at 60 Hz/s
fs = 512
t = np.arange(fs) / fs
x = np.cos(2 * np.pi * (40 * t + 30 * t**2)).astype(np.float64)

act = ACTv7(length=len(x), FS=fs,
            fc_info=(20.0, 120.0, 2.0),     # centre frequency grid, Hz
            logDt_info=(-4.0, -1.0, 0.5),   # log-duration grid, log-seconds
            c_info=(-80.0, 80.0, 10.0))     # chirp-rate grid, Hz/s^2
atoms, cert = act.transform(x, order=4, method="omp")

print(f"reconstruction error: {cert.reconstruction_error:.4f}")
for a in atoms:
    print(f"  tc={a.tc:.1f}  fc={a.fc:.2f}  logDt={a.logDt:.2f}  c={a.c:.2f}")
```

`ACTv6` / `ACTv7` also accept sample-domain grids directly (just omit `FS`).
`for_eeg(...)` and `for_eeg_v7(...)` are convenience factories pre-tuned for
EEG band decomposition.

### Asymmetric atom (recommended for best accuracy)

```python
import numpy as np
from act import ACTv9Asym

# diagonal seeding is on by default: same dictionary cost as ACTv7,
# but the atom's left/right widths are split apart during refinement.
act = ACTv9Asym(length=len(x))
atoms, cert = act.transform(x, order=4)
print(f"energy explained: {cert.energy_explained_fraction:.4f}")
```

On time-asymmetric bursts (e.g. fast rise / slow decay) the asymmetric atom
explains markedly more energy at the same atom count and wall-clock cost — see
`examples/asymmetric_chirplet_v9.py`.

## Gravitational-wave example

`examples/gw190521_act.py` reproduces the multi-atom ACT analysis of the
GW190521 binary-black-hole merger from the accompanying paper. It downloads
LIGO Hanford open strain data via GWOSC, band-passes and whitens it, and runs
the V6/V7 ACT with a noise-only overfitting control:

```bash
pip install -e ".[examples]"
python examples/gw190521_act.py
```

On the burst-dominated 0.24 s window, a single off-grid-refined chirplet
captures `R^2 = 0.75` of the whitened-strain energy, versus `R^2 = 0.35` for a
brute-force single-chirplet template search. Running the identical ACT on a
signal-free window quantifies overfitting — the signal-minus-noise `R^2` gap
is the honestly-explained signal fraction.

### Chirplet families: which atom for which source?

`examples/gw_family_comparison.py` runs the symmetric Gaussian and the V9–V12
families on **both** GW190521 and GW150914 under the same noise-controlled
metric. The best family is **source-dependent**: an asymmetric *envelope* (V9)
gives the best single-atom signal-minus-noise gap on the short, time-asymmetric
GW190521 merger (`0.358 → 0.366`), whereas a higher-order *phase*
(cubic/logarithmic/fully-asymmetric, V10–V12) wins on the long,
strongly-accelerating GW150914 inspiral (single-atom `R^2 = 0.49 → 0.67`,
gap `+34–41%`). In each case the noise control rejects the families whose
higher `R^2` is merely fitted detector noise.

```bash
python examples/gw_family_comparison.py          # both events
python examples/gw_family_comparison.py 190521   # one event
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Citing this work

If you use this code, please cite the accompanying paper:

> A. Vicol, S. A. Sher, X. Chen, and S. Mann, "Chirplet-Based Analysis of
> Gravitational-Waves: From Classical Chirplets to Best Chirplet Chains,"
> 2026.

and this repository:
`https://gitlab.com/adaptive-chirplet-transform/adaptive-chirplet-transform`.

The chirplet transform and the adaptive chirplet transform were introduced by
S. Mann and S. Haykin (Vision Interface '91; *Optical Engineering* **31**(6),
1992; *IEEE Trans. Signal Processing* **43**(11), 1995).

## License

Released under the MIT License — see [LICENSE](LICENSE).
