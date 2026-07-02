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
default for best accuracy at equal cost**; `ACTv7` remains a solid
symmetric-atom default.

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
| `chirplet_v13_skew.py` | v13 | **Experimental — skew-normal Gaussian envelope** (5 params: `tc, fc, logDt, skew, c`). A *smooth* onset/decay asymmetry — `Gaussian × (1+erf(skew·d/√2·Dt))` — rather than v9's hard two-width kink; reduces exactly to F0 at `skew=0`. See the note below. |

> **Note on the asymmetric atom.** Real bursts (EEG spindles, GW chirps) are
> often slightly asymmetric in time; a single Gaussian width over- or
> under-fits one flank. `ACTv9Asym` fits both flanks while paying only the
> symmetric dictionary's cost, which is why it is the efficiency winner of the
> lineage. A reconstruction gain is a reconstruction gain — whether it helps a
> given downstream task is application-dependent.

> **Note on `ACTv13Skew` (experimental).** This atom was discovered by a
> *multi-model LLM-guided family search* — Anthropic Claude Fable 5 and Google
> Gemini acting as the proposer/reasoner (the OpenAI leg was quota-blocked at
> run time), extending the paper's closed 30-family grammar with new envelope
> primitives and gating every candidate through the identical OMP pipeline. The
> smooth skew-normal envelope beats the asymmetric Gaussian **at matched
> parameter count for every phase law** on a controlled *synthetic* burst bank
> (+2% to +9.5% lower reconstruction error at order 16; the win is largest with
> a logarithmic phase). **This has not yet been confirmed on the real held-out
> EEG that the `ACTv9Asym` result rests on**, so `ACTv13Skew` is a *candidate*
> atom, not a validated successor to v9–v12. It also refines with a numerical
> (not yet analytic) gradient, so it is slower per OMP run than the flagship
> engine — use it where reconstruction quality, not latency, is the budget. To
> promote it: replicate on real EEG with the paper's Wilcoxon protocol and add a
> closed-form analytic gradient + Newton polish (as `ACTv9Asym` has).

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
