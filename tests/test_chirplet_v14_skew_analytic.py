"""Tests for ACTv14Skew -- the skew-normal chirplet with an analytic gradient.

The gates, in the order a reader should trust them:
  1. the atom is v13's atom bit-for-bit (so skew==0 is still F0 exactly);
  2. every analytic partial derivative of the normalised atom matches a central
     finite difference at random interior parameters (the load-bearing gate);
  3. the cost gradient matches a finite difference of the cost;
  4. at identical seeds on identical residues the analytic refine reaches a cost
     at least as low as v13's numerical refine (up to solver tolerance);
  5. the Newton polish never worsens the cost it is asked to polish;
  6. diagonal seeding builds the symmetric-sized dictionary, the transform runs,
     the residual never grows, and the skew parameter is actually exercised.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from act import ACTv13Skew, ACTv14Skew, ACTv9Asym, skew_make_atom
from act.chirplet_v14_skew_analytic import skew_atom_and_grad, skew_cost_and_grad
from act.chirplet_v3 import make_atom as v3_make_atom

LEN = 512
RNG = np.random.default_rng(1234)


def _asym_burst(n=LEN, tc=256, rise=12.0, decay=60.0, f0=0.10, chirp=3e-4):
    t = np.arange(n, dtype=float)
    d = t - tc
    width = np.where(d < 0, rise, decay)
    x = np.exp(-0.5 * (d / width) ** 2) * np.cos(2 * np.pi * (f0 * d + chirp * d * d))
    return (x / np.linalg.norm(x)).astype(np.float64)


def _random_interior_params(k):
    """Parameters away from every clip so the derivative is the true one."""
    out = []
    for _ in range(k):
        out.append(np.array([
            RNG.uniform(120.0, 400.0),        # tc
            RNG.uniform(3.0, 60.0),           # fc
            RNG.uniform(2.0, 5.0),            # logDt
            RNG.uniform(-3.0, 3.0),           # skew
            RNG.uniform(-9.0, 9.0),           # c
        ]))
    return out


# 1 -- same atom as v13 -------------------------------------------------------
def test_atom_is_v13_atom_and_skew_zero_is_f0():
    for p in _random_interior_params(4):
        psi, *_ = skew_atom_and_grad(*p, length=LEN)
        ref = skew_make_atom(*p, length=LEN).astype(np.complex128)
        assert float(np.max(np.abs(psi - ref))) < 1e-6
    g = v3_make_atom(200, 20.0, 3.0, 5.0, length=LEN).astype(np.complex128)
    psi0, *_ = skew_atom_and_grad(200, 20.0, 3.0, 0.0, 5.0, length=LEN)
    assert float(np.max(np.abs(psi0 - g))) < 1e-6


# 2 -- analytic atom gradient == central finite difference -------------------
def test_atom_gradient_matches_finite_differences():
    h = 1e-5
    worst = 0.0
    for p in _random_interior_params(8):
        _, *grads = skew_atom_and_grad(*p, length=LEN)
        for k in range(5):
            pp, pm = p.copy(), p.copy()
            pp[k] += h
            pm[k] -= h
            fd = (skew_atom_and_grad(*pp, length=LEN)[0]
                  - skew_atom_and_grad(*pm, length=LEN)[0]) / (2 * h)
            scale = max(float(np.max(np.abs(fd))), 1e-8)
            rel = float(np.max(np.abs(grads[k] - fd))) / scale
            worst = max(worst, rel)
            assert rel < 1e-5, f"param {k}: analytic vs FD relative error {rel:.2e}"
    assert worst < 1e-5


# 3 -- cost gradient == finite difference of the cost ------------------------
def test_cost_gradient_matches_finite_differences():
    x = _asym_burst() + 0.05 * RNG.standard_normal(LEN)
    res = x.astype(np.complex128)
    h = 1e-6
    for p in _random_interior_params(6):
        c0, g = skew_cost_and_grad(p, res, LEN)
        for k in range(5):
            pp, pm = p.copy(), p.copy()
            pp[k] += h
            pm[k] -= h
            fd = (skew_cost_and_grad(pp, res, LEN)[0] - skew_cost_and_grad(pm, res, LEN)[0]) / (2 * h)
            assert abs(g[k] - fd) < 1e-5 * max(1.0, abs(fd)), \
                f"cost grad param {k}: analytic {g[k]:.6e} vs FD {fd:.6e}"


# 4 -- analytic refine reaches the numerical refine's cost, faster --------------
def test_analytic_refine_reaches_numerical_refine_cost():
    """Two local optimisers on a non-convex cost need not stop at the same point, so
    the contract is: from the same seed the analytic refine reaches the numerical
    refine's cost to within 1e-4 (the improvement itself is ~0.4) and takes no longer."""
    import time
    x = _asym_burst(rise=10.0, decay=70.0)
    res = x.astype(np.complex64)
    v13 = ACTv13Skew(length=LEN)
    v14 = ACTv14Skew(length=LEN, diagonal_seed=False, newton=False)
    seeds = [v13.dict_params[v13._search(res)].copy()]
    seeds.append(seeds[0] + np.array([5.0, 1.0, 0.2, 0.5, 1.0]))
    t13 = t14 = 0.0
    for seed in seeds:
        t0 = time.perf_counter(); p13 = v13._refine(seed, res); t13 += time.perf_counter() - t0
        t0 = time.perf_counter(); p14 = v14._refine(seed, res); t14 += time.perf_counter() - t0
        c_seed = -abs(complex(skew_make_atom(*seed, length=LEN).conj() @ res))
        c13 = -abs(complex(skew_make_atom(*p13, length=LEN).conj() @ res))
        c14 = -abs(complex(skew_make_atom(*p14, length=LEN).conj() @ res))
        assert c14 < c_seed - 0.05 and c13 < c_seed - 0.05, "a refine barely moved"
        assert c14 <= c13 + 1e-4, f"analytic refine cost {c14:.6f} worse than numerical {c13:.6f}"
    assert t14 <= t13, f"analytic refine slower than numerical ({t14:.3f}s vs {t13:.3f}s)"


# 5 -- Newton polish never worsens ------------------------------------------
def test_newton_polish_never_worsens_cost():
    x = _asym_burst(rise=10.0, decay=70.0) + 0.02 * RNG.standard_normal(LEN)
    res = x.astype(np.complex64)
    no_newton = ACTv14Skew(length=LEN, newton=False)
    with_newton = ACTv14Skew(length=LEN, newton=True)
    seed = no_newton.dict_params[no_newton._search(res)].copy()
    p_a = no_newton._refine(seed, res)
    p_b = with_newton._refine(seed, res)
    c_a = -abs(complex(skew_make_atom(*p_a, length=LEN).conj() @ res))
    c_b = -abs(complex(skew_make_atom(*p_b, length=LEN).conj() @ res))
    assert c_b <= c_a + 1e-9


# 6 -- engine: diagonal seeding, monotone residual, skew exercised -----------
def test_diagonal_seed_is_symmetric_dictionary_size_and_transform_runs():
    x = _asym_burst(rise=8.0, decay=70.0)
    v14 = ACTv14Skew(length=LEN)
    v9 = ACTv9Asym(length=LEN, diagonal_seed=True)
    assert v14.dict_atoms.shape[0] == v9.dict_atoms.shape[0] == 1584
    full = ACTv14Skew(length=LEN, diagonal_seed=False)
    assert full.dict_atoms.shape[0] == 5 * 1584
    atoms, cert = v14.transform(x, order=4)
    assert len(atoms) == 4
    hist = cert.residual_energy_history
    assert hist[-1] <= hist[0] + 1e-9
    assert 0.0 <= cert.reconstruction_error <= 1.0
    assert cert.energy_explained_fraction > 0.3
    assert any(abs(a["skew"]) > 1e-3 for a in cert.atoms), "skew never left the diagonal seed"
    assert cert.atom_form == "skew_gaussian_complex_analytic_diag"


if __name__ == "__main__":
    test_atom_is_v13_atom_and_skew_zero_is_f0()
    test_atom_gradient_matches_finite_differences()
    test_cost_gradient_matches_finite_differences()
    test_analytic_refine_reaches_numerical_refine_cost()
    test_newton_polish_never_worsens_cost()
    test_diagonal_seed_is_symmetric_dictionary_size_and_transform_runs()
    print("all ACTv14Skew tests passed")


def test_numerical_path_takes_its_finite_difference_step_from_the_constructor():
    """The paper's skew-nd* engine is the numerical path with h=1e-4; the step is a
    constructor argument so a replication can name it, and the default stays FD_EPS."""
    from act.chirplet_v13_skew import FD_EPS
    default = ACTv14Skew(length=128, tc_info=(0, 128, 16), analytic_grad=False, newton=False)
    named = ACTv14Skew(length=128, tc_info=(0, 128, 16), analytic_grad=False, newton=False,
                       fd_eps=1e-4)
    assert default.fd_eps == FD_EPS
    assert named.fd_eps == 1e-4
    rng = np.random.default_rng(3)
    x = rng.standard_normal(128)
    x = x / np.linalg.norm(x)
    _, c_default = default.transform(x, order=2)
    _, c_named = named.transform(x, order=2)
    assert np.isfinite(c_default.reconstruction_error) and np.isfinite(c_named.reconstruction_error)
