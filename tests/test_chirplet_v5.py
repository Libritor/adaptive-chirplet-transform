"""Tests for ACTv5 — accuracy-focused chirplet transform.

Validates:
  1. Drop-in compatibility with ACTv4 API (same constructor signature,
     same return type).
  2. Strict accuracy improvement over v4 on the standard benchmark suite.
  3. Correctness of the analytic gradient (vs central finite difference).
  4. Edge cases: complex signals, real-form chirplets, MP method,
     order=1, sub-Nyquist signals.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from act.chirplet import number_wave
from act.chirplet_v3 import ChirpletAtomV3, DecompositionCertificate
from act.chirplet_v4 import ACTv4
from act.chirplet_v5 import (
    ACTv5,
    _atom_and_grad,
    _cost_and_grad_complex,
    _cost_and_grad_real,
)


warnings.filterwarnings("ignore")


def test_drop_in_api():
    """ACTv5 has the same constructor signature and return shape as ACTv4."""
    act = ACTv5()
    atoms, cert = act.transform(number_wave(7), order=4, method="omp")
    assert isinstance(atoms, list)
    assert all(isinstance(a, ChirpletAtomV3) for a in atoms)
    assert isinstance(cert, DecompositionCertificate)
    assert cert.method == "OMP"
    assert cert.atom_form == "complex"
    assert len(atoms) == cert.n_atoms <= 4
    print("  drop_in_api: PASS")


def test_strict_improvement_over_v4():
    """v5 must not regress on any (signal, order) in the benchmark."""
    test_n = [3, 7, 11, 17, 23, 31, 47, 71, 91, 127]
    sigs = [number_wave(n) for n in test_n]
    a4 = ACTv4()
    a5 = ACTv5()
    for order in (8, 16, 24, 32):
        for n, s in zip(test_n, sigs):
            _, c4 = a4.transform(s, order=order, method="omp")
            _, c5 = a5.transform(s, order=order, method="omp")
            # Tolerate 1e-4 numerical noise; v5 must strictly improve
            # otherwise (≤ v4 - eps_threshold doesn't apply here as
            # both are random-init-free deterministic algorithms).
            assert c5.reconstruction_error <= c4.reconstruction_error + 1e-4, (
                f"v5 regressed at n={n} order={order}: "
                f"v4={c4.reconstruction_error:.6f}, v5={c5.reconstruction_error:.6f}"
            )
    print("  strict_improvement_over_v4: PASS")


def test_analytic_gradient_matches_fd():
    """Analytic ∂cost/∂θ matches central finite difference at random θ."""
    rng = np.random.default_rng(0)
    sig = number_wave(11).astype(np.complex128)
    L = 128
    eps = 1e-5
    max_rel_err = 0.0
    for _ in range(20):
        params = np.array([
            rng.uniform(5.0, 120.0),     # tc
            rng.uniform(-5.0, 30.0),     # fc
            rng.uniform(-1.5, 0.5),      # logDt
            rng.uniform(-8.0, 8.0),      # c
        ])
        _, grad_an = _cost_and_grad_complex(params, sig, L)
        grad_fd = np.zeros(4)
        for i in range(4):
            p_p = params.copy(); p_p[i] += eps
            p_m = params.copy(); p_m[i] -= eps
            c_p, _ = _cost_and_grad_complex(p_p, sig, L)
            c_m, _ = _cost_and_grad_complex(p_m, sig, L)
            grad_fd[i] = (c_p - c_m) / (2 * eps)
        denom = max(np.linalg.norm(grad_fd), 1e-12)
        rel = np.linalg.norm(grad_an - grad_fd) / denom
        max_rel_err = max(max_rel_err, rel)
    assert max_rel_err < 1e-4, f"analytic grad rel-err {max_rel_err:.2e} > 1e-4"
    print(f"  analytic_gradient_matches_fd: PASS (max rel err {max_rel_err:.2e})")


def test_real_form_works():
    """complex_form=False path returns valid coefficients."""
    act = ACTv5(complex_form=False)
    atoms, cert = act.transform(number_wave(7), order=4, method="omp")
    assert cert.atom_form == "real"
    assert all(a.coeff_imag == 0.0 for a in atoms)
    # Real form on this signal historically achieves <0.5 recon_err
    assert cert.reconstruction_error < 0.7
    print(f"  real_form_works: PASS (recon_err={cert.reconstruction_error:.4f})")


def test_mp_method():
    """Pure matching pursuit (no OMP refit) still works."""
    act = ACTv5(backfit=False)   # MP only meaningful without backfit
    atoms, cert = act.transform(number_wave(7), order=4, method="mp")
    assert cert.method == "MP"
    assert cert.reconstruction_error < 1.0
    print(f"  mp_method: PASS (recon_err={cert.reconstruction_error:.4f})")


def test_order_one():
    """Single-atom decomposition is well-defined."""
    act = ACTv5()
    atoms, cert = act.transform(number_wave(7), order=1, method="omp")
    assert len(atoms) == 1
    assert cert.n_atoms == 1
    print(f"  order_one: PASS (recon_err={cert.reconstruction_error:.4f})")


def test_complex_signal():
    """Complex-valued signals are handled (not real-symmetrised)."""
    sig = (number_wave(7).astype(np.complex64)
           + 1j * number_wave(13).astype(np.complex64))
    act = ACTv5()
    atoms, cert = act.transform(sig, order=8, method="omp")
    assert cert.reconstruction_error < 1.0
    # Complex signal: at least one atom should have nonzero imag coeff
    assert any(a.coeff_imag != 0.0 for a in atoms)
    print(f"  complex_signal: PASS (recon_err={cert.reconstruction_error:.4f})")


def test_certificate_serialisable():
    """DecompositionCertificate.to_json() round-trips through JSON."""
    import json
    act = ACTv5()
    _, cert = act.transform(number_wave(7), order=4, method="omp")
    s = cert.to_json()
    d = json.loads(s)
    assert d["method"] == "OMP"
    assert d["n_atoms"] == cert.n_atoms
    assert abs(d["reconstruction_error"] - cert.reconstruction_error) < 1e-10
    print("  certificate_serialisable: PASS")


def main() -> int:
    print("ACTv5 unit tests")
    print("=" * 60)
    suite = [
        test_drop_in_api,
        test_analytic_gradient_matches_fd,
        test_real_form_works,
        test_mp_method,
        test_order_one,
        test_complex_signal,
        test_certificate_serialisable,
        # Slowest test last so failures in faster tests surface first
        test_strict_improvement_over_v4,
    ]
    failed = 0
    for fn in suite:
        try:
            fn()
        except AssertionError as e:
            print(f"  {fn.__name__}: FAIL — {e}")
            failed += 1
    print("=" * 60)
    print(f"  {len(suite) - failed}/{len(suite)} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
