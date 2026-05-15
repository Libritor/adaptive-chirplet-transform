"""Adaptive Chirplet Transform for Axiomatic Universe wavefunctions.

Decomposes N=128 wavefunctions into chirplet atoms parameterized by
(tc, fc, logDt, c) — center time, center frequency, log-duration, and
chirp rate. The chirp rate captures "reasoning curvature" that pure
FFT cannot see.

Provides:
  - ChirpletAnalyzer: decompose, similarity, entropy
  - GPU acceleration via CuPy when available
  - numberWave-compatible wavefunction generation
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.optimize import minimize
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .statement import Statement

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False

N_SAMPLES = 128
SPECTRAL_SIGMA = 0.5


class ChirpletAtom(NamedTuple):
    tc: float
    fc: float
    logDt: float
    c: float
    coeff: float


def statement_to_wavefunction(stmt: "Statement", N: int = N_SAMPLES) -> np.ndarray:
    """Map any statement to a deterministic 128-sample wavefunction (for ACT / chirplet edges).

    Uses SHA-256 of the surface text to pick a tone index in 1..127,
    matching the ``number_wave`` construction used in validation tests.
    """
    h = int.from_bytes(
        hashlib.sha256(stmt.text.encode("utf-8")).digest()[:8], "big"
    )
    n = (h % 127) + 1
    return number_wave(n, N=N)


def number_wave(n: int, N: int = N_SAMPLES, sigma: float = SPECTRAL_SIGMA) -> np.ndarray:
    """Gaussian wave packet centered at frequency n/(2N), matching the JS numberWave."""
    center = n / (2.0 * N)
    k = np.arange(N, dtype=np.float32)
    freq = k / N
    psi = (
        np.exp(-((freq - center) ** 2) / (2.0 * sigma ** 2))
        * np.cos(2.0 * np.pi * n * k / N)
    ).astype(np.float32)
    norm = np.linalg.norm(psi)
    if norm > 1e-12:
        psi /= norm
    return psi


class ACT:
    """Adaptive Chirplet Transform adapted for 128-sample wavefunctions.

    Based on the ACT by Nishant Kumar, adapted for short signals typical
    of the Axiomatic Universe framework.
    """

    def __init__(
        self,
        length: int = N_SAMPLES,
        tc_info: tuple = (0, N_SAMPLES, 8),
        fc_info: tuple = (1.0, 48, 3.0),
        logDt_info: tuple = (-2.0, 0.5, 0.5),
        c_info: tuple = (-10, 10, 2.5),
        use_gpu: bool = False,
    ):
        self.length = length
        self.tc_info = tc_info
        self.fc_info = fc_info
        self.logDt_info = logDt_info
        self.c_info = c_info
        self.use_gpu = use_gpu and GPU_AVAILABLE

        self.xp = cp if self.use_gpu else np
        self._generate_dictionary()

    def _generate_dictionary(self):
        tc_vals = np.arange(*self.tc_info)
        fc_vals = np.arange(*self.fc_info)
        logDt_vals = np.arange(*self.logDt_info)
        c_vals = np.arange(*self.c_info)

        params = []
        atoms = []
        for tc in tc_vals:
            for fc in fc_vals:
                for logDt in logDt_vals:
                    for c in c_vals:
                        atom = self._make_atom(tc, fc, logDt, c)
                        if np.linalg.norm(atom) > 1e-12:
                            atoms.append(atom)
                            params.append([tc, fc, logDt, c])

        self.dict_mat = np.array(atoms, dtype=np.float32)
        self.param_mat = np.array(params, dtype=np.float32)

        if self.use_gpu:
            self.dict_mat_gpu = cp.asarray(self.dict_mat)
        else:
            self.dict_mat_gpu = None

    def _make_atom(self, tc: float, fc: float, logDt: float, c: float) -> np.ndarray:
        """Generate a unit-energy Gaussian chirplet atom."""
        Dt = np.exp(np.clip(logDt, -10, 10))
        t = np.arange(self.length, dtype=np.float64)
        gaussian = np.exp(-0.5 * ((t - tc) / max(Dt, 1e-6)) ** 2)
        phase = 2.0 * np.pi * (c * (t - tc) ** 2 + fc * (t - tc)) / self.length
        chirplet = gaussian * np.cos(phase)
        norm = np.linalg.norm(chirplet)
        if norm > 1e-12:
            chirplet /= norm
        return chirplet.astype(np.float32)

    def _search(self, signal: np.ndarray) -> tuple[int, float]:
        """Find best matching dictionary atom."""
        if self.use_gpu and self.dict_mat_gpu is not None:
            sig_gpu = cp.asarray(signal)
            projections = self.dict_mat_gpu @ sig_gpu
            idx = int(cp.argmax(cp.abs(projections)))
            coeff = float(projections[idx].get())
        else:
            projections = self.dict_mat @ signal
            idx = int(np.argmax(np.abs(projections)))
            coeff = float(projections[idx])
        return idx, coeff

    def _refine_cost(self, params, signal):
        atom = self._make_atom(*params)
        return -abs(float(atom @ signal))

    def transform(self, signal: np.ndarray, order: int = 8) -> list[ChirpletAtom]:
        """Decompose signal into `order` chirplet atoms via matching pursuit + BFGS."""
        signal = signal.astype(np.float32)
        residue = signal.copy()
        atoms: list[ChirpletAtom] = []

        for _ in range(order):
            if np.linalg.norm(residue) < 1e-10:
                break

            idx, _ = self._search(residue)
            init_params = self.param_mat[idx].copy()

            result = minimize(
                self._refine_cost, init_params, args=(residue,),
                method="L-BFGS-B",
                options={"maxiter": 50, "ftol": 1e-8}
            )
            refined = result.x

            atom_wave = self._make_atom(*refined)
            coeff = float(atom_wave @ residue)
            residue = residue - atom_wave * coeff

            atoms.append(ChirpletAtom(
                tc=float(refined[0]),
                fc=float(refined[1]),
                logDt=float(refined[2]),
                c=float(refined[3]),
                coeff=coeff
            ))

        return atoms


class ChirpletAnalyzer:
    """High-level API for chirplet analysis of wavefunctions."""

    def __init__(self, use_gpu: bool = False, order: int = 8):
        self.act = ACT(use_gpu=use_gpu)
        self.order = order
        self._cache: dict[int, list[ChirpletAtom]] = {}

    def decompose(self, wave: np.ndarray, cache_key: int | None = None) -> list[ChirpletAtom]:
        """Decompose a wavefunction into chirplet atoms."""
        if cache_key is not None and cache_key in self._cache:
            return self._cache[cache_key]
        atoms = self.act.transform(wave, order=self.order)
        if cache_key is not None:
            self._cache[cache_key] = atoms
        return atoms

    def chirplet_similarity(self, wave_a: np.ndarray, wave_b: np.ndarray,
                            key_a: int | None = None, key_b: int | None = None) -> float:
        """Chirplet-based similarity using the full 4D parameter space.

        Computes a weighted overlap of chirplet atoms from two decompositions.
        Returns value in [0, 1] where 1 = identical decompositions.
        """
        atoms_a = self.decompose(wave_a, cache_key=key_a)
        atoms_b = self.decompose(wave_b, cache_key=key_b)

        if not atoms_a or not atoms_b:
            return 0.0

        total_energy_a = sum(a.coeff ** 2 for a in atoms_a)
        total_energy_b = sum(b.coeff ** 2 for b in atoms_b)
        if total_energy_a < 1e-12 or total_energy_b < 1e-12:
            return 0.0

        sigma_tc = max(5.0, self.act.length / 4)
        sigma_fc = max(5.0, self.act.length / 4)
        sigma_logDt = 2.0
        sigma_c = 10.0

        overlap = 0.0
        for a in atoms_a:
            for b in atoms_b:
                d2 = (
                    ((a.tc - b.tc) / sigma_tc) ** 2 +
                    ((a.fc - b.fc) / sigma_fc) ** 2 +
                    ((a.logDt - b.logDt) / sigma_logDt) ** 2 +
                    ((a.c - b.c) / sigma_c) ** 2
                )
                kernel = np.exp(-0.5 * d2)
                overlap += a.coeff * b.coeff * kernel

        norm = np.sqrt(total_energy_a * total_energy_b)
        similarity = overlap / norm
        return float(np.clip(similarity, 0.0, 1.0))

    def chirplet_entropy(self, wave: np.ndarray, cache_key: int | None = None) -> float:
        """Information-theoretic entropy of chirplet decomposition.

        Measures how energy is distributed across chirplet atoms.
        Low entropy = concentrated (simple structure), high = spread out (complex).
        """
        atoms = self.decompose(wave, cache_key=cache_key)
        if not atoms:
            return 0.0

        energies = np.array([a.coeff ** 2 for a in atoms])
        total = energies.sum()
        if total < 1e-12:
            return 0.0

        probs = energies / total
        probs = probs[probs > 1e-15]
        return float(-np.sum(probs * np.log2(probs)))

    def dominant_chirp_rate(self, wave: np.ndarray, cache_key: int | None = None) -> float:
        """Return the chirp rate of the dominant atom.

        Nonzero chirp rate indicates "reasoning curvature" — the logical
        structure varies across the wavefunction domain.
        """
        atoms = self.decompose(wave, cache_key=cache_key)
        if not atoms:
            return 0.0
        dominant = max(atoms, key=lambda a: abs(a.coeff))
        return dominant.c

    def inner_product_similarity(self, wave_a: np.ndarray, wave_b: np.ndarray) -> float:
        """Standard inner product (Born amplitude) for comparison."""
        dot = float(np.dot(wave_a, wave_b))
        na = float(np.linalg.norm(wave_a))
        nb = float(np.linalg.norm(wave_b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return abs(dot / (na * nb))

    def batch_decompose(self, waves: list[np.ndarray]) -> list[list[ChirpletAtom]]:
        """Decompose multiple wavefunctions (GPU-accelerated if available)."""
        return [self.decompose(w, cache_key=i) for i, w in enumerate(waves)]

    def clear_cache(self):
        self._cache.clear()


def batch_chirplet_similarity_matrix(
    waves: list[np.ndarray],
    analyzer: ChirpletAnalyzer | None = None,
    use_gpu: bool = False
) -> np.ndarray:
    """Compute pairwise chirplet similarity matrix for a list of wavefunctions."""
    if analyzer is None:
        analyzer = ChirpletAnalyzer(use_gpu=use_gpu)

    n = len(waves)
    sim = np.zeros((n, n), dtype=np.float32)

    decomps = [analyzer.decompose(w, cache_key=i) for i, w in enumerate(waves)]

    for i in range(n):
        sim[i, i] = 1.0
        for j in range(i + 1, n):
            s = analyzer.chirplet_similarity(waves[i], waves[j], key_a=i, key_b=j)
            sim[i, j] = s
            sim[j, i] = s

    return sim


def inner_product_similarity_matrix(waves: list[np.ndarray]) -> np.ndarray:
    """Compute pairwise inner product similarity matrix."""
    n = len(waves)
    mat = np.zeros((n, n), dtype=np.float32)
    norms = [np.linalg.norm(w) for w in waves]
    for i in range(n):
        mat[i, i] = 1.0
        for j in range(i + 1, n):
            if norms[i] > 1e-12 and norms[j] > 1e-12:
                s = abs(float(np.dot(waves[i], waves[j])) / (norms[i] * norms[j]))
            else:
                s = 0.0
            mat[i, j] = s
            mat[j, i] = s
    return mat
