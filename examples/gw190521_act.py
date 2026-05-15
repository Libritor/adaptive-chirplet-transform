"""GW190521 Adaptive Chirplet Transform example.

Reproduces the multi-atom ACT analysis of the GW190521 binary-black-hole
merger reported in:

    A. Vicol, S. A. Sher, X. Chen, S. Mann, "Chirplet-Based Analysis of
    Gravitational-Waves: From Classical Chirplets to Best Chirplet Chains."

The script:
  1. Downloads (or loads from cache) 32 s of LIGO Hanford (H1) strain around
     GW190521 from the Gravitational Wave Open Science Center (GWOSC).
  2. Band-passes (40-100 Hz), notches 60 Hz, and whitens the strain.
  3. Runs the V6 and V7 ACT on a 0.24 s burst-dominated window and records the
     reconstruction energy ratio R^2 = ||s_hat||^2 / ||s||^2 at every order.
  4. Runs the *identical* ACT on a signal-free noise-only window as an
     overfitting control -- the signal-minus-noise R^2 gap is the
     honestly-explained signal fraction.
  5. Computes a brute-force single-chirplet baseline on the same window.
  6. Writes reconstruction / energy-ratio / residual figures and a JSON
     summary to examples/output/.

Requires the `examples` extra:

    pip install -e ".[examples]"      # numpy, scipy, h5py, matplotlib, gwosc
    python examples/gw190521_act.py
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Make the `act` package importable when run directly from a fresh clone.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import h5py
from scipy import signal as sp_signal
from scipy.signal import welch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from act.chirplet_v6 import ACTv6
from act.chirplet_v7 import ACTv7
from act.chirplet_v3 import make_atom

OUTDIR = Path(__file__).resolve().parent / "output"
OUTDIR.mkdir(parents=True, exist_ok=True)
GW_HDF5 = OUTDIR / "H-H1_GWOSC_4KHZ_R1-1242442952-32.hdf5"
GPS_EVENT = 1242442967.4

# Tuned analysis configuration.
HALF_S = 0.12          # half-window, seconds (=> 0.24 s window)
TARGET_FS = 512.0      # analysis sample rate after decimation
FC_HI_HZ = 120.0       # top of the centre-frequency grid
C_SPAN = 50.0          # chirp-rate grid half-span
DT_LO_MS = 6.0         # shortest chirplet duration
DT_HI_MS = 80.0        # longest chirplet duration
MAX_ORDER = 24         # highest decomposition order to sweep


def ensure_strain_file(path: Path = GW_HDF5) -> Path:
    """Return a path to the 32 s, 4 kHz H1 strain file around GW190521,
    downloading it from GWOSC if it is not already cached."""
    if path.exists():
        return path
    print(f"[data] {path.name} not cached -- fetching from GWOSC ...")
    try:
        from gwosc.locate import get_urls
    except ImportError:
        raise SystemExit(
            "gwosc is required to download the strain data.\n"
            "  pip install gwosc\n"
            "or manually download the 4 kHz, 32 s H1 strain file covering "
            f"GPS {int(GPS_EVENT)} from https://gwosc.org/ and place it at:\n"
            f"  {path}"
        )
    import urllib.request

    urls = get_urls("H1", int(GPS_EVENT) - 8, int(GPS_EVENT) + 8,
                    sample_rate=4096, format="hdf5")
    if not urls:
        raise SystemExit("GWOSC returned no strain URLs for GW190521 (H1).")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[data] downloading {urls[0]}")
    urllib.request.urlretrieve(urls[0], path)
    return path


def load_whitened():
    """Load, band-pass, notch and whiten the H1 strain around GW190521."""
    fs = 4096.0
    with h5py.File(ensure_strain_file(), "r") as f:
        strain = f["strain"]["Strain"][()]
        gps_start = float(f["meta"]["GPSstart"][()])
    t_abs = gps_start + np.arange(len(strain)) / fs
    mask = (t_abs >= GPS_EVENT - 8.0) & (t_abs <= GPS_EVENT + 2.0)
    t_win = t_abs[mask] - GPS_EVENT
    sw = sp_signal.detrend(strain[mask])
    low, high = 40 / (0.5 * fs), 100.0 / (0.5 * fs)
    b, a = sp_signal.butter(4, [low, high], btype="bandpass")
    sw = sp_signal.filtfilt(b, a, sw)
    bn, an = sp_signal.iirnotch(60.0, 30.0, fs)
    sw = sp_signal.filtfilt(bn, an, sw)
    f_psd, psd = welch(strain, fs=fs, nperseg=int(4 * fs))
    Nt = len(sw)
    freqs = np.fft.rfftfreq(Nt, d=1 / fs)
    hf = np.fft.rfft(sw)
    psd_i = np.interp(freqs, f_psd, psd)
    white = np.fft.irfft(hf / (np.sqrt(psd_i) + 1e-24), n=Nt)
    return fs, t_win, white


def extract_window(t_win, white, fs, centre_s, half_s, target_fs=TARGET_FS):
    """Decimate to `target_fs` then extract a +/- half_s window about centre_s."""
    decim = int(round(fs / target_fs))
    x_ds = sp_signal.decimate(white, decim, ftype="fir", zero_phase=True)
    t_ds = t_win[::decim][:len(x_ds)]
    m = (t_ds >= centre_s - half_s) & (t_ds <= centre_s + half_s)
    x = x_ds[m]
    t = t_ds[m]
    x = x / (np.std(x) + 1e-24)
    return t, x


def build_act(cls, N, fs_a, **extra):
    """Build a physics-tuned ACT (V6 or V7) for an N-sample, fs_a-Hz window."""
    win_s = N / fs_a
    fc_lo = 20.0 * win_s
    fc_hi = FC_HI_HZ * win_s
    fc_step = max(0.5, (fc_hi - fc_lo) / 36.0)
    logdt_lo = math.log(max(2.0, DT_LO_MS / 1000.0 * fs_a))
    logdt_hi = math.log(max(3.0, DT_HI_MS / 1000.0 * fs_a))
    logdt_step = max(0.25, (logdt_hi - logdt_lo) / 7.0)
    return cls(
        length=N,
        tc_info=(0, N, max(1, N // 32)),
        fc_info=(fc_lo, fc_hi, fc_step),
        logDt_info=(logdt_lo, logdt_hi, logdt_step),
        c_info=(-C_SPAN, C_SPAN, max(1.0, 2 * C_SPAN / 14.0)),
        complex_form=True,
        sub_grid=True,
        backfit_passes=2,
        **extra,
    )


def r2_per_order(act, x, max_order):
    """Reconstruction energy ratio R^2 at every decomposition order."""
    x64 = x.astype(np.float64)
    sig_energy = float(np.dot(x64, x64))
    _, cert = act.transform(x64, order=max_order, emit_certificate=True)
    out = []
    if cert and hasattr(cert, "residual_energy_history"):
        for k in range(1, len(cert.residual_energy_history)):
            res = cert.residual_energy_history[k]
            out.append((k, 1.0 - res / sig_energy))
    return out


def reconstruct(act, x, order):
    """Sum the first `order` chirplet atoms into a real reconstruction."""
    x64 = x.astype(np.float64)
    atoms, _ = act.transform(x64, order=order, emit_certificate=True)
    recon = np.zeros(len(x64), dtype=np.complex128)
    for atom in atoms:
        a = make_atom(atom.tc, atom.fc, atom.logDt, atom.c,
                      length=len(x64), complex_form=True)
        recon += complex(atom.coeff_real, atom.coeff_imag) * a
    return np.real(recon)


def brute_force_baseline(t, x):
    """Single-best-chirplet brute-force template search (discrete unit-norm),
    on the SAME window as the ACT -- the paper's single-chirplet baseline."""
    def cm(t0, f0, Q, d):
        tau = t - t0
        A = (8 * np.pi * f0**2 / Q**2) ** 0.25
        env = np.exp(-(2 * np.pi * f0) ** 2 * tau**2 / Q**2)
        ph = 2 * np.pi * (f0 * tau + 0.5 * d * tau**2)
        psi = A * env * np.exp(1j * ph)
        nrm = np.sqrt(np.real(np.vdot(psi, psi)))
        return psi / nrm if nrm > 0 else psi

    sig_energy = float(np.real(np.vdot(x, x)))
    best_E = -1.0
    for t0 in np.linspace(-0.08, 0.08, 9):
        for f0 in np.linspace(30, 200, 13):
            for Q in (8.0, 16.0, 32.0, 64.0):
                for d in np.linspace(-600, 600, 9):
                    E = abs(np.vdot(cm(t0, f0, Q, d), x)) ** 2
                    if E > best_E:
                        best_E = E
    return best_E / (sig_energy + 1e-24)


def main() -> int:
    print("=" * 78)
    print("GW190521 ACT -- multi-atom analysis with a noise-only control")
    print("=" * 78)
    fs, t_win, white = load_whitened()

    # Signal window, centred on the event.
    t_sig, x_sig = extract_window(t_win, white, fs, 0.0, HALF_S)
    # Noise-only window: same length, 4 s before the event (no GW signal).
    t_noise, x_noise = extract_window(t_win, white, fs, -4.0, HALF_S)
    L = min(len(x_sig), len(x_noise))
    x_sig, t_sig = x_sig[:L], t_sig[:L]
    x_noise = x_noise[:L]
    print(f"\n[windows] {L}-sample signal + noise-only windows (+/-{HALF_S} s)")

    print("[V7] signal window ...")
    v7_sig = build_act(ACTv7, L, TARGET_FS, newton_refine=True)
    sig_curve = r2_per_order(v7_sig, x_sig, MAX_ORDER)
    print("[V7] noise-only window (overfitting control) ...")
    v7_noise = build_act(ACTv7, L, TARGET_FS, newton_refine=True)
    noise_curve = r2_per_order(v7_noise, x_noise, MAX_ORDER)
    print("[V6] signal window ...")
    v6_sig = build_act(ACTv6, L, TARGET_FS)
    v6_curve = r2_per_order(v6_sig, x_sig, MAX_ORDER)
    print("[baseline] brute-force single chirplet ...")
    bf_R2 = brute_force_baseline(t_sig, x_sig)

    sig_d, noise_d, v6_d = dict(sig_curve), dict(noise_curve), dict(v6_curve)
    print(f"\n{'order':>5s} {'V6 R2':>8s} {'V7 R2':>8s} {'noise R2':>9s} {'gap':>8s}")
    print(f"{'BF':>5s} {'':>8s} {bf_R2:>8.4f} {'':>9s} {'':>8s}")
    gaps = []
    for k in sorted(sig_d):
        gap = sig_d[k] - noise_d.get(k, 0.0)
        gaps.append((k, gap))
        if k <= 8 or k % 4 == 0:
            print(f"{k:>5d} {v6_d.get(k, 0):>8.4f} {sig_d[k]:>8.4f} "
                  f"{noise_d.get(k, 0):>9.4f} {gap:>8.4f}")
    best_k, best_gap = max(gaps, key=lambda kv: kv[1])
    print(f"\n[headline] largest signal-minus-noise gap at {best_k} atom(s): "
          f"signal R2={sig_d[best_k]:.3f}, noise R2={noise_d.get(best_k, 0):.3f}, "
          f"gap={best_gap:.3f}")

    HEAD_K = 3
    recon_head = reconstruct(v7_sig, x_sig, HEAD_K)
    recon_8 = reconstruct(v7_sig, x_sig, 8)

    # Figure 1: reconstruction.
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_sig, x_sig, color="0.45", lw=1.1, label="Whitened strain (data)")
    ax.plot(t_sig, recon_head, color="tab:blue", lw=1.8,
            label=f"V7 ACT, {HEAD_K} atoms (R$^2$={sig_d[HEAD_K]:.3f})")
    ax.plot(t_sig, recon_8, color="tab:green", lw=1.2, ls="-.", alpha=0.8,
            label=f"V7 ACT, 8 atoms (R$^2$={sig_d.get(8, 0):.3f})")
    ax.set_xlabel("Time relative to event [s]")
    ax.set_ylabel("Whitened strain (normalized)")
    ax.set_title("GW190521: tuned multi-atom Adaptive Chirplet Transform")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTDIR / "act_v7_reconstruction.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: energy ratio vs order with the noise-only control.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ks = sorted(sig_d)
    ax.plot(ks, [v6_d.get(k, 0) for k in ks], "o-", color="tab:green",
            ms=4, label="V6 ACT (signal)")
    ax.plot(ks, [sig_d[k] for k in ks], "s-", color="tab:blue",
            ms=4, label="V7 ACT (signal)")
    ax.plot(ks, [noise_d.get(k, 0) for k in ks], "^--", color="tab:red",
            ms=4, label="V7 ACT (noise-only control)")
    ax.fill_between(ks, [noise_d.get(k, 0) for k in ks],
                    [sig_d[k] for k in ks], alpha=0.15, color="tab:blue",
                    label="genuine signal (signal $-$ noise gap)")
    ax.set_xlabel("Number of chirplet atoms (decomposition order)")
    ax.set_ylabel("Reconstruction energy ratio R$^2$")
    ax.set_title("GW190521: reconstruction quality vs atom count")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, ls=":", alpha=0.6)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(OUTDIR / "act_energy_ratio_vs_order.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: reconstruction and residual.
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(t_sig, x_sig, color="0.45", lw=1.1, label="Data")
    axes[0].plot(t_sig, recon_head, color="tab:blue", lw=1.6,
                 label=f"V7 ACT ({HEAD_K} atoms)")
    axes[0].set_ylabel("Whitened strain")
    axes[0].legend(fontsize=8)
    axes[0].set_title("GW190521: tuned V7 reconstruction and residual")
    axes[1].plot(t_sig, x_sig - recon_head, color="tab:red", lw=1.0)
    axes[1].set_ylabel("Residual")
    axes[1].set_xlabel("Time relative to event [s]")
    fig.tight_layout()
    fig.savefig(OUTDIR / "act_v7_residual.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "config": {
            "window_half_s": HALF_S, "analysis_fs": TARGET_FS, "n_samples": L,
            "fc_hi_hz": FC_HI_HZ, "c_span": C_SPAN,
            "dt_range_ms": [DT_LO_MS, DT_HI_MS], "sub_grid": True,
        },
        "brute_force_single_chirplet_R2": bf_R2,
        "v6_signal_R2_per_order": [{"order": k, "R2": v} for k, v in v6_curve],
        "v7_signal_R2_per_order": [{"order": k, "R2": v} for k, v in sig_curve],
        "v7_noise_only_R2_per_order": [{"order": k, "R2": v}
                                       for k, v in noise_curve],
        "headline": {
            "brute_force_single_chirplet_R2": bf_R2,
            "act_1_atom_signal_R2": sig_d.get(1),
            "act_1_atom_noise_R2": noise_d.get(1),
            "act_3_atom_signal_R2": sig_d.get(3),
            "act_3_atom_noise_R2": noise_d.get(3),
            "best_gap_atom_count": best_k,
            "signal_minus_noise_gap": best_gap,
        },
    }
    (OUTDIR / "gw190521_act_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[output] figures + summary written to {OUTDIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
