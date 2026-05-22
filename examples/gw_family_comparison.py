"""Chirplet-family comparison on GW190521 and GW150914.

Reproduces Table II of:

    A. Vicol, S. A. Sher, X. Chen, S. Mann, "Chirplet-Based Analysis of
    Gravitational-Waves: From Classical Chirplets to Best Chirplet Chains."

It runs Mann & Haykin's symmetric Gaussian chirplet and the
FunSearch-discovered richer families (V9 asymmetric envelope; V10 cubic
and logarithmic phase; V11 asymmetric chirp; V12 fully asymmetric) on the
*same* whitened window, dictionary grid and metric for each event --- the
asymmetric atoms are seeded on the symmetric diagonal and refined apart
(``diagonal_seed=True``), so every family pays the same dictionary cost
and the comparison isolates the atom *shape*.

Metric: single-atom reconstruction energy ratio R^2 = ||s_hat||^2/||s||^2,
with the noise-only R^2 averaged over several signal-free off-source
windows; the signal-minus-noise gap is the honestly-explained signal
fraction.

Headline finding --- the best chirplet family is source-dependent:
  * GW190521 (short, time-asymmetric merger/ringdown): an asymmetric
    *envelope* (quadratic chirp) gives the best gap.
  * GW150914 (long, accelerating inspiral): a higher-order *phase*
    (cubic/log/full-asymmetric) gives the best gap; the envelope alone
    does not help.
In both cases the noise control rejects the families whose higher R^2 is
merely fitted detector noise.

    pip install -e ".[examples]"
    python examples/gw_family_comparison.py          # both events
    python examples/gw_family_comparison.py 190521   # one event

Note: GWOSC serves GW150914 only as a 4096 s O1 bulk file (~130 MB,
cached after the first run); GW190521 is a 32 s file (~1 MB).
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import h5py
from scipy import signal as sp_signal
from scipy.signal import welch

from act.chirplet_v7 import ACTv7
from act.chirplet_v9_asym import ACTv9Asym
from act.chirplet_v10_asym_cubic import ACTv10AsymCubic
from act.chirplet_v10_asym_log import ACTv10AsymLog
from act.chirplet_v11_asym_log_asymchirp import ACTv11AsymLogAsymChirp
from act.chirplet_v12_full_asym import ACTv12FullAsym

OUTDIR = Path(__file__).resolve().parent / "output"
OUTDIR.mkdir(parents=True, exist_ok=True)

# Per-event configuration. fc_lo is fixed at 20 Hz; fc_hi, the chirp-rate
# span and the duration range are tuned to each source's morphology.
EVENTS = {
    "GW190521": dict(gps=1242442967.4, band=(40.0, 100.0), fs=512.0,
                     half_s=0.12, fc_hi=120.0, c_span=50.0, dt_ms=(6.0, 80.0)),
    "GW150914": dict(gps=1126259462.4, band=(35.0, 350.0), fs=1024.0,
                     half_s=0.10, fc_hi=350.0, c_span=150.0, dt_ms=(3.0, 60.0)),
}
NOISE_CENTRES = [-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, 1.0, 1.5]


def ensure_strain_file(cfg) -> Path:
    """Download (and cache) the 4 kHz H1 strain covering the event."""
    from gwosc.locate import get_urls
    import urllib.request
    gps = cfg["gps"]
    urls = get_urls("H1", int(gps) - 8, int(gps) + 8, sample_rate=4096,
                    format="hdf5")
    if not urls:
        raise SystemExit(f"GWOSC returned no H1 strain URLs near GPS {gps}.")
    path = OUTDIR / urls[0].split("/")[-1]
    if not path.exists():
        print(f"[data] downloading {urls[0]}")
        urllib.request.urlretrieve(urls[0], path)
    return path


def load_whitened(cfg):
    fs = 4096.0
    with h5py.File(ensure_strain_file(cfg), "r") as f:
        strain = f["strain"]["Strain"][()]
        gps_start = float(f["meta"]["GPSstart"][()])
    gps = cfg["gps"]
    t_abs = gps_start + np.arange(len(strain)) / fs
    mask = (t_abs >= gps - 8.0) & (t_abs <= gps + 2.0)
    t_win = t_abs[mask] - gps
    sw = sp_signal.detrend(strain[mask])
    lo, hi = cfg["band"]
    b, a = sp_signal.butter(4, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="bandpass")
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


def extract_window(t_win, white, fs, centre_s, half_s, target_fs):
    decim = int(round(fs / target_fs))
    x_ds = sp_signal.decimate(white, decim, ftype="fir", zero_phase=True)
    t_ds = t_win[::decim][:len(x_ds)]
    m = (t_ds >= centre_s - half_s) & (t_ds <= centre_s + half_s)
    x = x_ds[m]
    return x / (np.std(x) + 1e-24)


def grids(N, fs_a, cfg):
    win_s = N / fs_a
    fc = (20.0 * win_s, cfg["fc_hi"] * win_s,
          max(0.5, (cfg["fc_hi"] - 20.0) * win_s / 36.0))
    lo = math.log(max(2.0, cfg["dt_ms"][0] / 1000.0 * fs_a))
    hi = math.log(max(3.0, cfg["dt_ms"][1] / 1000.0 * fs_a))
    ldt = (lo, hi, max(0.25, (hi - lo) / 7.0))
    tc = (0, N, max(1, N // 32))
    cs = cfg["c_span"]
    c = (-cs, cs, max(1.0, 2 * cs / 14.0))
    return tc, fc, ldt, c


def make_family(name, N, fs_a, cfg):
    tc, fc, ldt, c = grids(N, fs_a, cfg)
    klog, c3 = (-2.0, 2.0, 1.0), (-0.05, 0.05, 0.025)
    if name == "symmetric":
        return ACTv7(length=N, tc_info=tc, fc_info=fc, logDt_info=ldt,
                     c_info=c, complex_form=True, sub_grid=True,
                     backfit_passes=2, newton_refine=True)
    common = dict(length=N, tc_info=tc, fc_info=fc, logDt_l_info=ldt,
                  logDt_r_info=ldt, diagonal_seed=True, backfit_passes=2)
    if name == "asym_quad":
        return ACTv9Asym(c_info=c, newton=True, **common)
    if name == "asym_cubic":
        return ACTv10AsymCubic(c_info=c, c3_info=c3, **common)
    if name == "asym_log":
        return ACTv10AsymLog(c_info=c, klog_info=klog, **common)
    if name == "asym_log_asymchirp":
        return ACTv11AsymLogAsymChirp(c_l_info=c, c_r_info=c, klog_info=klog,
                                      **common)
    if name == "full_asym":
        return ACTv12FullAsym(c_l_info=c, c_r_info=c, klog_l_info=klog,
                              klog_r_info=klog, **common)
    raise ValueError(name)


FAMILIES = [
    ("symmetric",          "Symmetric Gaussian (Mann-Haykin)"),
    ("asym_quad",          "Asym. envelope x quadratic (V9)"),
    ("asym_cubic",         "Asym. x cubic (V10)"),
    ("asym_log",           "Asym. x logarithmic (V10)"),
    ("asym_log_asymchirp", "Asym. + log + asym. chirp (V11)"),
    ("full_asym",          "Fully asymmetric (V12)"),
]


def r2_at(act, x, orders=(1, 3)):
    x64 = x.astype(np.float64)
    e = float(np.dot(x64, x64))
    _, cert = act.transform(x64, order=max(orders), emit_certificate=True)
    h = cert.residual_energy_history
    return {k: 1.0 - h[k] / e for k in orders if k < len(h)}


def run_event(event):
    cfg = EVENTS[event]
    print("\n" + "=" * 72)
    print(f"{event}: band {cfg['band']} Hz, {cfg['fs']:.0f} Hz, "
          f"+/-{cfg['half_s']}s window")
    print("=" * 72)
    fs, t_win, white = load_whitened(cfg)
    x_sig = extract_window(t_win, white, fs, 0.0, cfg["half_s"], cfg["fs"])
    n0 = extract_window(t_win, white, fs, -4.0, cfg["half_s"], cfg["fs"])
    L = min(len(x_sig), len(n0))
    x_sig = x_sig[:L]
    noises = [extract_window(t_win, white, fs, cc, cfg["half_s"], cfg["fs"])[:L]
              for cc in NOISE_CENTRES]
    print(f"[windows] {L} samples, {len(noises)} off-source noise windows\n")
    print(f"{'family':<34} {'sigR2(1)':>9} {'noiseR2(1)':>11} {'gap(1)':>8}")
    rows = []
    for key, label in FAMILIES:
        act = make_family(key, L, cfg["fs"], cfg)
        sig = r2_at(act, x_sig)[1]
        nz = [r2_at(make_family(key, L, cfg["fs"], cfg), xn)[1] for xn in noises]
        nmean = float(np.mean(nz))
        gap = sig - nmean
        rows.append((label, sig, nmean, gap))
        print(f"{label:<34} {sig:>9.3f} {nmean:>11.3f} {gap:>8.3f}")
    best = max(rows, key=lambda r: r[3])
    print(f"\n[{event}] best single-atom gap: {best[0]}  (gap={best[3]:.3f})")
    return rows


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else None
    events = ([e for e in EVENTS if which in e] if which else list(EVENTS))
    if not events:
        raise SystemExit(f"unknown event {which!r}; choose from {list(EVENTS)}")
    for ev in events:
        run_event(ev)
    print("\nThe winning family tracks the source: an asymmetric envelope for "
          "the\nGW190521 merger, a higher-order phase for the GW150914 inspiral.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
