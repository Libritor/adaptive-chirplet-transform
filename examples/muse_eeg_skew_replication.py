"""Real-EEG replication of the skew-normal chirplet (ACTv13/v14) -- the promotion gate.

The ``ACTv13Skew`` note says what would promote the skew atom from *candidate* to
*validated*: replicate its synthetic-bank win on real held-out EEG with the paper's
Wilcoxon protocol. This script is that replication, on consumer-EEG recordings the
atom has never seen (Muse-2 / Muse-S four-channel raw EEG, 256 Hz nominal, Mind
Monitor / Muse-app CSV export with ``TP9_RAW .. TP10_RAW`` columns).

PROTOCOL (fixed before the first run; nothing below was tuned on the result)
  * Epoch = 512 consecutive raw samples of one channel, non-overlapping, zero-mean and
    unit-L2 normalised (the paper's ``windowize``).
  * Inclusion gate per epoch -- Bluetooth packet loss varies per recording, so a window
    is kept only if (a) every sample is finite, (b) the timestamp span of its 512
    samples is within [1.5 s, 2.2 s] (a 256 Hz packet stream spans ~1.95 s; a lossy one
    stretches), (c) fewer than 1% of samples sit on the ADC rails (<= 0 or >= 1649), and
    (d) it passes the paper's near-constant check. Up to ``--per-file`` epochs per
    channel are taken, evenly spaced through the accepted candidates.
  * Files whose bytes hash identically are counted once. Recordings are reported by a
    short content hash, never by file name.
  * Variants, all real-signal OMP on the same (Re, -Im) basis, same order, same grids:
      F0    ACTv7        symmetric Gaussian x quadratic, analytic grad + Newton   (1584-atom dict)
      v9    ACTv9Asym    asymmetric Gaussian, diagonal seed, analytic + Newton   (1584)
      v9full ACTv9Asym   asymmetric Gaussian, FULL (logDt_l x logDt_r) grid       (6336)
      v13   ACTv13Skew   skew-normal, FULL skew grid, numerical gradient         (7920)
      v14fd ACTv14Skew   skew-normal, diagonal seed, numerical gradient, no Newton (1584)
      v14   ACTv14Skew   skew-normal, diagonal seed, analytic + Newton           (1584)
      v14full ACTv14Skew skew-normal, FULL skew grid, analytic + Newton          (7920)
  * Orders {8, 16, 24, 32}; headline order 16. Metric: ``reconstruction_error`` (relative
    residual norm) per epoch, plus wall seconds.
  * The acceptance bar is the Axiomatic-Universe held-out bar from the discovery
    pipeline (``experiments/exp_chirplet_heldout.py``), applied to each skew variant
    against F0 -- a variant WINS iff all six hold:
      c1  mean error <= F0 - 3% at every order          (EEG only here; no EMG class)
      c2  >= 70% of epochs improved vs F0 at order 16
      c3  no epoch regressed > 15% vs F0 at any order
      c4  Wilcoxon signed-rank p < 0.01 vs F0 at order 16
      c5  mean wall time <= 2 x F0 at order 16
      c6  mean improvement > 0 at all four orders
  * Reported as facts, not gated: v14 vs v9 (skew vs asymmetric at equal parameter
    count and equal dictionary), v14full vs v9full (the same question with each atom's
    own full seed grid), v14 vs v13 (analytic vs numerical at equal atom), and
    v14 vs v14fd (the gradient's own effect at equal dictionary).

The decision rule is the bar. Whatever it says is what the README says.

Run:
    python examples/muse_eeg_skew_replication.py --data /path/to/muse_csvs
    python examples/muse_eeg_skew_replication.py --data ... --quick     # smoke run
Writes the full per-epoch record to examples/output/ (ignored by git) and a compact
summary next to this script (committed).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LENGTH = 512
CHANNELS = ("TP9_RAW", "AF7_RAW", "AF8_RAW", "TP10_RAW")
ORDERS = (8, 16, 24, 32)
HEADLINE = 16
SPAN_MS = (1500.0, 2200.0)
RAIL_LO, RAIL_HI, RAIL_FRAC = 0.0, 1649.0, 0.01
VARIANTS = ("F0", "v9", "v9full", "v13", "v14fd", "v14", "v14full")
OUT_FULL = Path(__file__).resolve().parent / "output" / "muse_eeg_skew_replication.json"
OUT_SUMMARY = Path(__file__).resolve().parent / "muse_eeg_skew_replication_results.json"


# --------------------------------------------------------------------------- data
def _read_csv(path: Path):
    """Return (ms, {channel: values}) with rows lacking any raw value dropped."""
    ms, cols = [], {c: [] for c in CHANNELS}
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        rdr = csv.reader(fh)
        hdr = next(rdr, None)
        if not hdr:
            return None
        idx = {h: i for i, h in enumerate(hdr)}
        if any(c not in idx for c in CHANNELS) or "ms_ELAPSED" not in idx:
            return None
        need = [idx[c] for c in CHANNELS] + [idx["ms_ELAPSED"]]
        for row in rdr:
            if len(row) <= max(need):
                continue
            try:
                vals = [float(row[i]) for i in need[:-1]]
                t = float(row[need[-1]])
            except ValueError:
                continue
            ms.append(t)
            for c, v in zip(CHANNELS, vals):
                cols[c].append(v)
    if len(ms) < 2 * LENGTH:
        return None
    return np.asarray(ms), {c: np.asarray(v) for c, v in cols.items()}


def _windows(ms, sig, per_file):
    """Accepted, normalised epochs from one channel (see PROTOCOL)."""
    cands = []
    for i in range(0, len(sig) - LENGTH + 1, LENGTH):
        w = sig[i:i + LENGTH]
        if np.any(~np.isfinite(w)):
            continue
        span = float(ms[i + LENGTH - 1] - ms[i])
        if not (SPAN_MS[0] <= span <= SPAN_MS[1]):
            continue
        if float(np.mean((w <= RAIL_LO) | (w >= RAIL_HI))) >= RAIL_FRAC:
            continue
        if float(np.std(w)) < 1e-3 * (1.0 + abs(float(np.mean(w)))):
            continue
        w = w - float(np.mean(w))
        nrm = float(np.linalg.norm(w))
        if nrm < 1e-6:
            continue
        cands.append((i, w / nrm))
    if not cands:
        return []
    if len(cands) <= per_file:
        return cands
    pick = np.linspace(0, len(cands) - 1, per_file).round().astype(int)
    return [cands[k] for k in sorted(set(pick.tolist()))]


def load_epochs(data_dir: Path, per_file: int):
    epochs, seen, recordings = [], set(), []
    for p in sorted(data_dir.glob("*.csv")):
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
        if h in seen:
            continue
        seen.add(h)
        got = _read_csv(p)
        if got is None:
            continue
        ms, cols = got
        n_here = 0
        for c in CHANNELS:
            for start, w in _windows(ms, cols[c], per_file):
                epochs.append({"rec": h, "ch": c, "start": int(start), "x": w})
                n_here += 1
        recordings.append({"rec": h, "rows": int(len(ms)),
                           "span_s": round(float(ms[-1] - ms[0]) / 1000.0, 1),
                           "epochs": n_here})
    return epochs, recordings


# --------------------------------------------------------------------------- workers
_ENGINES = None


def _build_engines():
    from act import ACTv7, ACTv9Asym, ACTv13Skew, ACTv14Skew
    common = dict(fc_info=(1.0, 80.0, 9.0), logDt_info=(1.5, 6.0, 1.2), c_info=(-12.0, 12.0, 7.0))
    return {
        "F0": ACTv7(length=LENGTH, tc_info=(0, LENGTH, 48), **common),
        "v9": ACTv9Asym(length=LENGTH, diagonal_seed=True),
        "v9full": ACTv9Asym(length=LENGTH, diagonal_seed=False),
        "v13": ACTv13Skew(length=LENGTH),
        "v14fd": ACTv14Skew(length=LENGTH, analytic_grad=False, newton=False, diagonal_seed=True),
        "v14": ACTv14Skew(length=LENGTH, analytic_grad=True, newton=True, diagonal_seed=True),
        "v14full": ACTv14Skew(length=LENGTH, analytic_grad=True, newton=True, diagonal_seed=False),
    }


def _init():
    global _ENGINES
    _ENGINES = _build_engines()


def _job(args):
    k, x, order = args
    out = {}
    for name in VARIANTS:
        eng = _ENGINES[name]
        t0 = time.perf_counter()
        _, cert = eng.transform(x, order=order)
        out[name] = {"err": float(cert.reconstruction_error),
                     "wall": float(time.perf_counter() - t0)}
    return k, order, out


# --------------------------------------------------------------------------- stats
def _wilcoxon(a, b):
    try:
        from scipy.stats import wilcoxon
        d = np.asarray(a) - np.asarray(b)
        if np.all(np.abs(d) < 1e-12):
            return None
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return None


def _compare(err_a, err_b, wall_a, wall_b):
    """Variant A against baseline B on paired epochs."""
    a, b = np.asarray(err_a), np.asarray(err_b)
    rel = (a - b) / np.maximum(b, 1e-12)
    return {"mean_err": float(a.mean()), "base_mean_err": float(b.mean()),
            "mean_rel_change": float(rel.mean()),
            "pct_improved": float(np.mean(a < b)),
            "worst_regression": float(rel.max()),
            "wilcoxon_p": _wilcoxon(a, b),
            "mean_wall": float(np.mean(wall_a)), "base_mean_wall": float(np.mean(wall_b)),
            "wall_ratio": float(np.mean(wall_a) / max(np.mean(wall_b), 1e-12)),
            "n": int(len(a))}


def _bar(per_order):
    """The six-point held-out bar for one variant vs F0 (per_order[order] = _compare)."""
    c1 = all(per_order[o]["mean_err"] <= per_order[o]["base_mean_err"] * 0.97 for o in ORDERS)
    c2 = per_order[HEADLINE]["pct_improved"] >= 0.70
    c3 = all(per_order[o]["worst_regression"] <= 0.15 for o in ORDERS)
    p = per_order[HEADLINE]["wilcoxon_p"]
    c4 = p is not None and p < 0.01
    c5 = per_order[HEADLINE]["wall_ratio"] <= 2.0
    c6 = all(per_order[o]["mean_rel_change"] < 0 for o in ORDERS)
    return {"c1_mean_err_minus_3pct_all_orders": c1, "c2_70pct_improved_at_16": c2,
            "c3_no_15pct_regression": c3, "c4_wilcoxon_p<0.01_at_16": c4,
            "c5_wall<=2xF0_at_16": c5, "c6_mean_improvement_all_orders": c6,
            "wins": bool(c1 and c2 and c3 and c4 and c5 and c6)}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="directory of Muse CSV recordings")
    ap.add_argument("--per-file", type=int, default=3, help="epochs per channel per recording")
    ap.add_argument("--orders", default=",".join(map(str, ORDERS)))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="2 epochs/channel, orders 8 and 16")
    args = ap.parse_args()

    orders = tuple(int(o) for o in args.orders.split(","))
    per_file = args.per_file
    if args.quick:
        orders, per_file = (8, 16), 1

    epochs, recordings = load_epochs(Path(args.data), per_file)
    if not epochs:
        sys.exit("no epochs passed the inclusion gate -- check --data")
    print(f"{len(recordings)} distinct recordings, {len(epochs)} epochs "
          f"({per_file}/channel max), orders {orders}, {args.workers} workers")

    jobs = [(k, e["x"], o) for k, e in enumerate(epochs) for o in orders]
    results = {o: {v: {"err": [None] * len(epochs), "wall": [None] * len(epochs)} for v in VARIANTS}
               for o in orders}
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for n, (k, o, out) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            for v in VARIANTS:
                results[o][v]["err"][k] = out[v]["err"]
                results[o][v]["wall"][k] = out[v]["wall"]
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} jobs  {time.time() - t0:.0f}s", flush=True)

    summary = {"protocol": {"length": LENGTH, "span_ms": SPAN_MS, "rail": [RAIL_LO, RAIL_HI, RAIL_FRAC],
                            "per_file": per_file, "orders": list(orders), "headline": HEADLINE,
                            "variants": list(VARIANTS)},
               "recordings": recordings, "n_epochs": len(epochs),
               "channels": {c: int(sum(1 for e in epochs if e["ch"] == c)) for c in CHANNELS},
               "mean_err": {}, "mean_wall": {}, "vs_F0": {}, "bar_vs_F0": {},
               "v14_vs_v9": {}, "v14_vs_v13": {}, "v14_vs_v14fd": {}, "v13_vs_v9": {},
               "v14full_vs_v14": {}, "v14full_vs_v9": {}, "v14full_vs_v9full": {}, "v13_vs_v14full": {}}
    for o in orders:
        R = results[o]
        summary["mean_err"][o] = {v: float(np.mean(R[v]["err"])) for v in VARIANTS}
        summary["mean_wall"][o] = {v: float(np.mean(R[v]["wall"])) for v in VARIANTS}
        summary["vs_F0"][o] = {v: _compare(R[v]["err"], R["F0"]["err"], R[v]["wall"], R["F0"]["wall"])
                               for v in VARIANTS if v != "F0"}
        summary["v14_vs_v9"][o] = _compare(R["v14"]["err"], R["v9"]["err"], R["v14"]["wall"], R["v9"]["wall"])
        summary["v14_vs_v13"][o] = _compare(R["v14"]["err"], R["v13"]["err"], R["v14"]["wall"], R["v13"]["wall"])
        summary["v14_vs_v14fd"][o] = _compare(R["v14"]["err"], R["v14fd"]["err"], R["v14"]["wall"], R["v14fd"]["wall"])
        summary["v13_vs_v9"][o] = _compare(R["v13"]["err"], R["v9"]["err"], R["v13"]["wall"], R["v9"]["wall"])
        summary["v14full_vs_v14"][o] = _compare(R["v14full"]["err"], R["v14"]["err"], R["v14full"]["wall"], R["v14"]["wall"])
        summary["v14full_vs_v9"][o] = _compare(R["v14full"]["err"], R["v9"]["err"], R["v14full"]["wall"], R["v9"]["wall"])
        summary["v14full_vs_v9full"][o] = _compare(R["v14full"]["err"], R["v9full"]["err"], R["v14full"]["wall"], R["v9full"]["wall"])
        summary["v13_vs_v14full"][o] = _compare(R["v13"]["err"], R["v14full"]["err"], R["v13"]["wall"], R["v14full"]["wall"])
    if all(o in orders for o in ORDERS):
        for v in ("v13", "v14fd", "v14", "v14full", "v9", "v9full"):
            summary["bar_vs_F0"][v] = _bar({o: summary["vs_F0"][o][v] for o in ORDERS})
    else:
        summary["bar_vs_F0"] = {"note": "bar needs all four orders; run without --quick"}

    OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    OUT_FULL.write_text(json.dumps({"summary": summary, "per_epoch": {
        str(o): {v: results[o][v] for v in VARIANTS} for o in orders},
        "epochs": [{k: e[k] for k in ("rec", "ch", "start")} for e in epochs]}, indent=1),
        encoding="utf-8")
    if not args.quick:
        OUT_SUMMARY.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print("\nmean reconstruction error (lower is better) and mean wall seconds per epoch")
    print("order  " + "".join(f"{v:>16s}" for v in VARIANTS))
    for o in orders:
        print(f"{o:5d}  " + "".join(f"{summary['mean_err'][o][v]:8.4f}/{summary['mean_wall'][o][v]:6.2f}s"
                                     for v in VARIANTS))
    print("\nvs F0 at the headline order: mean rel. change, % improved, worst regression, Wilcoxon p")
    for v in VARIANTS[1:]:
        c = summary["vs_F0"][HEADLINE if HEADLINE in orders else orders[-1]][v]
        print(f"  {v:6s} {c['mean_rel_change']:+.3%}  {c['pct_improved']:.0%}  "
              f"{c['worst_regression']:+.1%}  p={c['wilcoxon_p']}")
    if isinstance(summary["bar_vs_F0"], dict) and "v14" in summary["bar_vs_F0"]:
        for v, b in summary["bar_vs_F0"].items():
            print(f"  bar {v:6s}: " + ("WIN" if b["wins"] else "no") + "  " +
                  " ".join(f"{k.split('_')[0]}={'Y' if ok else 'n'}" for k, ok in b.items() if k != "wins"))
    o = HEADLINE if HEADLINE in orders else orders[-1]
    for name in ("v14_vs_v9", "v14full_vs_v9", "v14full_vs_v9full", "v14_vs_v13", "v14_vs_v14fd",
                 "v13_vs_v9", "v13_vs_v14full", "v14full_vs_v14"):
        c = summary[name][o]
        print(f"  {name:12s} @{o}: {c['mean_rel_change']:+.3%} err, {c['pct_improved']:.0%} improved, "
              f"p={c['wilcoxon_p']}, wall x{c['wall_ratio']:.2f}")
    print(f"\nfull record: {OUT_FULL}")


if __name__ == "__main__":
    main()
