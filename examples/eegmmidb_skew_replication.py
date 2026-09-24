"""Set C of the ICASSP 2027 paper: the public PhysioNet EEGMMIDB replication.

This is the one held-out set anyone can regenerate end to end. The data are the
EEG Motor Movement/Imagery Database (Schalk et al. 2004; Goldberger et al. 2000),
fetched with MNE's ``eegbci`` loader from PhysioNet on first use (about 2.5 MB per
subject for the two baseline runs); the engines are the ones in this repository plus
the reference open-source ACT (Kumar, https://github.com/nishantkumar201/adaptive-
chirplet-transform, commit 66e7fbd), which ``--ref-dir`` points at.

PROTOCOL (the paper's, fixed before the run; nothing here was tuned on the result)
  * Subjects S001..S0NN (``--subjects``, paper: 20), runs R01 (eyes open) and R02
    (eyes closed), channels Fp1, Fz, C3, Cz, C4, Pz, O1, O2 (``eegbci.standardize``
    names), 160 Hz. One epoch per subject-run-channel: the 512 samples centred in the
    run (a 3.2 s window; the grids are the sample-domain grids of Set A, unchanged).
  * Gate: every sample finite and the epoch not near-constant. Epochs are zero-mean and
    unit-L2 normalised. No timestamp or ADC-rail gate: EDF streams are contiguous.
  * Engines, all on the same 512-sample epochs, orders {8, 16, 24, 32}, headline 16:
      F0       ACTv7        symmetric Gaussian x quadratic, analytic grad + Newton + back-fit (1584)
      F0noref  ACTv7        the same with the parameter refinement removed (seeds only)
      v9       ACTv9Asym    two-width Gaussian, diagonal seed                     (1584)
      v9full   ACTv9Asym    two-width Gaussian, full width grid                   (6336)
      v13      ACTv13Skew   skew-normal, full skew grid, numerical grad h=1e-6    (7920)
      v14fd    ACTv14Skew   skew-normal, diagonal seed, numerical h=1e-6, no Newton (1584)
      v14fdx   ACTv14Skew   the same with h=1e-4 (the paper's skew-nd*)           (1584)
      v14      ACTv14Skew   skew-normal, diagonal seed, analytic grad + Newton    (1584)
      v14full  ACTv14Skew   skew-normal, full skew grid, analytic grad + Newton   (7920)
      ref      reference ACT as shipped: real cosine atom, plain matching pursuit,
               numerical BFGS on a float32 atom, given F0's dictionary in its units
               (Hz, seconds, Hz/s at FS=160; the translation is checked at start-up)
      ref64    the same with a float64 atom
  * Metric: relative residual norm per epoch (the reference's ``norm_residue`` is the
    same quantity), wall seconds, paired Wilcoxon against F0, the six-point bar.
  * For the reference engines the seed of every atom is recorded, so the run reports
    how many atoms its BFGS moved off the dictionary seed (displacement in grid cells).

Run (about 15 minutes on 28 workers for the paper's 20 subjects):
    python examples/eegmmidb_skew_replication.py --ref-dir /path/to/kumar/adaptive-chirplet-transform
    python examples/eegmmidb_skew_replication.py --ref-dir ... --quick      # smoke run
Writes the per-epoch record to examples/output/ (ignored by git) and the committed
summary examples/eegmmidb_skew_replication_results.json, which
paper/icassp2027/analysis/make_paper.py turns into the paper's Set C column.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from muse_eeg_skew_replication import _bar, _compare, _wilcoxon  # noqa: E402

LENGTH = 512
FS = 160.0
CHANNELS = ("Fp1", "Fz", "C3", "Cz", "C4", "Pz", "O1", "O2")
RUNS = (1, 2)
ORDERS = (8, 16, 24, 32)
HEADLINE = 16
VARIANTS = ("F0", "F0noref", "v9", "v9full", "v13", "v14fd", "v14fdx", "v14", "v14full",
            "ref", "ref64")
REF_VARIANTS = ("ref", "ref64")
# F0's sample-domain grids (examples/muse_eeg_skew_replication.py)
TC_INFO, FC_INFO, LOGDT_INFO, C_INFO = (0, LENGTH, 48), (1.0, 80.0, 9.0), (1.5, 6.0, 1.2), (-12.0, 12.0, 7.0)
OUT_FULL = HERE / "output" / "eegmmidb_skew_replication.json"
OUT_SUMMARY = HERE / "eegmmidb_skew_replication_results.json"
DEFAULT_DATA = Path.home() / "mne_data"


# --------------------------------------------------------------------------- data
def load_epochs(n_subjects: int, data_dir: Path):
    import mne
    from mne.datasets import eegbci
    mne.set_log_level("ERROR")
    epochs, runs = [], []
    for subject in range(1, n_subjects + 1):
        files = eegbci.load_data(subject, list(RUNS), path=str(data_dir), update_path=False,
                                 verbose=False)
        for run, f in zip(RUNS, files):
            raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
            eegbci.standardize(raw)
            if abs(float(raw.info["sfreq"]) - FS) > 1e-6:
                raise SystemExit(f"{f}: sampling rate {raw.info['sfreq']} Hz, protocol needs {FS}")
            n = raw.n_times
            start = (n - LENGTH) // 2
            data = raw.get_data(picks=list(CHANNELS))
            n_here = 0
            for ch, row in zip(CHANNELS, data):
                w = row[start:start + LENGTH]
                if len(w) < LENGTH or np.any(~np.isfinite(w)):
                    continue
                # EDF values are volts (~1e-5); a near-constant epoch is one with no spread
                if float(np.std(w)) <= 1e-9 * max(1.0, float(np.max(np.abs(w)))):
                    continue
                w = w - float(np.mean(w))
                nrm = float(np.linalg.norm(w))
                if nrm < 1e-12:
                    continue
                epochs.append({"subject": subject, "run": run, "ch": ch, "start": int(start),
                               "x": (w / nrm).astype(np.float64)})
                n_here += 1
            runs.append({"subject": subject, "run": run, "samples": int(n), "epochs": n_here})
    return epochs, runs


# --------------------------------------------------------------------------- reference engine
def _load_reference(ref_dir: Path):
    spec = importlib.util.spec_from_file_location("kumar_act", str(ref_dir / "act.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_grids():
    """F0's dictionary in the reference's units: tc in samples, fc in Hz, logDt in
    log-seconds, c in Hz/s. make_atom's phase is 2*pi*(c d^2 + fc d)/L with d in samples;
    the reference's is 2*pi*(c_r tau^2 + fc_r tau) with tau = d/FS, so fc_r = fc*FS/L and
    c_r = c*FS^2/L; its envelope width is in seconds, so logDt_r = logDt - ln(FS)."""
    s = FS / LENGTH
    fc = tuple(v * s for v in FC_INFO)
    logdt = (LOGDT_INFO[0] - math.log(FS), LOGDT_INFO[1] - math.log(FS), LOGDT_INFO[2])
    c = (C_INFO[0] * FS * FS / LENGTH, C_INFO[1] * FS * FS / LENGTH, C_INFO[2] * FS * FS / LENGTH)
    return TC_INFO, fc, logdt, c


def check_translation(ref_mod) -> float:
    """The reference atom built from translated parameters must be F0's real atom."""
    from act.chirplet_v3 import make_atom
    r = ref_mod.ACT.__new__(ref_mod.ACT)
    r.FS, r.length, r.complex, r.float32 = FS, LENGTH, False, False
    worst = 1.0
    for tc, fc, logdt, c in ((240.0, 33.0, 3.9, 5.0), (96.0, 10.0, 2.7, -5.0), (400.0, 71.0, 5.1, 9.0)):
        a = make_atom(tc, fc, logdt, c, length=LENGTH, complex_form=False)
        b = r.g(tc, fc * FS / LENGTH, logdt - math.log(FS), c * FS * FS / LENGTH)
        worst = min(worst, float(abs(a @ b)))
    return worst


class _RefEngine:
    """The reference ACT on one dictionary, recording each atom's seed."""

    def __init__(self, ref_mod, float32: bool, cache: Path):
        tc, fc, logdt, c = _ref_grids()
        self.act = ref_mod.ACT(FS=int(FS), length=LENGTH, dict_addr=str(cache), tc_info=tc,
                               fc_info=fc, logDt_info=logdt, c_info=c, complex=False,
                               force_regenerate=not cache.exists(), mute=True)
        self.act.float32 = float32
        self.steps = np.array([tc[2], fc[2], logdt[2], c[2]], dtype=np.float64)
        self.n_atoms = int(len(self.act.param_mat))
        self._seeds = []
        search = self.act.search_dictionary

        def logged(signal):
            ind, proj = search(signal)
            self._seeds.append(np.asarray(self.act.param_mat[ind], dtype=np.float64))
            return ind, proj
        self.act.search_dictionary = logged

    def transform(self, x, order):
        self._seeds = []
        out = self.act.transform(np.asarray(x, dtype=np.float64), order=order)
        seeds = np.asarray(self._seeds, dtype=np.float64)
        moved = np.abs(np.asarray(out["params"], dtype=np.float64) - seeds) / self.steps
        disp = moved.max(axis=1)  # displacement of each atom in grid cells (largest axis)
        return float(out["norm_residue"]), disp


# --------------------------------------------------------------------------- workers
_ENGINES = None
_REF_DIR = None


def _build_engines(ref_dir: Path):
    from act import ACTv7, ACTv9Asym, ACTv13Skew, ACTv14Skew

    class ACTv7SeedsOnly(ACTv7):
        """F0 with the parameter refinement removed: the dictionary seed is the atom."""

        def _refine(self, init_params, residue):
            return np.asarray(init_params, dtype=np.float64)

    common = dict(fc_info=FC_INFO, logDt_info=LOGDT_INFO, c_info=C_INFO)
    ref_mod = _load_reference(ref_dir)
    cache = OUT_FULL.parent / f"ref_dict_fs{int(FS)}_L{LENGTH}.p"
    return {
        "F0": ACTv7(length=LENGTH, tc_info=TC_INFO, **common),
        "F0noref": ACTv7SeedsOnly(length=LENGTH, tc_info=TC_INFO, newton_refine=False, **common),
        "v9": ACTv9Asym(length=LENGTH, diagonal_seed=True),
        "v9full": ACTv9Asym(length=LENGTH, diagonal_seed=False),
        "v13": ACTv13Skew(length=LENGTH),
        "v14fd": ACTv14Skew(length=LENGTH, analytic_grad=False, newton=False, diagonal_seed=True),
        "v14fdx": ACTv14Skew(length=LENGTH, analytic_grad=False, newton=False, diagonal_seed=True,
                             fd_eps=1e-4),
        "v14": ACTv14Skew(length=LENGTH, analytic_grad=True, newton=True, diagonal_seed=True),
        "v14full": ACTv14Skew(length=LENGTH, analytic_grad=True, newton=True, diagonal_seed=False),
        "ref": _RefEngine(ref_mod, float32=True, cache=cache),
        "ref64": _RefEngine(ref_mod, float32=False, cache=cache),
    }


def _init(ref_dir):
    global _ENGINES
    # the reference's numerical BFGS divides by a zero finite difference on float32 atoms;
    # that is the behaviour under study, not something to print 1280 times
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    _ENGINES = _build_engines(Path(ref_dir))


def _job(args):
    k, x, order = args
    out = {}
    for name in VARIANTS:
        eng = _ENGINES[name]
        t0 = time.perf_counter()
        if name in REF_VARIANTS:
            err, disp = eng.transform(x, order)
            out[name] = {"err": err, "wall": float(time.perf_counter() - t0),
                         "moved": float(np.mean(disp > 0.01)), "disp_med": float(np.median(disp))}
        else:
            _, cert = eng.transform(x, order=order)
            out[name] = {"err": float(cert.reconstruction_error),
                         "wall": float(time.perf_counter() - t0)}
    return k, order, out


# --------------------------------------------------------------------------- main
PAIRS = (("v14", "v9"), ("v14", "v13"), ("v14", "v14fd"), ("v13", "v9"), ("v14full", "v14"),
         ("v14full", "v9"), ("v14full", "v9full"), ("v13", "v14full"), ("v9", "v9full"),
         ("v14fdx", "v14"), ("v14fdx", "v14fd"),
         ("F0", "ref"), ("v9", "ref"), ("v14", "ref"), ("v14full", "ref"), ("F0noref", "ref"),
         ("ref64", "ref"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref-dir", required=True,
                    help="clone of nishantkumar201/adaptive-chirplet-transform at 66e7fbd")
    ap.add_argument("--subjects", type=int, default=20, help="subjects S001..S0NN (paper: 20)")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="MNE data directory (download target)")
    ap.add_argument("--orders", default=",".join(map(str, ORDERS)))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--quick", action="store_true", help="2 subjects, orders 8 and 16")
    args = ap.parse_args()

    ref_dir = Path(args.ref_dir)
    if not (ref_dir / "act.py").exists():
        sys.exit(f"--ref-dir {ref_dir} has no act.py")
    worst = check_translation(_load_reference(ref_dir))
    if worst < 1 - 1e-6:
        sys.exit(f"unit translation to the reference atom failed (|corr| = {worst:.9f})")
    print(f"reference atom translation checked: min |corr| = {worst:.9f}")

    orders = tuple(int(o) for o in args.orders.split(","))
    n_subjects = args.subjects
    if args.quick:
        orders, n_subjects = (8, 16), 2

    epochs, runs = load_epochs(n_subjects, Path(args.data))
    if not epochs:
        sys.exit("no epochs")
    print(f"{n_subjects} subjects, {len(runs)} runs, {len(epochs)} epochs, orders {orders}, "
          f"{args.workers} workers")

    jobs = [(k, e["x"], o) for k, e in enumerate(epochs) for o in orders]
    results = {o: {v: {"err": [None] * len(epochs), "wall": [None] * len(epochs)} for v in VARIANTS}
               for o in orders}
    for o in orders:
        for v in REF_VARIANTS:
            results[o][v]["moved"] = [None] * len(epochs)
            results[o][v]["disp_med"] = [None] * len(epochs)
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(str(ref_dir),)) as pool:
        for n, (k, o, out) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            for v in VARIANTS:
                for key, val in out[v].items():
                    results[o][v][key][k] = val
            if n % 50 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} jobs  {time.time() - t0:.0f}s", flush=True)

    summary = {"protocol": {"dataset": "PhysioNet EEGMMIDB 1.0.0", "fs": FS, "length": LENGTH,
                            "subjects": n_subjects, "runs": list(RUNS), "channels": list(CHANNELS),
                            "window": "centred in the run", "orders": list(orders),
                            "headline": HEADLINE, "variants": list(VARIANTS),
                            "reference": "nishantkumar201/adaptive-chirplet-transform@66e7fbd",
                            "ref_moved_threshold_cells": 0.01},
               "runs": runs, "n_epochs": len(epochs), "n_subjects": n_subjects,
               "n_gated": len(epochs),
               "channels": {c: int(sum(1 for e in epochs if e["ch"] == c)) for c in CHANNELS},
               "mean_err": {}, "mean_wall": {}, "vs_F0": {}, "bar_vs_F0": {}, "ref_moved": {},
               "pairs": {}}
    for o in orders:
        R = results[o]
        summary["mean_err"][o] = {v: float(np.mean(R[v]["err"])) for v in VARIANTS}
        summary["mean_wall"][o] = {v: float(np.mean(R[v]["wall"])) for v in VARIANTS}
        summary["vs_F0"][o] = {v: _compare(R[v]["err"], R["F0"]["err"], R[v]["wall"], R["F0"]["wall"])
                               for v in VARIANTS if v != "F0"}
        summary["ref_moved"][o] = {v: {"pct_atoms_moved": float(100 * np.mean(R[v]["moved"])),
                                       "median_displacement_cells": float(np.median(R[v]["disp_med"]))}
                                   for v in REF_VARIANTS}
        summary["pairs"][o] = {f"{a}_vs_{b}": _compare(R[a]["err"], R[b]["err"], R[a]["wall"], R[b]["wall"])
                               for a, b in PAIRS}
        # equal coefficient count: F0 at order n against the reference at order 2n
        if 2 * o in orders:
            a, b = np.asarray(R["F0"]["err"]), np.asarray(results[2 * o]["ref"]["err"])
            summary["pairs"][o]["F0_vs_ref_double_order"] = _compare(a, b, R["F0"]["wall"],
                                                                      results[2 * o]["ref"]["wall"])
    if all(o in orders for o in ORDERS):
        for v in VARIANTS:
            if v != "F0":
                summary["bar_vs_F0"][v] = _bar({o: summary["vs_F0"][o][v] for o in ORDERS})
    else:
        summary["bar_vs_F0"] = {"note": "bar needs all four orders; run without --quick"}

    OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    OUT_FULL.write_text(json.dumps({"summary": summary, "per_epoch": {
        str(o): {v: results[o][v] for v in VARIANTS} for o in orders},
        "epochs": [{k: e[k] for k in ("subject", "run", "ch", "start")} for e in epochs]}, indent=1),
        encoding="utf-8")
    if not args.quick:
        OUT_SUMMARY.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print("\nmean reconstruction error (lower is better) / mean wall seconds per epoch")
    print("order  " + "".join(f"{v:>15s}" for v in VARIANTS))
    for o in orders:
        print(f"{o:5d}  " + "".join(f"{summary['mean_err'][o][v]:7.4f}/{summary['mean_wall'][o][v]:6.2f}s"
                                     for v in VARIANTS))
    o = HEADLINE if HEADLINE in orders else orders[-1]
    print(f"\nvs F0 at order {o}: mean rel. change, % improved, worst regression, Wilcoxon p")
    for v in VARIANTS[1:]:
        c = summary["vs_F0"][o][v]
        print(f"  {v:8s} {c['mean_rel_change']:+.3%}  {c['pct_improved']:.0%}  "
              f"{c['worst_regression']:+.1%}  p={c['wilcoxon_p']}")
    for v in REF_VARIANTS:
        m = summary["ref_moved"][o][v]
        print(f"  {v}: {m['pct_atoms_moved']:.1f}% of atoms moved off their seed, "
              f"median displacement {m['median_displacement_cells']:.3f} cells")
    if "v14" in summary["bar_vs_F0"]:
        for v, b in summary["bar_vs_F0"].items():
            print(f"  bar {v:8s}: " + ("WIN" if b["wins"] else "no") + "  " +
                  " ".join(f"{k.split('_')[0]}={'Y' if ok else 'n'}" for k, ok in b.items() if k != "wins"))
    print(f"\nfull record: {OUT_FULL}")


if __name__ == "__main__":
    main()
