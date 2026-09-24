"""Regenerate numbers.tex, table_main.tex, fig_pareto.pdf and fig_paired.pdf for the
ICASSP 2027 paper from the committed result summaries.

Inputs (all relative to the repository root)
  examples/muse_eeg_skew_replication_results.json      Set A  (examples/muse_eeg_skew_replication.py)
  examples/eegmmidb_skew_replication_results.json      Set C  (examples/eegmmidb_skew_replication.py)
  paper/icassp2027/analysis/pinned_numbers.tex         Set B and the macros that come from other
                                                       experiments (see the header of that file)
  examples/output/*.json (optional, ignored by git)     per-epoch records for fig_paired

Every macro in numbers.tex is either computed here from a summary or copied from
pinned_numbers.tex; the script refuses to write if a macro the paper uses is neither.
Run from the repository root:

    python paper/icassp2027/analysis/make_paper.py            # write the four outputs
    python paper/icassp2027/analysis/make_paper.py --check    # compare with the committed files
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper" / "icassp2027"
PINNED = PAPER / "analysis" / "pinned_numbers.tex"
SET_A = ROOT / "examples" / "muse_eeg_skew_replication_results.json"
SET_C = ROOT / "examples" / "eegmmidb_skew_replication_results.json"
RECORD_A = ROOT / "examples" / "output" / "muse_eeg_skew_replication.json"
RECORD_C = ROOT / "examples" / "output" / "eegmmidb_skew_replication.json"

ORDERS = {8: "Eight", 16: "Sixteen", 24: "TwentyFour", 32: "ThirtyTwo"}
NAMES = {"F0": "Fzero", "v9": "vNine", "v9full": "vNineFull", "v13": "vThirteen",
         "v14fd": "vFourteenFD", "v14fdx": "vFourteenFDX", "v14": "vFourteen",
         "v14full": "vFourteenFull", "ref": "Ref", "ref64": "RefSixtyFour", "F0noref": "FzeroNoRef"}
ERR_WALL = ("F0", "v9", "v9full", "v13", "v14fd", "v14", "v14full")
VS_F0_FULL = ("v9", "v9full", "v13", "v14fd", "v14", "v14full", "v14fdx")   # d imp p wr worst
VS_F0_REF = ("ref", "ref64", "F0noref")                                     # d wr p speed
PAIRS = (("v14", "v9"), ("v14full", "v9full"), ("v13", "v14full"), ("v14", "v14fd"),
         ("v14full", "v9"), ("v14full", "v14"), ("v9", "v9full"), ("v13", "v9"),
         ("v14fdx", "v14"), ("v14fdx", "v14fd"))                            # d p wr imp speed
REF_PAIRS = (("F0", "ref"), ("v9", "ref"), ("v14", "ref"), ("v14full", "ref"),
             ("F0noref", "ref"), ("ref64", "ref"))                          # d p wr imp gain
LABELS = {"v9": "asym-d", "v9full": "asym-f", "v13": "skew-n", "v14fd": "skew-nd",
          "v14fdx": "skew-nd*", "v14": "skew-d", "v14full": "skew-f"}
SET_TITLES = {"A": "Set A: Muse, 3 participants", "B": "Set B: Muse pool",
              "C": "Set C: PhysioNet EEGMMIDB"}


# --------------------------------------------------------------------------- formatting
def fmt_p(p):
    if p is None:
        return "--"
    p = float(p)
    if p >= 0.01:
        return f"{p:.2f}"
    e = int(math.floor(math.log10(p)))
    m = int(round(p / 10 ** e))
    if m == 10:
        m, e = 1, e + 1
    return f"{m}\\times10^{{{e}}}"


def fmt_d(x):
    return f"{100 * x:+.1f}"


def sig2(x):
    """Two significant figures (the table's wall column for the reference rows)."""
    if x == 0:
        return "0"
    digits = max(0, 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{digits}f}"


def p_is_significant(p):
    if p is None or p == "--":
        return False
    if isinstance(p, str):
        return "times10" in p or float(p) < 0.01
    return float(p) < 0.01


# --------------------------------------------------------------------------- inputs
def load_pinned():
    txt = PINNED.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", txt))


def _pair(summary, a, b, o):
    """The paired comparison a-vs-b at order o from either summary layout."""
    key = f"{a}_vs_{b}"
    if "pairs" in summary:
        return summary["pairs"][str(o)].get(key)
    return summary.get(key, {}).get(str(o))


def delta_of_means(summary, a, b, o):
    ma, mb = summary["mean_err"][str(o)][a], summary["mean_err"][str(o)][b]
    return ma / mb - 1.0


# --------------------------------------------------------------------------- macros per set
def set_macros(summary, S):
    """Computed macros for one set (A or C) from its summary JSON."""
    M = {}
    variants = summary["protocol"]["variants"]
    orders = [int(o) for o in summary["protocol"]["orders"]]
    M[f"nEpochs{S}"] = str(summary["n_epochs"])
    for o in orders:
        O = ORDERS[o]
        for v in ERR_WALL:
            if v in variants:
                M[f"err{NAMES[v]}{O}{S}"] = f"{summary['mean_err'][str(o)][v]:.3f}"
                M[f"wall{NAMES[v]}{O}{S}"] = f"{summary['mean_wall'][str(o)][v]:.2f}"
        for v in VS_F0_FULL + VS_F0_REF:
            V = NAMES[v]
            if v not in variants:
                for k in ("d", "imp", "p", "wr", "worst", "speed"):
                    M[f"{k}{V}{O}{S}"] = "--"
                continue
            c = summary["vs_F0"][str(o)][v]
            d = delta_of_means(summary, v, "F0", o)
            M[f"d{V}{O}{S}"] = fmt_d(d)
            M[f"p{V}{O}{S}"] = fmt_p(c["wilcoxon_p"])
            if v in VS_F0_FULL:
                M[f"imp{V}{O}{S}"] = f"{100 * c['pct_improved']:.0f}"
                M[f"wr{V}{O}{S}"] = f"{c['wall_ratio']:.2f}"
                M[f"worst{V}{O}{S}"] = fmt_d(c["worst_regression"])
            else:
                M[f"wr{V}{O}{S}"] = f"{c['wall_ratio']:.3f}"
                M[f"speed{V}{O}{S}"] = f"{1.0 / c['wall_ratio']:.0f}"
        for a, b in PAIRS:
            n = f"{NAMES[a]}vs{NAMES[b]}"
            c = _pair(summary, a, b, o) if (a in variants and b in variants) else None
            if c is None:
                for k in ("d", "p", "wr", "imp", "speed"):
                    M[f"{k}{n}{O}{S}"] = "--"
                continue
            M[f"d{n}{O}{S}"] = fmt_d(delta_of_means(summary, a, b, o))
            M[f"p{n}{O}{S}"] = fmt_p(c["wilcoxon_p"])
            M[f"wr{n}{O}{S}"] = f"{c['wall_ratio']:.2f}"
            M[f"imp{n}{O}{S}"] = f"{100 * c['pct_improved']:.0f}"
            M[f"speed{n}{O}{S}"] = f"{1.0 / c['wall_ratio']:.1f}"
        for a, b in REF_PAIRS:
            n = f"{NAMES[a]}vs{NAMES[b]}"
            c = _pair(summary, a, b, o) if (a in variants and b in variants) else None
            if c is None:
                for k in ("d", "p", "wr", "imp", "gain"):
                    M[f"{k}{n}{O}{S}"] = "--"
                continue
            d = delta_of_means(summary, a, b, o)
            M[f"d{n}{O}{S}"] = fmt_d(d)
            M[f"p{n}{O}{S}"] = fmt_p(c["wilcoxon_p"])
            M[f"wr{n}{O}{S}"] = f"{c['wall_ratio']:.1f}"
            M[f"imp{n}{O}{S}"] = f"{100 * c['pct_improved']:.0f}"
            M[f"gain{n}{O}{S}"] = f"{-100 * d:.0f}"
        if "ref_moved" in summary:
            r = summary["ref_moved"][str(o)]["ref"]
            M[f"refMoved{O}{S}"] = f"{r['pct_atoms_moved']:.0f}"
            M[f"refMovedMed{O}{S}"] = f"{r['median_displacement_cells']:.3f}"
        else:
            M[f"refMoved{O}{S}"] = M[f"refMovedMed{O}{S}"] = "--"
    # equal coefficient count: F0 at order n against the reference at order 2n
    for o in (8, 16):
        c = _pair(summary, "F0", "ref_double_order", o) if "ref" in variants else None
        if c is None:
            M[f"FzeroEqCoef{ORDERS[o]}{S}"] = "--"
        else:
            M[f"FzeroEqCoef{ORDERS[o]}{S}"] = f"{100 * (1 - c['mean_err'] / c['base_mean_err']):.0f}"
    # ranges over orders
    def rng(vals):
        return min(vals), max(vals)

    num_d = [100 * delta_of_means(summary, "v13", "v14full", o) for o in orders]
    num_wr = [_pair(summary, "v13", "v14full", o)["wall_ratio"] for o in orders]
    M[f"numWorseLo{S}"], M[f"numWorseHi{S}"] = (f"{x:.0f}" for x in rng(num_d))
    M[f"numSlowLo{S}"], M[f"numSlowHi{S}"] = (f"{x:.1f}" for x in rng(num_wr))
    fd_d = [abs(100 * delta_of_means(summary, "v14", "v14fd", o)) for o in orders]
    fd_s = [1.0 / _pair(summary, "v14", "v14fd", o)["wall_ratio"] for o in orders]
    M[f"fdWorseLo{S}"], M[f"fdWorseHi{S}"] = (f"{x:.1f}" for x in rng(fd_d))
    M[f"fdSlowLo{S}"], M[f"fdSlowHi{S}"] = (f"{x:.1f}" for x in rng(fd_s))
    tie_d = [abs(100 * delta_of_means(summary, "v14", "v9", o)) for o in orders]
    tie_p = [_pair(summary, "v14", "v9", o)["wilcoxon_p"] for o in orders]
    M[f"tieAbsHi{S}"] = f"{max(tie_d):.1f}"
    M[f"tiePLo{S}"] = f"{min(tie_p):.2f}"
    sa_d = [100 * delta_of_means(summary, "v14full", "v9full", o) for o in orders]
    sa_p = [_pair(summary, "v14full", "v9full", o)["wilcoxon_p"] for o in orders]
    sa_wr = [_pair(summary, "v14full", "v9full", o)["wall_ratio"] for o in orders]
    M[f"skewVsAsymLo{S}"], M[f"skewVsAsymHi{S}"] = (f"{x:.1f}" for x in rng(sa_d))
    M[f"skewVsAsymAbsLo{S}"], M[f"skewVsAsymAbsHi{S}"] = (f"{x:.1f}" for x in rng([abs(x) for x in sa_d]))
    M[f"skewVsAsymPHi{S}"] = f"{max(sa_p):.2f}"
    M[f"skewVsAsymWrLo{S}"], M[f"skewVsAsymWrHi{S}"] = (f"{x:.2f}" for x in rng(sa_wr))
    sf_d = [100 * delta_of_means(summary, "v14full", "F0", o) for o in orders]
    M[f"skewFullLo{S}"], M[f"skewFullHi{S}"] = (f"{x:.1f}" for x in rng(sf_d))
    M[f"skewFullAbsLo{S}"], M[f"skewFullAbsHi{S}"] = (f"{x:.1f}" for x in rng([abs(x) for x in sf_d]))
    bar = summary["bar_vs_F0"]
    M[f"barPass{S}"] = str(sum(1 for k, ok in bar["v14full"].items() if k != "wins" and ok))
    M[f"barWinsAny{S}"] = "yes" if any(b.get("wins") for b in bar.values() if isinstance(b, dict)) else "no"
    return M


def dict_macros():
    from act import ACTv7, ACTv9Asym, ACTv13Skew, ACTv14Skew
    common = dict(fc_info=(1.0, 80.0, 9.0), logDt_info=(1.5, 6.0, 1.2), c_info=(-12.0, 12.0, 7.0))
    n = {"Fzero": len(ACTv7(length=512, tc_info=(0, 512, 48), **common).dict_params),
         "vNine": len(ACTv9Asym(length=512, diagonal_seed=True).dict_params),
         "vNineFull": len(ACTv9Asym(length=512, diagonal_seed=False).dict_params),
         "vThirteen": len(ACTv13Skew(length=512).dict_params),
         "vFourteenFD": len(ACTv14Skew(length=512, diagonal_seed=True).dict_params),
         "vFourteen": len(ACTv14Skew(length=512, diagonal_seed=True).dict_params),
         "vFourteenFull": len(ACTv14Skew(length=512, diagonal_seed=False).dict_params)}
    M = {f"dict{k}": f"{v:,}" for k, v in n.items()}
    M["dictRatioSkew"] = f"{n['vFourteenFull'] / n['vFourteen']:.0f}"
    M["dictRatioAsym"] = f"{n['vNineFull'] / n['vNine']:.0f}"
    return M, n


def all_macros(M):
    for stem, fn in (("numWorseLo", min), ("numWorseHi", max), ("numSlowLo", min), ("numSlowHi", max),
                     ("fdWorseLo", min), ("fdWorseHi", max), ("fdSlowLo", min), ("fdSlowHi", max)):
        vals = [float(M[f"{stem}{S}"]) for S in "ABC" if f"{stem}{S}" in M]
        dec = 0 if stem.startswith("numWorse") else 1
        M[f"{stem}All"] = f"{fn(vals):.{dec}f}"


# --------------------------------------------------------------------------- table
TABLE_ROWS = (
    ("reference ACT~\\cite{kumar2024act}: MP, num.\\ BFGS", "ref", "1,584"),
    ("\\quad same, float64 cost", "ref64", "1,584"),
    ("F0 seeds only (no refine)", "F0noref", "1,584"),
    ("F0 Gaussian (ACTv7)", "F0", "1,584"),
    ("asym-d: diag.\\ seed", "v9", "1,584"),
    ("asym-f: full grid", "v9full", "6,336"),
    ("skew-n: ACTv13Skew, num.\\ $h{=}10^{-6}$, full", "v13", "7,920"),
    ("skew-nd: num.\\ $h{=}10^{-6}$, diag.", "v14fd", "1,584"),
    ("skew-nd$^\\star$: num.\\ $h{=}10^{-4}$, diag.", "v14fdx", "1,584"),
    ("skew-d: \\textbf{ACTv14Skew}, diag.\\ seed", "v14", "1,584"),
    ("skew-f: \\textbf{ACTv14Skew}, full grid", "v14full", "7,920"),
)


def table(M, sizes):
    lines = ["% generated by analysis/make_paper.py", "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
             "engine (order 16) & $|\\mathcal D|$ & \\multicolumn{2}{c}{Set A} & \\multicolumn{2}{c}{Set B} "
             "& \\multicolumn{2}{c}{Set C} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
             " & & $\\Delta$err & wall & $\\Delta$err & wall & $\\Delta$err & wall \\\\ \\midrule"]
    best = {}
    for S in "ABC":
        cands = [(float(M[f"d{NAMES[v]}Sixteen{S}"]), v) for _, v, _ in TABLE_ROWS
                 if v != "F0" and M.get(f"d{NAMES[v]}Sixteen{S}", "--") != "--"]
        best[S] = min(cands)[1] if cands else None
    for label, v, size in TABLE_ROWS:
        cells = []
        for S in "ABC":
            if v == "F0":
                cells += [M.get(f"errFzeroSixteen{S}", "--"), "1"]
                continue
            d, p, wr = (M.get(f"{k}{NAMES[v]}Sixteen{S}", "--") for k in ("d", "p", "wr"))
            if d == "--":
                cells += ["--", "--"]
                continue
            sig = p_is_significant(p)
            cell = f"${d}$\\%" + ("$^{\\ast}$" if sig else "")
            if sig and float(d) < 0:
                cell = f"\\textbf{{{cell}}}"
            if best[S] == v:
                cell = f"\\underline{{{cell}}}"
            wall = sig2(float(wr)) if v in VS_F0_REF else wr
            cells += [cell, wall]
        lines.append(f"{label} & {size} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- figures
def _style(v):
    blue, red = "#2b7bba", "#d62728"
    return {"v9": dict(marker="o", color=red, mfc="none"), "v9full": dict(marker="o", color=red),
            "v13": dict(marker="^", color=blue), "v14fd": dict(marker="v", color=blue, mfc="none"),
            "v14": dict(marker="D", color=blue, mfc="none"), "v14full": dict(marker="D", color=blue),
            "v14fdx": dict(marker="<", color=blue, mfc="none")}[v]


def fig_pareto(M, sizes, n_epochs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.9), sharey=False)
    order = ("v9", "v9full", "v13", "v14fd", "v14", "v14full", "v14fdx")
    handles = {}
    for ax, S in zip(axes, "ABC"):
        ax.axhline(1.0, color="0.8", lw=0.8, ls=":")
        ax.axvline(1.0, color="0.8", lw=0.8, ls=":")
        h, = ax.plot([1.0], [1.0], marker="s", color="0.2", ls="none", ms=7)
        handles.setdefault("F0", h)
        for v in order:
            d, wr = M.get(f"d{NAMES[v]}Sixteen{S}", "--"), M.get(f"wr{NAMES[v]}Sixteen{S}", "--")
            if d == "--":
                continue
            st = _style(v)
            h, = ax.plot([float(wr)], [1 + float(d) / 100], ls="none", ms=6, mew=1.2, **st)
            handles.setdefault(v, h)
        notes = []
        if M.get(f"dRefSixteen{S}", "--") != "--":
            notes.append(f"reference ACT: {float(M[f'wrRefSixteen{S}']):.2f}$\\times$ wall, "
                         f"{1 + float(M[f'dRefSixteen{S}']) / 100:.2f}$\\times$ error")
        if M.get(f"dFzeroNoRefSixteen{S}", "--") != "--":
            notes.append(f"F0 seeds only: {1 + float(M[f'dFzeroNoRefSixteen{S}']) / 100:.2f}$\\times$ error")
        if notes:
            ax.text(0.03, 0.96, "\n".join(notes), transform=ax.transAxes, va="top", ha="left", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.6))
        ax.set_xscale("log")
        ax.set_xlim(0.7, 12)
        ys = [1.0] + [1 + float(M[f"d{NAMES[v]}Sixteen{S}"]) / 100 for v in order
                      if M.get(f"d{NAMES[v]}Sixteen{S}", "--") != "--"]
        ax.set_ylim(min(ys) - 0.015, max(ys) + (0.045 if notes else 0.015))
        ax.set_title(f"{SET_TITLES[S]}, $n={n_epochs[S]}$", fontsize=8.5)
        ax.set_xlabel("wall time / F0 (order 16)")
        ax.grid(False)
    axes[0].set_ylabel("recon. error / F0")
    labels = {"F0": "F0"} | LABELS
    keys = ["F0"] + [v for v in order if v in handles]
    fig.legend([handles[k] for k in keys],
               [f"{labels[k]} ({sizes.get(NAMES[k], 1584):,})" for k in keys],
               loc="lower center", ncol=8, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12),
               handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_paired(records, out):
    """Violin of the per-epoch error change against F0 at order 16, one panel per set
    with a per-epoch record on disk. Engines shown are the ones every panel has."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    sets = [S for S in "ABC" if S in records]
    if not sets:
        return False
    common = [v for v in ("v9", "v9full", "v13", "v14fd", "v14fdx", "v14", "v14full")
              if all(v in records[S]["per_epoch"]["16"] for S in sets)]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.5 * len(sets), 2.3), sharey=True, squeeze=False)
    for ax, S in zip(axes[0], sets):
        R = records[S]["per_epoch"]["16"]
        f0 = np.asarray(R["F0"]["err"])
        data, colors = [], []
        for v in common:
            e = np.asarray(R[v]["err"])
            data.append(100 * (e - f0) / f0)
            colors.append("#d62728" if v.startswith("v9") else "#2b7bba")
        parts = ax.violinplot(data, showmedians=False, showextrema=False, widths=0.85)
        for body, col, v in zip(parts["bodies"], colors, common):
            body.set_facecolor(col)
            body.set_alpha(0.35 if v in ("v9", "v14fd", "v14fdx", "v14") else 0.7)
            body.set_edgecolor("none")
        for i, d in enumerate(data, 1):
            ax.hlines(np.median(d), i - 0.3, i + 0.3, color="black", lw=2)
            ax.text(i, 47, f"{100 * np.mean(d < 0):.0f}%", ha="center", va="top", fontsize=7.5)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xticks(range(1, len(common) + 1))
        ax.set_xticklabels([LABELS[v] for v in common], rotation=30, ha="right")
        ax.set_ylim(-52, 52)
        ax.set_title(SET_TITLES[S], fontsize=9)
    axes[0][0].set_ylabel("error change vs F0 (%)")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- main
def used_macros():
    txt = (PAPER / "main.tex").read_text(encoding="utf-8")
    return set(re.findall(r"\\([A-Za-z]+)", txt))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="diff against the committed numbers.tex")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))

    pinned = load_pinned()
    M = dict(pinned)
    dm, sizes = dict_macros()
    M.update(dm)
    summaries = {}
    for S, path in (("A", SET_A), ("C", SET_C)):
        if path.exists():
            summaries[S] = json.loads(path.read_text(encoding="utf-8"))
            M.update(set_macros(summaries[S], S))
            print(f"Set {S}: {path.relative_to(ROOT)} ({summaries[S]['n_epochs']} epochs)")
        else:
            print(f"Set {S}: {path.relative_to(ROOT)} missing -- using pinned values only")
    if "A" in summaries:
        M["nRecordingsA"] = str(len(summaries["A"]["recordings"]))
    if "C" in summaries:
        c = summaries["C"]
        M["nSubjectsC"] = str(c["n_subjects"])
        M["nRunsC"] = M["nRecordingsC"] = str(len(c["runs"]))
        M["nGatedC"] = str(c["n_gated"])
    all_macros(M)

    used = used_macros()
    old = (PAPER / "numbers.tex").read_text(encoding="utf-8") if (PAPER / "numbers.tex").exists() else ""
    old_macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", old))
    # a macro the paper uses and the committed numbers.tex defines must be computed or pinned
    missing = sorted(u for u in used if u in old_macros and u not in M)
    if missing:
        msg = "macros used by main.tex that are neither computed nor pinned: " + ", ".join(missing)
        if args.check:
            print(msg)
        else:
            sys.exit(msg)

    ordered = [k for k in old_macros if k in M] + [k for k in M if k not in old_macros]
    numbers = "% generated by analysis/make_paper.py -- do not edit\n" + \
        "".join(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n" for k in ordered)
    tab = table(M, sizes)

    if args.check:
        changed = [(k, old_macros.get(k), M[k]) for k in ordered if old_macros.get(k) != M[k]]
        print(f"{len(changed)} of {len(ordered)} macros differ from the committed numbers.tex")
        for k, a, b in changed[:400]:
            print(f"  {k}: {a} -> {b}")
        return

    (PAPER / "numbers.tex").write_text(numbers, encoding="utf-8")
    (PAPER / "table_main.tex").write_text(tab, encoding="utf-8")
    n_epochs = {S: M.get(f"nEpochs{S}", "?") for S in "ABC"}
    fig_pareto(M, sizes, n_epochs, PAPER / "figures" / "fig_pareto.pdf")
    records = {}
    for S, path in (("A", RECORD_A), ("C", RECORD_C)):
        if path.exists():
            records[S] = json.loads(path.read_text(encoding="utf-8"))
    if fig_paired(records, PAPER / "figures" / "fig_paired.pdf"):
        print("fig_paired.pdf from per-epoch records of sets " + ", ".join(sorted(records)))
    else:
        print("fig_paired.pdf left as committed: no per-epoch record under examples/output/")
    print(f"wrote numbers.tex ({len(ordered)} macros), table_main.tex, fig_pareto.pdf")


if __name__ == "__main__":
    main()
