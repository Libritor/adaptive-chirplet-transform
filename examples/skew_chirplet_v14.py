"""ACTv14Skew demo -- the skew-normal atom with the analytic-gradient engine.

Decomposes the same fast-rise / slow-decay burst as ``asymmetric_chirplet_v9.py``
with three engines that share ONE dictionary size (1584 symmetric seeds):
the symmetric flagship (v7), the asymmetric Gaussian (v9), and the skew-normal
atom refined analytically (v14) -- and, for the engineering point, the same
skew atom refined numerically (v14 with ``analytic_grad=False``). The gradient
is what changes, not the atom.
Run:  python examples/skew_chirplet_v14.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from act import ACTv7, ACTv9Asym, ACTv14Skew


def asymmetric_burst(n=512, tc=256, rise=12.0, decay=60.0, f0=0.12):
    t = np.arange(n, dtype=float)
    d = t - tc
    width = np.where(d < 0, rise, decay)
    x = np.exp(-0.5 * (d / width) ** 2) * np.cos(2 * np.pi * f0 * d)
    return (x / np.linalg.norm(x)).astype(np.float64)


def main():
    x = asymmetric_burst()
    order = 4
    grids = dict(fc_info=(1.0, 80.0, 9.0), logDt_info=(1.5, 6.0, 1.2), c_info=(-12.0, 12.0, 7.0))
    engines = [
        ("ACTv7  symmetric, analytic", ACTv7(length=len(x), tc_info=(0, len(x), 48), **grids)),
        ("ACTv9  asymmetric, analytic", ACTv9Asym(length=len(x), diagonal_seed=True)),
        ("ACTv14 skew, numerical (v13 path)", ACTv14Skew(length=len(x), analytic_grad=False, newton=False)),
        ("ACTv14 skew, analytic + Newton", ACTv14Skew(length=len(x))),
    ]
    print(f"order = {order} atoms, dictionary = {engines[0][1].dict_atoms.shape[0] if hasattr(engines[0][1], 'dict_atoms') else '-'} seeds")
    for name, eng in engines:
        t0 = time.perf_counter()
        _, cert = eng.transform(x, order=order)
        dt = time.perf_counter() - t0
        extra = ""
        if isinstance(eng, ACTv14Skew):
            skews = [a["skew"] for a in cert.atoms]
            extra = f"  skew of atoms: {np.round(skews, 2).tolist()}  Newton accepted {eng.newton_acceptance_rate():.0%}"
        print(f"  {name:36s} energy explained = {cert.energy_explained_fraction:.4f}  "
              f"residual {cert.final_residual_energy:.3e}  wall {dt:.2f}s{extra}")


if __name__ == "__main__":
    main()
