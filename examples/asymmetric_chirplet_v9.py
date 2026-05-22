"""ACTv9Asym demo — the asymmetric-Gaussian flagship.

Decomposes a time-asymmetric burst (fast rise, slow decay) and shows that the
asymmetric atom captures it with fewer/cleaner atoms than a symmetric Gaussian.
Run:  python examples/asymmetric_chirplet_v9.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from act import ACTv9Asym, ACTv7


def asymmetric_burst(n=512, tc=256, rise=12.0, decay=60.0, f0=0.12):
    """A burst with a sharp rise and a long decay (left/right widths differ)."""
    t = np.arange(n, dtype=float)
    d = t - tc
    width = np.where(d < 0, rise, decay)
    env = np.exp(-0.5 * (d / width) ** 2)
    x = env * np.cos(2 * np.pi * f0 * d)
    return (x / np.linalg.norm(x)).astype(np.float64)


def main():
    x = asymmetric_burst()
    order = 4

    asym = ACTv9Asym(length=len(x))                 # diagonal seeding on by default
    a_atoms, a_cert = asym.transform(x, order=order)

    sym = ACTv7(length=len(x),
                fc_info=(1.0, 200.0, 4.0),
                logDt_info=(1.5, 6.0, 0.5),
                c_info=(-12.0, 12.0, 4.0))
    s_atoms, s_cert = sym.transform(x, order=order)

    print(f"order = {order} atoms")
    print(f"  ACTv9Asym  energy explained = {a_cert.energy_explained_fraction:.4f}"
          f"  (residual {a_cert.final_residual_energy:.4e})")
    print(f"  ACTv7      energy explained = {s_cert.energy_explained_fraction:.4f}"
          f"  (residual {s_cert.final_residual_energy:.4e})")
    better = a_cert.final_residual_energy <= s_cert.final_residual_energy
    print(f"  asymmetric atom captures the burst at least as well: {better}")


if __name__ == "__main__":
    main()
