"""Step 6x: how large is the scatter of one seat (sigma), and does it grow with distance walked?

Per (route, true seat) with >= 10 trajectories (evaluation labels): sigma = rms sd of the
seat points around their own mean (sqrt of mean of the two principal variances), against
L = mean straight distance from the last pin used to correct the seat point (lx, ly) to the
seat point, i.e. the uncorrected part of the walk.
Usage: uv run python scripts/06x_seat_error_vs_distance.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Output (git-ignored): outputs/06_seats/spread/sigma_vs_distance.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "spread"


def main() -> None:
    configure_style()
    p = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    rows = []
    for (env, r, s), m in p.groupby(["environment", "route", "seat"]):
        if len(m) < 10:
            continue
        xy = m[["px", "py"]].to_numpy()
        ev = np.linalg.eigvalsh(np.cov((xy - xy.mean(0)).T))
        rows.append(
            dict(
                env=env,
                route=r,
                seat=s,
                L=float(np.hypot(m.px - m.lx, m.py - m.ly).mean()),
                sigma=float(np.sqrt(ev.mean())),
            )
        )
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(12, 7.5))
    for env, mk in ((1, "o"), (2, "s")):
        m = d[d.env == env]
        ax.scatter(m.L, m.sigma, s=150, marker=mk, c="#0072B2", ec="k", label=f"環境{env}")
    for e in d.itertuples():
        ax.annotate(
            f"席{e.seat}", (e.L, e.sigma), xytext=(8, 4), textcoords="offset points", fontsize=10
        )
    a, b = np.polyfit(d.L, d.sigma, 1)
    t = np.linspace(0, 6.5, 10)
    ax.plot(t, a * t + b, "k--", lw=1.5, label=f"直線の当てはめ:σ ≈ {b:.2f} + {a:.3f} × L")
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("補正されずに歩いた距離 L [m](最後に使ったアンカー → 席の点)")
    ax.set_ylabel("1 席の散らばり σ [m]")
    ax.legend(loc="lower right")
    ax.set_title(
        f"1 席分の散らばり σ:{d.sigma.min():.2f}〜{d.sigma.max():.2f} m"
        f"(平均 {d.sigma.mean():.2f} m)\n"
        "歩いた距離が 0 に近くても約 0.45 m 残る + 距離とともに少しずつ増える",
        loc="left",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(OUT / "sigma_vs_distance.png", dpi=75, bbox_inches="tight")
    print(d.round(2).to_string(index=False))
    print(f"fit: sigma = {b:.3f} + {a:.4f} L")


if __name__ == "__main__":
    main()
