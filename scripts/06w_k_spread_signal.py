"""Step 6w: can the spread of a route's seat points tell how many seats (k) it holds?

Model: k seats spaced pitch apart along a line, each seen with error sd sigma ->
spread along the main axis s = sqrt(sigma^2 + pitch^2 (k^2 - 1) / 12).
Left: s of every route vs its true k (evaluation labels), with the band s_k covers when
sigma ranges over the single-seat sd actually seen (along the main axis of each true seat).
Right: s vs w (spread across the main axis): is a one-seat route round (s = w)?
Usage: uv run python scripts/06w_k_spread_signal.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Output (git-ignored): outputs/06_seats/spread/k_signal.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import configure_style
from seatcount.seats import describe_blocks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "spread"
PITCH = 0.9  # tentative seat pitch [m] for the explanation only
K_COL = {1: "#0072B2", 2: "#E69F00", 3: "#009E73"}


def main() -> None:
    configure_style()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    rows, seat_sd = [], []
    for env, g in pts.groupby("environment"):
        rs = sorted(g.route.unique())
        b = describe_blocks({r: g[g.route == r][["px", "py"]].to_numpy() for r in rs})
        for e in b.itertuples():
            m = g[g.route == e.route]
            vc = m.seat.value_counts()
            seats = vc.index[vc >= 10]
            u = np.array([e.ux, e.uy])
            xy = m[["px", "py"]].to_numpy()
            seat_sd += [float((xy[(m.seat == q).to_numpy()] @ u).std()) for q in seats]
            rows.append(dict(env=env, route=e.route, s=e.s, w=e.w, k=len(seats)))
    d = pd.DataFrame(rows)
    lo, hi = min(seat_sd), max(seat_sd)

    fig, axes = plt.subplots(1, 2, figsize=(22, 8.5))
    ax = axes[0]
    for k in (1, 2, 3):
        a, b = (np.sqrt(sg**2 + PITCH**2 * (k**2 - 1) / 12) for sg in (lo, hi))
        ax.axhspan(a, b, color=K_COL[k], alpha=0.18)
        ax.text(3.45, (a + b) / 2, f"k = {k} なら s はこの範囲", va="center", color=K_COL[k])
    rng = np.random.default_rng(0)
    for e in d.itertuples():
        x = e.k + rng.uniform(-0.15, 0.15)
        ax.scatter(x, e.s, s=160, c=K_COL[e.k], ec="k", zorder=5, marker="o" if e.env == 1 else "s")
        ax.annotate(f"{e.route}", (x, e.s), xytext=(10, -4), textcoords="offset points", fontsize=9)
    ax.scatter([], [], c="w", ec="k", marker="o", label="環境1")
    ax.scatter([], [], c="w", ec="k", marker="s", label="環境2")
    ax.legend(loc="upper left")
    ax.set_xlim(0.5, 4.6)
    ax.set_xticks([1, 2, 3], ["正解 1 席", "正解 2 席", "正解 3 席"])
    ax.set_ylabel("主軸の標準偏差 s [m]")
    ax.set_title(
        f"① 広がり s と正解の席数(帯 = 1 席の誤差 σ が実際の {lo:.2f}〜{hi:.2f} m のとき、"
        f"間隔 {PITCH} m)\n→ 帯が重なっている = s だけでは k を決めきれない",
        loc="left",
        fontsize=13,
    )
    ax = axes[1]
    for e in d.itertuples():
        ax.scatter(e.w, e.s, s=160, c=K_COL[e.k], ec="k", marker="o" if e.env == 1 else "s")
    t = np.linspace(0.3, 1.0, 10)
    ax.plot(t, t, "k--", lw=1.5, label="s = w(丸い散らばり)")
    for k in (1, 2, 3):
        ax.scatter([], [], c=K_COL[k], ec="k", s=100, label=f"正解 {k} 席")
    ax.legend(loc="upper left")
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("直交方向の標準偏差 w [m]")
    ax.set_ylabel("主軸の標準偏差 s [m]")
    ax.set_title(
        "② 1 席だけの系列でも s > w(細長い)\n→ w を「1 席の誤差」とみなす方法は使えない",
        loc="left",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUT / "k_signal.png", dpi=70, bbox_inches="tight")
    print(d.round(2).to_string(index=False))
    print(f"single-seat sd along the main axis: {lo:.2f} - {hi:.2f} m")


if __name__ == "__main__":
    main()
