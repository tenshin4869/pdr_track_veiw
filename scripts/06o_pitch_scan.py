"""Step 6o: which seat pitch Delta gives each route its true number of seats k (evaluation).

k = round(sqrt(1 + 12 (s^2 - sigma^2) / Delta^2)) (sigma = smallest route spread of the
environment, sigma-a). For every route the range of Delta that gives the true k is solved in
closed form, so one can see whether a common Delta per seat type exists. Also shows the
spread s of one-seat routes (the "noise" of sigma) against the spread a two-seat route would
have, and the true vs measured spacing of neighbouring seats along a route's main axis.
Labels (true seats of a route = seats with >= 10 trajectories) are for evaluation only.
Usage: uv run python scripts/06o_pitch_scan.py
Needs outputs/06_seats/seat_points.csv, seat_type/blocks.csv, seat_type/groups.csv.
Output (git-ignored): outputs/06_seats/pitch_scan.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEATS, configure_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
TYPE_COL = {"counter": "#0072B2", "table": "#D55E00"}
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
D_MAX = 2.0


def short(route: str) -> str:
    return route.replace(" → ", "→")


def route_table() -> pd.DataFrame:
    pts = pd.read_csv(OUT / "seat_points.csv")
    blocks = pd.read_csv(OUT / "seat_type" / "blocks.csv")
    groups = pd.read_csv(OUT / "seat_type" / "groups.csv")
    rows = []
    for env in (1, 2):
        b = blocks[blocks.environment == env].set_index("route")
        t = groups[groups.environment == env].set_index("route").seat_type
        sigma = b.s.min()
        for r, m in pts[pts.environment == env].groupby("route"):
            vc = m.seat.value_counts()
            seats = sorted(int(s) for s in vc.index[vc >= 10])
            k = len(seats)
            a = 12 * (b.loc[r, "s"] ** 2 - sigma**2)
            lo = np.sqrt(a / ((k + 0.5) ** 2 - 1))
            hi = np.inf if k == 1 else np.sqrt(a / ((k - 0.5) ** 2 - 1))
            u = b.loc[r, ["ux", "uy"]].to_numpy(float)
            proj = [float(m[m.seat == s][["px", "py"]].mean().to_numpy() @ u) for s in seats]
            meas = [abs(p2 - p1) for p1, p2 in zip(proj, proj[1:], strict=False)]
            true = [
                float(np.hypot(*np.subtract(SEATS[s2], SEATS[s1])))
                for s1, s2 in zip(seats, seats[1:], strict=False)
            ]
            rows.append(
                dict(
                    environment=env,
                    route=r,
                    seat_type=t[r],
                    seats=seats,
                    k=k,
                    s=b.loc[r, "s"],
                    sigma=sigma,
                    lo=lo,
                    hi=hi,
                    meas=meas,
                    true=true,
                )
            )
    return pd.DataFrame(rows)


def ranges_panel(ax, df) -> None:
    order = df.sort_values(["seat_type", "environment"]).reset_index(drop=True)
    for i, e in order.iterrows():
        col = TYPE_COL[e.seat_type]
        hi = min(e.hi, D_MAX)
        ax.barh(i, hi - e.lo, left=e.lo, color=col, alpha=0.7, height=0.6)
        ax.text(
            D_MAX + 0.02,
            i,
            f"正解 k = {e.k}(席 {','.join(map(str, e.seats))})",
            va="center",
            fontsize=11,
        )
        if e.s == e.sigma:
            ax.text(0.42, i, "σ にした系列(必ず 1)", va="center", fontsize=10, color="#555")
    ax.set_yticks(
        range(len(order)), [f"環境{e.environment} {short(e.route)}" for _, e in order.iterrows()]
    )
    ax.invert_yaxis()
    for d in (0.7, 0.9):
        ax.axvline(d, c="k", ls=":", lw=1)
        ax.text(
            d,
            len(order) - 0.1,
            f"実際の間隔\n{'テーブル' if d == 0.7 else 'カウンター'} {d} m",
            ha="center",
            fontsize=10,
        )
    ax.set_xlim(0.4, D_MAX)
    ax.set_xlabel("席の間隔 Δ [m]")
    ax.set_title(
        "① 各代表系列で、席数 k が正解になる Δ の範囲(棒)\n"
        "→ 同じ席種の全ての棒を 1 本の縦線で貫ける Δ はない",
        loc="left",
        fontsize=13,
        weight="bold",
    )


def noise_panel(ax, df) -> None:
    one = df[df.k == 1]
    for i, (_, e) in enumerate(one.iterrows()):
        ax.scatter(e.s, i, s=120, c=TYPE_COL[e.seat_type], edgecolors="k", zorder=5)
        ax.text(
            e.s + 0.02,
            i,
            f"環境{e.environment} {short(e.route)}  {e.s:.2f} m",
            va="center",
            fontsize=10,
        )
    lo, hi = one.s.min(), one.s.max()
    ax.axvspan(lo, hi, color="#999", alpha=0.15)
    for d in (0.7, 0.9):
        two = np.sqrt(lo**2 + d**2 * 3 / 12)
        ax.axvline(two, c="#1f7a4d", lw=2, ls="--")
        ax.text(
            two + (0.06 if d == 0.9 else -0.06),
            len(one) - 0.3,
            f"2 席の系列\n(σ {lo:.2f}・Δ {d})\n{two:.2f} m",
            ha="center",
            fontsize=10,
            color="#1f7a4d",
        )
    ax.set_yticks([])
    ax.set_xlim(0.4, 1.1)
    ax.set_ylim(-0.7, len(one) + 0.9)
    ax.set_xlabel("代表系列の広がり s [m]")
    ax.set_title(
        "② 1 席の系列どうしでも広がりが 0.51〜0.81 m とばらつく(灰の帯)\n"
        "→ 2 席に増えたときの広がり(緑の線)と区別できない",
        loc="left",
        fontsize=13,
        weight="bold",
    )


def spacing_panel(ax, df) -> None:
    xs, ys, cs, labs = [], [], [], []
    for _, e in df.iterrows():
        for t, m in zip(e.true, e.meas, strict=True):
            xs.append(t)
            ys.append(m)
            cs.append(TYPE_COL[e.seat_type])
            labs.append(f"環境{e.environment} {short(e.route)}")
    ax.plot([0, 1.3], [0, 1.3], c="k", lw=1, ls=":")
    ax.text(1.05, 1.12, "測った = 実際", fontsize=10, rotation=40)
    ax.scatter(xs, ys, s=120, c=cs, edgecolors="k", zorder=5)
    seen = {}
    for x, y, lab in zip(xs, ys, labs, strict=True):
        n = seen.setdefault((round(x, 1), round(y, 1)), 0)
        seen[(round(x, 1), round(y, 1))] += 1
        ax.annotate(lab, (x, y), xytext=(8, -4 - 14 * n), textcoords="offset points", fontsize=9)
    for t, c in TYPE_COL.items():
        ax.scatter([], [], s=100, c=c, edgecolors="k", label=TYPE_JA[t])
    ax.legend(loc="upper left", fontsize=11)
    ax.set_xlim(0.3, 1.3)
    ax.set_ylim(0.0, 1.3)
    ax.set_aspect("equal")
    ax.set_xlabel("実際の隣の席との間隔 [m]")
    ax.set_ylabel("軌跡で測った間隔(系列の向きに沿って)[m]")
    ax.set_title(
        "③ 隣り合う席の間隔:実際と、軌跡で測ったもの\n"
        "カウンター 0.67〜1.07(実際 0.9)、テーブル 0.36〜0.37(実際 0.7)",
        loc="left",
        fontsize=13,
        weight="bold",
    )


def main() -> None:
    configure_style()
    df = route_table()
    print(df.drop(columns=["seats"]).round(2).to_string(index=False))
    fig = plt.figure(figsize=(27, 8.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 0.85], wspace=0.42)
    ranges_panel(fig.add_subplot(gs[0]), df)
    noise_panel(fig.add_subplot(gs[1]), df)
    spacing_panel(fig.add_subplot(gs[2]), df)
    fig.savefig(OUT / "pitch_scan.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()
