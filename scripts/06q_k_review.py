"""Step 6q: review of the number of seats k per route (evaluation and explanation).

Now: k from the spread s of the seat POINTS (2-D, endpoint corrected with all anchors but the
last) along the route's main axis, sigma = smallest s of the environment, pitch 0.9 m.
Candidate: the same formula on a WALKED DISTANCE (1-D): from the second-to-last anchored turn
(or the start) to the end. It holds where the person turned last (= which seat along the
previous leg) and how far they walked after it, without the heading error of the position.
Labels (true seats with >= 10 trajectories) are for evaluation only.
Usage: uv run python scripts/06q_k_review.py
Needs outputs/03_anchors/route8/turns.csv, outputs/05_classify/seq3/classification.csv,
  outputs/06_seats/seat_points.csv.
Outputs (git-ignored): outputs/06_seats/k_review/{k_review.png, measures.csv, k.csv}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import SEAT_COLORS, configure_style

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "06_seats" / "k_review"
PITCH = 0.9  # SeatCountConfig.pitch_m (tentative prior)
MAX_K = 4


def k_of(s: float, sigma: float) -> int:
    return int(
        np.clip(np.floor(np.sqrt(max(0.0, 1 + 12 * (s**2 - sigma**2) / PITCH**2)) + 0.5), 1, MAX_K)
    )


def measures() -> pd.DataFrame:
    """Per trajectory: position along its route's main axis and the walked distance."""
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(ROOT / "outputs/03_anchors/route8/turns.csv", keep_default_na=False)
    by = dict(tuple(turns[turns.anchor_id != ""].sort_values("t_mid").groupby("trial_id")))
    pts = pd.read_csv(ROOT / "outputs/06_seats/seat_points.csv")
    rows = []
    for r in pts.itertuples():
        tr = cache["trials"][r.trial_id]
        st = tr["steps"].iloc[: tr["end_step_index"] + 2]
        walked = float(np.hypot(np.diff(st.x), np.diff(st.y)).sum())
        s = by[r.trial_id].s.to_numpy()
        rows.append(
            dict(
                trial_id=r.trial_id,
                environment=r.environment,
                route=r.route,
                seat=r.seat,
                px=r.px,
                py=r.py,
                dist=walked - (s[-2] if len(s) > 1 else 0.0),
            )
        )
    d = pd.DataFrame(rows)
    pos = []
    for _, m in d.groupby(["environment", "route"]):
        xy = m[["px", "py"]].to_numpy()
        c = xy.mean(0)
        u = np.linalg.eigh(np.cov((xy - c).T))[1][:, -1]
        pos.append(pd.Series((xy - c) @ u, index=m.index))
    return d.assign(pos=pd.concat(pos))


def k_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for env, g in d.groupby("environment"):
        s = {col: g.groupby("route")[col].std() for col in ("pos", "dist")}
        for r, m in g.groupby("route"):
            vc = m.seat.value_counts()
            row = dict(environment=env, route=r, true_k=int((vc >= 10).sum()))
            for col in ("pos", "dist"):
                row[f"s_{col}"] = s[col][r]
                row[f"k_{col}"] = k_of(s[col][r], s[col].min())
            rows.append(row)
    return pd.DataFrame(rows)


def short(r: str) -> str:
    return r.replace(" → ", "→")


def strip_panel(ax, d, k, col, title, xlabel) -> None:
    """One row per route: points per true seat (colour), per-seat mean +-1 sd, k now vs true."""
    order = k.sort_values(["environment", "route"]).reset_index(drop=True)
    rng = np.random.default_rng(0)
    for i, e in order.iterrows():
        m = d[(d.environment == e.environment) & (d.route == e.route)]
        vc = m.seat.value_counts()
        x = m[col] - m[col].mean()
        ax.scatter(
            x,
            i + rng.uniform(-0.18, 0.18, len(m)),
            s=10,
            c=[SEAT_COLORS[int(s)] for s in m.seat],
            alpha=0.6,
        )
        for s in vc.index[vc >= 10]:
            xs = x[m.seat == s]
            ax.errorbar(
                xs.mean(), i - 0.33, xerr=xs.std(), fmt="v", c=SEAT_COLORS[int(s)], ms=9, capsize=4
            )
        ok = e[f"k_{col}"] == e.true_k
        ax.text(
            3.3,
            i,
            f"k = {e[f'k_{col}']}(正解 {e.true_k})" + (" ○" if ok else " ×"),
            va="center",
            fontsize=12,
            color="#1f7a4d" if ok else "#a3342a",
            weight="bold",
        )
    ax.set_yticks(
        range(len(order)), [f"環境{e.environment} {short(e.route)}" for _, e in order.iterrows()]
    )
    ax.invert_yaxis()
    ax.set_xlim(-3.2, 4.6)
    ax.axvline(0, c="#ccc", lw=1)
    n_ok = int((order[f"k_{col}"] == order.true_k).sum())
    ax.set_title(f"{title}\n正解 {n_ok}/{len(order)} 系列", loc="left", fontsize=13, weight="bold")
    ax.set_xlabel(xlabel)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    d = measures()
    k = k_table(d)
    d.to_csv(OUT / "measures.csv", index=False, encoding="utf-8-sig")
    k.to_csv(OUT / "k.csv", index=False, encoding="utf-8-sig")
    print(k.round(2).to_string(index=False))
    per = (
        d.groupby(["environment", "route", "seat"])[["pos", "dist"]]
        .agg(["mean", "std", "count"])
        .round(2)
    )
    print(per[per[("pos", "count")] >= 10].to_string())
    fig, axes = plt.subplots(1, 2, figsize=(24, 10), sharey=True)
    strip_panel(
        axes[0],
        d,
        k,
        "pos",
        "今:席の点(位置)を系列の向きに投影した値",
        "系列の平均からのずれ [m](色 = 正解の席、▼ = 席ごとの平均 ±1 標準偏差)",
    )
    strip_panel(
        axes[1],
        d,
        k,
        "dist",
        "案:最後から 2 番目のアンカーから終点までの歩いた距離",
        "系列の平均からのずれ [m](色 = 正解の席、▼ = 席ごとの平均 ±1 標準偏差)",
    )
    fig.suptitle(
        "系列ごとの席数 k:同じ式 k = √(1 + 12(s² − σ²)/Δ²) を、"
        "位置の広がりと歩いた距離の広がりに当てた比較"
        f"(Δ = {PITCH} m、σ = その環境で最も狭い系列)",
        fontsize=15,
        y=1.0,
    )
    fig.tight_layout()
    fig.savefig(OUT / "k_review.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()
