"""Step 6za: seat count S2-S6 with the calibrated sigma and the seat pitch per type.

S2 blocks per representative route -> S3 seat type (seats.furniture_groups) -> S4 k
(setting G: evenly spaced clouds, seats.grid_k; B/A: the midpoint thresholds,
seats.midpoint_k; k <= 3) -> seat candidates centre +- (k - 1) D / 2 on
the main axis -> S5 hand-to-hand sharing (seats.assemble_hands: end candidates of two blocks
facing each other, closer than D / 2, D = the smaller pitch of the two) -> S6 count.
sigma = one-seat calibration (scripts/09_kousei_sigma.py). D = real pitch x PDR stretch.
Settings: "G" (k by evenly spaced clouds, seats.grid_k, user decision 2026-11-19, main),
"B" (midpoint k, counter 1.0 m / table 0.6 m, user 2026-11-06) and "A" (midpoint, 0.6 / 0.5,
the previous trial) for comparison. Nothing is tuned on the labels; labels
(true seat of each trajectory) are used only to evaluate k and each share.

Usage: uv run python scripts/06za_seat_count.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/seat_count_final/
  routes_{A,B,G}.csv, shares_{A,B,G}.csv, summary.csv, thresholds_B.png, env{1,2}_{B,G}.png
"""

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import configure_style, draw_layout
from seatcount.seats import (
    assemble_hands,
    block_candidates,
    block_relations,
    describe_blocks,
    expected_spread,
    furniture_groups,
    grid_k,
    midpoint_k,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "seat_count_final"
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
TYPE_COL = {"counter": "#0072B2", "table": "#D55E00"}
ROUTE_COL = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#CC79A7"]
# label boxes (data coordinates) per route index: counters above, tables to the right
LABEL_POS = [(0.3, 5.6), (6.0, 5.4), (6.9, -0.9), (7.0, 0.3), (7.0, 2.4)]


@dataclass(frozen=True)
class CountConfig:
    # Tentative values (requirements D2), not tuned on the experiment.
    sigma_m: float = 0.5745  # one-seat spread, calibration 2026-11-06 (provisional)
    pitch_real_m: dict = field(
        default_factory=lambda: {"counter": 1.0, "table": 0.6}
    )  # seat pitch per type in the real room (user, 2026-11-06, provisional)
    stretch: float = 1.12  # PDR distances are this much longer (calibration, first 3 m)
    max_k: int = 3  # user hypothesis 2026-11-06: a route confuses at most 3 neighbouring seats
    share_ratio: float = 0.5  # share if end candidates are closer than this x pitch (midpoint)
    k_rule: str = "midpoint"  # "midpoint" (seats.midpoint_k) or "grid" (seats.grid_k)

    def pitch(self, seat_type: str) -> float:
        return self.pitch_real_m[seat_type] * self.stretch


SETTINGS = {
    "G": CountConfig(k_rule="grid"),
    "B": CountConfig(),
    "A": CountConfig(pitch_real_m={"counter": 0.6, "table": 0.5}),
}


def run_env(g: pd.DataFrame, cfg: CountConfig):
    pts = {r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")}
    b = describe_blocks(pts).set_index("route")
    grp = furniture_groups(b.reset_index(), block_relations(b.reset_index())).set_index("route")
    res, rows = {}, []
    for r, blk in b.iterrows():
        t = grp.seat_type[r]
        axis = np.array([blk.ux, blk.uy])
        if cfg.k_rule == "grid":
            xa = (pts[r] - [blk.cx, blk.cy]) @ axis  # main-axis coordinate
            k = grid_k(xa, cfg.sigma_m, cfg.pitch(t), cfg.max_k)["k"]
        else:
            k = midpoint_k(blk.s, cfg.sigma_m, cfg.pitch(t), cfg.max_k)
        res[r] = dict(seats=block_candidates([blk.cx, blk.cy], axis, k, cfg.pitch(t)))
        # evaluation only: true seats of the route (>= 10 trajectories) and their centroids
        m = g[g.route == r]
        vc = m.seat.value_counts()
        true = sorted(int(x) for x in vc.index[vc >= 10])
        cent = {s: m[m.seat == s][["px", "py"]].to_numpy().mean(0) for s in true}
        label = [min(cent, key=lambda s: np.hypot(*(c - cent[s]))) for c in res[r]["seats"]]
        rows.append(
            dict(
                route=r,
                seat_type=t,
                n=int(blk.n),
                s=blk.s,
                k=k,
                k_true=len(true),
                true_seats="・".join(map(str, true)),
                cand_labels="・".join(map(str, label)),
            )
        )
        res[r]["labels"] = label
    routes = pd.DataFrame(rows)
    types = grp.seat_type.to_dict()

    def share(ra, rb):
        return cfg.share_ratio * min(cfg.pitch(types[ra]), cfg.pitch(types[rb]))

    out = assemble_hands(res, share)
    # shares = seat ids holding candidates of two routes
    shares = []
    for sid, m in out.groupby("seat_id"):
        if len(m) < 2:
            continue
        (ra, ja), (rb, jb) = list(zip(m.route, m.peak, strict=True))[:2]
        la, lb = res[ra]["labels"][ja], res[rb]["labels"][jb]
        d = float(np.hypot(*(res[ra]["seats"][ja] - res[rb]["seats"][jb])))
        shares.append(
            dict(
                seat_id=sid,
                route_a=ra,
                route_b=rb,
                dist=d,
                limit=share(ra, rb),
                seat_a=la,
                seat_b=lb,
                correct=la == lb,
            )
        )
    shares = pd.DataFrame(
        shares,
        columns=["seat_id", "route_a", "route_b", "dist", "limit", "seat_a", "seat_b"]
        + ["correct"],
    )
    # candidate pairs of different routes that are the same true seat but were NOT shared
    missed = []
    ends = [(r, j) for r, v in res.items() for j in sorted({0, len(v["seats"]) - 1})]
    sid = {(r, p): s for r, p, s in zip(out.route, out.peak, out.seat_id, strict=True)}
    for i, (ra, ja) in enumerate(ends):
        for rb, jb in ends[i + 1 :]:
            if ra == rb or res[ra]["labels"][ja] != res[rb]["labels"][jb]:
                continue
            if sid[(ra, ja)] != sid[(rb, jb)]:
                d = float(np.hypot(*(res[ra]["seats"][ja] - res[rb]["seats"][jb])))
                missed.append((ra, rb, res[ra]["labels"][ja], d, share(ra, rb)))
    return routes, shares, out, res, b, missed


def threshold_figure(tab: pd.DataFrame, cfg: CountConfig, path: Path) -> None:
    ks = np.arange(1, cfg.max_k + 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharex=True)
    for ax, t in zip(axes, ("counter", "table"), strict=True):
        sk = expected_spread(ks, cfg.sigma_m, cfg.pitch(t))
        bounds = np.r_[0.0, (sk[:-1] + sk[1:]) / 2, 2.0]
        for i, k in enumerate(ks):
            ax.axvspan(bounds[i], bounds[i + 1], color=plt.cm.Greys(0.08 + 0.1 * i), zorder=0)
            ax.text(
                (max(bounds[i], 0.4) + min(bounds[i + 1], 1.3)) / 2,
                1.02,
                f"k = {k}" + (" 以上は 3" if k == cfg.max_k else ""),
                ha="center",
                transform=ax.get_xaxis_transform(),
                fontsize=11,
            )
            ax.axvline(sk[i], color="#999", ls=":", lw=1)
        for b_ in bounds[1:-1]:
            ax.axvline(b_, color="k", lw=1.2)
        sel = tab[tab.seat_type == t].reset_index(drop=True)
        for j, r in sel.iterrows():
            y = len(sel) - j
            ok = r.k == r.k_true
            ax.plot(r.s, y, "o", ms=10, color=TYPE_COL[t], mec="k")
            ax.text(
                r.s + 0.015,
                y + 0.18,
                f"環境{r.environment} {r.route.replace(' → ', '→')}  s = {r.s:.2f}"
                f" → k = {r.k}(正解 {r.k_true}{' ○' if ok else ' ×'})",
                fontsize=9,
                color="#1f7a4d" if ok else "#a3342a",
            )
        ax.set_ylim(0.3, len(sel) + 0.9)
        ax.set_yticks([])
        ax.set_xlim(0.4, 1.3)
        ax.set_xlabel("代表系列の広がり s (m)")
        ax.set_title(
            f"{TYPE_JA[t]}:Δ = {cfg.pitch_real_m[t]:.1f} × {cfg.stretch} = {cfg.pitch(t):.3f} m"
            f"\n点線 = 予想 s_k({', '.join(f'{v:.2f}' for v in sk)})、実線 = 境目",
            fontsize=11,
            pad=24,
        )
    fig.suptitle(
        f"S4 席数 k の判定(予想の中間、σ = {cfg.sigma_m:.2f} m、k ≤ {cfg.max_k}、"
        "席種は推定値。正解は確認用)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def topview_figure(env, g, routes, shares, out, res, b, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    draw_layout(ax)
    order = list(routes.route)
    for i, r in enumerate(order):
        col = ROUTE_COL[i % len(ROUTE_COL)]
        m = g[g.route == r]
        ax.scatter(m.px, m.py, s=7, color=col, alpha=0.25, zorder=2)
        c = res[r]["seats"]
        ax.plot(c[:, 0], c[:, 1], "-", color=col, lw=6, alpha=0.5, zorder=3)
        ax.scatter(c[:, 0], c[:, 1], s=140, color=col, edgecolors="k", zorder=8)
        rr = routes.set_index("route").loc[r]
        ax.annotate(
            f"{r.replace(' → ', '→')}\n{TYPE_JA[rr.seat_type]} k = {rr.k}(正解 {rr.k_true})",
            b.loc[r, ["cx", "cy"]].to_numpy(),
            xytext=LABEL_POS[i % len(LABEL_POS)],
            textcoords="data",
            fontsize=9,
            color=col,
            weight="bold",
            zorder=9,
            bbox=dict(fc="white", ec=col, alpha=0.9),
            arrowprops=dict(arrowstyle="-", color=col, lw=1),
        )
    for _, s in shares.iterrows():
        m = out[out.seat_id == s.seat_id]
        ax.scatter(
            m.seat_x.iloc[0],
            m.seat_y.iloc[0],
            s=600,
            facecolors="none",
            edgecolors="#1f7a4d" if s.correct else "#a3342a",
            lw=3,
            zorder=10,
        )
    n_final = out.seat_id.nunique()
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-1.5, 6.0)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(
        f"環境{env}:席の候補(大きい点)と共有(輪:緑 = 正しい・赤 = 誤り)\n"
        f"k の合計 {routes.k.sum()} − 共有 {len(shares)} = {n_final} 席(正解 8)"
        "。背景の家具・席番号は確認用",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    summary = []
    for name, cfg in SETTINGS.items():
        all_r, all_s = [], []
        for env, g in pts.groupby("environment"):
            routes, shares, out, res, b, missed = run_env(g, cfg)
            routes.insert(0, "environment", env)
            shares.insert(0, "environment", env)
            all_r.append(routes)
            all_s.append(shares)
            n_final = out.seat_id.nunique()
            summary.append(
                dict(
                    setting=name,
                    environment=env,
                    pitch_counter=cfg.pitch("counter"),
                    pitch_table=cfg.pitch("table"),
                    k_sum=int(routes.k.sum()),
                    k_correct=int((routes.k == routes.k_true).sum()),
                    shares=len(shares),
                    shares_correct=int(shares.correct.sum()),
                    missed_shares=len(missed),
                    final=n_final,
                    truth=8,
                )
            )
            print(f"[{name}] env{env}: missed same-seat ends {missed}")
            if name in ("B", "G"):
                topview_figure(env, g, routes, shares, out, res, b, OUT / f"env{env}_{name}.png")
        tab = pd.concat(all_r)
        tab.to_csv(OUT / f"routes_{name}.csv", index=False, encoding="utf-8-sig")
        pd.concat(all_s).to_csv(OUT / f"shares_{name}.csv", index=False, encoding="utf-8-sig")
        print(f"[{name}]")
        print(tab.round(3).to_string(index=False))
        print(pd.concat(all_s).round(3).to_string(index=False))
        if name == "B":
            threshold_figure(tab, cfg, OUT / "thresholds_B.png")
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
