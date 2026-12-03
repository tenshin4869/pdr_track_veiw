"""Step 6r: the seat count drawn as blocks, with the joining process (explanation of 06p).

Per environment and furniture: (1) each route's block = k seat tiles (pitch apart along the
route's main axis), (2) every pair of tiles of different routes examined closest first, with
its distance against the share distance (merged / already one seat / would join two seats of
one route / too far), (3) the seats after joining. Settings: SeatCountConfig defaults
(share distance = factor x sigma). True seats (layout) for evaluation only.
Usage: uv run python scripts/06r_seat_count_blocks.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/seat_count/env{e}_blocks.png, merge_log.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Polygon

from seatcount.layout import configure_style, draw_layout
from seatcount.seats import (
    SeatCountConfig,
    SeatTypeConfig,
    block_relations,
    count_seats,
    describe_blocks,
    furniture_groups,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "seat_count"
ROUTE_COL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255"]
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
TYPE_COL = {"counter": "#0072B2", "table": "#D55E00"}
TRUE_SEATS = {"counter": 4, "table": 4}
RESULT = {
    "merged": ("#1f7a4d", "-", 3.5, "結合(同じ席)"),
    "same_route": ("#888888", "--", 1.5, "結合しない(同じ系列の席どうしになる)"),
    "same_seat": ("#888888", ":", 1.2, "すでに同じ席"),
    "too_far": ("#a3342a", ":", 1.5, "結合しない(共有の距離より遠い)"),
}


def tile(ax, c, u, size, col, alpha=0.75, lw=1.5):
    v = np.array([-u[1], u[0]])
    h = size / 2
    pts = [c + h * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ax.add_patch(Polygon(pts, fc=col, alpha=alpha, ec="k", lw=lw, zorder=5))


def zoom(ax, xy, pad=0.9):
    for txt in ax.texts:  # layout labels outside the zoomed area
        txt.set_clip_on(txt.get_transform() is ax.transData)
    lo, hi = xy.min(0) - pad, xy.max(0) + pad
    span = max(hi - lo)
    c = (lo + hi) / 2
    ax.set_xlim(c[0] - span / 2, c[0] + span / 2)
    ax.set_ylim(c[1] - span / 2, c[1] + span / 2)
    ax.set_aspect("equal")


def furniture_row(axes, env, gid, out, log, blocks, pts, label, col, pitch) -> None:
    m = out[out.group == gid]
    t = m.seat_type.iloc[0]
    lg = log[log.group == gid]
    share = lg.share_m.iloc[0] if len(lg) else np.nan
    bi = blocks.set_index("route")
    xy = m[["x", "y"]].to_numpy()
    name = {(r.route, r.peak): f"{label[r.route]}{r.peak + 1}" for r in m.itertuples()}

    # (1) blocks before joining
    ax = axes[0]
    draw_layout(ax)
    for r in m.route.unique():
        p = pts[r]
        ax.scatter(p[:, 0], p[:, 1], s=4, c=col[r], alpha=0.15)
        u = bi.loc[r, ["ux", "uy"]].to_numpy(float)
        for c in m[m.route == r].itertuples():
            tile(ax, np.array([c.x, c.y]), u, pitch * 0.92, col[r])
            ax.text(
                c.x,
                c.y,
                name[(c.route, c.peak)],
                ha="center",
                va="center",
                fontsize=10,
                weight="bold",
                color="white",
                zorder=7,
            )
    lines = [
        f"{label[r]} = {r.replace(' → ', '→')}:k = {m[m.route == r].k.iloc[0]}"
        for r in m.route.unique()
    ]
    ax.text(
        0.02,
        0.02,
        "\n".join(lines),
        transform=ax.transAxes,
        fontsize=10,
        va="bottom",
        bbox=dict(fc="white", ec="#ccc", alpha=0.9),
        zorder=9,
    )
    zoom(ax, xy)
    ax.set_title(
        f"① {TYPE_JA[t]}:系列ごとのブロック(1 マス = 1 席の候補)\n合計 {len(m)} マス",
        loc="left",
        fontsize=13,
        weight="bold",
    )

    # (2) joining process
    ax = axes[1]
    for c in m.itertuples():
        u = bi.loc[c.route, ["ux", "uy"]].to_numpy(float)
        tile(ax, np.array([c.x, c.y]), u, pitch * 0.5, col[c.route], alpha=0.5, lw=1)
        ax.text(
            c.x,
            c.y,
            name[(c.route, c.peak)],
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            zorder=7,
        )
    pos = {(c.route, c.peak): np.array([c.x, c.y]) for c in m.itertuples()}
    shown = lg[lg.dist <= 2 * share].reset_index(drop=True)
    rows = []
    for i, s in shown.iterrows():
        a, b = pos[(s.route_a, s.peak_a)], pos[(s.route_b, s.peak_b)]
        c, ls, lw, ja = RESULT[s.result]
        ax.plot([a[0], b[0]], [a[1], b[1]], c=c, ls=ls, lw=lw, zorder=4)
        mid = (a + b) / 2
        ax.text(
            mid[0],
            mid[1],
            f"{i + 1}",
            fontsize=10,
            color=c,
            weight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=c),
            zorder=8,
        )
        na, nb = name[(s.route_a, s.peak_a)], name[(s.route_b, s.peak_b)]
        sign = "<" if s.dist <= share else ">"
        rows.append(f"{i + 1}. {na}–{nb}  {s.dist:.3f} m {sign} {share:.3f} m → {ja}")
    hidden = len(lg) - len(shown)
    if hidden:
        rows.append(f"(ほか {hidden} 組は {2 * share:.2f} m より遠く、図に描いていない)")
    if not rows:
        rows = ["違う系列のマスの組がない(系列が 1 つ)"]
    ax.text(
        0.0,
        -0.04,
        "\n".join(rows),
        transform=ax.transAxes,
        fontsize=11,
        va="top",
        bbox=dict(fc="white", ec="#ccc"),
    )
    lo = xy.min(0) - 0.7
    ax.plot([lo[0], lo[0] + share], [lo[1], lo[1]], c="#1f7a4d", lw=4)
    ax.text(lo[0], lo[1] + 0.08, f"共有の距離 {share:.2f} m", color="#1f7a4d", fontsize=11)
    zoom(ax, xy)
    ax.set_title(
        f"② 結合の判定:違う系列のマスの組を近い順に調べる\n共有の距離 = {share:.2f} m"
        f"(緑の線の長さ)、番号 = 調べた順",
        loc="left",
        fontsize=13,
        weight="bold",
    )

    # (3) after joining
    ax = axes[2]
    draw_layout(ax)
    for _sid, sm in m.groupby("seat_id"):
        x, y = sm.seat_x.iloc[0], sm.seat_y.iloc[0]
        for c in sm.itertuples():
            ax.plot([c.x, x], [c.y, y], c="#555", lw=1, zorder=4)
            ax.scatter(c.x, c.y, s=40, c=col[c.route], edgecolors="k", zorder=5, marker="s")
        many = len(sm) > 1
        ax.add_patch(
            Circle(
                (x, y),
                pitch * 0.4,
                fc=TYPE_COL[t],
                alpha=0.35 if many else 0.15,
                ec=TYPE_COL[t],
                lw=3 if many else 1.5,
                zorder=6,
            )
        )
        ax.text(
            x,
            y,
            "+".join(name[(c.route, c.peak)] for c in sm.itertuples()),
            fontsize=9,
            ha="center",
            va="center",
            zorder=7,
            weight="bold" if many else "normal",
        )
    n = m.seat_id.nunique()
    ok = n == TRUE_SEATS[t]
    zoom(ax, xy)
    ax.set_title(
        f"③ 結合後:{len(m)} マス − 結合 {len(m) - n} = {n} 席(正解 {TRUE_SEATS[t]})"
        f" {'○' if ok else '×'}\n濃い丸 = 複数の系列が共有した席",
        loc="left",
        fontsize=13,
        weight="bold",
        color="#1f7a4d" if ok else "#a3342a",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = SeatCountConfig()
    allp = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    logs = []
    for env in (1, 2):
        g = allp[allp.environment == env]
        pts = {r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")}
        blocks = describe_blocks(pts)
        grp = furniture_groups(blocks, block_relations(blocks, SeatTypeConfig()))
        log = []
        out = count_seats(pts, grp, cfg, log=log)
        log = pd.DataFrame(log)
        logs.append(log.assign(environment=env))
        routes = sorted(pts)
        col = dict(zip(routes, ROUTE_COL, strict=False))
        label = {r: "ABCDE"[i] for i, r in enumerate(routes)}
        gids = sorted(out.group.unique(), key=lambda k: out[out.group == k].seat_type.iloc[0])
        fig, axes = plt.subplots(len(gids), 3, figsize=(24, 10.5 * len(gids)))
        for row, gid in zip(axes, gids, strict=True):
            t = out[out.group == gid].seat_type.iloc[0]
            furniture_row(row, env, gid, out, log, blocks, pts, label, col, cfg.pitch_m[t])
        total = out.seat_id.nunique()
        fig.suptitle(
            f"環境{env}:ブロックの結合による席数の推定(共有の距離 = カウンター "
            f"{cfg.share_factor['counter']:g}σ・テーブル {cfg.share_factor['table']:g}σ、"
            f"Δ = {cfg.pitch_m['counter']} m)。合計 {total} 席(正解 8)",
            fontsize=17,
            y=1.0,
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_blocks.png", dpi=60, bbox_inches="tight")
        plt.close(fig)
        print(f"env{env}: total {total}")
        print(log.round(2).to_string(index=False))
    pd.concat(logs).to_csv(OUT / "merge_log.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
