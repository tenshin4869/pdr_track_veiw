"""Step 6d: assemble the blocks hand to hand (blocks share one END seat), route8 mode.

Parts as in scripts/06c (seat points = endpoints corrected with all anchors but the last,
k from the spread, pitch 0.9 m). Two blocks of different routes share one seat when an end
candidate of each is within the threshold and (for blocks of >= 2 seats) the rest of each
block points away in opposite directions (seats.assemble_hands). Thresholds 0.6 / 0.8 / 1.0 m.
Labels (evaluation only): true seat of a candidate = majority seat of the route's points
nearest to it; a join is correct if both candidates have the same true seat.
Usage: uv run python scripts/06d_assembly_hands.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/hands/{env{e}_hands.png, joins.csv, totals.csv}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEATS, configure_style, draw_layout
from seatcount.seats import SeatConfig, assemble_hands, spread_counts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "hands"
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255", "#56B4E9"]
THRESHOLDS = (0.6, 0.8, 1.0)
SHOW = 1.0  # threshold drawn in the figure


def parts(g: pd.DataFrame, cfg: SeatConfig):
    routes = list(g.route.value_counts().index)
    res = spread_counts({r: g[g.route == r][["px", "py"]].to_numpy() for r in routes}, cfg)
    tag = {r: chr(ord("A") + i) for i, r in enumerate(routes)}
    truth = {}
    for r in routes:
        m = g[g.route == r]
        xy, s = m[["px", "py"]].to_numpy(), res[r]["seats"]
        near = np.argmin(
            np.hypot(xy[:, None, 0] - s[None, :, 0], xy[:, None, 1] - s[None, :, 1]), 1
        )
        for j in range(len(s)):
            vc = m.seat[near == j].value_counts()
            truth[(r, j)] = int(vc.index[0]) if len(vc) else None
    return routes, res, tag, truth


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = SeatConfig()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    totals, joins = [], []
    for env in (1, 2):
        g = pts[pts.environment == env]
        routes, res, tag, truth = parts(g, cfg)
        for th in THRESHOLDS:
            out = assemble_hands(res, th, cfg)
            sid = dict(zip(zip(out.route, out.peak, strict=True), out.seat_id, strict=True))
            groups = out.groupby("seat_id")
            n_ok = n_bad = 0
            for _, grp in groups:
                if len(grp) < 2:
                    continue
                members = list(zip(grp.route, grp.peak, strict=True))
                seats_true = {truth[m] for m in members}
                ok = len(seats_true) == 1
                n_ok += ok
                n_bad += not ok
                joins.append(
                    dict(
                        environment=env,
                        threshold=th,
                        joined=" + ".join(f"{tag[r]}{j + 1}" for r, j in members),
                        true_seats=sorted(seats_true),
                        correct=ok,
                    )
                )
            totals.append(
                dict(
                    environment=env,
                    threshold=th,
                    blocks_total=sum(v["k"] for v in res.values()),
                    estimated=out.seat_id.nunique(),
                    true=len(SEATS),
                    correct_joins=n_ok,
                    wrong_joins=n_bad,
                )
            )
            del sid

        # figure at SHOW
        out = assemble_hands(res, SHOW, cfg)
        fig, axes = plt.subplots(1, 3, figsize=(30, 9.5))
        col = {r: ROUTE_COLS[i % len(ROUTE_COLS)] for i, r in enumerate(routes)}
        for ax in axes[:2]:
            draw_layout(ax)
            for r in routes:
                v = res[r]
                u, w = v["axis"], np.array([-v["axis"][1], v["axis"][0]]) * 0.2
                e0, e1 = v["seats"][0] - u * 0.35, v["seats"][-1] + u * 0.35
                poly = np.array([e0 + w, e1 + w, e1 - w, e0 - w, e0 + w])
                ax.fill(poly[:, 0], poly[:, 1], color=col[r], alpha=0.3)
                ax.plot(poly[:, 0], poly[:, 1], c=col[r], lw=2, label=f"{tag[r]}: {r}(1×{v['k']})")
                for j, p in enumerate(v["seats"]):
                    end = j in (0, len(v["seats"]) - 1)
                    ax.scatter(
                        *p,
                        s=110 if end else 50,
                        c=col[r],
                        edgecolors="k",
                        marker="D" if end else "o",
                        zorder=6,
                    )
                    ax.annotate(
                        f"{tag[r]}{j + 1}(席{truth[(r, j)]})",
                        p,
                        xytext=(6, 6),
                        textcoords="offset points",
                        fontsize=10,
                        zorder=7,
                    )
        axes[0].set_title(
            "① パーツ:◆ = 端(手)、○ = 内側の席。括弧は正解の席(評価用)", loc="left", fontsize=13
        )
        axes[0].legend(loc="upper left", fontsize=10)
        # pairs considered
        ax = axes[1]
        ends = [(r, j) for r in routes for j in sorted({0, len(res[r]["seats"]) - 1})]
        sid = dict(zip(zip(out.route, out.peak, strict=True), out.seat_id, strict=True))
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                (ra, ja), (rb, jb) = ends[a], ends[b]
                if ra == rb:
                    continue
                pa, pb = res[ra]["seats"][ja], res[rb]["seats"][jb]
                dist = float(np.hypot(*(pa - pb)))
                if dist > 1.5:
                    continue
                if sid[(ra, ja)] == sid[(rb, jb)]:
                    ok = truth[(ra, ja)] == truth[(rb, jb)]
                    st, c, why = (
                        "-",
                        "#1f7a4d" if ok else "#a3342a",
                        "共有(正)" if ok else "共有(誤)",
                    )
                elif dist > SHOW:
                    st, c, why = ":", "#999999", "遠い"
                else:
                    st, c, why = "--", "#7b3fa0", "向き・使用済みで不可"
                ax.plot(*np.column_stack([pa, pb]), ls=st, c=c, lw=3 if st == "-" else 1.8)
                mid = (pa + pb) / 2
                ax.text(
                    *mid,
                    f"{dist:.2f} m {why}",
                    fontsize=10,
                    color=c,
                    ha="center",
                    bbox=dict(fc="white", ec="none", alpha=0.8),
                )
        ax.set_title(
            f"② 手と手の組み合わせ(しきい値 {SHOW} m):緑 = 正しい共有、赤 = 誤った共有、"
            "紫 = 近いが不可、灰 = 遠い",
            loc="left",
            fontsize=12,
        )
        ax = axes[2]
        draw_layout(ax)
        pos = out.groupby("seat_id")[["seat_x", "seat_y"]].first()
        for r in routes:
            ax.scatter(res[r]["seats"][:, 0], res[r]["seats"][:, 1], s=40, c=col[r], zorder=6)
        ax.scatter(
            pos.seat_x, pos.seat_y, s=480, facecolors="none", edgecolors="k", lw=2.2, zorder=7
        )
        ax.set_title(
            f"③ 組み立て結果:{len(pos)} 席(ブロックの合計 {sum(v['k'] for v in res.values())} 席、"
            f"正解 {len(SEATS)} 席)",
            loc="left",
            fontsize=13,
        )
        for a in axes:
            a.set_xlim(-0.5, 8.5)
            a.set_ylim(-1.5, 6.0)
        fig.suptitle(
            f"環境{env}:手と手のようにブロックの端の 1 席を共有して組み立てる", fontsize=16, y=1.02
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_hands.png", dpi=65, bbox_inches="tight")
        plt.close(fig)
    t, j = pd.DataFrame(totals), pd.DataFrame(joins)
    t.to_csv(OUT / "totals.csv", index=False, encoding="utf-8-sig")
    j.to_csv(OUT / "joins.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
    print(j.to_string(index=False))


if __name__ == "__main__":
    main()
