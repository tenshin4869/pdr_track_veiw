"""Step 6c: show the assembly of the blocks (parts) step by step, route8 mode.

Seat points = endpoints corrected with all anchors but the last; parts from the spread
(seats.spread_counts, pitch 0.9 m). For every pair of seat candidates from different routes
within 1.0 m: distance, same last anchor or not, merged or not under rule D (same last anchor
only) and under distance only. Labels (evaluation only): the true seat of a candidate = the
majority seat of the route's points nearest to it.
Usage: uv run python scripts/06c_assembly_process.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/assembly/{env{e}_assembly.png, pairs.csv}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEATS, configure_style, draw_layout
from seatcount.seats import SeatConfig, assemble, spread_counts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "assembly"
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255", "#56B4E9"]
SHOW_M = 1.0  # pairs drawn up to this distance


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = SeatConfig()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    all_pairs = []
    for env in (1, 2):
        g = pts[pts.environment == env]
        routes = list(g.route.value_counts().index)
        col = {r: ROUTE_COLS[i % len(ROUTE_COLS)] for i, r in enumerate(routes)}
        tag = {r: chr(ord("A") + i) for i, r in enumerate(routes)}
        res = spread_counts({r: g[g.route == r][["px", "py"]].to_numpy() for r in routes}, cfg)
        last = {r: r.split(" → ")[-1] for r in routes}
        cand = []  # (name, route, xy, true seat)
        for r in routes:
            m = g[g.route == r]
            xy = m[["px", "py"]].to_numpy()
            s = res[r]["seats"]
            near = np.argmin(
                np.hypot(xy[:, None, 0] - s[None, :, 0], xy[:, None, 1] - s[None, :, 1]), 1
            )
            for j, p in enumerate(s):
                seat = m.seat[near == j].value_counts()
                cand.append((f"{tag[r]}{j + 1}", r, p, int(seat.index[0]) if len(seat) else None))
        blocks = {r: res[r]["seats"] for r in routes}
        out_d = assemble(blocks, cfg, last_anchor=last)
        out_any = assemble(blocks, cfg)
        sid_d = dict(zip(zip(out_d.route, out_d.peak, strict=True), out_d.seat_id, strict=True))
        sid_a = dict(
            zip(zip(out_any.route, out_any.peak, strict=True), out_any.seat_id, strict=True)
        )
        pairs = []
        idx = {c[0]: (c[1], int(c[0][1:]) - 1) for c in cand}
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                a, b = cand[i], cand[j]
                if a[1] == b[1]:
                    continue
                dist = float(np.hypot(*(a[2] - b[2])))
                if dist > SHOW_M:
                    continue
                same_last = last[a[1]] == last[b[1]]
                pairs.append(
                    dict(
                        environment=env,
                        a=a[0],
                        b=b[0],
                        route_a=a[1],
                        route_b=b[1],
                        dist_m=round(dist, 2),
                        last_a=last[a[1]],
                        last_b=last[b[1]],
                        same_last_anchor=same_last,
                        merged_D=sid_d[idx[a[0]]] == sid_d[idx[b[0]]],
                        merged_distance_only=sid_a[idx[a[0]]] == sid_a[idx[b[0]]],
                        true_seat_a=a[3],
                        true_seat_b=b[3],
                        truly_same_seat=a[3] == b[3],
                        pa=a[2],
                        pb=b[2],
                    )
                )
        all_pairs += pairs

        fig, axes = plt.subplots(1, 3, figsize=(30, 9.5))
        # (1) parts
        ax = axes[0]
        draw_layout(ax)
        for r in routes:
            m = g[g.route == r]
            ax.scatter(m.px, m.py, s=8, c=col[r], alpha=0.25)
            v = res[r]
            u, w = v["axis"], np.array([-v["axis"][1], v["axis"][0]]) * 0.2
            e0, e1 = v["seats"][0] - u * 0.35, v["seats"][-1] + u * 0.35
            poly = np.array([e0 + w, e1 + w, e1 - w, e0 - w, e0 + w])
            ax.fill(poly[:, 0], poly[:, 1], color=col[r], alpha=0.3)
            ax.plot(
                poly[:, 0],
                poly[:, 1],
                c=col[r],
                lw=2,
                label=f"{tag[r]}: {r}(1×{v['k']}、最後のアンカー {last[r]})",
            )
        for c in cand:
            ax.scatter(*c[2], s=90, c=col[c[1]], edgecolors="k", zorder=6)
            ax.annotate(
                c[0],
                c[2],
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=12,
                weight="bold",
                zorder=7,
            )
        ax.set_title(f"① パーツ:経路ごとのブロック(席候補 {len(cand)} 個)", loc="left", fontsize=14)
        ax.legend(loc="upper left", fontsize=10)
        # (2) candidate pairs
        ax = axes[1]
        draw_layout(ax)
        for c in cand:
            ax.scatter(*c[2], s=90, c=col[c[1]], edgecolors="k", zorder=6)
            ax.annotate(
                c[0],
                c[2],
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=12,
                weight="bold",
                zorder=7,
            )
        for p in pairs:
            if p["dist_m"] > cfg.merge_dist_m:
                style, colr, why = ":", "#999999", "遠い"
            elif p["merged_D"]:
                style, colr, why = "-", "#1f7a4d", "統合"
            elif not p["same_last_anchor"]:
                style, colr, why = "--", "#D55E00", "最後のアンカーが違う"
            else:
                style, colr, why = "--", "#7b3fa0", "同じ経路の席が重なる"
            ax.plot(*np.column_stack([p["pa"], p["pb"]]), ls=style, c=colr, lw=2.5)
            mid = (p["pa"] + p["pb"]) / 2
            ax.text(
                *mid,
                f"{p['dist_m']:.2f} m\n{why}",
                fontsize=9,
                color=colr,
                ha="center",
                bbox=dict(fc="white", ec="none", alpha=0.8),
            )
        ax.set_title(
            f"② 組み合わせの候補(別の経路の席候補どうし、{SHOW_M} m 以内)\n"
            f"実線 = 統合、破線 = 近い({cfg.merge_dist_m} m 以内)が D で不可、点線 = 遠い",
            loc="left",
            fontsize=13,
        )
        # (3) result D vs distance only
        ax = axes[2]
        draw_layout(ax)
        for name, out, mk, sz in (
            ("D(最後のアンカーが同じ経路だけ)", out_d, "o", 520),
            ("距離だけ", out_any, "s", 260),
        ):
            pos = out.groupby("seat_id")[["seat_x", "seat_y"]].first()
            ax.scatter(
                pos.seat_x,
                pos.seat_y,
                s=sz,
                marker=mk,
                facecolors="none",
                edgecolors="k" if mk == "o" else "#D55E00",
                lw=2,
                label=f"{name}:{len(pos)} 席",
                zorder=7,
            )
        for c in cand:
            ax.scatter(*c[2], s=40, c=col[c[1]], zorder=6)
        ax.set_title(f"③ 組み立て結果(正解 {len(SEATS)} 席)", loc="left", fontsize=14)
        ax.legend(loc="upper left", fontsize=11)
        for a in axes:
            a.set_xlim(-0.5, 8.5)
            a.set_ylim(-1.5, 6.0)
        if pairs:  # zoom panel 2 onto the pairs
            q = np.vstack([np.vstack([p["pa"], p["pb"]]) for p in pairs])
            lo, hi = q.min(0) - 0.6, q.max(0) + 0.6
            span = max(hi - lo) / 2
            mid = (lo + hi) / 2
            axes[1].set_xlim(mid[0] - span, mid[0] + span)
            axes[1].set_ylim(mid[1] - span, mid[1] + span)
            for t in axes[1].texts:  # layout labels outside the zoom must not widen the figure
                t.set_clip_on(True)
        fig.suptitle(
            f"環境{env}:パーツの組み立ての過程"
            "(席の点 = 最後のアンカーだけ補正しない終点、席の間隔 0.9 m)",
            fontsize=16,
            y=1.04,
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_assembly.png", dpi=65, bbox_inches="tight")
        plt.close(fig)
    df = pd.DataFrame(all_pairs).drop(columns=["pa", "pb"])
    df.to_csv(OUT / "pairs.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
