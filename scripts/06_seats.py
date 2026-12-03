"""Step 6: seat counting with blocks (exploration), route8 mode, Step-3 sequences.

Per trajectory classified to a representative route (scripts/05_classify.py --seq seq3):
seat point = endpoint corrected with its anchors except the last one. Per route: number of
peaks k along the main axis (BIC) -> a 1 x k block of seat candidates. Blocks of different
routes are assembled where candidates are within merge_dist_m; the assembled seats are counted.
Evaluation only (labels): seats of a route = true seats with >= min_members trajectories in
it; total = 8 seats.
Usage: uv run python scripts/06_seats.py
Outputs (git-ignored): outputs/06_seats/{env{e}_blocks.png, env{e}_peaks.png, blocks.csv,
  seats.csv, seat_points.csv}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import SEAT_COLORS, SEATS, configure_style, draw_layout
from seatcount.seats import SeatConfig, assemble, count_peaks, seat_point

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "06_seats"
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255", "#56B4E9"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = SeatConfig()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(SRC3 / "turns.csv", keep_default_na=False)
    anchors = pd.read_csv(SRC3 / "anchors.csv")
    cls = pd.read_csv(
        ROOT / "outputs" / "05_classify" / "seq3" / "classification.csv", keep_default_na=False
    )
    cls = cls[cls.proposed != ""]
    by_tid = dict(tuple(turns[turns.anchor_id != ""].sort_values("t_mid").groupby("trial_id")))

    pts = []
    for r in cls.itertuples():
        c = {
            a.anchor_id: complex(a.x, a.y)
            for a in anchors[anchors.environment == r.environment].itertuples()
        }
        g = by_tid[r.trial_id]
        pins = [(x.t_mid, complex(x.x, x.y), c[x.anchor_id]) for x in g.itertuples()]
        tr = cache["trials"][r.trial_id]
        p = seat_point(tr["steps"].iloc[: tr["end_step_index"] + 2], pins)
        last = pins[-2][2] if len(pins) > 1 else 0j  # last pin used for the seat point
        pts.append(
            dict(
                trial_id=r.trial_id,
                environment=r.environment,
                route=r.proposed,
                seat=r.seat,
                lx=last.real,
                ly=last.imag,
                px=p[0],
                py=p[1],
            )
        )
    pts = pd.DataFrame(pts)
    pts.to_csv(OUT / "seat_points.csv", index=False, encoding="utf-8-sig")

    all_blocks, all_seats, summary = [], [], []
    for env, g in pts.groupby("environment"):
        routes = list(g.route.value_counts().index)
        col = {r: ROUTE_COLS[i % len(ROUTE_COLS)] for i, r in enumerate(routes)}
        res, blocks, rows = {}, {}, []
        for r in routes:
            m = g[g.route == r]
            res[r] = count_peaks(m[["px", "py"]].to_numpy(), cfg)
            blocks[r] = res[r]["seats"]
            vc = m.seat.value_counts()
            true_seats = sorted(vc.index[vc >= cfg.min_members])
            lab = res[r]["labels"]
            peak_seat = [m.seat[lab == j].value_counts().index[0] for j in range(res[r]["k"])]
            rows.append(
                dict(
                    environment=env,
                    route=r,
                    n=len(m),
                    k=res[r]["k"],
                    k_true=len(true_seats),
                    true_seats=true_seats,
                    peak_majority_seat=peak_seat,
                )
            )
        seats = assemble(blocks, cfg)
        n_est = seats.seat_id.nunique()
        all_blocks += rows
        all_seats.append(seats.assign(environment=env))
        summary.append(
            dict(
                environment=env,
                estimated_seats=n_est,
                true_seats=len(SEATS),
                routes_k_correct=sum(x["k"] == x["k_true"] for x in rows),
                routes=len(rows),
            )
        )

        # --- top view: seat points by route | blocks and assembled seats
        fig, axes = plt.subplots(1, 2, figsize=(22, 9))
        ax = axes[0]
        draw_layout(ax)
        for r in routes:
            m = g[g.route == r]
            ax.scatter(m.px, m.py, s=14, c=col[r], alpha=0.55, label=f"{r}(n={len(m)})")
        ax.set_title(
            "① 席の点(最後のアンカーだけ補正しない終点)、色 = 代表経路", loc="left", fontsize=13
        )
        ax.legend(loc="upper left", fontsize=9)
        ax = axes[1]
        draw_layout(ax)
        for x in rows:
            r = x["route"]
            s = res[r]["seats"]
            u = res[r]["axis"]
            w = np.array([-u[1], u[0]]) * 0.18
            ends = [s[0] - u * 0.3, s[-1] + u * 0.3]
            poly = np.array([ends[0] + w, ends[1] + w, ends[1] - w, ends[0] - w, ends[0] + w])
            ax.fill(poly[:, 0], poly[:, 1], color=col[r], alpha=0.25)
            ax.plot(
                poly[:, 0],
                poly[:, 1],
                c=col[r],
                lw=2,
                label=f"{r}:1×{x['k']} ブロック(正解 {x['k_true']} 席)",
            )
            ax.scatter(s[:, 0], s[:, 1], s=60, c=col[r], edgecolors="k", zorder=6)
        pos = seats.groupby("seat_id")[["seat_x", "seat_y"]].first()
        for sid, p in pos.iterrows():
            ax.scatter(
                p.seat_x, p.seat_y, s=420, facecolors="none", edgecolors="k", lw=2.5, zorder=7
            )
            ax.annotate(
                f"S{sid + 1}",
                (p.seat_x, p.seat_y),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=12,
                weight="bold",
                zorder=8,
            )
        ax.set_title(
            f"② ブロック(代表経路ごとの席候補)と組み立てた席(○):"
            f"推定 {n_est} 席 / 正解 {len(SEATS)} 席",
            loc="left",
            fontsize=13,
        )
        ax.legend(loc="upper left", fontsize=9)
        for a in axes:
            a.set_xlim(-0.5, 8.5)
            a.set_ylim(-1.5, 6.0)
        fig.suptitle(
            f"環境{env}:レゴブロック方式の席数推定(席の点 → ブロック → 組み立て)", fontsize=16
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_blocks.png", dpi=75, bbox_inches="tight")
        plt.close(fig)

        # --- per route: points along the main axis, true seats stacked, chosen mixture
        fig, axes = plt.subplots(1, len(routes), figsize=(6.2 * len(routes), 5.2), squeeze=False)
        for ax, r in zip(axes[0], routes, strict=True):
            m = g[g.route == r]
            q = (m[["px", "py"]].to_numpy() - res[r]["centre"]) @ res[r]["axis"]
            bins = np.linspace(q.min() - 0.2, q.max() + 0.2, 28)
            ss = sorted(m.seat.unique())
            ax.hist(
                [q[(m.seat == s).to_numpy()] for s in ss],
                bins=bins,
                stacked=True,
                color=[SEAT_COLORS[s] for s in ss],
                label=[f"席{s}" for s in ss],
                density=True,
            )
            k = res[r]["k"]
            lab = res[r]["labels"]
            xs = np.linspace(bins[0], bins[-1], 300)
            for j in range(k):
                qj = q[lab == j]
                ax.plot(
                    xs, len(qj) / len(q) * norm.pdf(xs, qj.mean(), qj.std() + 1e-6), "k-", lw=1.8
                )
            b = res[r]["bic"]
            bic_txt = "、".join(f"k={kk}: {b[1] - v:+.0f}" for kk, v in b.items() if kk > 1)
            ax.set_title(f"{r}\n山の数 k = {k}(BIC の改善 {bic_txt})", loc="left", fontsize=11)
            ax.set_xlabel("主軸に沿った位置 [m]")
            ax.set_yticks([])
            ax.legend(fontsize=9)
        fig.suptitle(
            f"環境{env}:代表経路ごとの席の点の分布(色 = 正解の席、黒線 = 選んだ山)", fontsize=14
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_peaks.png", dpi=75, bbox_inches="tight")
        plt.close(fig)

    b = pd.DataFrame(all_blocks)
    b.to_csv(OUT / "blocks.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_seats).to_csv(OUT / "seats.csv", index=False, encoding="utf-8-sig")
    print(b.to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
