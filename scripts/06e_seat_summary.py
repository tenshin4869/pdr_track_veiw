"""Step 6e: one-page summary of the current seat counting, per environment (route8 mode).

Current pipeline: seat points = endpoints corrected with all anchors but the last; per route
k from the spread (pitch 0.9 m); blocks joined hand to hand (end seats within the share
distance of their seat type = half the pitch of that type, HandShareConfig; was 1.0 m for
all until 2026-10-16; seat type from S2-S4).
Left: top view (blocks, assembled seats, true seats). Right: k per route vs truth.
Labels for evaluation only.
Usage: uv run python scripts/06e_seat_summary.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Output (git-ignored): outputs/06_seats/summary.png
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEATS, configure_style, draw_layout
from seatcount.seats import (
    HandShareConfig,
    SeatConfig,
    SeatTypeConfig,
    assemble_hands,
    block_relations,
    describe_blocks,
    furniture_groups,
    hand_share_distances,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255", "#56B4E9"]
OK, NG = "#1f7a4d", "#a3342a"

_spec = importlib.util.spec_from_file_location("hands", ROOT / "scripts" / "06d_assembly_hands.py")
hands = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hands)


def hands_types(g: pd.DataFrame) -> dict:
    """Seat type of each route (S2-S4)."""
    pts = {r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")}
    b = describe_blocks(pts)
    grp = furniture_groups(b, block_relations(b, SeatTypeConfig()))
    return dict(zip(grp.route, grp.seat_type, strict=True))


def main() -> None:
    share_cfg = HandShareConfig()
    summary(
        lambda g: hand_share_distances(hands_types(g), share_cfg),
        "共有の距離 = 隣の席との間隔 Δ の半分"
        f"(カウンター {share_cfg.share_ratio * share_cfg.pitch_m['counter']:.2f} m・テーブル "
        f"{share_cfg.share_ratio * share_cfg.pitch_m['table']:.2f} m;"
        f"基準の Δ = カウンター {share_cfg.pitch_m['counter']:g} m・テーブル "
        f"{share_cfg.pitch_m['table']:g} m)",
        OUT / "summary.png",
    )


def summary(share_of, share_text: str, path: Path) -> None:
    """The one-page figure; ``share_of(g)`` gives assemble_hands' share distance for the seat
    points ``g`` of one environment, ``share_text`` describes it in the title."""
    configure_style()
    cfg = SeatConfig()
    pts = pd.read_csv(OUT / "seat_points.csv")
    fig, axes = plt.subplots(2, 2, figsize=(24, 18), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, env in enumerate((1, 2)):
        g = pts[pts.environment == env]
        routes, res, tag, truth = hands.parts(g, cfg)
        out = assemble_hands(res, share_of(g), cfg)
        col = {r: ROUTE_COLS[n % len(ROUTE_COLS)] for n, r in enumerate(routes)}
        # wrong / right joins
        notes = []
        for _, grp in out.groupby("seat_id"):
            if len(grp) > 1:
                m = list(zip(grp.route, grp.peak, strict=True))
                ts = {truth[x] for x in m}
                notes.append((grp[["x", "y"]].mean().to_numpy(), len(ts) == 1, sorted(ts)))
        ax = axes[i, 0]
        draw_layout(ax)
        for r in routes:
            v = res[r]
            u, w = v["axis"], np.array([-v["axis"][1], v["axis"][0]]) * 0.2
            e0, e1 = v["seats"][0] - u * 0.35, v["seats"][-1] + u * 0.35
            poly = np.array([e0 + w, e1 + w, e1 - w, e0 - w, e0 + w])
            ax.fill(poly[:, 0], poly[:, 1], color=col[r], alpha=0.3)
            ax.plot(poly[:, 0], poly[:, 1], c=col[r], lw=2, label=f"{r}(1×{v['k']})")
            ax.scatter(v["seats"][:, 0], v["seats"][:, 1], s=45, c=col[r], edgecolors="k", zorder=6)
        pos = out.groupby("seat_id")[["seat_x", "seat_y"]].first()
        ax.scatter(
            pos.seat_x,
            pos.seat_y,
            s=520,
            facecolors="none",
            edgecolors="k",
            lw=2.2,
            zorder=7,
            label="組み立てた席(○)",
        )
        for p, ok, ts in notes:
            ax.annotate(
                f"{'正しい共有' if ok else '誤った共有'}(席{'・'.join(map(str, ts))})",
                p,
                xytext=(10 if ok else 30, -60 if ok else -45),
                textcoords="offset points",
                fontsize=12,
                color=OK if ok else NG,
                weight="bold",
                arrowprops=dict(arrowstyle="->", color=OK if ok else NG, lw=1.8),
            )
        n_est = len(pos)
        k_wrong = sum(
            res[r]["k"] != int((g[g.route == r].seat.value_counts() >= 10).sum()) for r in routes
        )
        wrong_joins = sum(not ok for _, ok, _ in notes)
        if n_est == len(SEATS) and not k_wrong and not wrong_joins:
            verdict, vcol = "正解", OK
        elif n_est == len(SEATS):
            verdict, vcol = "数は一致するが、誤りどうしの打ち消し合い", "#b07d00"
        else:
            verdict, vcol = "不一致", NG
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.0)
        ax.set_title(
            f"環境{env}:推定 {n_est} 席 / 正解 {len(SEATS)} 席 → {verdict}\n"
            f"(ブロックの合計 {sum(v['k'] for v in res.values())} 席、共有 {len(notes)} 件、"
            f"うち誤り {wrong_joins} 件)",
            loc="left",
            fontsize=15,
            color=vcol,
        )
        ax.legend(loc="upper left", fontsize=10)
        # k per route
        ax = axes[i, 1]
        rows = []
        for r in routes:
            vc = g[g.route == r].seat.value_counts()
            true_seats = sorted(vc.index[vc >= 10])
            rows.append((r, res[r]["k"], len(true_seats), res[r]["k_raw"], true_seats))
        y = np.arange(len(rows))[::-1]
        for yy, (_, k, kt, kr, ts) in zip(y, rows, strict=True):
            ax.barh(yy + 0.18, kt, 0.36, color="#bbbbbb")
            ax.barh(yy - 0.18, k, 0.36, color=OK if k == kt else NG)
            ax.text(
                k + 0.05,
                yy - 0.18,
                f"推定 {k}(計算値 {kr:.2f})",
                va="center",
                fontsize=11,
                color=OK if k == kt else NG,
            )
            ax.text(
                kt + 0.05,
                yy + 0.18,
                f"正解 {kt}(席 {'・'.join(map(str, ts))})",
                va="center",
                fontsize=11,
                color="#555",
            )
        ax.set_yticks(y, [r for r, *_ in rows], fontsize=11)
        ax.set_xlim(0, 4.6)
        ax.set_xlabel("席数")
        ok_n = sum(k == kt for _, k, kt, *_ in rows)
        ax.set_title(
            f"経路ごとの席数(ブロックの大きさ):{ok_n}/{len(rows)} 経路が正解",
            loc="left",
            fontsize=14,
        )
    fig.suptitle(
        "席数推定の現状(席の点 = 最後のアンカーだけ補正しない終点 → 広がりから各経路の席数"
        f" → 端の 1 席を共有して組み立て)\n席の間隔 0.9 m(仮)、{share_text}\n"
        "色:緑 = 正解、赤 = 誤り(正解ラベルは評価だけに使用)",
        fontsize=16,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    main()
