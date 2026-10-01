"""Step 3n: sequential (context-based) anchor extraction (conditions 1-5) vs current method.

A = current: 2-D DBSCAN on corrected positions + split, iterated (re-anchoring)
B = sequential: same direction, same previous anchor, similar walked distance from it,
    roughly the same position, >= 20 trajectories (anchors.extract_anchors_sequential)
Both use valley splitting of long turns. Seat/route labels only for evaluation and plotting.
Usage: uv run python scripts/03n_sequential_compare.py
Outputs (git-ignored): outputs/03_anchors/route8/sequential/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.anchors import (
    AnchorConfig,
    TurnConfig,
    extract_anchors_reanchored,
    extract_anchors_sequential,
)
from seatcount.experiment import (
    aligned_trajectories,
    all_turns,
    cache_for_mode,
    evaluate,
    pdr_cache,
)
from seatcount.layout import SEAT_COLORS, SEATS, configure_style
from seatcount.plots import draw_trajs, draw_turns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "03_anchors" / "route8" / "sequential"
LABELS = {
    "raw": "補正なし",
    "A": "A:現行(位置でまとめて反復)",
    "B": "B:条件①〜⑤(直前のアンカーからの距離)",
}


def draw_tree(ax, anchors: pd.DataFrame) -> None:
    """Arrows from each anchor's previous anchor (context) to the anchor."""
    pos = {r.anchor_id: (r.x, r.y) for r in anchors.itertuples()} | {"入口": (0.0, 0.0)}
    for r in anchors.itertuples():
        x0, y0 = pos[r.context]
        ax.annotate(
            "",
            xy=(r.x, r.y),
            xytext=(x0, y0),
            zorder=9,
            arrowprops=dict(
                arrowstyle="->", color="#333", lw=1.4, alpha=0.7, shrinkA=6, shrinkB=12
            ),
        )
        ax.text(
            (x0 + r.x) / 2,
            (y0 + r.y) / 2,
            f"{r.d_median:.1f}m",
            fontsize=8,
            color="#333",
            zorder=9,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.5),
        )


def seat_rows(results, inv, env, seats, path) -> None:
    fig, axes = plt.subplots(len(seats), 3, figsize=(20, 5.6 * len(seats)))
    for i, seat in enumerate(seats):
        ids = inv.trial_id[inv.seat == seat]
        for j, key in enumerate(LABELS):
            trajs, anchors = results[key]
            xcol, ycol = ("x", "y") if key == "raw" else ("ax", "ay")
            draw_trajs(
                axes[i, j],
                trajs[trajs.trial_id.isin(ids)],
                inv,
                xcol,
                ycol,
                f"席{seat}・{LABELS[key]}",
                anchors,
                target=seat,
            )
    fig.suptitle(f"環境{env}・席ごとの軌跡(左:補正なし、中:A、右:B)", fontsize=16, y=0.997)
    fig.tight_layout()
    fig.savefig(path, dpi=60, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns_all = all_turns(cache, TurnConfig(split_at_valleys=True))
    cfg = AnchorConfig()
    rows, tables = [], []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        runs = {"A": extract_anchors_reanchored(t0, cfg), "B": extract_anchors_sequential(t0, cfg)}
        trajs = {}
        for key, (a, t) in runs.items():
            trajs[key] = aligned_trajectories(cache, t, a, cfg, inv.trial_id)
            rows.append(
                dict(
                    environment=env,
                    method=LABELS[key],
                    n_iter=int(t.n_iter.iloc[0]),
                    **evaluate(t, a, trajs[key], inv),
                )
            )
            tab = a.copy()
            tab["routes"] = [
                ",".join(
                    str(k)
                    for k, v in t[t.anchor_id == r.anchor_id]
                    .route.value_counts()
                    .sort_index()
                    .items()
                    if v >= 5
                )
                for r in a.itertuples()
            ]
            tables.append(tab.assign(environment=env, method=key))

        # 1) anchors
        fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
        for ax, key in zip(axes, ("A", "B"), strict=True):
            a, t = runs[key]
            draw_turns(ax, t, a, "ax", "ay", f"環境{env}・{LABELS[key]}(アンカー{len(a)}個)")
        draw_tree(axes[1], runs["B"][0])
        axes[1].plot([], [], c="#333", label="直前のアンカー→アンカー(数字は歩いた距離)")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_anchors_A_vs_B.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        # 2) all trajectories
        results = {
            "raw": (trajs["B"], None),
            "A": (trajs["A"], runs["A"][0]),
            "B": (trajs["B"], runs["B"][0]),
        }
        fig, axes = plt.subplots(1, 3, figsize=(28, 7.5))
        for ax, key in zip(axes, LABELS, strict=True):
            tr, a = results[key]
            xcol, ycol = ("x", "y") if key == "raw" else ("ax", "ay")
            draw_trajs(ax, tr, inv, xcol, ycol, f"環境{env}・{LABELS[key]}", a)
        for s in SEATS:
            axes[2].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}")
        axes[2].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_trajectories_raw_A_B.png", dpi=90, bbox_inches="tight")
        plt.close(fig)

        # 3) per seat
        seat_rows(results, inv, env, [1, 2, 3, 4], OUT / f"env{env}_by_seat_1-4.png")
        seat_rows(results, inv, env, [5, 6, 7, 8], OUT / f"env{env}_by_seat_5-8.png")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    anchors = pd.concat(tables)
    anchors.to_csv(OUT / "anchors.csv", index=False, encoding="utf-8-sig")
    cols = [
        "environment",
        "method",
        "n_anchors",
        "coverage",
        "n_route_types",
        "route_consistency",
        "end_spread_aligned",
        "seat_acc_aligned",
        "n_iter",
    ]
    print(metrics[cols].round(3).to_string(index=False))
    print(anchors.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
