"""Step 3o: anchors with the simplified sequential method (direction, distance from the previous
anchor with a dynamic tolerance, density), and the corrected trajectories.

Candidates: long turns split at rate valleys; seating motion (turn starting within the last step)
excluded; first turn of each direction after the previous anchor.
Seat/route labels are used only for evaluation and plotting.
Usage: uv run python scripts/03o_sequential_anchors.py
Outputs (git-ignored): outputs/03_anchors/route8/sequential_v2/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, extract_anchors_sequential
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
OUT = ROOT / "outputs" / "03_anchors" / "route8" / "sequential_v2"
LABELS = {"raw": "補正なし", "B": "補正後(方法B)"}


def seat_rows(results, inv, env, seats, path) -> None:
    fig, axes = plt.subplots(len(seats), 2, figsize=(14, 5.6 * len(seats)))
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
    fig.suptitle(f"環境{env}・席ごとの軌跡(左:補正なし、右:補正後)", fontsize=16, y=0.997)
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
        anchors, t = extract_anchors_sequential(t0, cfg)
        trajs = aligned_trajectories(cache, t, anchors, cfg, inv.trial_id)
        rows.append(dict(environment=env, **evaluate(t, anchors, trajs, inv)))
        tab = anchors.copy()
        tab["routes"] = [
            ",".join(
                str(k)
                for k, v in t[t.anchor_id == r.anchor_id].route.value_counts().sort_index().items()
                if v >= 5
            )
            for r in anchors.itertuples()
        ]
        tables.append(tab.assign(environment=env))

        fig, ax = plt.subplots(figsize=(11, 7.5))
        draw_turns(
            ax, t, anchors, "ax", "ay", f"環境{env}・曲がり地点とアンカー(アンカー{len(anchors)}個)"
        )
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_anchors.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        results = {"raw": (trajs, None), "B": (trajs, anchors)}
        fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
        for ax, key in zip(axes, LABELS, strict=True):
            tr, a = results[key]
            xcol, ycol = ("x", "y") if key == "raw" else ("ax", "ay")
            draw_trajs(ax, tr, inv, xcol, ycol, f"環境{env}・{LABELS[key]}", a)
        for s in SEATS:
            axes[1].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_trajectories.png", dpi=90, bbox_inches="tight")
        plt.close(fig)

        seat_rows(results, inv, env, [1, 2, 3, 4], OUT / f"env{env}_by_seat_1-4.png")
        seat_rows(results, inv, env, [5, 6, 7, 8], OUT / f"env{env}_by_seat_5-8.png")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    anchors = pd.concat(tables)
    anchors.to_csv(OUT / "anchors.csv", index=False, encoding="utf-8-sig")
    cols = [
        "environment",
        "n_anchors",
        "coverage",
        "n_route_types",
        "route_consistency",
        "end_spread_raw",
        "end_spread_aligned",
        "seat_acc_raw",
        "seat_acc_aligned",
    ]
    print(metrics[cols].round(3).to_string(index=False))
    print(anchors.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
