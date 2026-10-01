"""Step 3k: one-pass anchor extraction (then correction) vs iterative re-anchoring.

A = extract all anchors once from uncorrected positions, then correct trajectories to them
    (= the iterative method with max_iter=1).
B = iterative re-anchoring (current method).
Seat/route labels are used only for evaluation and plotting.
Usage: uv run python scripts/03k_onepass_vs_iterative.py
Outputs (git-ignored): outputs/03_anchors/route8/onepass_vs_iterative/
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, extract_anchors_reanchored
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
MODE = "route8"
OUT = ROOT / "outputs" / "03_anchors" / MODE / "onepass_vs_iterative"
LABELS = {"raw": "補正なし", "A": "1回だけ抽出→補正", "B": "反復(採用した方法)"}


def new_in_b(a_a: pd.DataFrame, a_b: pd.DataFrame, tol: float = 0.6) -> set[str]:
    """Anchors of B with no same-direction anchor of A within ``tol`` m."""
    out = set()
    for b in a_b.itertuples():
        same = a_a[a_a.direction == b.direction]
        if not (np.hypot(same.x - b.x, same.y - b.y) < tol).any():
            out.add(b.anchor_id)
    return out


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
    fig.suptitle(
        f"環境{env}・席ごとの軌跡(左:補正なし、中:1回だけ抽出→補正、右:反復)", fontsize=16, y=0.997
    )
    fig.tight_layout()
    fig.savefig(path, dpi=60, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), MODE)
    turns_all = all_turns(cache, TurnConfig())
    cfgs = {"A": replace(AnchorConfig(), max_iter=1), "B": AnchorConfig()}
    rows = []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        runs = {}
        for key, cfg in cfgs.items():
            anchors, t = extract_anchors_reanchored(t0, cfg)
            trajs = aligned_trajectories(cache, t, anchors, cfg, inv.trial_id)
            m = evaluate(t, anchors, trajs, inv)
            runs[key] = (anchors, t, trajs)
            rows.append(
                dict(
                    environment=env,
                    method=LABELS[key],
                    n_iter=int(t.n_iter.iloc[0]),
                    anchor_sd_mean=float(anchors.sd.mean()),
                    **m,
                )
            )
        (a_a, t_a, tr_a), (a_b, t_b, tr_b) = runs["A"], runs["B"]
        found = new_in_b(a_a, a_b)

        # 1) anchors: A vs B (A's positions are uncorrected; B's are corrected with earlier anchors)
        fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
        draw_turns(
            axes[0],
            t_a,
            a_a,
            "ax",
            "ay",
            f"環境{env}・1回だけ抽出(補正前の位置)(アンカー{len(a_a)}個)",
        )
        draw_turns(
            axes[1],
            t_b,
            a_b,
            "ax",
            "ay",
            f"環境{env}・反復で抽出(アンカー{len(a_b)}個、"
            f"うち1回だけでは見つからないもの {len(found)}個)",
        )
        for a in a_b[a_b.anchor_id.isin(found)].itertuples():
            axes[1].scatter(a.x, a.y, s=900, facecolors="none", edgecolors="red", lw=2.5, zorder=12)
        axes[1].scatter(
            [],
            [],
            s=200,
            facecolors="none",
            edgecolors="red",
            lw=2.5,
            label="反復で初めて見つかったアンカー",
        )
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_anchors_A_vs_B.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        # 2) all trajectories: raw / A / B
        results = {"raw": (tr_b, None), "A": (tr_a, a_a), "B": (tr_b, a_b)}
        fig, axes = plt.subplots(1, 3, figsize=(28, 7.5))
        for ax, key in zip(axes, LABELS, strict=True):
            trajs, anchors = results[key]
            xcol, ycol = ("x", "y") if key == "raw" else ("ax", "ay")
            draw_trajs(ax, trajs, inv, xcol, ycol, f"環境{env}・{LABELS[key]}", anchors)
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
    cols = [
        "environment",
        "method",
        "n_anchors",
        "anchor_sd_mean",
        "coverage",
        "n_route_types",
        "route_consistency",
        "end_spread_raw",
        "end_spread_aligned",
        "seat_acc_raw",
        "seat_acc_aligned",
        "n_iter",
    ]
    print(metrics[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
