"""Step 3r: method A vs method A + splitting also on the distance walked since the previous
anchor (improvement 2), with the walked test either competing on BIC or used only when position
cannot split (position first; adopted 2026-10-02).

Figures per environment (route8):
  env{e}_anchors.png      - turn points and anchors (A / max BIC / position first)
  env{e}_trajectories.png - corrected trajectories (same three settings)
  env{e}_{key}_by_seat.png - corrected trajectories per seat for each method
Also: metrics.csv, split_log.csv (every split test), and a false-split check on simulated
one-corner clusters (two tests instead of one may split more often).
Usage: uv run python scripts/03r_walked_split_compare.py
Outputs (git-ignored): outputs/03_anchors/route8/walked_split/
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, extract_anchors_reanchored, split_cluster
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
OUT = ROOT / "outputs" / "03_anchors" / "route8" / "walked_split"
SETTINGS = {
    "A": "方法A(位置で分割)",
    "walk_prev_maxbic": "方法A+距離(直前のアンカーから・BIC の大きいほう)",
    "walk_prev": "方法A+距離(直前のアンカーから・位置で分けられないときだけ)",
}


def false_split_rate(cfg: AnchorConfig, n_rep: int, seed: int) -> pd.DataFrame:
    """Simulated single corners (60 trajectories): how often is the cluster split?"""
    rng = np.random.default_rng(seed)
    rows = []
    for tail in ("normal", "heavy"):
        for walked_test in (False, True):
            n_split = 0
            for _ in range(n_rep):
                n = 60
                if tail == "normal":
                    noise = rng.normal(size=(n, 3))
                else:
                    noise = rng.standard_t(3, size=(n, 3)) / np.sqrt(3)
                xy = noise[:, :2] * [0.4, 0.25]
                # walked distance to a corner 6 m from the start: stride scale error ~10 %
                # and a position error along the path
                walked = 6.0 * (1 + 0.1 * rng.normal(size=n)) + 0.4 * noise[:, 2]
                parts, _ = split_cluster(
                    xy, np.arange(n), cfg, walked=walked if walked_test else None
                )
                n_split += len(parts) > 1
            rows.append(
                dict(
                    tail=tail,
                    test="位置+歩いた距離" if walked_test else "位置のみ",
                    false_split_rate=n_split / n_rep,
                )
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    base = AnchorConfig()
    cfgs = {
        "A": base,
        "walk_prev_maxbic": replace(
            base, split_walked_from="prev_anchor", split_walked_rule="max_bic"
        ),
        "walk_prev": replace(
            base, split_walked_from="prev_anchor", split_walked_rule="position_first"
        ),
    }
    print(false_split_rate(base, n_rep=300, seed=0).to_string(index=False))

    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns_all = all_turns(cache, TurnConfig())
    rows, logs, anchor_rows = [], [], []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        res = {}
        for key, cfg in cfgs.items():
            a, t = extract_anchors_reanchored(t0, cfg)
            tr = aligned_trajectories(cache, t, a, cfg, inv.trial_id)
            res[key] = (a, t, tr)
            n_iter = int(t.n_iter.iloc[0])
            rows.append(
                dict(
                    environment=env, method=SETTINGS[key], n_iter=n_iter, **evaluate(t, a, tr, inv)
                )
            )
            logs += [dict(environment=env, method=key, **e) for e in a.attrs["split_log"]]
            for r in a.itertuples():
                m = t[t.anchor_id == r.anchor_id]
                anchor_rows.append(
                    dict(
                        environment=env,
                        method=key,
                        anchor=r.anchor_id,
                        x=r.x,
                        y=r.y,
                        n=r.n_trajectories,
                        walked_from_start_median=m.s.median(),
                        routes=m.route.value_counts().sort_index().to_dict(),
                    )
                )

        info = {}
        for key, (a, t, _) in res.items():
            n_iter = int(t.n_iter.iloc[0])
            state = "上限で打ち切り" if n_iter >= base.max_iter else "で収束"
            info[key] = f"(アンカー{len(a)}個、{n_iter}回{state})"

        fig, axes = plt.subplots(1, 3, figsize=(30, 7.5))
        for ax, key in zip(axes, cfgs, strict=True):
            a, t, _ = res[key]
            draw_turns(ax, t, a, "ax", "ay", f"環境{env}・{SETTINGS[key]}{info[key]}")
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_anchors.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(30, 7.5))
        for ax, key in zip(axes, cfgs, strict=True):
            a, _, tr = res[key]
            draw_trajs(
                ax, tr, inv, "ax", "ay", f"環境{env}・{SETTINGS[key]}・補正後の軌跡{info[key]}", a
            )
        for s in SEATS:
            axes[-1].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}")
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_trajectories.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        panels = [(f"席{s}", s, s) for s in range(1, 9)]
        for key in cfgs:
            a, _, tr = res[key]
            fig, axes = plt.subplots(3, 3, figsize=(21, 15))
            for ax, (name, route, seat) in zip(axes.flat, panels, strict=False):
                ids = inv.trial_id[inv.route == route]
                draw_trajs(ax, tr[tr.trial_id.isin(ids)], inv, "ax", "ay", name, a, target=seat)
            axes.flat[-1].axis("off")
            fig.suptitle(f"環境{env}・{SETTINGS[key]}・補正後の軌跡(席別)", fontsize=16, y=0.995)
            fig.tight_layout()
            fig.savefig(OUT / f"env{env}_{key}_by_seat.png", dpi=90, bbox_inches="tight")
            plt.close(fig)

    m = pd.DataFrame(rows)
    m.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(OUT / "split_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(anchor_rows).to_csv(OUT / "anchors.csv", index=False, encoding="utf-8-sig")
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
    print(m[cols].round(3).to_string(index=False))
    print(pd.DataFrame(anchor_rows).round(2).to_string(index=False))
    lg = pd.DataFrame(logs)
    print(
        lg[lg.split | (lg.delta_bic >= base.split_min_delta_bic)][
            ["environment", "method", "axis", "n", "delta_bic", "dist_m", "parts_n_traj", "split"]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
