"""Step 3c: compare correction methods x parameter sets, per environment (for the decision).

Seat/route labels are used only for evaluation and plotting.
Usage: uv run python scripts/03c_compare_methods.py
Outputs (git-ignored): outputs/03_anchors/compare/
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, _cluster, extract_anchors_reanchored
from seatcount.experiment import (
    aligned_trajectories,
    all_turns,
    cache_for_mode,
    evaluate,
    pdr_cache,
)
from seatcount.layout import SEAT_COLORS, SEATS, configure_style
from seatcount.plots import draw_trajs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
MODE = "route8"  # routes 8 and 9 are never analysed together
OUT = ROOT / "outputs" / "03_anchors" / MODE / "compare"
METHODS = {
    "none": ("補正なし（草稿どおり）", {}),
    "translation": ("平行移動のみ", {"transform": "translation"}),
    "sim_wide": ("相似変換・上限ゆるい", {"scale_range": (0.7, 1.4), "max_rot_deg": 45.0}),
    "sim_tight": ("相似変換・上限きつい", {"scale_range": (0.9, 1.1), "max_rot_deg": 20.0}),
}
PARAMS = {"p035_20": (0.35, 20), "p050_15": (0.5, 15)}


def run(cache, turns_all, env, method, eps, ms):
    # comparison of correction methods without splitting (split was added later)
    cfg = replace(AnchorConfig(eps_m=eps, min_samples=ms, split=False), **METHODS[method][1])
    inv = cache["inventory"][cache["inventory"].environment == env]
    t = turns_all[turns_all.environment == env].reset_index(drop=True)
    if method == "none":
        anchors, labels = _cluster(t, t[["x", "y"]].to_numpy(), cfg)
        t = t.assign(anchor_id=labels, n_iter=1)
        trajs = aligned_trajectories(cache, t.assign(anchor_id=""), anchors, cfg, inv.trial_id)
    else:
        anchors, t = extract_anchors_reanchored(t, cfg)
        trajs = aligned_trajectories(cache, t, anchors, cfg, inv.trial_id)
    return (
        inv,
        t,
        anchors,
        trajs,
        evaluate(t, anchors, trajs, inv) | {"n_iter": int(t.n_iter.iloc[0])},
    )


def seat_grid(trajs, inv, anchors, title, path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(21, 15))
    panels = [(f"席{s}", s, s) for s in range(1, 8)] + [(f"席8（ルート{r}）", r, 8) for r in (8, 9)]
    for ax, (name, route, seat) in zip(axes.flat, panels, strict=True):
        ids = inv.trial_id[inv.route == route]
        draw_trajs(ax, trajs[trajs.trial_id.isin(ids)], inv, "ax", "ay", name, anchors, target=seat)
    fig.suptitle(title, fontsize=16, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), MODE)
    turns_all = all_turns(cache, TurnConfig())
    rows = []
    for pkey, (eps, ms) in PARAMS.items():
        fig, axes = plt.subplots(len(METHODS), 2, figsize=(18, 7 * len(METHODS)))
        for i, (method, (label, _)) in enumerate(METHODS.items()):
            for j, env in enumerate((1, 2)):
                inv, t, anchors, trajs, m = run(cache, turns_all, env, method, eps, ms)
                rows.append(
                    dict(
                        params=pkey,
                        eps_m=eps,
                        min_samples=ms,
                        method=method,
                        label=label,
                        environment=env,
                        **m,
                    )
                )
                draw_trajs(
                    axes[i, j],
                    trajs,
                    inv,
                    "ax",
                    "ay",
                    f"環境{env}・{label}（eps={eps}, min_samples={ms}）",
                    anchors,
                )
                if method != "none":
                    seat_grid(
                        trajs,
                        inv,
                        anchors,
                        f"環境{env}・{label}・補正後の軌跡（席別, eps={eps}, min_samples={ms}）",
                        OUT / f"seat_grid_env{env}_{method}_{pkey}.png",
                    )
        for s in SEATS:
            axes[0, 1].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}")
        axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"methods_{pkey}.png", dpi=70, bbox_inches="tight")
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    cols = [
        "params",
        "method",
        "environment",
        "n_anchors",
        "coverage",
        "route_consistency",
        "n_route_types",
        "end_spread_aligned",
        "seat_acc_aligned",
        "n_iter",
    ]
    print(df[cols].round(3).to_string(index=False))
    for r in df.itertuples():
        print(r.params, r.method, r.environment, r.modal_sequences)


if __name__ == "__main__":
    main()
