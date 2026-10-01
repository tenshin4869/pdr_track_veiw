"""Step 3m: effect of splitting long turns at heading-rate valleys (route8, final settings).

Figures per environment:
  env{e}_valley_anchors.png  - turn points and anchors, without / with valley splitting
  env{e}_valley_route8.png   - route-8 trajectories (corrected) with their right turns,
                               without / with valley splitting
Usage: uv run python scripts/03m_valley_split_compare.py
Outputs (git-ignored): outputs/03_anchors/route8/valley_split/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, extract_anchors_reanchored
from seatcount.experiment import (
    aligned_trajectories,
    all_turns,
    cache_for_mode,
    evaluate,
    pdr_cache,
)
from seatcount.layout import configure_style, draw_layout
from seatcount.plots import DIR_COLORS, draw_anchors, draw_turns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "03_anchors" / "route8" / "valley_split"
SETTINGS = {
    "off": ("谷で分割しない", TurnConfig(split_at_valleys=False)),
    "on": ("谷で分割する", TurnConfig(split_at_valleys=True)),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    cfg = AnchorConfig()
    turns = {k: all_turns(cache, tc) for k, (_, tc) in SETTINGS.items()}
    rows = []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        res = {}
        for key, (label, _) in SETTINGS.items():
            t0 = turns[key][turns[key].environment == env].reset_index(drop=True)
            a, t = extract_anchors_reanchored(t0, cfg)
            tr = aligned_trajectories(cache, t, a, cfg, inv.trial_id)
            res[key] = (a, t, tr)
            rows.append(
                dict(
                    environment=env,
                    setting=label,
                    n_turns=len(t0),
                    n_iter=int(t.n_iter.iloc[0]),
                    **evaluate(t, a, tr, inv),
                )
            )

        fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
        for ax, key in zip(axes, SETTINGS, strict=True):
            a, t, _ = res[key]
            draw_turns(
                ax,
                t,
                a,
                "ax",
                "ay",
                f"環境{env}・{SETTINGS[key][0]}(曲がり{len(t)}個・アンカー{len(a)}個)",
            )
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_valley_anchors.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
        for ax, key in zip(axes, SETTINGS, strict=True):
            a, t, tr = res[key]
            r8 = t[(t.route == 8) & (t.direction == "R")]
            for _tid, g in tr[tr.trial_id.isin(r8.trial_id)].groupby("trial_id"):
                ax.plot(g.ax, g.ay, c="#882255", lw=0.7, alpha=0.3)
            on = r8.anchor_id != ""
            ax.scatter(
                r8.ax[on],
                r8.ay[on],
                s=30,
                c=DIR_COLORS["R"],
                edgecolors="k",
                lw=0.4,
                zorder=6,
                label=f"右折(アンカーに所属、{on.sum()}個)",
            )
            ax.scatter(
                r8.ax[~on],
                r8.ay[~on],
                s=30,
                facecolors="none",
                edgecolors=DIR_COLORS["R"],
                lw=1.2,
                zorder=6,
                label=f"右折(どのアンカーにも入らない、{(~on).sum()}個)",
            )
            draw_anchors(ax, a)
            draw_layout(ax, 8)
            ax.set_xlim(-1, 9.5)
            ax.set_ylim(-2.5, 5)
            ax.set_title(f"環境{env}・ルート8(席8)・{SETTINGS[key][0]}", loc="left")
            ax.legend(loc="upper left", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_valley_route8.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

    m = pd.DataFrame(rows)
    m.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    cols = [
        "environment",
        "setting",
        "n_turns",
        "n_anchors",
        "coverage",
        "n_route_types",
        "route_consistency",
        "end_spread_aligned",
        "seat_acc_aligned",
        "n_iter",
    ]
    print(m[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
