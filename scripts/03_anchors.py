"""Step 3: turn detection and anchor extraction per environment (draft §6.3).

Seat/route labels are used only for evaluation and plotting.
Usage: uv run python scripts/03_anchors.py
Outputs (git-ignored): outputs/03_anchors/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, detect_turns, extract_anchors
from seatcount.io import build_inventory, load_recording
from seatcount.layout import configure_style, draw_layout
from seatcount.pdr import PDRConfig, run_pdr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "03_anchors"
DIR_COLORS = {"L": "#0072B2", "R": "#D55E00"}


def plot_turns(turns: pd.DataFrame, anchors: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    for d, name in (("L", "左折"), ("R", "右折")):
        t = turns[turns.direction == d]
        on = t.anchor_id != ""
        ax.scatter(t.x[on], t.y[on], s=8, c=DIR_COLORS[d], alpha=0.45, label=f"{name}地点")
        ax.scatter(
            t.x[~on],
            t.y[~on],
            s=8,
            facecolors="none",
            edgecolors=DIR_COLORS[d],
            alpha=0.35,
            lw=0.6,
            label=f"{name}地点（アンカー外）",
        )
    for a in anchors.itertuples():
        ax.scatter(
            a.x, a.y, s=260, marker="*", c=DIR_COLORS[a.direction], edgecolors="black", zorder=10
        )
        ax.annotate(
            f"{a.anchor_id} (n={a.n_trajectories})",
            (a.x, a.y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            zorder=11,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        )
    draw_layout(ax)
    ax.set_xlim(-1.5, 8.5)
    ax.set_ylim(-2.5, 5.5)
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    tcfg, acfg = TurnConfig(), AnchorConfig()
    inv = build_inventory(DATA)
    turns = []
    for r in inv.itertuples():
        res = run_pdr(load_recording(r.path), PDRConfig())
        tr = detect_turns(res.signals, res.steps, res.walk_start_s, res.walk_end_s, tcfg)
        turns.append(
            tr.assign(
                trial_id=r.trial_id,
                environment=r.environment,
                route=r.route,
                seat=r.seat,
                order=range(len(tr)),
            )
        )
    turns = pd.concat(turns, ignore_index=True)

    all_anchors, labelled = [], []
    for env in (1, 2):
        t = turns[turns.environment == env].reset_index(drop=True)
        anchors, labels = extract_anchors(t, acfg)
        t["anchor_id"] = labels
        labelled.append(t)
        all_anchors.append(anchors.assign(environment=env))
        n = t.trial_id.nunique()
        plot_turns(
            t,
            anchors,
            f"環境{env}・曲がり地点とアンカー（軌跡{n}本、曲がり{len(t)}個）",
            OUT / f"env{env}_anchors.png",
        )
    turns = pd.concat(labelled, ignore_index=True)
    anchors = pd.concat(all_anchors, ignore_index=True)
    turns.to_csv(OUT / "turns.csv", index=False, encoding="utf-8-sig")
    anchors.to_csv(OUT / "anchors.csv", index=False, encoding="utf-8-sig")

    print(
        f"turns: {len(turns)}  per trajectory (median): "
        f"{turns.groupby('trial_id').size().median():.0f}  on an anchor: "
        f"{(turns.anchor_id != '').mean():.0%}"
    )
    print(anchors.round(2).to_string(index=False))

    # Evaluation only: per route, how consistent are the turn / anchor sequences?
    seq = (
        turns.sort_values(["trial_id", "order"])
        .groupby("trial_id")
        .agg(
            environment=("environment", "first"),
            route=("route", "first"),
            dirs=("direction", " ".join),
            anchors=("anchor_id", lambda s: " ".join(a for a in s if a) or "-"),
        )
    )
    rows = []
    for (env, route), g in seq.groupby(["environment", "route"]):
        for col in ("dirs", "anchors"):
            vc = g[col].value_counts()
            rows.append(
                dict(
                    environment=env,
                    route=route,
                    kind=col,
                    top=vc.index[0],
                    share=vc.iloc[0] / len(g),
                    second=vc.index[1] if len(vc) > 1 else "",
                    n_patterns=len(vc),
                )
            )
    cons = pd.DataFrame(rows)
    cons.to_csv(OUT / "route_consistency.csv", index=False, encoding="utf-8-sig")
    print(
        cons.pivot_table(
            index=["environment", "route"], columns="kind", values="top", aggfunc="first"
        ).to_string()
    )
    print(
        cons.pivot_table(index=["environment", "route"], columns="kind", values="share")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
