"""Step 3j: check DBSCAN eps with the k-distance graph (k = min_samples).

For every turn point, the distance to its k-th nearest turn point (same direction, same
environment, positions corrected with the earlier anchors) is sorted; the knee of the curve
separates points inside dense groups from sparse ones and is the usual guide for eps.
Usage: uv run python scripts/03j_eps_kdistance.py   (needs outputs/03_anchors/route8/turns.csv)
Output (git-ignored): outputs/03_anchors/route8/eps_kdistance.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from seatcount.anchors import AnchorConfig
from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "03_anchors" / "route8"
COL = {"L": "#0072B2", "R": "#D55E00"}


def knee(y: np.ndarray) -> int:
    """Index of the point farthest below the chord of an increasing, convex curve."""
    x = np.linspace(0, 1, len(y))
    yn = (y - y.min()) / (y.max() - y.min())
    return int(np.argmax(x - yn))


def main() -> None:
    configure_style()
    cfg = AnchorConfig()
    k = cfg.min_samples
    turns = pd.read_csv(OUT / "turns.csv", keep_default_na=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, env in zip(axes, (1, 2), strict=True):
        for d, name in (("R", "右折"), ("L", "左折")):
            xy = turns[(turns.environment == env) & (turns.direction == d)][["ax", "ay"]].to_numpy()
            dist = NearestNeighbors(n_neighbors=k).fit(xy).kneighbors(xy)[0][:, -1]
            y = np.sort(dist)
            pct = np.linspace(0, 100, len(y))
            i = knee(y)
            ax.plot(pct, y, c=COL[d], lw=2, label=f"{name}({len(y)}点)")
            ax.scatter(pct[i], y[i], s=90, c=COL[d], edgecolors="k", zorder=5)
            ax.annotate(
                f"肘 {y[i]:.2f} m",
                (pct[i], y[i]),
                xytext=(-75, 18),
                textcoords="offset points",
                fontsize=11,
                color=COL[d],
                arrowprops=dict(arrowstyle="->", color=COL[d]),
            )
        ax.axhline(cfg.eps_m, c="k", ls="--", lw=1.2)
        ax.text(1, cfg.eps_m + 0.03, f"採用している eps = {cfg.eps_m} m", fontsize=11)
        ax.set_ylim(0, 2.0)
        ax.set_xlabel("曲がり地点(距離の小さい順に並べた割合)[%]")
        ax.set_title(f"環境{env}", loc="left", fontsize=13)
        ax.legend(loc="upper left")
    axes[0].set_ylabel(f"{k}番目に近い曲がり地点までの距離 [m]")
    fig.suptitle(
        f"k 距離グラフ(k = min_samples = {k}):肘より下は密集の中、上はまばらな点", fontsize=14
    )
    fig.tight_layout()
    fig.savefig(OUT / "eps_kdistance.png", dpi=95, bbox_inches="tight")


if __name__ == "__main__":
    main()
