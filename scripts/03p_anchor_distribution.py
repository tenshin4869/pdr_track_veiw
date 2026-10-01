"""Step 3p: spread and shape (peaks) of the turn points of selected anchors (L2, R2).

For each environment and anchor: (1) the member turn points by route on the room layout with a
2-sigma ellipse, (2) a 2-D density (contours) to see the peaks, (3) the distribution along the
main axis with 1- and 2-peak Gaussian fits and the BIC difference used by the split rule.
Positions are those used for clustering (corrected with the anchors passed before).
Usage: uv run python scripts/03p_anchor_distribution.py [--anchors L2 R2]
Needs outputs/03_anchors/route8/turns.csv (scripts/03_anchors.py).
Output (git-ignored): outputs/03_anchors/route8/anchor_distribution.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde, norm
from sklearn.mixture import GaussianMixture

from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "03_anchors" / "route8"
ROUTE_COLORS = {
    1: "#999999",
    2: "#E69F00",
    3: "#009E73",
    4: "#CC79A7",
    5: "#56B4E9",
    6: "#D55E00",
    7: "#333333",
    8: "#882255",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", nargs="+", default=["L2", "R2"])
    args = ap.parse_args()
    configure_style()
    turns = pd.read_csv(OUT / "turns.csv", keep_default_na=False)
    panels = [(env, aid) for env in (1, 2) for aid in args.anchors]
    fig, axes = plt.subplots(
        len(panels),
        3,
        figsize=(22, 6.2 * len(panels)),
        gridspec_kw={"width_ratios": [1.15, 1, 1.1]},
    )
    rows = []
    for (env, aid), ax_row in zip(panels, axes, strict=True):
        m = turns[(turns.environment == env) & (turns.anchor_id == aid)]
        xy = m[["ax", "ay"]].to_numpy()
        centre = xy.mean(0)
        cov = np.cov(xy.T)
        evals, evecs = np.linalg.eigh(cov)
        major, minor = np.sqrt(evals[1]), np.sqrt(evals[0])
        angle = np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))

        # (1) scatter by route
        ax = ax_row[0]
        for route, g in m.groupby("route"):
            ax.scatter(
                g.ax,
                g.ay,
                s=22,
                c=ROUTE_COLORS[route],
                alpha=0.8,
                edgecolors="none",
                label=f"ルート{route}({len(g)}本)",
            )
        ax.add_patch(
            Ellipse(
                centre,
                4 * major,
                4 * minor,
                angle=angle,
                fill=False,
                ec="k",
                lw=2,
                ls="--",
                label="2σ の楕円",
            )
        )
        ax.scatter(
            *centre,
            s=320,
            marker="*",
            c="#0072B2" if aid.startswith("L") else "#D55E00",
            edgecolors="k",
            zorder=10,
        )
        draw_layout(ax)
        ax.set_xlim(centre[0] - 3.2, centre[0] + 3.2)
        ax.set_ylim(centre[1] - 2.6, centre[1] + 2.6)
        ax.set_title(
            f"環境{env}・{aid}(n={len(m)}):曲がり地点(ルート別)\n"
            f"広がり:長軸 σ={major:.2f} m、短軸 σ={minor:.2f} m",
            loc="left",
            fontsize=11,
        )
        ax.legend(loc="upper left", fontsize=8)

        # (2) 2-D density
        ax = ax_row[1]
        kde = gaussian_kde(xy.T)
        gx, gy = np.meshgrid(
            np.linspace(centre[0] - 3, centre[0] + 3, 150),
            np.linspace(centre[1] - 2.4, centre[1] + 2.4, 120),
        )
        z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        ax.contourf(gx, gy, z, levels=12, cmap="Blues" if aid.startswith("L") else "Oranges")
        ax.contour(gx, gy, z, levels=12, colors="k", linewidths=0.4, alpha=0.5)
        ax.scatter(xy[:, 0], xy[:, 1], s=4, c="k", alpha=0.4)
        u = evecs[:, 1]
        ax.plot(
            *np.column_stack([centre - 2.5 * u, centre + 2.5 * u]),
            "r--",
            lw=1.5,
            label="主軸(最も広がっている方向)",
        )
        draw_layout(ax)
        ax.set_xlim(centre[0] - 3, centre[0] + 3)
        ax.set_ylim(centre[1] - 2.4, centre[1] + 2.4)
        ax.set_title("点の密度(等高線):山の数と伸びている向き", loc="left", fontsize=11)
        ax.legend(loc="upper left", fontsize=8)

        # (3) along the main axis
        ax = ax_row[2]
        proj = (xy - centre) @ u
        g1 = GaussianMixture(1).fit(proj[:, None])
        g2 = GaussianMixture(2, n_init=5, random_state=0).fit(proj[:, None])
        dbic = g1.bic(proj[:, None]) - g2.bic(proj[:, None])
        lab = g2.predict(proj[:, None])
        cent2 = [xy[lab == k].mean(0) for k in range(2)]
        dist2 = float(np.hypot(*(cent2[0] - cent2[1])))
        n2 = [m.trial_id[lab == k].nunique() for k in range(2)]
        bins = np.linspace(proj.min() - 0.2, proj.max() + 0.2, 30)
        ax.hist(proj, bins=bins, density=True, color="#d0d6de", edgecolor="white")
        xs = np.linspace(bins[0], bins[-1], 300)
        ax.plot(
            xs,
            norm.pdf(xs, g1.means_[0, 0], np.sqrt(g1.covariances_[0, 0, 0])),
            "k--",
            lw=1.6,
            label="山 1 つで当てはめ",
        )
        mix = np.zeros_like(xs)
        for k, c in enumerate(("#0072B2", "#E69F00")):
            comp = g2.weights_[k] * norm.pdf(xs, g2.means_[k, 0], np.sqrt(g2.covariances_[k, 0, 0]))
            mix += comp
            ax.plot(xs, comp, c=c, lw=1.6, label=f"山 2 つの片方({n2[k]}本)")
        ax.plot(xs, mix, c="#7b3fa0", lw=2, alpha=0.7, label="山 2 つの合計")
        # route composition along the axis (evaluation only)
        for route, g in m.groupby("route"):
            pr = (g[["ax", "ay"]].to_numpy() - centre) @ u
            ax.plot(np.median(pr), ax.get_ylim()[1] * 0 + 0.02, "v", c=ROUTE_COLORS[route], ms=9)
        ok = dbic >= 10 and dist2 >= 1.0 and min(n2) >= 20
        ax.set_title(
            f"主軸に沿った分布:BIC の差 = {dbic:.1f}(基準 10)・山の中心の距離 "
            f"{dist2:.2f} m\n→ 分割の判定:{'分ける' if ok else '分けない'}"
            "(▼ はルートごとの中央の位置)",
            loc="left",
            fontsize=11,
        )
        ax.set_xlabel("主軸に沿った位置 [m](0 = アンカーの中心)")
        ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=8)
        rows.append(
            dict(
                environment=env,
                anchor=aid,
                n=len(m),
                sd_major=major,
                sd_minor=minor,
                delta_bic=dbic,
                peak_dist=dist2,
                parts_traj=n2,
                routes=m.route.value_counts().sort_index().to_dict(),
            )
        )

    fig.tight_layout()
    fig.savefig(OUT / "anchor_distribution.png", dpi=80, bbox_inches="tight")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
