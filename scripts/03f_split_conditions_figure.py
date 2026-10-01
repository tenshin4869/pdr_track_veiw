"""Step 3f: figure explaining what each anchor-split condition rejects (synthetic examples).

Usage: uv run python scripts/03f_split_conditions_figure.py
Output (git-ignored): outputs/03_anchors/split_conditions_explained.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from seatcount.layout import configure_style

OUT = Path(__file__).resolve().parents[1] / "outputs" / "03_anchors"


def fit(v: np.ndarray) -> dict:
    p = v[:, None]
    g1 = GaussianMixture(1).fit(p)
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(p)
    lab = g2.predict(p)
    m, s = g2.means_.ravel(), np.sqrt(g2.covariances_.ravel())
    n = [int((lab == k).sum()) for k in range(2)]
    cent = [v[lab == k].mean() if n[k] else np.nan for k in range(2)]
    return dict(
        g1=g1,
        dbic=g1.bic(p) - g2.bic(p),
        m=m,
        s=s,
        w=g2.weights_,
        n=n,
        D=np.sqrt(2) * abs(m[0] - m[1]) / np.sqrt((s**2).sum()),
        dist=abs(cent[0] - cent[1]),
    )


def find(gen, cond, tries=400):
    """Draw samples until one shows the situation to illustrate."""
    for _ in range(tries):
        v = gen()
        f = fit(v)
        if cond(f):
            return v, f
    raise RuntimeError("no example found")


def main() -> None:
    configure_style()
    rng = np.random.default_rng(11)
    cases = [
        (
            "① 山が1つ(正規分布)",
            "2つに分けると左右半分に分かれ、D は約2.5〜2.7になる。\n"
            "BIC は「1つの山で十分」と判断する。",
            find(lambda: rng.normal(0, 0.4, 120), lambda f: f["D"] >= 2 and f["dbic"] < 0),
        ),
        (
            "② 山が1つ(裾が重い):細い山+太い山",
            "中心が同じ「細い山」と「太い山」で裾を表す。\n"
            "BIC は2つを選ぶが、中心が同じなので D と距離が小さい。",
            find(
                lambda: rng.standard_t(3, 300) * 0.3,
                lambda f: f["dbic"] >= 10 and f["D"] < 2 and min(f["n"]) >= 20,
            ),
        ),
        (
            "③ 山が1つ(裾が重い):はぐれた少数の点",
            "遠くにはぐれた数本の点を「2つ目の山」とみなす。\nBIC・D・距離は満たしてしまうが、本数が足りない。",
            find(
                lambda: rng.standard_t(3, 120) * 0.3,
                lambda f: f["dbic"] >= 10 and f["D"] >= 2 and f["dist"] >= 0.6 and min(f["n"]) < 20,
            ),
        ),
        (
            "④ 本当に2つの角(1.2 m 離れている)",
            "すべての条件を満たし、分割される。",
            find(
                lambda: np.concatenate([rng.normal(0, 0.35, 100), rng.normal(1.2, 0.35, 40)]),
                lambda f: f["dbic"] >= 10 and f["D"] >= 2 and min(f["n"]) >= 20,
            ),
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    for ax, (title, note, (v, f)) in zip(axes.flat, cases, strict=True):
        lo, hi = np.percentile(v, [0.5, 99.5])
        lo, hi = lo - 0.3, hi + 0.3
        ax.hist(v, bins=np.linspace(lo, hi, 40), density=True, color="#d0d6de", edgecolor="white")
        x = np.linspace(lo, hi, 400)
        g1m, g1s = f["g1"].means_[0, 0], np.sqrt(f["g1"].covariances_[0, 0, 0])
        ax.plot(x, norm.pdf(x, g1m, g1s), "k--", lw=1.5, label="山1つで当てはめ")
        for k, c in enumerate(("#0072B2", "#D55E00")):
            ax.plot(
                x,
                f["w"][k] * norm.pdf(x, f["m"][k], f["s"][k]),
                c=c,
                lw=2.2,
                label=f"山2つの{'AB'[k]}({f['n'][k]}本)",
            )

        def ok(b):
            return "○" if b else "×"

        txt = (
            f"BICの差 = {f['dbic']:.0f}  {ok(f['dbic'] >= 10)}(10以上)\n"
            f"Ashman の D = {f['D']:.1f}  {ok(f['D'] >= 2)}(2以上)\n"
            f"中心の距離 = {f['dist']:.2f} m  {ok(f['dist'] >= 0.6)}(0.6 m以上)\n"
            f"少ない方の本数 = {min(f['n'])}  {ok(min(f['n']) >= 20)}(20以上)"
        )
        ax.text(
            0.98,
            0.97,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10.5,
            bbox=dict(fc="white", ec="#999", alpha=0.95),
        )
        ax.set_title(title, fontsize=13, loc="left")
        ax.set_xlabel("主軸に沿った位置 [m]")
        ax.set_yticks([])
        ax.text(0.02, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=10)
        ax.legend(loc="center right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "split_conditions_explained.png", dpi=95, bbox_inches="tight")


if __name__ == "__main__":
    main()
