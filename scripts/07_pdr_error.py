"""Step 7: PDR error from the calibration walks of 2026-10-22 (straight and one 90 deg turn).

Straight (2-10 m): endpoint error along / across the walk; bias = mean, scatter = sd;
sigma = sqrt((sd_along^2 + sd_across^2) / 2) (the per-axis sd of the 2-D scatter);
fit sigma(L) = sigma0 + c L. Length ratio = estimated / true length.
Turn (3 m, turn, 2 or 4 m): the same in the frame of the second leg, plus the turn-angle
error (measured turn - 90 deg), compared with a straight walk of the same total length.
PDR = confirmed Step 2 settings; recordings that turned in place before walking are dropped.
Usage: uv run python scripts/07_pdr_error.py
Outputs (git-ignored): outputs/07_pdr_error/{trials.csv, summary.csv, straight.png, turn.png}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.calibration import (
    TURN_LEG_M,
    calibration_inventory,
    straight_error,
    turn_error,
)
from seatcount.io import load_recording
from seatcount.layout import configure_style
from seatcount.pdr import PDRConfig, has_valid_start, run_pdr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "誤差"
OUT = ROOT / "outputs" / "07_pdr_error"
L_COL = {2.0: "#0072B2", 4.0: "#E69F00", 6.0: "#009E73", 8.0: "#CC79A7", 10.0: "#882255"}
SIDE_COL = {"left": "#0072B2", "right": "#D55E00"}


def scatter_stats(g: pd.DataFrame) -> pd.Series:
    sa, sc = g.along.std(), g.across.std()
    return pd.Series(
        dict(
            n=len(g),
            bias_along=g.along.mean(),
            bias_across=g.across.mean(),
            sd_along=sa,
            sd_across=sc,
            sigma=float(np.sqrt((sa**2 + sc**2) / 2)),
            rms=float(np.sqrt((g.along**2 + g.across**2).mean())),
        )
    )


def run_all() -> pd.DataFrame:
    inv = calibration_inventory(DATA)
    rows = []
    for r in inv.itertuples():
        res = run_pdr(load_recording(r.path), PDRConfig())
        base = dict(kind=r.kind, group=r.group, length_m=r.length_m, valid=has_valid_start(res))
        if r.kind == "straight":
            rows.append(base | straight_error(res, r.length_m))
        else:
            rows.append(base | turn_error(res, 2.0 if np.isnan(r.length_m) else r.length_m))
    d = pd.DataFrame(rows)
    # folder name lost the post-turn distance: take the one (2 / 4 m) nearest to that
    # folder's median measured second leg, and recompute
    lost = d.kind.eq("turn") & d.length_m.isna()
    if lost.any():
        for p, g in d[lost].groupby("group"):
            leg = np.median(np.abs(g.est_y))
            d.loc[g.index, "length_m"] = 2.0 if abs(leg - 2) < abs(leg - 4) else 4.0
            print(
                f"{p}: post-turn distance not in folder name -> {d.loc[g.index[0], 'length_m']} m"
            )
        for i in d.index[lost]:
            res = run_pdr(load_recording(inv.path[i]), PDRConfig())
            d.loc[i, list(turn_error(res, d.length_m[i]))] = list(
                turn_error(res, d.length_m[i]).values()
            )
    return d


def straight_figure(s: pd.DataFrame, st: pd.DataFrame, fit) -> None:
    sigma0, c = fit
    fig, axes = plt.subplots(1, 3, figsize=(27, 8))
    ax = axes[0]
    for L, g in s.groupby("length_m"):
        ax.scatter(g.est_x, g.est_y, s=60, c=L_COL[L], ec="k", label=f"{L:g} m(n = {len(g)})")
        ax.scatter([L], [0], s=400, marker="+", c="k", lw=3)
    ax.axhline(0, c="#999", lw=1)
    ax.set_aspect("equal")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("x [m](歩く向き)")
    ax.set_ylabel("y [m](左が +)")
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("① 推定した終点(+ = 本当の終点)", loc="left", fontsize=15)
    ax = axes[1]
    Ls = st.index.to_numpy()
    for col, name, mk in (("along", "縦(歩く向き)", "o"), ("across", "横(左が +)", "s")):
        ax.errorbar(
            Ls,
            st[f"bias_{col}"],
            yerr=st[f"sd_{col}"],
            marker=mk,
            ms=10,
            capsize=6,
            lw=2,
            label=f"{name}のずれ:平均 ± 標準偏差",
        )
    ax.axhline(0, c="k", lw=1)
    ax.set_xlabel("本当の距離 L [m]")
    ax.set_ylabel("ずれ [m]")
    ax.legend(loc="lower left", fontsize=11)
    ax.set_title("② 偏り(平均)と散らばり(標準偏差)", loc="left", fontsize=15)
    ax = axes[2]
    ax.plot(Ls, st.sd_along, "o-", ms=9, label="縦の標準偏差")
    ax.plot(Ls, st.sd_across, "s-", ms=9, label="横の標準偏差")
    ax.plot(Ls, st.sigma, "D", ms=12, c="k", label="σ(縦横の平均的な標準偏差)")
    t = np.linspace(0, 10.5, 10)
    ax.plot(t, sigma0 + c * t, "k--", lw=2, label=f"当てはめ:σ = {sigma0:.2f} + {c:.3f} × L")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, None)
    ax.set_xlabel("本当の距離 L [m]")
    ax.set_ylabel("標準偏差 [m]")
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("③ 散らばりは距離とともにどう増えるか", loc="left", fontsize=15)
    fig.suptitle("直進だけのときの PDR の誤差(1 人 × 各距離 10 回)", fontsize=17)
    fig.tight_layout()
    fig.savefig(OUT / "straight.png", dpi=65, bbox_inches="tight")
    plt.close(fig)


def turn_figure(t: pd.DataFrame, tt: pd.DataFrame, fit) -> None:
    sigma0, c = fit
    fig, axes = plt.subplots(1, 3, figsize=(27, 8.5))
    ax = axes[0]
    for (side, L), g in t.groupby(["side", "length_m"]):
        sgn = 1 if side == "left" else -1
        ax.scatter(
            g.est_x,
            g.est_y,
            s=60,
            c=SIDE_COL[side],
            marker="o" if L == 2 else "s",
            ec="k",
            label=f"{'左' if side == 'left' else '右'}折 → {L:g} m(n = {len(g)})",
        )
        ax.scatter([TURN_LEG_M], [sgn * L], s=400, marker="+", c="k", lw=3)
    for sgn in (1, -1):
        ax.plot([0, TURN_LEG_M, TURN_LEG_M], [0, 0, sgn * 4], c="#999", lw=1.5)
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-6, 6)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("① 推定した終点(灰色 = 本当の経路、+ = 本当の終点)", loc="left", fontsize=15)
    ax = axes[1]
    bins = np.arange(-30, 31, 3)
    for side, g in t.groupby("side"):
        ax.hist(
            g.turn_err_deg,
            bins=bins,
            alpha=0.6,
            color=SIDE_COL[side],
            label=f"{'左' if side == 'left' else '右'}折:平均 {g.turn_err_deg.mean():+.1f}°、"
            f"標準偏差 {g.turn_err_deg.std():.1f}°",
        )
    ax.axvline(0, c="k", lw=1)
    ax.set_xlim(-15, 15)
    ax.set_xlabel("曲がり角の誤差 = 推定した曲がり角度 − 90° [°](+ = 曲がりすぎ)")
    ax.set_ylabel("試行の数")
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("② 曲がり角そのものの誤差", loc="left", fontsize=15)
    ax = axes[2]
    x = np.arange(len(tt))
    straight_same = sigma0 + c * (TURN_LEG_M + tt.index.get_level_values("length_m").to_numpy())
    ax.bar(
        x - 0.2, straight_same, 0.4, color="#bbbbbb", label="同じ総距離を直進したときの σ(当てはめ)"
    )
    ax.bar(x + 0.2, tt.sigma, 0.4, color="#7b3fa0", label="L 字(曲がり 1 つ)の σ")
    for i, (a, b) in enumerate(zip(straight_same, tt.sigma, strict=True)):
        ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=12)
        ax.text(i + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=12, weight="bold")
    ax.set_xticks(
        x,
        [
            f"{'左' if s == 'left' else '右'}折 → {L:g} m\n(総距離 {TURN_LEG_M + L:g} m)"
            for s, L in tt.index
        ],
    )
    ax.set_ylabel("σ [m]")
    ax.set_ylim(0, 0.7)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("③ 曲がりが 1 つ入ると散らばりはどれだけ増えるか", loc="left", fontsize=15)
    fig.suptitle(
        "曲がり角を 1 つ含むときの PDR の誤差(3 m 直進 → 90° → 2 m / 4 m、各条件 10 回)",
        fontsize=17,
    )
    fig.tight_layout()
    fig.savefig(OUT / "turn.png", dpi=65, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    d = run_all()
    d.to_csv(OUT / "trials.csv", index=False, encoding="utf-8-sig")
    if (~d.valid).any():
        print(f"dropped (turned in place before walking): {int((~d.valid).sum())}")
    d = d[d.valid]
    s, t = d[d.kind == "straight"], d[d.kind == "turn"]
    st = s.groupby("length_m").apply(scatter_stats, include_groups=False)
    st["ratio_mean"] = s.groupby("length_m").ratio.mean()
    st["ratio_sd"] = s.groupby("length_m").ratio.std()
    st["dir_sd_deg"] = s.groupby("length_m").dir_deg.std()
    c, sigma0 = np.polyfit(st.index.to_numpy(), st.sigma.to_numpy(), 1)
    tt = t.groupby(["side", "length_m"]).apply(scatter_stats, include_groups=False)
    tt["turn_err_mean_deg"] = t.groupby(["side", "length_m"]).turn_err_deg.mean()
    tt["turn_err_sd_deg"] = t.groupby(["side", "length_m"]).turn_err_deg.std()
    tt["folders"] = t.groupby(["side", "length_m"]).group.agg(lambda x: ",".join(sorted(set(x))))
    pd.concat([st.assign(kind="straight"), tt.reset_index().assign(kind="turn")]).to_csv(
        OUT / "summary.csv", encoding="utf-8-sig"
    )
    print(st.round(3).to_string())
    print(f"fit: sigma(L) = {sigma0:.3f} + {c:.4f} L")
    print(tt.round(3).to_string())
    te = np.radians(t.turn_err_deg)
    print(
        f"turn error all: mean {t.turn_err_deg.mean():+.1f} deg, sd {t.turn_err_deg.std():.1f} deg;"
        f" sd x 2 m = {2 * te.std():.2f} m, sd x 4 m = {4 * te.std():.2f} m"
    )
    straight_figure(s, st, (sigma0, c))
    turn_figure(t, tt, (sigma0, c))


if __name__ == "__main__":
    main()
