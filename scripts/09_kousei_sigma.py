"""One-seat calibration (data/kousei/): sigma = spread of the endpoints at one seat.

Protocol (2026-11): stand still 3 s, walk 3 m straight, turn right, walk L = 2 / 4 / 6 m,
sit down, stay still 3 s, stop recording. Folders ``<L>m`` and ``<L>m 2`` are two phones
(called device A and B; file names are never written out). The two phones recorded the SAME
walks at the same time (equal durations and step counts, endpoints ~0.15 m apart). By the
user's decision (2026-11-06) the devices are not distinguished: s is computed on all points
of one condition together.

Processing is the same as for the seat points (draft §6, S1): PDR (confirmed settings),
the start-heading check, endpoint = last step before the first clear stop. The only turn is
the last anchor, which S1 does not correct, so the seat point is the PDR endpoint itself.
Spread s = sd along the direction the points spread most (``seats.describe_blocks``), the
same statistic as S4. True seat positions are used only to show the offset, not for sigma.

Output: outputs/09_kousei_sigma/
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from seatcount.calibration import TURN_LEG_M, TurnSplitConfig, _leg_headings, turn_error
from seatcount.io import load_recording
from seatcount.pdr import PDRConfig, has_valid_start, run_pdr
from seatcount.seats import describe_blocks

ROOT = Path("data/kousei/kousei")
OUT = Path("outputs/09_kousei_sigma")
COLOR = "#0072B2"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]


def inventory() -> pd.DataFrame:
    rows = []
    for p in sorted(ROOT.rglob("*.zip")):
        if "__MACOSX" in p.parts:
            continue
        m = re.fullmatch(r"(\d+)m( 2)?", p.parent.name)
        if m is None:
            raise ValueError(f"unexpected folder: {p.parent.name}")
        rows.append(dict(L=float(m.group(1)), device="B" if m.group(2) else "A", path=p))
    return pd.DataFrame(rows)


def process(inv: pd.DataFrame):
    rows, trajs = [], {}
    for i, r in inv.iterrows():
        res = run_pdr(load_recording(r.path), PDRConfig())
        row = dict(L=r.L, device=r.device, valid_start=has_valid_start(res))
        try:
            e = turn_error(res, r.L)
            _, _, k = _leg_headings(res, TurnSplitConfig())
            leg1 = res.steps.length_m.to_numpy()[1 : k + 1].sum()  # steps before the turn
            row |= dict(
                side=e["side"],
                x=e["est_x"],
                y=e["est_y"],
                turn_err_deg=e["turn_err_deg"],
                stretch=leg1 / TURN_LEG_M,
            )
        except ValueError:
            row |= dict(side="none")
        rows.append(row)
        trajs[i] = res.steps.iloc[: res.end_step_index + 2][["x", "y"]].to_numpy()
    return pd.DataFrame(rows, index=inv.index), trajs


def robust_s(xy: np.ndarray) -> float:
    """Outlier-robust check of s: 1.4826 x MAD of the points projected on the main axis."""
    c = np.median(xy, 0)
    _, evecs = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
    p = (xy - c) @ evecs[:, -1]
    return float(1.4826 * np.median(np.abs(p - np.median(p))))


def ellipse(ax, xy, color, **kw):
    c = xy.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((xy - c).T))
    ang = np.degrees(np.arctan2(evecs[1, -1], evecs[0, -1]))
    ax.add_patch(
        Ellipse(
            c,
            2 * np.sqrt(evals[-1]),
            2 * np.sqrt(evals[0]),
            angle=ang,
            fill=False,
            color=color,
            **kw,
        )
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    df, trajs = process(inv)
    df["use"] = df.valid_start & (df.side == "right")
    print("recordings:", len(df), "used:", int(df.use.sum()))
    print(df.groupby("L").use.agg(["size", "sum"]))

    # ---- spread per condition: all points of one L together (no split by device) ----
    rows = []
    for L, g in df[df.use].groupby("L"):
        xy = g[["x", "y"]].to_numpy()
        b = describe_blocks({0: xy}).iloc[0]
        rows.append(
            dict(
                L=L,
                n=len(xy),
                s=b.s,
                w=b.w,
                s_robust=robust_s(xy),
                axis_deg=float(np.degrees(np.arctan2(b.uy, b.ux)) % 180),
                offset_x=b.cx - TURN_LEG_M,
                offset_y=b.cy + L,
                stretch=g.stretch.mean(),
                turn_err_sd_deg=g.turn_err_deg.std(),
            )
        )
    tab = pd.DataFrame(rows).set_index("L")
    tab.to_csv(OUT / "spread.csv")

    # sigma: representative value = root mean square of s over the conditions
    sigma_rms = float(np.sqrt(np.mean(tab.s**2)))
    # check for growth with L: s(L)^2 = a^2 + (b L)^2, least squares on s^2 (a^2, b^2 >= 0)
    A = np.column_stack([np.ones(len(tab)), tab.index.to_numpy() ** 2])
    coef, *_ = np.linalg.lstsq(A, tab.s.to_numpy() ** 2, rcond=None)
    if coef[1] < 0:  # s does not grow with L: the constrained fit is the constant RMS
        coef = np.array([np.mean(tab.s.to_numpy() ** 2), 0.0])
    print(tab.round(3).to_string())
    print(f"sigma (RMS of s over L) = {sigma_rms:.3f} m")
    print(f"fit: a = {np.sqrt(coef[0]):.3f} m, b = {np.sqrt(coef[1]):.4f} per m")
    pd.DataFrame(
        [dict(sigma_rms=sigma_rms, fit_a=np.sqrt(coef[0]), fit_b=np.sqrt(coef[1]))]
    ).to_csv(OUT / "sigma.csv", index=False)

    # ---- figure 1: trajectories per L ----
    Ls = sorted(df.L.unique())
    fig, axes = plt.subplots(1, len(Ls), figsize=(5 * len(Ls), 6.2), sharex=True, sharey=True)
    for ax, L in zip(axes, Ls, strict=True):
        for i in df.index[(df.L == L)]:
            t = trajs[i]
            ok = df.use[i]
            ax.plot(
                t[:, 0],
                t[:, 1],
                lw=0.7,
                alpha=0.5 if ok else 0.25,
                color=COLOR,
                ls="-" if ok else ":",
            )
            if ok:
                ax.plot(*t[-1], "o", ms=3, color=COLOR)
        ax.plot([0, TURN_LEG_M, TURN_LEG_M], [0, 0, -L], "k--", lw=1.2)
        ax.plot(TURN_LEG_M, -L, "ks", ms=9, mfc="none", mew=2)
        ax.plot(0, 0, "k^", ms=8)
        ax.set_title(f"曲がった後 L = {L:.0f} m")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].plot([], [], color=COLOR, label="PDR の軌跡")
    axes[0].plot([], [], "k--", label="本当の道順")
    axes[0].plot([], [], "ks", mfc="none", label="本当の席")
    axes[0].legend(fontsize=9, loc="lower left")
    fig.suptitle("校正実験の軌跡(PDR、スタート = 原点・最初は +x 向き)。点 = 終点")
    fig.tight_layout()
    fig.savefig(OUT / "trajectories.png", dpi=130)
    plt.close(fig)

    # ---- figure 2: endpoints around their own centre, with the 1-sd ellipse ----
    fig, axes = plt.subplots(1, len(Ls), figsize=(4.6 * len(Ls), 5), sharex=True, sharey=True)
    for ax, L in zip(axes, Ls, strict=True):
        xy = df[df.use & (df.L == L)][["x", "y"]].to_numpy()
        xy = xy - xy.mean(0)
        ax.plot(xy[:, 0], xy[:, 1], "o", ms=4, color=COLOR, alpha=0.8)
        ellipse(ax, xy, COLOR, lw=1.5)
        r = tab.loc[L]
        ang = np.radians(r.axis_deg)
        ax.annotate(
            "",
            xy=(r.s * np.cos(ang), r.s * np.sin(ang)),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="k", lw=1.5),
        )
        ax.plot(0, 0, "k+", ms=12)
        ax.set_title(f"L = {L:.0f} m:s = {r.s:.2f} m({int(r.n)} 点)", fontsize=10)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("中心からの x (m)")
    axes[0].set_ylabel("中心からの y (m)")
    fig.suptitle(
        "終点を中心(+)からの位置で見た図。楕円 = 1 標準偏差、矢印 = 一番伸びた向き(長さ s)"
    )
    fig.tight_layout()
    fig.savefig(OUT / "endpoints.png", dpi=130)
    plt.close(fig)

    # ---- figure 3: s vs L ----
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(tab.index, tab.s, "o-", color=COLOR, ms=6, lw=1, label="各距離の s")
    ax.axhline(sigma_rms, color="g", ls="--", label=f"σ = 二乗平均 {sigma_rms:.2f} m")
    xs = np.linspace(0, 7, 50)
    ax.plot(
        xs,
        np.sqrt(coef[0] + coef[1] * xs**2),
        color="gray",
        ls=":",
        label=f"√(a² + (bL)²)  a = {np.sqrt(coef[0]):.2f}, b = {np.sqrt(coef[1]):.3f}",
    )
    ax.set_xlabel("曲がった後に歩いた距離 L (m)")
    ax.set_ylabel("広がり s (m)")
    ax.set_xlim(0, 7)
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("1 席の広がり s と距離 L")
    fig.tight_layout()
    fig.savefig(OUT / "sigma_vs_L.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
