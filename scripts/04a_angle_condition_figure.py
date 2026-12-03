"""Step 4a: explain the angle condition of anchor passage (draft §6.4) with figures.

Angle condition: dtheta = wrap(mean heading over the distance d after leaving the circle of
radius r around the anchor - mean heading over the distance d before entering it). A right-turn
anchor needs dtheta < -threshold, a left-turn anchor dtheta > +threshold.
Tentative values for explanation only (draft §6.4 leaves r, d and the threshold open).

Figures (git-ignored, outputs/04_passage/):
  angle_condition_schematic.png - how dtheta is measured, and four typical cases
  angle_condition_real.png      - real env-1 trajectories whose Step-3 sequence misses an anchor
Usage: uv run python scripts/04a_angle_condition_figure.py
Needs outputs/03_anchors/route8/{turns,anchors,aligned_trajectories}.csv (scripts/03_anchors.py).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "04_passage"
R_M, D_M, THR_DEG = 1.0, 1.0, 30.0  # tentative (draft §6.4 【要確認】), explanation only
C_IN, C_OUT, C_REG = "#0072B2", "#D55E00", "#7b3fa0"


def densify(xy: np.ndarray, step: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Resample a polyline every ``step`` m; returns (points, distance along the path)."""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    ss = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])]), ss


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def angle_condition(xy: np.ndarray, centre, r=R_M, d=D_M):
    """Entry/exit of the first pass through the circle and the mean headings before/after."""
    p, s = densify(xy)
    inside = np.hypot(*(p - centre).T) < r
    if not inside.any():
        return None
    i0 = int(np.argmax(inside))
    i1 = i0 + int(np.argmax(~inside[i0:])) if (~inside[i0:]).any() else len(p) - 1
    head = np.arctan2(*np.diff(p, axis=0).T[::-1])  # direction of each small step

    def mean_dir(lo, hi):
        m = (s[:-1] >= lo) & (s[:-1] < hi)
        return float(np.angle(np.exp(1j * head[m]).mean())) if m.any() else np.nan

    th_in = mean_dir(s[i0] - d, s[i0])
    th_out = mean_dir(s[i1], s[i1] + d)
    return dict(
        p=p,
        s=s,
        head=head,
        i0=i0,
        i1=i1,
        th_in=th_in,
        th_out=th_out,
        dtheta=float(wrap(th_out - th_in)),
    )


def draw_case(ax, xy, centre, title, direction="R", legend=False, arrows=True):
    """Map view: path, circle, before/after segments and their mean directions."""
    res = angle_condition(xy, centre)
    p, s, i0, i1 = res["p"], res["s"], res["i0"], res["i1"]
    ax.add_patch(Circle(centre, R_M, fc=C_REG, alpha=0.08, ec=C_REG, ls="--", lw=1.5))
    ax.plot(p[:, 0], p[:, 1], c="#666", lw=1.5, label="軌跡")
    bef = (s >= s[i0] - D_M) & (s <= s[i0])
    aft = (s >= s[i1]) & (s <= s[i1] + D_M)
    ax.plot(p[bef, 0], p[bef, 1], c=C_IN, lw=5, alpha=0.8, label=f"入る直前の {D_M:g} m")
    ax.plot(p[aft, 0], p[aft, 1], c=C_OUT, lw=5, alpha=0.8, label=f"出た直後の {D_M:g} m")
    ax.scatter(
        *centre,
        s=260,
        marker="*",
        c=C_OUT if direction == "R" else C_IN,
        edgecolors="k",
        zorder=6,
        label=f"{'右折' if direction == 'R' else '左折'}アンカー",
    )
    ax.scatter(*p[i0], s=50, c="k", zorder=7)
    ax.scatter(*p[i1], s=50, c="k", marker="s", zorder=7)
    if arrows:
        for th, at, c in (
            (res["th_in"], p[bef].mean(0), C_IN),
            (res["th_out"], p[aft].mean(0), C_OUT),
        ):
            ax.annotate(
                "",
                xy=at + 0.7 * np.array([np.cos(th), np.sin(th)]),
                xytext=at,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5, mutation_scale=22),
            )
    dth = np.degrees(res["dtheta"])
    ok = dth < -THR_DEG if direction == "R" else dth > THR_DEG
    ax.set_title(
        f"{title}\nΔθ = {dth:+.0f}° → {'通過' if ok else '通過しない'}",
        loc="left",
        fontsize=12,
        color="#1f7a4d" if ok else "#a3342a",
    )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if legend:
        ax.legend(loc="lower left", fontsize=9)
    return res


def arc_path(radius, turn_deg, wobble=0.0, ds=0.01):
    """Path from a heading profile: 3 m east, turn by ``turn_deg`` (negative = right) along an
    arc of ``radius``, 3 m straight. ``wobble``: heading swings (deg) in the middle 2 m that
    cancel out. Returns (points, anchor centre = middle of the turn)."""
    th = np.radians(turn_deg)
    arc_len = max(radius * abs(th), 0.0)
    total = 6.0 + arc_len
    s = np.arange(0, total, ds)
    h = np.clip((s - 3.0) / arc_len, 0, 1) * th if arc_len > 0 else np.zeros_like(s)
    if wobble:
        mid = (s > 2.0) & (s < 4.0)
        h = h + np.radians(wobble) * np.sin((s - 2.0) * 2 * np.pi / 0.5) * mid
    xy = np.column_stack([np.cumsum(np.cos(h)) * ds, np.cumsum(np.sin(h)) * ds])
    k = int(np.searchsorted(s, 3.0 + arc_len / 2))
    xy -= xy[k]  # middle of the turn at the origin
    return xy


def schematic() -> None:
    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0, :2])
    xy = arc_path(0.9, -90)
    centre = np.array([0.0, 0.0])
    res = draw_case(ax, xy, centre, "Δθ の測り方(右折アンカーの例)", legend=True)
    p, i0, i1 = res["p"], res["i0"], res["i1"]
    ax.annotate(
        "入る点",
        p[i0],
        xytext=(-40, 25),
        textcoords="offset points",
        fontsize=12,
        arrowprops=dict(arrowstyle="->"),
    )
    ax.annotate(
        "出る点",
        p[i1],
        xytext=(30, 10),
        textcoords="offset points",
        fontsize=12,
        arrowprops=dict(arrowstyle="->"),
    )
    ax.annotate(
        f"半径 r = {R_M:g} m の領域",
        centre + [R_M * 0.7, R_M * 0.7],
        xytext=(30, 30),
        textcoords="offset points",
        fontsize=12,
        color=C_REG,
        arrowprops=dict(arrowstyle="->", color=C_REG),
    )
    ax.text(
        -3.0,
        -2.6,
        "θ_in:青い区間の平均の向き(東 = 0°)\nθ_out:橙の区間の平均の向き(南 = −90°)\n"
        "Δθ = θ_out − θ_in(−180°〜180° に直す)",
        fontsize=12,
    )
    ax.set_xlim(-3.9, 2.6)
    ax.set_ylim(-3.9, 1.6)

    ax = fig.add_subplot(gs[0, 2:])
    s, head = res["s"][:-1], np.degrees(res["head"])
    ax.plot(s, head, c="#666", lw=2, label="その瞬間の向き")
    s0, s1 = res["s"][i0], res["s"][i1]
    ax.axvspan(s0, s1, color=C_REG, alpha=0.1, label="領域の中")
    ax.axvspan(s0 - D_M, s0, color=C_IN, alpha=0.15)
    ax.axvspan(s1, s1 + D_M, color=C_OUT, alpha=0.15)
    ax.hlines(np.degrees(res["th_in"]), s0 - D_M, s0, colors=C_IN, lw=4, label="θ_in(入る前の平均)")
    ax.hlines(
        np.degrees(res["th_out"]), s1, s1 + D_M, colors=C_OUT, lw=4, label="θ_out(出た後の平均)"
    )
    ax.annotate(
        "",
        xy=(s1 + 0.2, np.degrees(res["th_out"])),
        xytext=(s1 + 0.2, np.degrees(res["th_in"])),
        arrowprops=dict(arrowstyle="<->", lw=2),
    )
    ax.text(
        s1 + 0.3,
        np.degrees(res["th_in"] + res["dtheta"] / 2),
        f"Δθ = {np.degrees(res['dtheta']):+.0f}°",
        fontsize=14,
    )
    ax.axhline(0, c="k", lw=0.5)
    ax.set_xlabel("歩いた距離 [m]")
    ax.set_ylabel("向き [°](反時計回りが正)")
    ax.set_title(
        "向きの変化で見ると:途中の曲がり方は見ず、前後の平均の差だけを見る", loc="left", fontsize=12
    )
    ax.legend(loc="lower left", fontsize=10)

    cases = [
        ("① 鋭く右折", arc_path(0.25, -90), "R"),
        ("② ゆっくり大回りで右折", arc_path(1.6, -90), "R"),
        ("③ まっすぐ通り過ぎる", arc_path(0, 0), "R"),
        ("④ 中でふらつくが、向きは変わらない", arc_path(0, 0, wobble=35), "R"),
    ]
    for k, (name, path, d) in enumerate(cases):
        ax = fig.add_subplot(gs[1, k])
        draw_case(ax, path, np.zeros(2), name, d)
        ax.set_xlim(-3.9, 3.9)
        ax.set_ylim(-3.9, 1.6)
    fig.suptitle(
        f"角度条件:右折アンカーなら Δθ < −{THR_DEG:g}°、左折アンカーなら Δθ > +{THR_DEG:g}° で通過"
        f"(r = {R_M:g} m、d = {D_M:g} m、しきい値 {THR_DEG:g}° は説明用の仮の値)",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(OUT / "angle_condition_schematic.png", dpi=80, bbox_inches="tight")


def real_examples() -> None:
    """Env-1 trajectories whose Step-3 sequence misses an anchor of their route's modal sequence
    although the (Step-3 aligned) trajectory goes through its circle. Labels: explanation only."""
    turns = pd.read_csv(SRC / "turns.csv", keep_default_na=False)
    anchors = pd.read_csv(SRC / "anchors.csv")
    trajs = pd.read_csv(SRC / "aligned_trajectories.csv")
    t = turns[turns.environment == 1]
    a = anchors[anchors.environment == 1].set_index("anchor_id")
    seq = (
        t[t.anchor_id != ""]
        .sort_values(["trial_id", "t_mid"])
        .groupby("trial_id")
        .anchor_id.apply(list)
    )
    inv = t[["trial_id", "route"]].drop_duplicates().set_index("trial_id")
    inv["seq"] = [seq.get(tid, []) for tid in inv.index]
    picks = []
    for route, want in ((2, "R1"), (8, "R3")):
        best = None
        for tid in inv.index[(inv.route == route) & inv.seq.apply(lambda v, w=want: w not in v)]:
            xy = trajs.loc[trajs.trial_id == tid, ["ax", "ay"]].to_numpy()
            res = angle_condition(xy, a.loc[want, ["x", "y"]].to_numpy(float))
            if res is None or np.isnan(res["dtheta"]):
                continue
            if best is None or res["dtheta"] < best[2]["dtheta"]:
                best = (tid, want, res)
        picks.append(best)
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    for ax, (tid, want, _) in zip(axes, picks, strict=True):
        xy = trajs.loc[trajs.trial_id == tid, ["ax", "ay"]].to_numpy()
        centre = a.loc[want, ["x", "y"]].to_numpy(float)
        draw_layout(ax)
        res = draw_case(ax, xy, centre, "", "R", legend=True, arrows=True)
        ax.set_xticks(range(0, 9))
        ax.set_yticks(range(-1, 6))
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 5)
        dth = np.degrees(res["dtheta"])
        route = inv.route[tid]
        verdict = (
            "通過と判定できる(今の系列の欠落を取り戻せる)"
            if dth < -THR_DEG
            else "通過しない(前後で向きがほとんど変わらず、曲がらずに斜めに抜けている)"
        )
        ax.set_title(
            f"環境1・ルート{route}・{tid}\n今の系列:{' '.join(inv.seq[tid]) or '(なし)'}"
            f"({want} が抜けている)\n角度条件:{want} の領域で Δθ = {dth:+.0f}° → {verdict}",
            loc="left",
            fontsize=12,
            color="#1f7a4d" if dth < -THR_DEG else "#a3342a",
        )
    fig.tight_layout()
    fig.savefig(OUT / "angle_condition_real.png", dpi=80, bbox_inches="tight")
    for tid, want, res in picks:
        print(tid, want, round(np.degrees(res["dtheta"]), 1))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    schematic()
    real_examples()


if __name__ == "__main__":
    main()
