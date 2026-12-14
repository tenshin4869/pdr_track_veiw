"""Step 3w: anchor clustering by DBSCAN (adopted) vs HDBSCAN, through to the seat count.

Question (user, 2026-12-03): HDBSCAN needs no single radius eps, so it might gather both the
dense early corners and the sparser late corners. Everything except the clustering call is the
same as the adopted pipeline (draft §6.3-§6.6, research_overview.md §4-§5):
re-anchoring -> anchor sequences -> representatives + classification -> seat points ->
seat count (scripts/06za_seat_count.py run_env).

Variants (all with min_samples 15; HDBSCAN min_cluster_size = 20 = the anchor adoption
threshold, so no new value is introduced):
  DBSCAN          eps 0.5 m + split (adopted)
  HDBSCAN-eom     + split / no split
  HDBSCAN-leaf    + split / no split
Plus one pass on the uncorrected positions (no re-anchoring, no split) for DBSCAN / HDBSCAN,
to see whether HDBSCAN alone finds the late corners.

Labels are used only for evaluation: purity uses the reference seat groups = routes that
share their modal anchor sequence under the adopted DBSCAN run (name-free partition of routes).

Usage: uv run python scripts/03w_hdbscan_compare.py
Outputs (git-ignored): outputs/03_anchors/hdbscan/
  metrics.csv, anchors.csv, env{e}_anchors.png, onepass.png, seat_counts.png
"""

import importlib.util
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, _cluster, extract_anchors_reanchored
from seatcount.experiment import all_turns, cache_for_mode, pdr_cache
from seatcount.layout import configure_style, draw_layout
from seatcount.seats import seat_point
from seatcount.sequences import (
    ClassifyConfig,
    RepresentativeConfig,
    classify,
    extract_representatives,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "03_anchors" / "hdbscan"
GUIDE = {1: "指示なし", 2: "指示あり"}
BASE = AnchorConfig()
VARIANTS = {
    "DBSCAN(採用)": BASE,
    "HDBSCAN-eom+分割": replace(BASE, cluster_method="hdbscan"),
    "HDBSCAN-eom 分割なし": replace(BASE, cluster_method="hdbscan", split=False),
    "HDBSCAN-leaf+分割": replace(BASE, cluster_method="hdbscan", hdbscan_selection="leaf"),
    "HDBSCAN-leaf 分割なし": replace(
        BASE, cluster_method="hdbscan", hdbscan_selection="leaf", split=False
    ),
}
ANCHOR_COLS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#882255"]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SC = load("06za_seat_count")


def sequences(turns: pd.DataFrame, inv: pd.DataFrame, cache: dict) -> pd.DataFrame:
    """Anchor sequence and terminal length per trajectory (as scripts/04_passage.py)."""
    by_tid = dict(tuple(turns.groupby("trial_id")))
    rows = []
    for r in inv.itertuples():
        tr = cache["trials"][r.trial_id]
        xy = tr["steps"].iloc[: tr["end_step_index"] + 2][["x", "y"]].to_numpy()
        s_end = float(np.hypot(*np.diff(xy, axis=0).T).sum())
        g = by_tid.get(r.trial_id, turns.iloc[:0])
        ev = []
        for x in g.sort_values("t_mid").itertuples():
            if x.anchor_id and (not ev or ev[-1][1] != x.anchor_id):
                ev.append((x.t_mid, x.anchor_id, x.s))
        rows.append(
            dict(
                trial_id=r.trial_id,
                route=r.route,
                seat=r.seat,
                seq=tuple(e[1] for e in ev),
                term_m=s_end - (ev[-1][2] if ev else 0.0),
            )
        )
    return pd.DataFrame(rows)


def seat_points(cls: pd.DataFrame, turns, anchors, cache) -> pd.DataFrame:
    """Seat point of every classified trajectory (as scripts/06_seats.py)."""
    c = {a.anchor_id: complex(a.x, a.y) for a in anchors.itertuples()}
    by_tid = dict(tuple(turns[turns.anchor_id != ""].sort_values("t_mid").groupby("trial_id")))
    rows = []
    for r in cls.itertuples():
        g = by_tid[r.trial_id]
        pins = [(x.t_mid, complex(x.x, x.y), c[x.anchor_id]) for x in g.itertuples()]
        tr = cache["trials"][r.trial_id]
        p = seat_point(tr["steps"].iloc[: tr["end_step_index"] + 2], pins)
        rows.append(dict(trial_id=r.trial_id, route=r.route_cls, seat=r.seat, px=p[0], py=p[1]))
    return pd.DataFrame(rows)


def name(seq) -> str:
    return " → ".join(seq) if seq else "(空)"


def run(env, t0, inv, cache, cfg, ref_group):
    anchors, turns = extract_anchors_reanchored(t0, cfg)
    seq = sequences(turns, inv, cache)
    modal = seq.groupby("route").seq.agg(lambda s: s.value_counts().index[0])
    consistency = float(
        seq.groupby("route").seq.agg(lambda s: s.value_counts().iloc[0] / len(s)).mean()
    )
    rep_tab = extract_representatives(list(seq.seq), RepresentativeConfig())
    reps = list(rep_tab.seq[rep_tab.representative])
    c = classify(seq[["trial_id", "seq", "term_m"]], reps, ClassifyConfig())
    seq["cls"] = c.cls.to_numpy()
    done = seq[seq.cls.notna()].copy()
    done["route_cls"] = done.cls.apply(name)
    done["ref"] = done.route.map(ref_group) if ref_group is not None else 0
    purity = float(
        np.mean([m.ref.value_counts(normalize=True).iloc[0] for _, m in done.groupby("route_cls")])
    )
    pts = seat_points(done, turns, anchors, cache)
    routes, shares, out, _res, _b, missed = SC.run_env(pts, SC.CFG)
    by_type = routes.groupby("seat_type").k.sum().to_dict()
    for _, s in shares.iterrows():  # a share removes one seat of its type
        t = routes.set_index("route").seat_type[s.route_a]
        by_type[t] -= 1
    metrics = dict(
        environment=env,
        n_anchors=len(anchors),
        n_iter=int(turns.n_iter.iloc[0]),
        converged=int(turns.n_iter.iloc[0]) < cfg.max_iter,
        coverage=float((turns.anchor_id != "").mean()),
        route_consistency=consistency,
        n_reps=len(reps),
        adoption=len(done) / len(seq),
        purity=purity,
        k_correct=int((routes.k == routes.k_true).sum()),
        n_routes=len(routes),
        shares=len(shares),
        shares_correct=int(shares.correct.sum()) if len(shares) else 0,
        counter=int(by_type.get("counter", 0)),
        table=int(by_type.get("table", 0)),
        total=int(out.seat_id.nunique()),
        anchors=" ".join(
            f"{a.anchor_id}({a.n_trajectories})"
            for a in anchors.sort_values("anchor_id").itertuples()
        ),
    )
    return metrics, anchors, turns, modal


def draw_anchor_panel(ax, turns, anchors, xcol, ycol, title):
    draw_layout(ax)
    ids = list(anchors.anchor_id)
    off = turns[turns.anchor_id == ""]
    ax.scatter(off[xcol], off[ycol], s=4, c="#bbbbbb", alpha=0.5, zorder=2)
    for i, a in enumerate(ids):
        m = turns[turns.anchor_id == a]
        col = ANCHOR_COLS[i % len(ANCHOR_COLS)]
        ax.scatter(m[xcol], m[ycol], s=6, color=col, alpha=0.55, zorder=3)
        row = anchors[anchors.anchor_id == a].iloc[0]
        ax.scatter(row.x, row.y, s=260, marker="*", color=col, edgecolors="k", zorder=7)
        ax.annotate(
            f"{a}({row.n_trajectories})",
            (row.x, row.y),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            weight="bold",
            zorder=8,
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.5),
        )
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-2.5, 5.8)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns_all = all_turns(cache, TurnConfig())
    rows, anchor_rows = [], []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        ref_group, results = None, {}
        for vname, cfg in VARIANTS.items():
            m, anchors, turns, modal = run(env, t0, inv, cache, cfg, ref_group)
            if ref_group is None:  # adopted DBSCAN run defines the reference seat groups
                ids = {s: i for i, s in enumerate(dict.fromkeys(modal.values))}
                ref_group = {r: ids[s] for r, s in modal.items()}
                m, anchors, turns, modal = run(env, t0, inv, cache, cfg, ref_group)
            rows.append(dict(variant=vname, **m))
            anchor_rows.append(anchors.assign(environment=env, variant=vname))
            results[vname] = (anchors, turns, m)
            print(f"env{env} {vname}: {m}")
        fig, axes = plt.subplots(2, 3, figsize=(19, 12))
        for ax, (vname, (anchors, turns, m)) in zip(axes.flat, results.items(), strict=False):
            draw_anchor_panel(
                ax,
                turns,
                anchors,
                "ax",
                "ay",
                f"{vname}\n代表点 {m['n_anchors']} 個・{m['n_iter']} 回"
                f"{'で収束' if m['converged'] else 'で打ち切り'}・"
                f"席数 {m['counter']}+{m['table']}={m['total']}(正解 8)",
            )
        axes.flat[-1].axis("off")
        axes.flat[-1].text(
            0.02,
            0.95,
            "点 = 補正後の曲がり点(色 = 代表点、灰 = どの代表点にも入らない)\n"
            "★ = 代表点(括弧内 = 軌跡の本数)\n背景の家具・席番号は確認用",
            transform=axes.flat[-1].transAxes,
            va="top",
            fontsize=11,
        )
        fig.suptitle(f"環境{env}({GUIDE[env]}):クラスタリング手法ごとの代表点", fontsize=15)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_anchors.png", dpi=80)
        plt.close(fig)

    # one pass on uncorrected positions: does HDBSCAN alone find the late corners?
    fig, axes = plt.subplots(2, 3, figsize=(19, 12))
    one = {
        "DBSCAN(eps 0.5 m)": replace(BASE, split=False),
        "HDBSCAN-eom": replace(BASE, split=False, cluster_method="hdbscan"),
        "HDBSCAN-leaf": replace(
            BASE, split=False, cluster_method="hdbscan", hdbscan_selection="leaf"
        ),
    }
    for row, env in zip(axes, (1, 2), strict=True):
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        for ax, (vname, cfg) in zip(row, one.items(), strict=True):
            a, lab = _cluster(t0, t0[["x", "y"]].to_numpy(), cfg)
            draw_anchor_panel(
                ax,
                t0.assign(anchor_id=lab),
                a,
                "x",
                "y",
                f"環境{env}({GUIDE[env]}) {vname}:代表点 {len(a)} 個",
            )
    fig.suptitle("補正なし(生の座標で 1 回だけクラスタリング)", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "onepass.png", dpi=80)
    plt.close(fig)

    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(anchor_rows).to_csv(OUT / "anchors.csv", index=False, encoding="utf-8-sig")

    # summary figure: seat counts and classification per variant
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    names = list(VARIANTS)
    x = np.arange(len(names))
    for env, dx, col in ((1, -0.2, "#0072B2"), (2, 0.2, "#D55E00")):
        d = met[met.environment == env].set_index("variant").loc[names]
        axes[0].bar(x + dx, d.total, 0.4, color=col, label=f"環境{env}({GUIDE[env]})")
        axes[1].bar(x + dx, d.k_correct, 0.4, color=col)
        axes[2].bar(x + dx, d.purity * d.adoption, 0.4, color=col)
        for i, v in enumerate(d.total):
            axes[0].text(x[i] + dx, v + 0.1, str(v), ha="center", fontsize=9)
    axes[0].axhline(8, color="k", ls="--", lw=1)
    axes[0].set_title("全体の席数(破線 = 正解 8)")
    axes[1].set_title("経路ごとの k が正しい数")
    axes[2].set_title("採用率 × 純度(正しく分類できた割合の目安)")
    for ax in axes:
        ax.set_xticks(x, [n.replace(" ", "\n").replace("+", "\n+") for n in names], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "seat_counts.png", dpi=90)
    plt.close(fig)
    cols = ["variant", "environment", "n_anchors", "n_iter", "coverage", "route_consistency"]
    cols += ["n_reps", "adoption", "purity", "k_correct", "shares_correct", "shares"]
    cols += ["counter", "table", "total"]
    print(met[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
