"""Step 4: anchor passage judgment and anchor sequences (draft §6.4), route8 mode.

Three sequences per trajectory (the choice is open, see tasks/todo.md):
  seq3  - Step 3: detected turns that fell into an anchor cluster
  seq4  - passage judgment by position (circle r) and angle (mean heading before/after),
          positions corrected with the anchors already passed, pins on detected turns
  seq4h - hybrid: seq3 plus the passages of seq4 that Step 3 did not have
Terminal length (walked after the last anchor) for each, for the classification (§6.6).
Evaluation (labels only here): the "true" sequence of a route is its most frequent Step-3
sequence (decided 2026-10-07); exact match, missing and extra anchors.
Usage: uv run python scripts/04_passage.py
Needs outputs/03_anchors/route8/{anchors,turns}.csv (scripts/03_anchors.py).
Outputs (git-ignored): outputs/04_passage/{passages,sequences,paths,metrics,metrics_by_route}.csv
"""

from pathlib import Path

import pandas as pd

from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.passage import PassageConfig, judge_passages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "04_passage"
VARIANTS = {"seq3": "Step 3", "seq4": "Step 4(位置+角度)", "seq4h": "Step 4 ハイブリッド"}
SAME_PASS_S = 1.5  # a seq4 passage within this time of a Step-3 turn at the same anchor = same


def errors(seq: tuple, truth: tuple) -> dict:
    return dict(
        exact=seq == truth,
        missing=any(a not in seq for a in truth),
        extra=any(a not in truth for a in seq) or len(seq) > len(set(seq)),
    )


def dedup(events: list[tuple]) -> list[tuple]:
    """(t, anchor, s) sorted by time, without the same anchor twice in a row."""
    out = []
    for e in sorted(events):
        if not out or out[-1][1] != e[1]:
            out.append(e)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = PassageConfig()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    anchors = pd.read_csv(SRC / "anchors.csv")
    turns = pd.read_csv(SRC / "turns.csv", keep_default_na=False)
    by_tid = dict(tuple(turns.groupby("trial_id")))
    inv = cache["inventory"].copy()

    passages, paths, cols = [], [], {f"{v}{x}": [] for v in VARIANTS for x in ("", "_term")}
    for r in inv.itertuples():
        tr = cache["trials"][r.trial_id]
        steps = tr["steps"].iloc[: tr["end_step_index"] + 2]
        t3 = by_tid.get(r.trial_id, turns.iloc[:0])
        p, path = judge_passages(
            steps, anchors[anchors.environment == r.environment], cfg, turns=t3
        )
        passages.append(p.assign(trial_id=r.trial_id, environment=r.environment))
        paths.append(path.iloc[::4].assign(trial_id=r.trial_id, environment=r.environment))
        known = [(x.t_mid, x.anchor_id, x.s) for x in t3.itertuples() if x.anchor_id]
        geo = [(x.t, x.anchor_id, x.s) for x in p.itertuples()]
        extra = [
            g
            for g in geo
            if not any(g[1] == k[1] and abs(g[0] - k[0]) < SAME_PASS_S for k in known)
        ]
        s_end = float(path.s.iloc[-1])
        for v, ev in (("seq3", dedup(known)), ("seq4", geo), ("seq4h", dedup(known + extra))):
            cols[v].append(tuple(e[1] for e in ev))
            cols[f"{v}_term"].append(s_end - (ev[-1][2] if ev else 0.0))
    for c, vals in cols.items():
        inv[c] = vals
    # "true" sequence = most frequent Step-3 sequence of the route (evaluation only)
    truth = inv.groupby(["environment", "route"]).seq3.agg(lambda s: s.value_counts().index[0])
    inv["truth"] = [truth[(e, r)] for e, r in zip(inv.environment, inv.route, strict=True)]

    rows, by_route = [], []
    for env, g in inv.groupby("environment"):
        for v, name in VARIANTS.items():
            e = pd.DataFrame([errors(s, t) for s, t in zip(g[v], g.truth, strict=True)]).mean()
            rows.append(dict(environment=env, sequence=name, **e.round(3).to_dict()))
        for route, h in g.groupby("route"):
            row = dict(environment=env, route=route, n=len(h), truth=" ".join(h.truth.iloc[0]))
            for v in VARIANTS:
                e = pd.DataFrame([errors(s, t) for s, t in zip(h[v], h.truth, strict=True)]).mean()
                row |= {f"{k}_{v}": e[k] for k in ("exact", "missing", "extra")}
            by_route.append(row)
    m, br = pd.DataFrame(rows), pd.DataFrame(by_route)
    pd.concat(passages).to_csv(OUT / "passages.csv", index=False)
    pd.concat(paths).to_csv(OUT / "paths.csv", index=False)
    keep = ["trial_id", "environment", "subject", "route", "seat", "truth"] + list(cols)
    out = inv[keep].copy()
    for c in ["truth", *VARIANTS]:
        out[c] = out[c].apply(" ".join)
    out.to_csv(OUT / "sequences.csv", index=False, encoding="utf-8-sig")
    m.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    br.to_csv(OUT / "metrics_by_route.csv", index=False, encoding="utf-8-sig")
    print(m.to_string(index=False))
    print(br.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
