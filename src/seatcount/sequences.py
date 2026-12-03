"""Representative sequences (draft §6.5) and classification by weighted edit distance (§6.6).

A sequence is a tuple of anchor ids in passing order, e.g. ("L1", "R1", "L2").
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson


@dataclass(frozen=True)
class RepresentativeConfig:
    # Tentative values (draft §6.5 【要確認】 n_min, alpha; p set empirically for now).
    n_min: int = 10  # a sequence without a parent needs at least this many trajectories
    alpha: float = 0.01  # significance level of the Poisson test
    # Probability that one trajectory of the parent shows this one-operation change.
    p_del: float = 0.10  # one anchor of the parent missed
    p_ins: float = 0.05  # one extra anchor
    p_sub: float = 0.03  # one anchor replaced by another


def one_edit(parent: tuple, s: tuple) -> str | None:
    """ "del" / "ins" / "sub" if ``s`` is ``parent`` changed by exactly one operation."""
    n, m = len(parent), len(s)
    if m == n - 1:
        return "del" if any(parent[:i] + parent[i + 1 :] == s for i in range(n)) else None
    if m == n + 1:
        return "ins" if any(s[:i] + s[i + 1 :] == parent for i in range(m)) else None
    if m == n and sum(a != b for a, b in zip(parent, s, strict=True)) == 1:
        return "sub"
    return None


def extract_representatives(seqs: list[tuple], cfg: RepresentativeConfig | None = None):
    """Representative sequences by the expected number of error-derived copies (draft §6.5).

    In decreasing order of count: the first is representative; a sequence with representative
    parents (one edit away) is representative if its count is significantly larger than
    mu = sum(n_parent * p(op)) (Poisson, P(X >= n) < alpha); without a parent it needs n_min.
    Empty sequences are ignored. Returns one row per distinct sequence.
    """
    cfg = cfg or RepresentativeConfig()
    p_op = {"del": cfg.p_del, "ins": cfg.p_ins, "sub": cfg.p_sub}
    counts = pd.Series([s for s in seqs if len(s)]).value_counts()
    reps: dict[tuple, int] = {}
    rows = []
    for s, n in counts.items():
        parents = {r: one_edit(r, s) for r in reps}
        parents = {r: op for r, op in parents.items() if op}
        if not reps:
            ok, mu, pval, why = True, np.nan, np.nan, "最頻"
        elif not parents:
            ok, mu, pval = n >= cfg.n_min, np.nan, np.nan
            why = f"親なし・{n} 本 {'≥' if ok else '<'} n_min {cfg.n_min}"
        else:
            mu = float(sum(reps[r] * p_op[op] for r, op in parents.items()))
            pval = float(poisson.sf(n - 1, mu))
            ok = pval < cfg.alpha
            why = f"親あり・期待 {mu:.1f} 本に対し {n} 本(p = {pval:.3g})"
        if ok:
            reps[s] = int(n)
        rows.append(
            dict(
                seq=s,
                n=int(n),
                parents=" / ".join(f"{' '.join(r)}({op})" for r, op in parents.items()),
                mu=mu,
                p_value=pval,
                representative=ok,
                reason=why,
            )
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ClassifyConfig:
    # Tentative costs and thresholds (draft §6.6: set empirically, then from labelled errors).
    c_del: float = 1.0  # an anchor of the representative missing in the observation (frequent)
    c_ins: float = 1.5  # an extra anchor in the observation
    c_sub_lr: float = 4.0  # right <-> left confusion (rare)
    # Same-direction substitution removed (user, 2026-12-01): used by 1 of 665 trajectories
    # and changed no classification (docs/notes/edit_distance_substitution.md). A different anchor
    # of the same direction is now delete + insert. Revisit if anchors lie close together.
    tau0: float = 1.0  # tau(n) = tau0 + tau1 * n, n = length of the observed sequence
    tau1: float = 0.5
    delta: float = 0.5  # margin d(2) - d(1)
    term_k: float = 3.0  # terminal length within median +- k * robust sd of the class
    term_min_sd_m: float = 0.5  # floor of that robust sd
    term_min_n: int = 5  # fewer exact members -> terminal condition not applied


def weighted_edit_distance(rep: tuple, obs: tuple, cfg: ClassifyConfig | None = None) -> float:
    """D(m, n) of draft §6.6 between representative ``rep`` and observation ``obs``.
    Substitution only between left and right turns; two different anchors of the same
    direction cannot be substituted (delete + insert instead)."""
    cfg = cfg or ClassifyConfig()

    def sub(a, b):
        if a == b:
            return 0.0
        if a[0] != b[0]:  # anchor ids start with the direction letter
            return cfg.c_sub_lr
        return np.inf

    m, n = len(rep), len(obs)
    d = np.zeros((m + 1, n + 1))
    d[:, 0] = np.arange(m + 1) * cfg.c_del
    d[0, :] = np.arange(n + 1) * cfg.c_ins
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i, j] = min(
                d[i - 1, j] + cfg.c_del,
                d[i, j - 1] + cfg.c_ins,
                d[i - 1, j - 1] + sub(rep[i - 1], obs[j - 1]),
            )
    return float(d[m, n])


def classify(
    obs: pd.DataFrame, reps: list[tuple], cfg: ClassifyConfig | None = None
) -> pd.DataFrame:
    """Classify each observed sequence to its nearest representative (draft §6.6 rules).

    ``obs``: trial_id, seq (tuple), term_m (walked after the last anchor passage).
    Classified only if d(1) <= tau(n), d(2) - d(1) >= delta and the terminal length is close
    to the class's typical value. Also returns the exact-match baseline (§6.8).
    """
    cfg = cfg or ClassifyConfig()
    ref = {}
    for r in reps:
        tl = obs.term_m[obs.seq.apply(lambda s, r=r: s == r)].to_numpy()
        if len(tl) >= cfg.term_min_n:
            mad = 1.4826 * np.median(np.abs(tl - np.median(tl)))
            ref[r] = (float(np.median(tl)), max(float(mad), cfg.term_min_sd_m))
    rows = []
    for o in obs.itertuples():
        d = sorted(
            ((weighted_edit_distance(r, o.seq, cfg), r) for r in reps),
            key=lambda x: x[0],
        )
        d1, best = d[0]
        d2 = d[1][0] if len(d) > 1 else np.inf
        tau = cfg.tau0 + cfg.tau1 * len(o.seq)
        ok_dist, ok_margin = d1 <= tau, d2 - d1 >= cfg.delta
        med, sd = ref.get(best, (np.nan, np.nan))
        ok_term = bool(np.isnan(med) or abs(o.term_m - med) <= cfg.term_k * sd)
        why = []
        if not len(o.seq):
            why.append("系列が空")
        if not ok_dist:
            why.append("距離")
        if not ok_margin:
            why.append("曖昧")
        if not ok_term:
            why.append("終端長")
        rows.append(
            dict(
                trial_id=o.trial_id,
                cls=best if not why else None,
                nearest=best,
                d1=d1,
                d2=d2,
                tau=tau,
                fail=" ".join(why),
                exact=o.seq if o.seq in reps else None,
            )
        )
    return pd.DataFrame(rows)
