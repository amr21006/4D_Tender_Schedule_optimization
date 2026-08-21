"""
E3 analysis: hypervolume comparison and pairwise set coverage on the
40-activity corridor instance.

No IGD is computed: the true Pareto front of a 4^40 instance is unknown, and a
reference set built from the algorithms' own output would not be independent.
"""
import json, io, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

A = "../results"

d = json.load(open(f"{A}/e3_runs.json"))
df = pd.DataFrame(d["rows"])
fronts = json.load(open(f"{A}/e3_final_fronts.json"))
CFG = ["SCI-Federated", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA", "NSGA-II"]
LBL = {"SCI-Federated": "Island-model\nensemble"}
lbl = lambda c: LBL.get(c, c)
REF = "SCI-Federated"


def a12(a, b):
    m, n = len(a), len(b)
    r = stats.rankdata(np.concatenate([a, b]))
    return (r[:m].sum() / m - (m + 1) / 2) / n


def holm(p):
    o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (k - i) * p[idx]); adj[idx] = min(1.0, run)
    return adj


def coverage(FA, FB):
    """C(A,B): share of B weakly dominated by at least one member of A."""
    FA, FB = np.asarray(FA), np.asarray(FB)
    if len(FA) == 0 or len(FB) == 0:
        return np.nan
    cov = 0
    for b in FB:
        if np.any(np.all(FA <= b, axis=1)):
            cov += 1
    return cov / len(FB)


lines = []
for ck in d["checkpoints"]:
    s = df[df.evals == ck]
    P = s.pivot(index="seed", columns="config", values="hv")[CFG]
    fr = stats.friedmanchisquare(*[P[c].values for c in CFG])
    lines.append(f"\n{'='*94}\nCORRIDOR INSTANCE, BUDGET = {ck:,} EVALUATIONS\n{'='*94}")
    lines.append(f"{'Configuration':24s}{'HV mean ± SD':>22s}{'|A| mean':>12s}"
                 f"{'vs ensemble':>34s}")
    others = [c for c in CFG if c != REF]
    raw = [stats.wilcoxon(P[REF].values, P[c].values).pvalue for c in others]
    adj = dict(zip(others, holm(np.array(raw))))
    for c in CFG:
        v = P[c].values
        nd = s[s.config == c].n_nondom.mean()
        if c == REF:
            note = "reference"
        else:
            pa = adj[c]; A12 = a12(P[REF].values, v)
            sym = "n.s." if pa >= 0.05 else ("ensemble better" if v.mean() < P[REF].mean()
                                             else "ensemble worse")
            note = f"{sym} (p={pa:.1e}, A12={A12:.2f})"
        lines.append(f"{c:24s}{v.mean():>13.4f} ± {v.std(ddof=1):<7.4f}{nd:>11.1f}"
                     f"{note:>34s}")
    lines.append(f"  Friedman chi2(5) = {fr.statistic:.3f}, p = {fr.pvalue:.3e}")

# ---- pairwise set coverage at the full budget -------------------------------
seeds = sorted(df.seed.unique())
C = pd.DataFrame(np.nan, index=CFG, columns=CFG)
for a in CFG:
    for b in CFG:
        if a == b:
            continue
        vals = [coverage(fronts[f"{a}|{s}"], fronts[f"{b}|{s}"]) for s in seeds]
        C.loc[a, b] = np.nanmean(vals)
lines.append(f"\n{'='*94}\nPAIRWISE SET COVERAGE C(row, column) AT 50,000 EVALUATIONS\n"
             f"(share of the column's front weakly dominated by the row's front, "
             f"mean over {len(seeds)} seeds)\n{'='*94}")
lines.append(C.round(3).to_string())

txt = "\n".join(lines)
print(txt)
open(f"{A}/e3_stats.txt", "w", encoding="utf-8").write(txt)
C.round(4).to_csv(f"{A}/e3_coverage.csv")
df.groupby(["evals", "config"]).agg(hv_mean=("hv", "mean"), hv_sd=("hv", "std"),
                                    nd_mean=("n_nondom", "mean")).reset_index() \
  .to_csv(f"{A}/e3_summary.csv", index=False)

# =============================================================== FIGURE 5 ===

# Figure generation is intentionally excluded from this release: the
# repository reproduces the reported statistics, not the display items.
