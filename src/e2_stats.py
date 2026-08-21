"""
E2-stats -- descriptive statistics and significance testing for the equal-budget
comparison. Friedman test across the six configurations (blocked by seed), then
Wilcoxon signed-rank post-hoc tests of the federated engine against each
constituent algorithm with Holm correction and Vargha-Delaney A12 effect size.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

OUT = "../results"
d = json.load(open(f"{OUT}/e2_runs.json"))
df = pd.DataFrame(d["rows"])
CONFIGS = d["configs"]
REF = "SCI-Federated"
METRICS = [("hv", "max"), ("igdplus", "min"), ("igd", "min"), ("coverage", "max")]


def a12(a, b):
    """Vargha-Delaney A12: P(a > b) + 0.5 P(a = b)."""
    m, n = len(a), len(b)
    r = stats.rankdata(np.concatenate([a, b]))
    return (r[:m].sum() / m - (m + 1) / 2) / n


def holm(pvals):
    order = np.argsort(pvals)
    k = len(pvals)
    adj = np.empty(k)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (k - i) * pvals[idx])
        adj[idx] = min(1.0, run)
    return adj


lines, records = [], []
for ck in d["checkpoints"]:
    sub = df[df.evals == ck]
    lines.append(f"\n{'='*104}\nBUDGET = {ck:,} evaluations "
                 f"({100*ck/1048576:.3f} % of the 1,048,576-schedule space)\n{'='*104}")
    piv = {m: sub.pivot(index="seed", columns="config", values=m)[CONFIGS]
           for m, _ in METRICS}

    hdr = f"{'Configuration':16s}" + "".join(f"{m.upper():>22s}" for m, _ in METRICS)
    lines.append(hdr)
    for c in CONFIGS:
        row = f"{c:16s}"
        for m, _ in METRICS:
            v = piv[m][c].values
            row += f"{v.mean():>13.5f}+-{v.std(ddof=1):<8.5f}"
        lines.append(row)

    for m, better in METRICS:
        P = piv[m]
        fr = stats.friedmanchisquare(*[P[c].values for c in CONFIGS])
        lines.append(f"\n  {m.upper()}  Friedman chi2({len(CONFIGS)-1}) = {fr.statistic:.3f}, "
                     f"p = {fr.pvalue:.3e}")
        others = [c for c in CONFIGS if c != REF]
        raw, stat_note = [], []
        for c in others:
            x, y = P[REF].values, P[c].values
            if np.allclose(x, y):
                raw.append(1.0); stat_note.append("identical")
            else:
                raw.append(stats.wilcoxon(x, y, zero_method="wilcox").pvalue)
                stat_note.append("")
        adj = holm(np.array(raw))
        for c, p, pa, note in zip(others, raw, adj, stat_note):
            x, y = P[REF].values, P[c].values
            A = a12(x, y)
            if better == "min":
                A = 1 - A
            verdict = ("=" if pa >= 0.05 else
                       (">" if (x.mean() > y.mean()) == (better == "max") else "<"))
            lines.append(f"     {REF} vs {c:10s} p={p:9.3e} p_holm={pa:9.3e} "
                         f"A12={A:5.3f} -> {REF} {verdict} {c} {note}")
            records.append(dict(evals=ck, metric=m, comparator=c, p_raw=float(p),
                                p_holm=float(pa), a12=float(A), verdict=verdict,
                                ref_mean=float(x.mean()), comp_mean=float(y.mean()),
                                ref_sd=float(x.std(ddof=1)), comp_sd=float(y.std(ddof=1))))

txt = "\n".join(lines)
print(txt)
open(f"{OUT}/e2_stats.txt", "w").write(txt)

summ = (df.groupby(["evals", "config"])
          .agg(hv_mean=("hv", "mean"), hv_sd=("hv", "std"),
               igd_mean=("igd", "mean"), igd_sd=("igd", "std"),
               igdplus_mean=("igdplus", "mean"), igdplus_sd=("igdplus", "std"),
               cov_mean=("coverage", "mean"), cov_sd=("coverage", "std"),
               nd_mean=("n_nondom", "mean"))
          .reset_index())
summ.to_csv(f"{OUT}/e2_summary.csv", index=False)
pd.DataFrame(records).to_csv(f"{OUT}/e2_tests.csv", index=False)

rt = pd.Series({k.split("|")[0]: v for k, v in d["runtimes"].items()})
rt = pd.DataFrame([{"config": k.split("|")[0], "seconds": v}
                   for k, v in d["runtimes"].items()])
print("\nMedian wall-clock seconds per run (budget "
      f"{d['budget']:,} evaluations):")
print(rt.groupby("config").seconds.agg(["median", "min", "max"]).round(2).to_string())
rt.groupby("config").seconds.agg(["median", "min", "max"]).round(3).to_csv(f"{OUT}/e2_runtime.csv")

contrib = pd.DataFrame(d["contributions"]).T
print("\nFederated per-island contribution to the final archive "
      "(distinct schedules, first discovery), mean over 30 seeds:")
print(contrib.mean().round(2).to_string())
print("mean archive size:", round(contrib.sum(axis=1).mean(), 2),
      "| min", int(contrib.sum(axis=1).min()), "| max", int(contrib.sum(axis=1).max()))
contrib.to_csv(f"{OUT}/e2_contributions.csv")

pi = pd.DataFrame([{"config": k.split("|")[0], **v} for k, v in d["per_island"].items()])
fed = pi[pi.config == "SCI-Federated"].drop(columns="config")
print("\nRealised evaluations per island (federated), mean:")
print(fed.mean().round(1).to_string())
fed.mean().round(1).to_csv(f"{OUT}/e2_island_evals.csv")
print("\nwrote e2_stats.txt / e2_summary.csv / e2_tests.csv / e2_contributions.csv")
