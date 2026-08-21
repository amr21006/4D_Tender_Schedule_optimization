"""
E4b -- Does the half-quadratic consensus ever change the selected schedule?

Under the CRITIC weights all five MCDM methods agree, so the consensus is not
discriminating for that particular weight vector. This experiment quantifies how
often the methods disagree, and how often the consensus selection differs from
each single method, over 2,000 weight vectors drawn uniformly from the simplex
(Dirichlet(1,1,1,1)), plus the equal-weight vector and the CRITIC vector.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from mcdm_lib import (vector_normalise, critic_weights, topsis, vikor,
                      promethee, copras, edas, hq_consensus, METHODS, OBJ)

OUT = "../results"
F_star = np.load(f"{OUT}/true_front_F.npy")
X_star = np.load(f"{OUT}/true_front_X.npy")
Z = vector_normalise(F_star + 1e-9)
w_critic, _, _ = critic_weights(Z)

rng = np.random.default_rng(20260814)
W = rng.dirichlet(np.ones(4), size=2000)
W = np.vstack([w_critic, np.full(4, 0.25), W])
tags = ["CRITIC", "equal"] + [f"dir{i}" for i in range(2000)]

rows = []
disagree = 0
cons_differs = {m: 0 for m in METHODS}
cons_differs_any = 0
sel_counter = {}
tau_acc = []

for w, tag in zip(W, tags):
    R = np.vstack([topsis(Z, w), vikor(Z, w), promethee(Z, w),
                   copras(Z, w), edas(Z, w)])
    cons, _, _ = hq_consensus(R)
    firsts = [int(np.argmin(R[k])) for k in range(5)]
    cfirst = int(np.argmin(cons))
    if len(set(firsts)) > 1:
        disagree += 1
    diffs = [m for k, m in enumerate(METHODS) if firsts[k] != cfirst]
    for m in diffs:
        cons_differs[m] += 1
    if diffs:
        cons_differs_any += 1
    sel_counter[cfirst] = sel_counter.get(cfirst, 0) + 1
    tau_acc.append(np.mean([stats.kendalltau(R[i], R[j]).statistic
                            for i in range(5) for j in range(i + 1, 5)]))
    rows.append(dict(tag=tag, w=[round(float(v), 4) for v in w],
                     firsts=firsts, consensus_first=cfirst))

n = len(W)
print(f"weight vectors evaluated                  : {n}")
print(f"vectors where the 5 methods disagree on #1: {disagree} ({100*disagree/n:.1f} %)")
print(f"vectors where consensus #1 differs from at least one single method: "
      f"{cons_differs_any} ({100*cons_differs_any/n:.1f} %)")
for m in METHODS:
    print(f"   consensus differs from {m:10s}: {cons_differs[m]:5d} "
          f"({100*cons_differs[m]/n:5.1f} %)")
print(f"mean pairwise Kendall tau between methods : {np.mean(tau_acc):.3f} "
      f"(min {np.min(tau_acc):.3f})")

top = sorted(sel_counter.items(), key=lambda kv: -kv[1])[:8]
print("\nmost frequently consensus-selected schedules:")
for idx, c in top:
    f = F_star[idx]
    print(f"  idx={idx:3d} modes={''.join(map(str,X_star[idx]))} n={c:4d} "
          f"({100*c/n:5.1f}%) cost={f[0]:11,.0f} time={f[1]:5.0f} "
          f"carbon={f[2]:11,.1f} res={f[3]:7.4f}")

json.dump(dict(
    n_weight_vectors=int(n),
    n_disagree=int(disagree), pct_disagree=100 * disagree / n,
    n_consensus_differs_any=int(cons_differs_any),
    pct_consensus_differs_any=100 * cons_differs_any / n,
    consensus_differs_by_method={m: int(v) for m, v in cons_differs.items()},
    pct_consensus_differs_by_method={m: 100 * v / n for m, v in cons_differs.items()},
    mean_pairwise_kendall=float(np.mean(tau_acc)),
    min_pairwise_kendall=float(np.min(tau_acc)),
    critic_weights=[float(v) for v in w_critic],
    top_selected=[dict(index=int(i), modes="".join(map(str, X_star[i])),
                       count=int(c), pct=100 * c / n,
                       F=[float(v) for v in F_star[i]]) for i, c in top],
), open(f"{OUT}/e4b_weight_sensitivity.json", "w"), indent=2)
pd.DataFrame(rows).to_csv(f"{OUT}/e4b_weight_rows.csv", index=False)
print("\nwrote e4b_weight_sensitivity.json")
