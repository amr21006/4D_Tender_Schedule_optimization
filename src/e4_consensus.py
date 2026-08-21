"""
E4 -- CRITIC weighting, the five individual MCDM rankings, and the
half-quadratic consensus, computed on the EXACT enumerated Pareto front.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

import sci_core as sc
from mcdm_lib import (vector_normalise, critic_weights, all_rankings,
                      hq_consensus, METHODS, OBJ)

OUT = "../results"
F_star = np.load(f"{OUT}/true_front_F.npy")
X_star = np.load(f"{OUT}/true_front_X.npy")
F_all = np.load(f"{OUT}/F_all.npy")
POWS = sc.N_MODE ** np.arange(sc.N_ACT - 1, -1, -1)

Z = vector_normalise(F_star + 1e-9)
w, sigma, conflict = critic_weights(Z)
print("CRITIC weights:", dict(zip(OBJ, np.round(w, 4))))
print("  contrast (sd) :", dict(zip(OBJ, np.round(sigma, 5))))
print("  conflict      :", dict(zip(OBJ, np.round(conflict, 4))))

R = all_rankings(Z, w)
cons_rank, R_star, hist = hq_consensus(R)
print(f"HQ solver: {len(hist)} iterations, final max|dR*| = {hist[-1]:.2e}")

df = pd.DataFrame(F_star, columns=OBJ)
df.insert(0, "Schedule", [f"S{i:03d}" for i in range(len(F_star))])
df["Modes"] = ["".join(map(str, x)) for x in X_star]
for k, m in enumerate(METHODS):
    df[f"R_{m}"] = R[k]
df["R_HQ_consensus"] = cons_rank
df["HQ_score"] = np.round(R_star, 4)
df = df.sort_values("R_HQ_consensus").reset_index(drop=True)
df.to_csv(f"{OUT}/e4_consensus_full.csv", index=False)

top1 = {m: int(np.argmin(R[k])) for k, m in enumerate(METHODS)}
top1["HQ consensus"] = int(np.argmin(cons_rank))
print("\nRank-1 schedule index by method:", top1)
print("Distinct rank-1 selections:", len(set(top1.values())))
for m, i in top1.items():
    f = F_star[i]
    print(f"  {m:14s} idx={i:3d} modes={''.join(map(str,X_star[i]))} "
          f"cost={f[0]:11,.0f} time={f[1]:5.0f} carbon={f[2]:11,.1f} res={f[3]:7.4f}")

allr = np.vstack([R, cons_rank]); labels = METHODS + ["HQ"]
tau = np.array([[stats.kendalltau(allr[i], allr[j]).statistic for j in range(6)]
                for i in range(6)])
print("\nKendall tau-b between rankings:")
print(pd.DataFrame(np.round(tau, 3), index=labels, columns=labels).to_string())

base = F_all[int((np.ones(10, dtype=np.int64) * POWS).sum())]
imp = (base - F_star) / base
strict = np.all(imp >= 0, axis=1)
cand = np.nonzero(strict)[0]
sel = int(cand[np.argmin(cons_rank[cand])])
overall = int(np.argmin(cons_rank))
print(f"\nExact-front schedules improving the CPM baseline in all four objectives: "
      f"{strict.sum()} of {len(F_star)}")
print(f"Consensus rank-1 overall           : idx={overall} modes={''.join(map(str,X_star[overall]))}")
print(f"Consensus-best strict-win schedule : idx={sel} modes={''.join(map(str,X_star[sel]))}")
print("  objectives            :", np.round(F_star[sel], 4))
print("  improvement vs CPM (%):", np.round(imp[sel] * 100, 2))

print("\nTop 10 by consensus rank:")
print(df.head(10).to_string(index=False))

json.dump(dict(
    front_size=int(len(F_star)),
    critic_weights=dict(zip(OBJ, [float(v) for v in w])),
    critic_contrast=dict(zip(OBJ, [float(v) for v in sigma])),
    critic_conflict=dict(zip(OBJ, [float(v) for v in conflict])),
    hq_sigma=1.0, hq_iterations=len(hist), hq_final_delta=hist[-1],
    rank1_by_method={k: int(v) for k, v in top1.items()},
    n_distinct_rank1=len(set(top1.values())),
    kendall_tau=[[float(v) for v in row] for row in tau], kendall_labels=labels,
    n_strict_wins_on_front=int(strict.sum()),
    selected_index=sel, selected_modes="".join(map(str, X_star[sel])),
    selected_F=[float(v) for v in F_star[sel]],
    selected_improvement_pct=[float(v) for v in imp[sel] * 100],
    consensus_rank1_index=overall,
    baseline_F=[float(v) for v in base],
), open(f"{OUT}/e4_consensus.json", "w"), indent=2)
print("\nwrote e4_consensus.json / e4_consensus_full.csv")
