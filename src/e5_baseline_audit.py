"""
E5 -- Baseline definition, audit of the reviewed Table II solution, and the
corrected benchmark table, all against the exact enumerated front.
"""
import json
import numpy as np
import sci_core as sc

OUT = "../results"
F_all = np.load(f"{OUT}/F_all.npy")
pl = np.load(f"{OUT}/peak_labor_all.npy")
pe = np.load(f"{OUT}/peak_equip_all.npy")
F_star = np.load(f"{OUT}/true_front_F.npy")
X_star = np.load(f"{OUT}/true_front_X.npy")
codes = np.load(f"{OUT}/true_front_codes.npy")
pows = sc.N_MODE ** np.arange(sc.N_ACT - 1, -1, -1)

OBJ = ["Cost ($)", "Time (d)", "Carbon (kgCO2e)", "Resource index"]


def show(tag, F, extra=""):
    print(f"{tag:44s} {F[0]:12,.0f} {F[1]:6.0f} {F[2]:12,.1f} {F[3]:9.4f}  {extra}")


print("=" * 118)
print(f"{'SOLUTION':44s} {'COST':>12s} {'TIME':>6s} {'CARBON':>12s} {'RES':>9s}")
print("=" * 118)

# --- the four uniform-mode schedules ----------------------------------------
uniform = {}
for m in range(4):
    c = int(((np.ones(10, dtype=np.int64) * m) * pows).sum())
    uniform[m] = c
    on_front = c in set(codes.tolist())
    show(f"Uniform Mode {m}" + ("  <- CPM baseline" if m == 1 else ""), F_all[c],
         f"peakL={pl[c]:.0f} peakE={pe[c]:.0f} on_exact_front={on_front}")

base_code = uniform[1]
base = F_all[base_code]

# --- reviewed Table II 'optimised solution' ---------------------------------
pub = np.array([4331850.0, 95.0, 150700.0, 10.39])
d = np.abs(F_all[:, :3] - pub[:3]).max(axis=1)
hit = np.nonzero((np.abs(F_all[:, 0] - pub[0]) < 1.0) &
                 (np.abs(F_all[:, 1] - pub[1]) < 0.5) &
                 (np.abs(F_all[:, 2] - pub[2]) < 1.0))[0]
print("-" * 118)
print(f"Reviewed Table II 'Optimized Solution' search: {len(hit)} exact match(es) "
      f"on (cost, time, carbon)")
for h in hit:
    modes = (h // pows) % sc.N_MODE
    dominators = np.nonzero(np.all(F_all <= F_all[h], axis=1) &
                            np.any(F_all < F_all[h], axis=1))[0]
    show(f"  match code={h} modes={list(modes)}", F_all[h],
         f"peakL={pl[h]:.0f} peakE={pe[h]:.0f} dominated_by={len(dominators)}")

# --- strict-win solutions vs the CPM baseline -------------------------------
imp = (base - F_all) / base                       # fractional improvement, all 4
# ">= 0" would count zero improvement, so the baseline scores as improving on
# itself; a schedule improves on it only when every objective is strictly better
strict = np.all(imp > 0, axis=1)
worse = np.all(imp < 0, axis=1)                   # strictly worse on all four
print("-" * 118)
print(f"Schedules that improve on the CPM baseline in ALL four objectives: "
      f"{strict.sum():,} of {len(F_all):,}")
best_total = np.nonzero(strict)[0][np.argmax(imp[strict].sum(axis=1))]
show("Max-total-improvement strict win (global)", F_all[best_total],
     f"modes={list((best_total//pows)%sc.N_MODE)} on_front={best_total in set(codes.tolist())}")

# --- exact front extremes ----------------------------------------------------
print("-" * 118)
for k, nm in enumerate(OBJ):
    i = int(np.argmin(F_star[:, k]))
    show(f"Exact-front minimum {nm}", F_star[i], f"modes={list(X_star[i])}")

print("-" * 118)
print("Exact front ideal :", np.round(F_star.min(axis=0), 4))
print("Exact front nadir :", np.round(F_star.max(axis=0), 4))
print("Front size        :", len(F_star))

# correlations on the exact front
C = np.corrcoef(F_star.T)
print("\nPearson r on the exact Pareto front (Cost, Time, Carbon, Resource):")
print(np.round(C, 4))
Cs = np.corrcoef(F_all.T)
print("\nPearson r over the complete enumerated space:")
print(np.round(Cs, 4))

json.dump(dict(
    cpm_baseline_code=int(base_code),
    cpm_baseline_modes=[1] * 10,
    cpm_baseline_F=[float(v) for v in base],
    cpm_baseline_peak_labor=float(pl[base_code]),
    cpm_baseline_peak_equip=float(pe[base_code]),
    uniform_mode_F={str(m): [float(v) for v in F_all[uniform[m]]] for m in range(4)},
    uniform_mode_on_exact_front={str(m): bool(uniform[m] in set(codes.tolist())) for m in range(4)},
    published_solution_matches=[int(h) for h in hit],
    published_solution_dominator_count=[int(np.sum(np.all(F_all <= F_all[h], axis=1) &
                                                   np.any(F_all < F_all[h], axis=1))) for h in hit],
    n_strict_wins_vs_baseline=int(strict.sum()),
    n_strictly_worse_than_baseline=int(worse.sum()),
    corr_exact_front=[[float(v) for v in row] for row in C],
    corr_full_space=[[float(v) for v in row] for row in Cs],
), open(f"{OUT}/e5_baseline_audit.json", "w"), indent=2)
