"""
E1 -- Exhaustive enumeration of the 10-activity highway interchange instance.

The decision vector is 10 execution-mode indices; start times are derived
deterministically by the CPM earliest-start forward pass, so the reachable
schedule set is exactly 4^10 = 1,048,576 mode combinations. Enumerating it
yields the EXACT Pareto front, which serves as an independent reference set
for IGD and as the ground truth for HV normalisation.

Outputs (all in ../results):
    F_all.npy         (1048576, 4) float64 objective matrix, base-4 indexed
    true_front_F.npy  exact Pareto-optimal objective vectors
    true_front_X.npy  exact Pareto-optimal mode vectors
    e1_summary.json
"""
import json, time, hashlib
import numpy as np
import sci_core as sc

OUT = "../results"
N = sc.N_MODE ** sc.N_ACT
CHUNK = 65536

t0 = time.time()
F_all = np.empty((N, 4), dtype=np.float64)
pl_all = np.empty(N, dtype=np.float32)
pe_all = np.empty(N, dtype=np.float32)

pows = sc.N_MODE ** np.arange(sc.N_ACT - 1, -1, -1)   # base-4, activity 0 = MSB

for start in range(0, N, CHUNK):
    stop = min(start + CHUNK, N)
    codes = np.arange(start, stop, dtype=np.int64)
    X = (codes[:, None] // pows[None, :]) % sc.N_MODE
    F_all[start:stop] = sc.evaluate(X)
    pl, pe = sc.peak_resources(X)
    pl_all[start:stop] = pl
    pe_all[start:stop] = pe

enum_time = time.time() - t0
print(f"Enumerated {N:,} schedules in {enum_time:.1f} s")

# ---- exact Pareto front -----------------------------------------------------
t1 = time.time()
mask = sc.nondominated_mask(F_all)
front_codes = np.nonzero(mask)[0]
F_star = F_all[front_codes]
X_star = (front_codes[:, None] // pows[None, :]) % sc.N_MODE
# distinct objective vectors on the front
F_star_u, uidx = np.unique(F_star, axis=0, return_index=True)
print(f"Exact Pareto front: {len(F_star):,} mode vectors, "
      f"{len(F_star_u):,} distinct objective vectors  ({time.time()-t1:.1f} s)")

# ---- feasibility audit ------------------------------------------------------
feas = (pl_all <= sc.MAX_LABOR) & (pe_all <= sc.MAX_EQUIP)
feas_front = feas[front_codes]
print(f"Resource-feasible schedules in full space : {feas.sum():,} / {N:,} "
      f"({100*feas.sum()/N:.2f}%)")
print(f"Resource-feasible schedules on exact front: {feas_front.sum():,} / {len(front_codes):,}")

# ---- feasible-only exact front ---------------------------------------------
Ff = F_all[feas]
codes_f = np.nonzero(feas)[0]
mask_f = sc.nondominated_mask(Ff)
front_codes_feas = codes_f[mask_f]
F_star_feas = F_all[front_codes_feas]
X_star_feas = (front_codes_feas[:, None] // pows[None, :]) % sc.N_MODE
print(f"Exact feasible Pareto front: {len(front_codes_feas):,} mode vectors")

np.save(f"{OUT}/F_all.npy", F_all)
np.save(f"{OUT}/peak_labor_all.npy", pl_all)
np.save(f"{OUT}/peak_equip_all.npy", pe_all)
np.save(f"{OUT}/true_front_F.npy", F_star)
np.save(f"{OUT}/true_front_X.npy", X_star)
np.save(f"{OUT}/true_front_codes.npy", front_codes)
np.save(f"{OUT}/true_front_feas_F.npy", F_star_feas)
np.save(f"{OUT}/true_front_feas_X.npy", X_star_feas)
np.save(f"{OUT}/true_front_feas_codes.npy", front_codes_feas)

ideal = F_all.min(axis=0)
nadir_front = F_star.max(axis=0)
summary = dict(
    n_activities=int(sc.N_ACT), n_modes_per_activity=int(sc.N_MODE),
    search_space=int(N),
    enumeration_seconds=round(enum_time, 2),
    exact_front_size=int(len(front_codes)),
    exact_front_distinct_objective_vectors=int(len(F_star_u)),
    exact_front_feasible_size=int(len(front_codes_feas)),
    n_resource_feasible=int(feas.sum()),
    ideal_point=[float(v) for v in ideal],
    front_nadir_point=[float(v) for v in nadir_front],
    global_max_point=[float(v) for v in F_all.max(axis=0)],
    F_all_sha256=hashlib.sha256(F_all.tobytes()).hexdigest(),
    true_front_sha256=hashlib.sha256(F_star.tobytes()).hexdigest(),
)
with open(f"{OUT}/e1_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
