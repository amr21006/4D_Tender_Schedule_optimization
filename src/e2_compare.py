"""
E2 -- Equal-budget comparison of the federated engine against each constituent
algorithm, 30 independent seeded runs, scored against the EXACT enumerated
Pareto front.

Common budget : 5,000 function evaluations (0.48 % of the 1,048,576-point space).
                A pilot run showed every configuration recovers the exact front
                well before 50,000 evaluations, so the budget is set where the
                configurations are still distinguishable.
Checkpoints   : 250 / 500 / 1,000 / 1,500 / 2,000 / 3,000 / 4,000 / 5,000
Configurations: SCI-Federated, NSGA-III, MOEA/D, RVEA, AGE-MOEA, NSGA-II
Metrics       : HV, IGD, IGD+ (normalised by the exact front) and exact-front
                coverage |A n P*| / |P*|
"""
import json, os, platform, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BUDGET = 5_000
CHECKPOINTS = (250, 500, 1_000, 1_500, 2_000, 3_000, 4_000, 5_000)
N_SEEDS = 30
CONFIGS = ["SCI-Federated", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA", "NSGA-II"]
OUT = "../results"


def _worker(job):
    import numpy as np
    import sci_core as sc
    import sci_engine as se
    from pymoo.indicators.hv import HV
    from pymoo.indicators.igd import IGD
    from pymoo.indicators.igd_plus import IGDPlus

    cfg, seed = job
    F_all = np.load(f"{OUT}/F_all.npy", mmap_mode="r")
    F_all = np.asarray(F_all)
    rd = np.load(f"{OUT}/ref_dirs_energy_4_200.npy")
    F_star = np.load(f"{OUT}/true_front_F.npy")
    star = set(np.load(f"{OUT}/true_front_codes.npy").tolist())

    ideal = F_star.min(axis=0)
    nadir = F_star.max(axis=0)
    rng = nadir - ideal
    Z_star = (F_star - ideal) / rng
    hv = HV(ref_point=np.full(4, 1.1))
    igd = IGD(pf=Z_star)
    igdp = IGDPlus(pf=Z_star)

    t0 = time.perf_counter()
    if cfg == "SCI-Federated":
        arc, snaps, gen, per = se.run_federated(F_all, rd, seed, BUDGET, CHECKPOINTS)
    else:
        arc, snaps, gen, per = se.run_standalone(F_all, rd, cfg, seed, BUDGET, CHECKPOINTS)
    runtime = time.perf_counter() - t0

    rows = []
    for m in CHECKPOINTS:
        codes = snaps.get(m, arc.codes)
        F = F_all[codes]
        keep = sc.nondominated_mask(F)
        F = F[keep]
        codes = codes[keep]
        Z = (F - ideal) / rng
        rows.append(dict(config=cfg, seed=seed, evals=int(m),
                         hv=float(hv(Z)), igd=float(igd(Z)), igdplus=float(igdp(Z)),
                         n_nondom=int(len(F)),
                         coverage=len(star & set(codes.tolist())) / len(F_star)))
    return dict(rows=rows, runtime=runtime, generations=int(gen),
                per_island=per, config=cfg, seed=seed,
                contributions=arc.contributions() if cfg == "SCI-Federated" else None,
                final_codes=[int(c) for c in arc.codes])


if __name__ == "__main__":
    jobs = [(c, s) for c in CONFIGS for s in range(1, N_SEEDS + 1)]
    print(f"{len(jobs)} runs; budget={BUDGET:,} evals; seeds=1..{N_SEEDS}", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for i, r in enumerate(ex.map(_worker, jobs), 1):
            results.append(r)
            print(f"  [{i:3d}/{len(jobs)}] {r['config']:14s} seed={r['seed']:2d} "
                  f"{r['runtime']:6.1f}s gens={r['generations']:5d}", flush=True)
    print(f"total wall time {time.time()-t0:.1f}s", flush=True)

    rows = [row for r in results for row in r["rows"]]
    json.dump(dict(
        budget=BUDGET, checkpoints=list(CHECKPOINTS), n_seeds=N_SEEDS,
        configs=CONFIGS, rows=rows,
        runtimes={f"{r['config']}|{r['seed']}": r["runtime"] for r in results},
        generations={f"{r['config']}|{r['seed']}": r["generations"] for r in results},
        per_island={f"{r['config']}|{r['seed']}": r["per_island"] for r in results},
        contributions={str(r["seed"]): r["contributions"] for r in results
                       if r["contributions"] is not None},
        final_codes={f"{r['config']}|{r['seed']}": r["final_codes"] for r in results},
        environment=dict(python=sys.version.split()[0], platform=platform.platform(),
                         processor=platform.processor(), cpu_count=os.cpu_count(),
                         numpy=np.__version__),
    ), open(f"{OUT}/e2_runs.json", "w"), indent=1)
    print("wrote e2_runs.json")
