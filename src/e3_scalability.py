"""
E3 -- Scalability experiment on the 40-activity corridor instance
(4^40 = 1.21e24 mode combinations), where exhaustive enumeration is impossible.

Because no true Pareto front exists for this instance, IGD is NOT reported: an
IGD reference set built from the algorithms' own outputs would not be an
independent ground truth. Comparison therefore uses (i) hypervolume against a
bounding box fixed a priori from a 200,000-schedule uniform sample drawn before
any optimisation run, and (ii) the pairwise set-coverage metric C(A,B), which
needs no reference set at all.
"""
import json, os, platform, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BUDGET = 50_000
CHECKPOINTS = (10_000, 25_000, 50_000)
N_SEEDS = 15
CONFIGS = ["SCI-Federated", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA", "NSGA-II"]
OUT = "../results"


def _worker(job):
    import numpy as np
    from pymoo.core.problem import Problem
    from pymoo.indicators.hv import HV
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    import sci_core as sc
    import sci_corridor as cor
    import sci_engine as se

    cfg, seed = job
    box = np.load(f"{OUT}/corridor_box.npy")
    lo, hi = box[0], box[1]
    rng_box = hi - lo

    class CorridorProblem(Problem):
        def __init__(self):
            super().__init__(n_var=cor.N_ACT, n_obj=4, n_ieq_constr=0,
                             xl=np.zeros(cor.N_ACT),
                             xu=np.full(cor.N_ACT, cor.N_MODE - 1), vtype=int)

        def _evaluate(self, x, out, *a, **k):
            xi = np.clip(np.rint(x).astype(np.int64), 0, cor.N_MODE - 1)
            out["F"] = cor.evaluate(xi)

    class Arc:
        """Non-dominated archive keyed by the raw decision vector."""
        def __init__(self):
            self.keys, self.X, self.F, self.origin = set(), None, None, {}

        def push(self, Xn, island):
            Xn = np.rint(Xn).astype(np.int64)
            fresh, kk = [], []
            for row in Xn:
                k = row.tobytes()
                if k not in self.keys:
                    self.keys.add(k); fresh.append(row); kk.append(k)
            if not fresh:
                return
            Xf = np.array(fresh); Ff = cor.evaluate(Xf)
            for k in kk:
                self.origin.setdefault(k, island)
            self.X = Xf if self.X is None else np.vstack([self.X, Xf])
            self.F = Ff if self.F is None else np.vstack([self.F, Ff])
            m = sc.nondominated_mask(self.F)
            self.X, self.F = self.X[m], self.F[m]
            self.keys = {r.tobytes() for r in self.X}

        def elites(self, n):
            if self.X is None or len(self.X) <= n:
                return self.X if self.X is not None else np.zeros((0, cor.N_ACT), int)
            d = se._crowding(self.F)
            return self.X[np.argsort(-d)[:n]]

        def contributions(self):
            live = {r.tobytes() for r in self.X} if self.X is not None else set()
            out = {n: 0 for n in se.ISLAND_NAMES}
            for k, isl in self.origin.items():
                if k in live:
                    out[isl] += 1
            return out

    prob = CorridorProblem()
    rd = np.load(f"{OUT}/ref_dirs_energy_4_200.npy")
    hv = HV(ref_point=np.full(4, 1.1))
    marks = sorted(CHECKPOINTS)
    snaps = {}
    arc = Arc()
    t0 = time.perf_counter()

    def _record(used):
        while marks and used >= marks[0]:
            snaps[marks.pop(0)] = (arc.X.copy(), arc.F.copy())

    if cfg == "SCI-Federated":
        share = BUDGET / 5
        pop = se.island_population(share)
        rd_isl = se.ref_dirs_for(pop)
        n_max_gen = max(2, int(np.ceil(share / pop)))
        tau = max(1, n_max_gen // 4)
        n_elite = max(5, int(pop * 0.1))
        islands = []
        for i, nm in enumerate(se.ISLAND_NAMES):
            a = se.make_algorithm(nm, rd_isl, pop_size=pop)
            a.setup(prob, termination=('n_gen', n_max_gen), seed=seed * 100 + i,
                    verbose=False)
            islands.append(a)
        gen, used = 0, 0
        while used < BUDGET and any(a.evaluator.n_eval < share for a in islands):
            gen += 1
            for a in islands:
                if a.evaluator.n_eval < share:
                    a.next()
            used = sum(a.evaluator.n_eval for a in islands)
            if gen % tau == 0:
                for a, nm in zip(islands, se.ISLAND_NAMES):
                    arc.push(a.pop.get("X"), nm)
                el = arc.elites(n_elite)
                if len(el):
                    Fe = cor.evaluate(el)
                    for a in islands:
                        fronts = NonDominatedSorting().do(a.pop.get("F"))
                        order = [i for f in fronts for i in f]
                        k = min(len(el), len(order))
                        for j, idx in enumerate(order[-k:]):
                            a.pop[idx] = a.pop[idx].copy()
                            a.pop[idx].X = el[j].astype(float)
                            a.pop[idx].F = Fe[j]
            if marks and used >= marks[0]:
                for a, nm in zip(islands, se.ISLAND_NAMES):
                    arc.push(a.pop.get("X"), nm)
                _record(used)
        for a, nm in zip(islands, se.ISLAND_NAMES):
            arc.push(a.pop.get("X"), nm)
        per = {n: int(a.evaluator.n_eval) for n, a in zip(se.ISLAND_NAMES, islands)}
    else:
        a = se.make_algorithm(cfg, rd)
        a.setup(prob, termination=('n_gen', max(2, int(np.ceil(BUDGET / se.POP_SIZE)))),
                seed=seed, verbose=False)
        gen, used = 0, 0
        while used < BUDGET:
            gen += 1
            a.next()
            used = a.evaluator.n_eval
            if gen % se.MIGRATION_INTERVAL == 0:
                arc.push(a.pop.get("X"), cfg)
            if marks and used >= marks[0]:
                arc.push(a.pop.get("X"), cfg)
                _record(used)
        arc.push(a.pop.get("X"), cfg)
        per = {cfg: int(a.evaluator.n_eval)}
    runtime = time.perf_counter() - t0
    for m in marks:
        snaps[m] = (arc.X.copy(), arc.F.copy())

    rows = []
    for m in CHECKPOINTS:
        Xs, Fs = snaps[m]
        Z = (Fs - lo) / rng_box
        rows.append(dict(config=cfg, seed=seed, evals=int(m),
                         hv=float(hv(Z)), n_nondom=int(len(Fs))))
    return dict(rows=rows, runtime=runtime, generations=int(gen), per_island=per,
                config=cfg, seed=seed,
                contributions=arc.contributions() if cfg == "SCI-Federated" else None,
                final_F=arc.F.tolist())


if __name__ == "__main__":
    jobs = [(c, s) for c in CONFIGS for s in range(1, N_SEEDS + 1)]
    print(f"{len(jobs)} corridor runs; budget={BUDGET:,}; seeds=1..{N_SEEDS}", flush=True)
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for i, r in enumerate(ex.map(_worker, jobs), 1):
            res.append(r)
            print(f"  [{i:3d}/{len(jobs)}] {r['config']:14s} seed={r['seed']:2d} "
                  f"{r['runtime']:7.1f}s gens={r['generations']:5d} "
                  f"|A|={r['rows'][-1]['n_nondom']:4d} HV={r['rows'][-1]['hv']:.4f}",
                  flush=True)
    print(f"total wall time {time.time()-t0:.1f}s", flush=True)

    json.dump(dict(
        instance="40-activity corridor, 4 modes per activity, 4^40 = 1.21e24",
        budget=BUDGET, checkpoints=list(CHECKPOINTS), n_seeds=N_SEEDS,
        configs=CONFIGS, rows=[r for x in res for r in x["rows"]],
        runtimes={f"{x['config']}|{x['seed']}": x["runtime"] for x in res},
        per_island={f"{x['config']}|{x['seed']}": x["per_island"] for x in res},
        contributions={str(x["seed"]): x["contributions"] for x in res
                       if x["contributions"] is not None},
        environment=dict(python=sys.version.split()[0], platform=platform.platform(),
                         cpu_count=os.cpu_count(), numpy=np.__version__),
    ), open(f"{OUT}/e3_runs.json", "w"), indent=1)
    np.save(f"{OUT}/e3_final_fronts.npy",
            np.array([np.array(x["final_F"], dtype=object) for x in res], dtype=object),
            allow_pickle=True)
    json.dump({f"{x['config']}|{x['seed']}": x["final_F"] for x in res},
              open(f"{OUT}/e3_final_fronts.json", "w"))
    print("wrote e3_runs.json")
