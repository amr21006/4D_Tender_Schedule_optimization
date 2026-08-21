"""
sci_engine.py -- corrected Symbiotic Construction Intelligence engine and the
standalone MOEA baselines, all evaluated through a pre-computed lookup of the
enumerated objective matrix so that every configuration is compared at an
identical function-evaluation budget.

Corrections relative to the released Federated_Model.py
-------------------------------------------------------
C1  The global archive stores DEEP COPIES keyed by the decision vector, so an
    island can no longer rewrite an archived objective vector in place.
C2  The archive is de-duplicated on the decision vector and re-filtered to the
    non-dominated set after every migration, so its cardinality is the number
    of DISTINCT non-dominated schedules.
C3  Provenance is recorded once per distinct schedule at the moment it first
    enters the archive, so contributions sum to the archive size instead of
    being counted once per island that happens to hold a matching objective
    vector.
C4  Every run is seeded explicitly and the seed is reported.
"""
import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.rvea import RVEA
from pymoo.algorithms.moo.age import AGEMOEA
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.decomposition.pbi import PBI
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

import sci_core as sc

POWS = sc.N_MODE ** np.arange(sc.N_ACT - 1, -1, -1)
ISLAND_NAMES = ["NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA", "NSGA-II"]

# hyper-parameters transcribed from the released CONFIG
POP_SIZE = 200
MIGRATION_INTERVAL = 25
N_ELITE = max(5, int(POP_SIZE * 0.1))       # = 20
SBX_PROB, SBX_ETA = 0.9, 15
PM_PROB, PM_ETA = 0.01, 20
MOEAD_NEIGHBOURS, MOEAD_PROB_MATING = 15, 0.7


def encode(X):
    return (np.asarray(X, dtype=np.int64) * POWS).sum(axis=1)


class LookupProblem(Problem):
    """4D problem answered from the enumerated objective matrix."""

    def __init__(self, F_all):
        self.F_all = F_all
        xu = np.full(sc.N_ACT, sc.N_MODE - 1)
        super().__init__(n_var=sc.N_ACT, n_obj=4, n_ieq_constr=0,
                         xl=np.zeros(sc.N_ACT), xu=xu, vtype=int)

    def _evaluate(self, x, out, *args, **kwargs):
        xi = np.clip(np.rint(x).astype(np.int64), 0, sc.N_MODE - 1)
        out["F"] = self.F_all[encode(xi)]


def _ops():
    return dict(sampling=IntegerRandomSampling(),
                crossover=SBX(prob=SBX_PROB, eta=SBX_ETA, vtype=float,
                              repair=RoundingRepair()),
                mutation=PM(prob=PM_PROB, eta=PM_ETA, vtype=float,
                            repair=RoundingRepair()))


TARGET_GENERATIONS = 20          # generational depth each island should reach
_REF_DIR_CACHE = {}


def ref_dirs_for(pop):
    """Riesz s-energy reference directions sized to the population."""
    if pop not in _REF_DIR_CACHE:
        from pymoo.util.ref_dirs import get_reference_directions
        _REF_DIR_CACHE[pop] = get_reference_directions("energy", 4, pop, seed=1)
    return _REF_DIR_CACHE[pop]


def island_population(share):
    """Population that gives an island TARGET_GENERATIONS within its own budget.

    With a fixed population of 200 an island holding a 1,000-evaluation share
    completes only five generations, which is fewer than the migration interval,
    so no migrated solution is ever evolved. Sizing the population to the share
    restores a functioning island model.
    """
    return int(min(POP_SIZE, max(20, share // TARGET_GENERATIONS)))


def make_algorithm(name, ref_dirs, pop_size=POP_SIZE):
    if name == "NSGA-III":
        return NSGA3(pop_size=pop_size, ref_dirs=ref_dirs,
                     eliminate_duplicates=True, **_ops())
    if name == "MOEA/D":
        return MOEAD(ref_dirs=ref_dirs, n_neighbors=min(MOEAD_NEIGHBOURS, pop_size - 1),
                     decomposition=PBI(), prob_neighbor_mating=MOEAD_PROB_MATING,
                     **_ops())
    if name == "RVEA":
        return RVEA(ref_dirs=ref_dirs, pop_size=pop_size, **_ops())
    if name == "AGE-MOEA":
        return AGEMOEA(pop_size=pop_size, **_ops())
    if name == "NSGA-II":
        return NSGA2(pop_size=pop_size, **_ops())
    raise ValueError(name)


def _crowding(F):
    """Standard crowding distance on a non-dominated set."""
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for k in range(m):
        o = np.argsort(F[:, k])
        d[o[0]] = d[o[-1]] = np.inf
        rng = F[o[-1], k] - F[o[0], k]
        if rng > 0:
            d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / rng
    return d


class Archive:
    """De-duplicated non-dominated archive with first-discovery provenance."""

    def __init__(self, F_all):
        self.F_all = F_all
        self.codes = np.empty(0, dtype=np.int64)
        self.origin = {}                       # code -> island name

    def push(self, X, island):
        codes = encode(X)
        new = np.setdiff1d(np.unique(codes), self.codes)
        for c in new:
            self.origin.setdefault(int(c), island)
        merged = np.union1d(self.codes, new)
        F = self.F_all[merged]
        keep = sc.nondominated_mask(F)
        self.codes = merged[keep]

    @property
    def F(self):
        return self.F_all[self.codes]

    @property
    def X(self):
        return (self.codes[:, None] // POWS[None, :]) % sc.N_MODE

    def contributions(self):
        live = set(self.codes.tolist())
        out = {n: 0 for n in ISLAND_NAMES}
        for c, isl in self.origin.items():
            if c in live:
                out[isl] += 1
        return out

    def elites(self, n):
        F = self.F
        if len(F) <= n:
            return self.X
        d = _crowding(F)
        idx = np.lexsort((self.codes, -d))[:n]     # sparsest first, code tie-break
        return self.X[idx]


def _inject(alg, elites, F_all):
    """Replace the worst individuals of alg.pop by the supplied elites."""
    if alg.pop is None or len(alg.pop) == 0 or len(elites) == 0:
        return
    fronts = NonDominatedSorting().do(alg.pop.get("F"))
    order = [i for f in fronts for i in f]                 # best -> worst
    k = min(len(elites), len(order))
    Fe = F_all[encode(elites[:k])]
    for j, idx in enumerate(order[-k:]):
        alg.pop[idx] = alg.pop[idx].copy()                 # break aliasing
        alg.pop[idx].X = elites[j].astype(float)
        alg.pop[idx].F = Fe[j]


def run_federated(F_all, ref_dirs, seed, budget, checkpoints=()):
    """Corrected federated island model.

    The total budget is partitioned equally across the five islands; each island
    stops once it has consumed budget/5 evaluations. Migration is synchronous
    every MIGRATION_INTERVAL generations across the still-active islands.
    """
    problem = LookupProblem(F_all)
    share = budget / len(ISLAND_NAMES)
    pop = island_population(share)
    rd = ref_dirs_for(pop)
    # RVEA schedules its angle-penalised distance on n_gen / n_max_gen, so the
    # declared generation horizon must match the budget actually granted; an
    # arbitrarily large horizon suppresses its offspring throughput.
    n_max_gen = max(2, int(np.ceil(share / pop)))
    # Migrate several times inside each island's own generation budget.
    tau = max(1, n_max_gen // 4)
    islands = []
    for i, name in enumerate(ISLAND_NAMES):
        alg = make_algorithm(name, rd, pop_size=pop)
        alg.setup(problem, termination=('n_gen', n_max_gen), seed=seed * 100 + i,
                  verbose=False)
        islands.append(alg)
    n_elite = max(5, int(pop * 0.1))

    archive = Archive(F_all)
    marks = sorted(checkpoints)
    snaps, gen, used = {}, 0, 0

    while used < budget and any(a.evaluator.n_eval < share for a in islands):
        gen += 1
        for alg in islands:
            if alg.evaluator.n_eval < share:
                alg.next()
        used = sum(a.evaluator.n_eval for a in islands)

        if gen % tau == 0:
            for alg, name in zip(islands, ISLAND_NAMES):
                if alg.pop is not None and len(alg.pop) > 0:
                    archive.push(np.rint(alg.pop.get("X")).astype(np.int64), name)
            el = archive.elites(n_elite)
            for alg in islands:
                _inject(alg, el, F_all)

        while marks and used >= marks[0]:
            for alg, name in zip(islands, ISLAND_NAMES):
                if alg.pop is not None and len(alg.pop) > 0:
                    archive.push(np.rint(alg.pop.get("X")).astype(np.int64), name)
            snaps[marks.pop(0)] = archive.codes.copy()

    for alg, name in zip(islands, ISLAND_NAMES):
        if alg.pop is not None and len(alg.pop) > 0:
            archive.push(np.rint(alg.pop.get("X")).astype(np.int64), name)
    for m in marks:
        snaps[m] = archive.codes.copy()

    per_island = {n: int(a.evaluator.n_eval) for n, a in zip(ISLAND_NAMES, islands)}
    return archive, snaps, gen, per_island


def run_standalone(F_all, ref_dirs, name, seed, budget, checkpoints=()):
    """Single algorithm at the same total evaluation budget and archive rules."""
    problem = LookupProblem(F_all)
    alg = make_algorithm(name, ref_dirs)
    n_max_gen = max(2, int(np.ceil(budget / POP_SIZE)))
    alg.setup(problem, termination=('n_gen', n_max_gen), seed=seed, verbose=False)
    archive = Archive(F_all)
    marks = sorted(checkpoints)
    snaps, used, gen = {}, 0, 0
    while used < budget:
        gen += 1
        alg.next()
        used = alg.evaluator.n_eval
        if gen % MIGRATION_INTERVAL == 0:
            archive.push(np.rint(alg.pop.get("X")).astype(np.int64), name)
        while marks and used >= marks[0]:
            archive.push(np.rint(alg.pop.get("X")).astype(np.int64), name)
            snaps[marks.pop(0)] = archive.codes.copy()
    archive.push(np.rint(alg.pop.get("X")).astype(np.int64), name)
    for m in marks:
        snaps[m] = archive.codes.copy()
    return archive, snaps, gen, {name: int(alg.evaluator.n_eval)}
