# Multi-Objective 4D Construction Tendering Schedule Optimization

Model implementation and experiment scripts for the paper *Multi-Objective 4D
Construction Tendering Schedule Optimization via Federated Evolutionary
Algorithms and Quadratic Consensus Ranking*.

Every number reported in the paper is produced by the scripts in `src/`. The
case-study data is defined in code, in `sci_core.py`, so the repository is
self-contained: no external data file is required.

Output files are not committed. Running the scripts in the order below writes
them into `results/`, which is where each script expects to find the output of
the ones before it.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.13.14 with the pinned versions in `requirements.txt`. Results are
deterministic given the seeds set inside each script.

## Reproduce

Run from inside `src/`:

```bash
cd src
mkdir -p ../results

python e1_enumerate.py            # ~13 s    exhaustive enumeration
python e2_compare.py              # ~25 min   10-activity comparison, 30 seeds
python e2_stats.py                # seconds   significance tests
python e3_scalability.py          # ~3 h      40-activity corridor, 15 seeds
python e3_stats.py                # seconds   corridor statistics
python e4_consensus.py            # seconds   CRITIC weights and MCDM ranking
python e4b_weight_sensitivity.py  # ~2 min    weight-sensitivity sweep
python e5_baseline_audit.py       # ~30 s     baseline definition and audit
```

`e2_compare.py` and `e3_scalability.py` use a process pool and dominate the
runtime; everything else is fast. Timings are for a 12-core machine.

## What each script establishes

| Script | Produces |
|---|---|
| `e1_enumerate.py` | All 4^10 = 1,048,576 schedules evaluated; the exact Pareto front of 136 schedules, used as the independent reference set |
| `e2_compare.py` | The federated engine and each of the five constituents at an equal 5,000-evaluation budget, 30 seeded replications |
| `e2_stats.py` | Friedman test blocked on seed, Holm-corrected Wilcoxon post-hoc tests, Vargha-Delaney effect sizes |
| `e3_scalability.py` | The same comparison on the 40-activity corridor (4^40 schedules) at 50,000 evaluations, 15 seeded replications |
| `e3_stats.py` | Corridor hypervolume comparison and pairwise set coverage. No IGD: the true front of a 4^40 instance is unknown, and a reference set built from the algorithms' own output would not be independent |
| `e4_consensus.py` | CRITIC weights, the five individual MCDM rankings and the half-quadratic consensus |
| `e4b_weight_sensitivity.py` | Whether the consensus changes the selection, swept over 2,002 weight vectors drawn from the simplex |
| `e5_baseline_audit.py` | The CPM baseline definition, its resource-feasibility audit, and the count of schedules that dominate it |

## Model

| Module | Contents |
|---|---|
| `sci_core.py` | The four objectives, the critical-path forward pass, resource profiles and the case-study data. Vectorized over populations |
| `sci_engine.py` | The island-model ensemble: five constituent algorithms, the de-duplicated global archive keyed on the mode vector, and Push-Pull migration |
| `sci_corridor.py` | The 40-activity corridor instance, generated deterministically from the base case |
| `mcdm_lib.py` | TOPSIS, VIKOR, PROMETHEE II, COPRAS and EDAS, CRITIC weighting, and the half-quadratic consensus solver |

### Two points that matter for reproduction

**Island population is sized to the budget, not fixed.** Each island is given a
population that lets it complete at least 20 generations within its share of the
evaluation budget, and the migration interval is a quarter of that generation
count. On the 10-activity instance this gives 50 individuals per island, 20
generations, migration every 5 generations, four migrations per run; on the
corridor, 200 individuals, 50 generations, migration every 12. A fixed
population of 200 would complete only five generations at the 10-activity
budget — fewer than one migration interval — so no migrated solution would ever
be evolved. See `island_population()` in `sci_engine.py`.

**The archive stores copies, keyed on the mode vector.** Merging island
populations by reference lets a later mutation rewrite an objective vector that
has already been archived. Provenance is recorded once per distinct schedule, at
first discovery, so contributions sum to the archive size rather than being
counted once per island that happens to hold a matching vector. See `Archive` in
`sci_engine.py`.

## Seeding

Every run is seeded explicitly. The 10-activity experiment uses 30 replications
with seeds 1 to 30 and the corridor uses 15 with seeds 1 to 15; island *j* of
replication *s* takes seed 100*s* + *j*. Reference directions for NSGA-III and
RVEA are generated with seed 1.

## Licence

MIT, see `LICENSE`.
