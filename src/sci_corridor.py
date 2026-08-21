"""
sci_corridor.py -- deterministic scalability instance.

The 10-activity interchange is replicated into a four-unit highway corridor
(40 activities, 4 execution modes each => 4^40 = 1.21e24 mode combinations), so
exhaustive enumeration is impossible and the metaheuristic layer is the only
available solver. Nothing here is sampled: every value is a documented,
deterministic transformation of the base-case parameters in sci_core.

Unit scale factors (interchange size along the corridor):
    Unit A 1.00, Unit B 1.15, Unit C 0.90, Unit D 1.25
Cost, material quantity, equipment hours and waste scale linearly with the unit
factor; durations and crew sizes scale and are rounded to integers with a floor
of 1. Within a unit the precedence network is the base network. Between units,
the Site Prep of unit k is a successor of the Earthwork of unit k-1 (corridor
mobilisation moves forward one interchange at a time).
Resource ceilings scale with the number of concurrently active units: 200
workers and 100 equipment units.
"""
import numpy as np
import sci_core as base

UNIT_SCALE = (1.00, 1.15, 0.90, 1.25)
N_UNITS = len(UNIT_SCALE)
N_ACT = base.N_ACT * N_UNITS
N_MODE = base.N_MODE
MAX_LABOR, MAX_EQUIP = 200, 100
CONFIG = base.CONFIG


def _build():
    cost = np.zeros((N_ACT, N_MODE)); dur = np.zeros((N_ACT, N_MODE), dtype=np.int64)
    carb = np.zeros((N_ACT, N_MODE)); lab = np.zeros((N_ACT, N_MODE))
    equ = np.zeros((N_ACT, N_MODE))
    preds = []
    for u, s in enumerate(UNIT_SCALE):
        off = u * base.N_ACT
        for i, ms in enumerate(base.METHODS):
            for m, (c, d, mat, eh, fu, wa, lb, eq) in enumerate(ms):
                a = off + i
                cost[a, m] = c * s * (1.0 + CONFIG['risk_contingency'])
                dur[a, m] = max(1, int(round(d * s)))
                carb[a, m] = (mat * s * CONFIG['gamma_mat']
                              + mat * s * CONFIG['supplier_distance'] * CONFIG['gamma_trans']
                              + eh * s * fu * CONFIG['gamma_fuel']
                              + wa * s * CONFIG['gamma_waste'])
                lab[a, m] = max(1, int(round(lb * s)))
                equ[a, m] = max(1, int(round(eq * s)))
            p = [off + q for q in base.PREDS[i]]
            if u > 0 and i == 0:                       # corridor mobilisation link
                p.append((u - 1) * base.N_ACT + 1)     # previous unit's Earthwork
            preds.append(p)
    return cost, dur, carb, lab, equ, preds


COST_T, DUR_T, CARB_T, LAB_T, EQU_T, PREDS = _build()
T_MAX = int(DUR_T.max(axis=1).sum()) + 2


def _forward_pass(X):
    X = np.asarray(X, dtype=np.int64)
    B = X.shape[0]
    rows = np.arange(N_ACT)
    dur = DUR_T[rows, X]
    es = np.zeros((B, N_ACT), dtype=np.int64)
    ef = np.zeros((B, N_ACT), dtype=np.int64)
    for i in range(N_ACT):
        if PREDS[i]:
            es[:, i] = ef[:, PREDS[i]].max(axis=1)
        ef[:, i] = es[:, i] + dur[:, i]
    return es, ef, dur


def _profiles(es, dur, per_act):
    B = es.shape[0]
    d = np.zeros((B, T_MAX + 1))
    bidx = np.arange(B)
    for i in range(N_ACT):
        s = es[:, i]; e = s + dur[:, i]
        np.add.at(d, (bidx, s), per_act[:, i])
        np.add.at(d, (bidx, e), -per_act[:, i])
    return np.cumsum(d[:, :T_MAX], axis=1)


def evaluate(X):
    """Identical objective algebra to sci_core.evaluate, corridor parameters."""
    X = np.asarray(X, dtype=np.int64)
    rows = np.arange(N_ACT)
    es, ef, dur = _forward_pass(X)
    makespan = ef.max(axis=1)

    z1 = COST_T[rows, X].sum(axis=1) + makespan * CONFIG['daily_indirect_cost']
    z2 = makespan.astype(float)
    z3 = CARB_T[rows, X].sum(axis=1)

    r_lab = _profiles(es, dur, LAB_T[rows, X])
    r_equ = _profiles(es, dur, EQU_T[rows, X])
    smooth_l = (r_lab ** 2).sum(axis=1); smooth_e = (r_equ ** 2).sum(axis=1)
    over_l = (np.maximum(0.0, r_lab - MAX_LABOR) ** 2).sum(axis=1)
    over_e = (np.maximum(0.0, r_equ - MAX_EQUIP) ** 2).sum(axis=1)
    day = np.arange(T_MAX)[None, :]
    active = day < makespan[:, None]
    idle_l = ((r_lab == 0) & active).sum(axis=1).astype(float)
    idle_e = ((r_equ == 0) & active).sum(axis=1).astype(float)

    sc = CONFIG['scale']; W = CONFIG
    j_lab = (W['w_smoothing'] * smooth_l * sc
             + W['w_overload'] * over_l * W['beta_penalty'] * sc
             + W['w_idleness'] * idle_l * W['lambda_penalty'])
    j_equ = (W['w_smoothing'] * smooth_e * sc
             + W['w_overload'] * over_e * W['beta_penalty'] * sc
             + W['w_idleness'] * idle_e * W['lambda_penalty'])
    return np.column_stack([z1, z2, z3, j_lab + j_equ])


def analytic_lower_bound():
    """Component-wise lower bound on each objective, valid for every schedule.

    Not jointly attainable, but a genuine bound, so no evaluated point can fall
    below it and normalised objectives are non-negative by construction.
    """
    best_mode = DUR_T.argmin(axis=1)
    X = best_mode[None, :]
    _, ef, _ = _forward_pass(X)
    t_min = float(ef.max())                       # CPM with shortest durations
    c_min = COST_T.min(axis=1).sum() + t_min * CONFIG['daily_indirect_cost']
    g_min = CARB_T.min(axis=1).sum()
    return np.array([c_min, t_min, g_min, 0.0])   # resource index is >= 0


def normalisation_box(n=200_000, seed=12345):
    """Algorithm-independent bounding box for HV normalisation, fixed a priori.

    Lower corner: analytic per-objective lower bound.
    Upper corner: component-wise maximum over a fixed uniform sample of the mode
    space and the four uniform-mode schedules, drawn BEFORE any optimisation run
    so it cannot depend on any algorithm's output.
    """
    rng = np.random.default_rng(seed)
    hi = evaluate(np.array([[m] * N_ACT for m in range(N_MODE)])).max(axis=0)
    for start in range(0, n, 20_000):
        X = rng.integers(0, N_MODE, size=(min(20_000, n - start), N_ACT))
        hi = np.maximum(hi, evaluate(X).max(axis=0))
    return analytic_lower_bound(), hi
