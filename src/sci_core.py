"""
sci_core.py -- Faithful, vectorised re-implementation of the executed model in
Multi_Objective_Research-main/Federated_Model.py (Symbiotic Construction
Intelligence, 4D tender optimisation).

Every constant and every formula below is transcribed from that file so that
enumeration results are numerically identical to the original evaluator.
"""
import numpy as np

# ---------------------------------------------------------------- CONFIG ----
CONFIG = {
    'risk_contingency': 0.05,
    'daily_indirect_cost': 7500.0,
    'gamma_mat': 0.15, 'gamma_trans': 0.02, 'gamma_fuel': 2.5, 'gamma_waste': 0.5,
    'supplier_distance': 50,
    'w_smoothing': 0.4, 'w_overload': 0.4, 'w_idleness': 0.2,
    'beta_penalty': 10.0, 'lambda_penalty': 2.0,
    'scale': 1e-4,
}
MAX_LABOR, MAX_EQUIP = 80, 40

# ------------------------------------------------------------- CASE DATA ----
# (cost_direct, duration, material_quantity, equipment_hours, fuel, waste, labor, equipment)
ACT_NAMES = ["Site Prep", "Earthwork", "Ramp (N)", "Ramp (S)", "Drainage",
             "Retaining Wall", "Bridge Deck", "Signage", "Paving", "Inspection"]
PREDS = [[], [0], [1], [1], [3], [4], [2, 3, 5], [4], [6], [7, 8]]
METHODS = [
    [(85000, 12, 500, 100, 15, 20, 18, 8), (105000, 9, 600, 120, 18, 25, 22, 10),
     (130000, 7, 700, 140, 20, 30, 28, 12), (90000, 7, 540, 105, 16, 12, 20, 9)],
    [(320000, 20, 5000, 300, 25, 100, 35, 20), (400000, 15, 5500, 350, 30, 120, 45, 25),
     (500000, 12, 6000, 400, 35, 150, 55, 30), (350000, 12, 4800, 310, 26, 80, 40, 22)],
    [(450000, 18, 2000, 250, 20, 50, 30, 18), (550000, 14, 2200, 280, 22, 60, 38, 22),
     (680000, 11, 2500, 320, 25, 75, 48, 28), (480000, 11, 1900, 240, 20, 40, 35, 20)],
    [(450000, 18, 2000, 250, 20, 50, 30, 18), (550000, 14, 2200, 280, 22, 60, 38, 22),
     (680000, 11, 2500, 320, 25, 75, 48, 28), (480000, 11, 1900, 240, 20, 40, 35, 20)],
    [(180000, 15, 800, 100, 12, 30, 20, 10), (225000, 12, 900, 120, 14, 35, 25, 12),
     (280000, 9, 1000, 140, 16, 40, 32, 15), (195000, 9, 850, 110, 13, 20, 24, 11)],
    [(280000, 16, 1500, 180, 15, 40, 25, 15), (350000, 12, 1700, 210, 18, 50, 32, 18),
     (430000, 10, 2000, 250, 20, 60, 40, 22), (300000, 9, 1600, 190, 16, 30, 30, 16)],
    [(650000, 25, 4000, 500, 30, 80, 40, 25), (800000, 20, 4500, 550, 35, 90, 50, 30),
     (980000, 15, 5000, 600, 40, 100, 62, 38), (700000, 16, 4200, 520, 32, 50, 48, 28)],
    [(95000, 8, 200, 50, 5, 10, 12, 6), (120000, 6, 250, 60, 6, 12, 15, 8),
     (150000, 5, 300, 70, 7, 15, 18, 10), (105000, 5, 220, 55, 5, 8, 14, 7)],
    [(380000, 14, 3000, 200, 18, 60, 30, 15), (470000, 10, 3500, 240, 20, 70, 38, 20),
     (580000, 8, 4000, 280, 25, 80, 48, 25), (410000, 8, 3200, 220, 19, 45, 35, 18)],
    [(45000, 6, 0, 10, 2, 0, 10, 4), (58000, 4, 0, 15, 3, 0, 12, 5),
     (72000, 3, 0, 20, 4, 0, 15, 6), (48000, 3, 0, 12, 2.5, 0, 11, 4)],
]
N_ACT = len(METHODS)
N_MODE = 4                                  # every activity has 4 modes


def _mode_tables():
    """Per-activity (n_mode,) arrays of cost_total, duration, carbon, labor, equip."""
    cost = np.zeros((N_ACT, N_MODE)); dur = np.zeros((N_ACT, N_MODE), dtype=np.int64)
    carb = np.zeros((N_ACT, N_MODE)); lab = np.zeros((N_ACT, N_MODE))
    equ = np.zeros((N_ACT, N_MODE))
    for i, ms in enumerate(METHODS):
        for m, (c, d, mat, eh, fu, wa, lb, eq) in enumerate(ms):
            cost[i, m] = c * (1.0 + CONFIG['risk_contingency'])
            dur[i, m] = d
            carb[i, m] = (mat * CONFIG['gamma_mat']
                          + mat * CONFIG['supplier_distance'] * CONFIG['gamma_trans']
                          + eh * fu * CONFIG['gamma_fuel']
                          + wa * CONFIG['gamma_waste'])
            lab[i, m] = lb; equ[i, m] = eq
    return cost, dur, carb, lab, equ


COST_T, DUR_T, CARB_T, LAB_T, EQU_T = _mode_tables()
T_MAX = int(DUR_T.max(axis=1).sum()) + 2     # safe scheduling horizon


def _forward_pass(X):
    """CPM earliest-start forward pass. Returns es, ef, dur arrays."""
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
    """Daily aggregate usage curve (B, T_MAX) from a per-activity rate array."""
    B = es.shape[0]
    d = np.zeros((B, T_MAX + 1))
    bidx = np.arange(B)
    for i in range(N_ACT):
        s = es[:, i]; e = s + dur[:, i]
        np.add.at(d, (bidx, s), per_act[:, i])
        np.add.at(d, (bidx, e), -per_act[:, i])
    return np.cumsum(d[:, :T_MAX], axis=1)


def evaluate(X):
    """X: (B, 10) int array of mode indices -> (B, 4) objective matrix.

    Reproduces ObjectiveCalculator4D.evaluate exactly. lag_mandatory == 0 for
    every method in the released case data, so the FS lag term vanishes.
    """
    X = np.asarray(X, dtype=np.int64)
    rows = np.arange(N_ACT)
    cost = COST_T[rows, X]
    carb = CARB_T[rows, X]
    lab = LAB_T[rows, X]
    equ = EQU_T[rows, X]

    es, ef, dur = _forward_pass(X)
    makespan = ef.max(axis=1)

    z1 = cost.sum(axis=1) + makespan * CONFIG['daily_indirect_cost']
    z2 = makespan.astype(float)
    z3 = carb.sum(axis=1)

    r_lab = _profiles(es, dur, lab)
    r_equ = _profiles(es, dur, equ)

    smooth_l = (r_lab ** 2).sum(axis=1); smooth_e = (r_equ ** 2).sum(axis=1)
    over_l = (np.maximum(0.0, r_lab - MAX_LABOR) ** 2).sum(axis=1)
    over_e = (np.maximum(0.0, r_equ - MAX_EQUIP) ** 2).sum(axis=1)
    day = np.arange(T_MAX)[None, :]
    active = day < makespan[:, None]                      # r[:makespan] window
    idle_l = ((r_lab == 0) & active).sum(axis=1).astype(float)
    idle_e = ((r_equ == 0) & active).sum(axis=1).astype(float)

    sc = CONFIG['scale']; W = CONFIG
    j_lab = (W['w_smoothing'] * smooth_l * sc
             + W['w_overload'] * over_l * W['beta_penalty'] * sc
             + W['w_idleness'] * idle_l * W['lambda_penalty'])
    j_equ = (W['w_smoothing'] * smooth_e * sc
             + W['w_overload'] * over_e * W['beta_penalty'] * sc
             + W['w_idleness'] * idle_e * W['lambda_penalty'])
    z4 = j_lab + j_equ
    return np.column_stack([z1, z2, z3, z4])


def peak_resources(X):
    """Return (peak_labor, peak_equipment) per solution -- feasibility audit."""
    X = np.asarray(X, dtype=np.int64)
    rows = np.arange(N_ACT)
    es, ef, dur = _forward_pass(X)
    r_lab = _profiles(es, dur, LAB_T[rows, X])
    r_equ = _profiles(es, dur, EQU_T[rows, X])
    return r_lab.max(axis=1), r_equ.max(axis=1)


def schedule_detail(x):
    """Activity-level schedule for one solution vector."""
    X = np.asarray(x, dtype=np.int64).reshape(1, -1)
    rows = np.arange(N_ACT)
    es, ef, dur = _forward_pass(X)
    return dict(mode=X[0], es=es[0], ef=ef[0], dur=dur[0],
                labor=LAB_T[rows, X][0], equip=EQU_T[rows, X][0],
                cost=COST_T[rows, X][0], carbon=CARB_T[rows, X][0])


def nondominated_mask(F):
    """Boolean mask of the non-dominated rows of F (minimisation)."""
    n = F.shape[0]
    order = np.lexsort(F.T[::-1])
    Fs = F[order]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        rest = Fs[i + 1:]
        d = np.all(Fs[i] <= rest, axis=1) & np.any(Fs[i] < rest, axis=1)
        keep[i + 1:][d] = False
    out = np.zeros(n, dtype=bool)
    out[order[keep]] = True
    return out
