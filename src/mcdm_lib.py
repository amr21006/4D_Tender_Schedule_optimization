"""
mcdm_lib.py -- the five MCDM operators, CRITIC weighting and the half-quadratic
consensus solver, transcribed from ConsensusDecision in the released
Federated_Model.py.

Geman-McClure potential (as implemented):
    phi(r) = r^2 / (2 (1 + (r/sigma)^2)),  sigma = 1
    half-quadratic weight w(r) = phi'(r)/r = 1 / (1 + (r/sigma)^2)^2
The multiplicative constant cancels in the normalised fixed-point update, so
sigma is the only free parameter.
"""
import numpy as np
import pandas as pd
from scipy import stats

OBJ = ["Cost", "Time", "Carbon", "Resources"]
METHODS = ["TOPSIS", "VIKOR", "PROMETHEE", "COPRAS", "EDAS"]


def vector_normalise(M):
    n = np.sqrt((M ** 2).sum(axis=0))
    n[n == 0] = 1.0
    return M / n


def critic_weights(Z):
    sigma = Z.std(axis=0)
    corr = pd.DataFrame(Z).corr().values
    conflict = (1.0 - corr).sum(axis=1)
    C = sigma * conflict
    return C / (C.sum() + 1e-9), sigma, conflict


def rank_from(score, ascending):
    return stats.rankdata(score if ascending else -score, method="ordinal")


def topsis(Z, w):
    pis, nis = Z.min(axis=0), Z.max(axis=0)
    d_p = np.sqrt((((Z - pis) * w) ** 2).sum(axis=1))
    d_n = np.sqrt((((Z - nis) * w) ** 2).sum(axis=1))
    return rank_from(d_n / (d_p + d_n + 1e-9), False)


def vikor(Z, w, v=0.5):
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    den = np.where(hi - lo == 0, 1e-9, hi - lo)
    S = (w * (Z - lo) / den).sum(axis=1)
    R = (w * (Z - lo) / den).max(axis=1)
    Sl, Sh, Rl, Rh = S.min(), S.max(), R.min(), R.max()
    if Sh == Sl: Sh += 1e-9
    if Rh == Rl: Rh += 1e-9
    Q = v * (S - Sl) / (Sh - Sl) + (1 - v) * (R - Rl) / (Rh - Rl)
    return rank_from(Q, True)


def promethee(Z, w):
    """PROMETHEE II, V-shape preference function with the criterion range as
    the strict-preference threshold."""
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    rng = np.where(hi - lo == 0, 1.0, hi - lo)
    diff = Z[None, :, :] - Z[:, None, :]
    P = np.maximum(0, diff) / rng
    pi = (P * w).sum(axis=2)
    n = Z.shape[0]
    phi = (pi.sum(axis=1) - pi.sum(axis=0)) / (n - 1)
    return rank_from(phi, False)


def copras(Z, w):
    """All four objectives are cost-type, so only the minimising sum S- exists."""
    return rank_from(1.0 / ((Z * w).sum(axis=1) + 1e-9), False)


def edas(Z, w):
    avg = Z.mean(axis=0)
    PDA = np.maximum(0, avg - Z) / (avg + 1e-9)
    NDA = np.maximum(0, Z - avg) / (avg + 1e-9)
    SP = (w * PDA).sum(axis=1); SN = (w * NDA).sum(axis=1)
    AS = 0.5 * (SP / (SP.max() + 1e-9) + (1 - SN / (SN.max() + 1e-9)))
    return rank_from(AS, False)


def all_rankings(Z, w):
    return np.vstack([topsis(Z, w), vikor(Z, w), promethee(Z, w),
                      copras(Z, w), edas(Z, w)])


def hq_consensus(R, sigma=1.0, iters=20, tol=1e-3):
    """Half-quadratic (iteratively reweighted) consensus of ranking vectors."""
    R_star = R.mean(axis=0)
    hist = []
    for _ in range(iters):
        d = R_star - R
        w = 1.0 / ((1.0 + (d / sigma) ** 2) ** 2)
        new = (w * R).sum(axis=0) / (w.sum(axis=0) + 1e-9)
        hist.append(float(np.max(np.abs(new - R_star))))
        R_star = new
        if hist[-1] < tol:
            break
    return stats.rankdata(R_star, method="ordinal"), R_star, hist
