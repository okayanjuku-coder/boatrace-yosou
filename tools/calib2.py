"""高確率帯の再較正の係数を求める。MBRACE_DIR(K/B の lzh)と ROWS_CACHE を環境変数で指定。"""
import sys, json, pickle
from datetime import date
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from calib_base import mats, probs, beta  # reuses cached rows
from calib_base import tr, te
KNEE = 0.7
def remap(P, k):
    Q = np.where(P > KNEE, KNEE + (P - KNEE) * k, P)
    # 減らした分を他の艇に比例配分
    out = Q.copy()
    for i in range(len(P)):
        top = P[i] > KNEE
        if top.any():
            rest = ~top
            out[i, rest] = P[i, rest] * (1 - Q[i, top].sum()) / P[i, rest].sum()
    return out
for early in (True, False):
    Xtr, wtr = mats(tr, early); Xte, wte = mats(te, early)
    Ptr, Pte = probs(Xtr @ beta), probs(Xte @ beta)
    nll = lambda P, w: -np.log(P[np.arange(len(P)), w]).mean()
    k = minimize_scalar(lambda k: nll(remap(Ptr, k), wtr), bounds=(0.3, 1.2), method="bounded").x
    print("early" if early else "full", "k=", round(k, 3), "test nll", round(nll(Pte, wte), 5), "->", round(nll(remap(Pte, k), wte), 5))
    Q = remap(Pte, k); won = np.zeros_like(Q); won[np.arange(len(Q)), wte] = 1
    for lo, hi in [(.7, .8), (.8, .9), (.9, 1.01)]:
        m = (Q.ravel() >= lo) & (Q.ravel() < hi)
        if m.sum(): print("  ", lo, round(Q.ravel()[m].mean(), 3), "->", round(won.ravel()[m].mean(), 3), m.sum())
