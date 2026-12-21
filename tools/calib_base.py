import sys, json, pickle, os
from pathlib import Path
from datetime import date
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load
from boatpred.features import race_matrix
cache = os.environ.get("ROWS_CACHE", "rows_raw.pkl")
if os.path.exists(cache):
    rows = pickle.load(open(cache, "rb"))
else:
    rows = load(Path(os.environ.get("MBRACE_DIR", "mbrace"))); pickle.dump(rows, open(cache, "wb"))
w = json.load(open(str(Path(__file__).resolve().parent.parent / "boatpred" / "weights.json"))); beta = np.array(w["beta"])
def mats(rows, early):
    X, win = [], []
    for d, p, res in rows:
        by = {b.boat: b for b in res.boats}
        X.append(race_matrix(jcd=p.jcd, boats=[{
            "course": b.boat if early else by[b.boat].course, "grade": b.grade, "nat_win": b.nat_win, "nat_2": b.nat_2,
            "loc_win": b.loc_win, "motor_2": b.motor_2, "boat_2": b.boat_2,
            "exhibition": None if early else by[b.boat].exhibition, "age": b.age, "weight": b.weight,
        } for b in sorted(p.boats, key=lambda x: x.boat)], wind=0 if early else (res.wind or 0), wave=0 if early else (res.wave or 0)))
        win.append([b.boat for b in res.boats if b.place == 1][0] - 1)
    return np.array(X), np.array(win)
cut = date(2025, 12, 31)
tr = [r for r in rows if r[0] <= cut]; te = [r for r in rows if r[0] > cut]
def probs(S, T=1.0):
    z = S / T; z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
if __name__ == "__main__":
    for early in (True, False):
        Xtr, wtr = mats(tr, early); Xte, wte = mats(te, early)
        Str, Ste = Xtr @ beta, Xte @ beta
        nll = lambda T, S, wv: -np.log(probs(S, T)[np.arange(len(S)), wv]).mean()
        T = minimize_scalar(lambda t: nll(t, Str, wtr), bounds=(0.5, 2.0), method="bounded").x
        print("== early" if early else "== full", "T=", round(T, 3), "test nll raw", round(nll(1, Ste, wte), 4), "scaled", round(nll(T, Ste, wte), 4))
        for TT in (1.0, T):
            P = probs(Ste, TT); won = np.zeros_like(P); won[np.arange(len(P)), wte] = 1
            fp, fw = P.ravel(), won.ravel()
            line = []
            for lo, hi in [(0.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.01)]:
                m = (fp >= lo) & (fp < hi)
                if m.sum(): line.append(f"{lo:.1f}:{fp[m].mean():.3f}->{fw[m].mean():.3f}(n{m.sum()})")
            print(" T", round(TT, 3), " ".join(line))
    