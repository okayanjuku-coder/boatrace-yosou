"""荒れ狙いの買い方の検証。引数は train.py の load/build の結果を pickle した (学習, 検証) のファイル。"""
import sys, json, pickle
from collections import defaultdict
import numpy as np
sys.path.insert(0, "/home/user/boatrace-yosou"); sys.path.insert(0, "/home/user/boatrace-yosou/tools")
from train import probs_from, combos
tr, te = pickle.load(open(sys.argv[1], "rb"))
w = json.load(open("/home/user/boatrace-yosou/boatpred/weights.json"))
beta, l2, l3 = np.array(w["beta"]), w["lam2"], w["lam3"]
strats = [("単勝","top",1),("2連単","no1",1),("2連単","no1",2),("2連複","no1",1),("2連複","no1",2),("3連単","no1",1),("3連単","no1",2),("3連複","no1",1)]
rng = np.random.default_rng(0)
for name, (X, O, M) in (("2025(学習期間)", tr), ("2026(検証)", te)):
    S = X @ beta
    per = defaultdict(list)  # (th,strat) -> list of (day, stake, pay)
    for s, (d, _, _, pay) in zip(S, M):
        c = combos(probs_from(s, l2, l3)); p1 = c["単勝"][(1,)]
        for th in (0.20, 0.25, 0.30):
            if p1 >= th: continue
            for kind, mode, k in strats:
                ranked = sorted(c[kind].items(), key=lambda kv: -kv[1])
                cand = ranked if mode == "top" else [kv for kv in ranked if 1 not in kv[0]]
                y = sum(pay.get(kind, {}).get(cb, 0) for cb, _ in cand[:k])
                per[(th, kind, mode, k)].append((d, 100 * k, y))
    print("==", name)
    for key, v in per.items():
        days = sorted({x[0] for x in v}); idx = {d: i for i, d in enumerate(days)}
        st = np.zeros(len(days)); py = np.zeros(len(days))
        for d, a, b in v: st[idx[d]] += a; py[idx[d]] += b
        boots = [py[i].sum() / st[i].sum() for i in (rng.integers(0, len(days), len(days)) for _ in range(2000))]
        lo, hi = np.percentile(boots, [5, 95])
        print(key, f"n={len(v)} roi={py.sum()/st.sum():.3f} 90%CI[{lo:.2f},{hi:.2f}] P(roi>1)={np.mean(np.array(boots)>1):.2f}")
