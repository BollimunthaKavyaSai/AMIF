"""Chronology test of the historical out-of-fold scores. For every scored historical block, all labels from the start of the block
onwards are flipped and all features of later steps are negated; the agents are refitted and the block is scored again. Forward
folds must give identical scores. Cyclic folds are the control. usage: chronology_test.py <elliptic | amlsim10k>"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from amifx.config import SPLITS, TABLES
from amifx.data.loader import load
from amifx.models.learners import forward_blocks, make_agents

ds = sys.argv[1]; end = SPLITS[ds]["main"].initial_end; D = load(ds); y = D.y.astype(int); R = []
init = np.where((y >= 0) & (D.step <= end))[0]; st = D.step[init]; B = forward_blocks(st)
pd.DataFrame([dict(data=ds, block=i + 1, scored_steps=f"{b[0]}-{b[-1]}", fitted_on="none (excluded)" if i == 0 else f"{B[0][0]}-{B[i - 1][-1]}", cases=int(np.isin(st, b).sum()),
                   illicit=int(y[init][np.isin(st, b)].sum())) for i, b in enumerate(B)]).to_csv(TABLES / f"chronology_blocks_{ds}.csv", index=False)


def neg(after):
    m = np.where(D.step > after)[0]
    for a in D._cache.values():
        if isinstance(a, np.ndarray) and a.ndim == 2 and len(a) == D.n and a.dtype.kind == "f":
            a[m] *= -1


def score(proto, trm, cur, lab, t):
    L = proto.clone(); L.fit(D, init[trm], lab[init[trm]], t); return L.predict(D, init[cur])


fold = pd.Series(st).map({s: k % 3 for k, s in enumerate(np.unique(st))}).values
for nm, proto in make_agents(0).items():
    for mode in ("forward", "cyclic"):
        if hasattr(proto, "crossfit"):
            proto.crossfit = mode
        units = [(b, st < b[0], np.isin(st, b)) for b in B[1:]] if mode == "forward" else [(np.unique(st[fold == 0]), fold != 0, fold == 0)]
        for b, trm, cur in units:
            a = score(proto, trm, cur, y, int(b[0])); y2 = y.copy(); keep = np.ones(cur.sum(), bool)
            if mode == "forward":
                last = b[-1]; q = (D.step >= b[0]) & (y >= 0)
            else:                                                     # judge the middle held-out step: corrupt only what lies after it
                last = b[len(b) // 2]; q = (D.step > last) & (y >= 0); keep = st[cur] == last
            y2[q] = 1 - y2[q]; neg(last)
            try:
                c = score(proto, trm, cur, y2, int(b[0]))
            finally:
                neg(last)
            a, c = a[keep], c[keep]; ch = ~((a == c) | (np.isnan(a) & np.isnan(c)))
            R.append(dict(data=ds, agent=nm, folds=mode, scored=f"{b[0]}-{b[-1]}" if mode == "forward" else f"step {last}", cases=len(a), changed=int(ch.sum()),
                          max_abs_change=float(np.nanmax(np.abs(a - c))) if ch.any() else 0.0, identical=not ch.any())); print(R[-1], flush=True)
F = pd.DataFrame(R); F.to_csv(TABLES / f"chronology_test_{ds}.csv", index=False); print(F.groupby("folds").agg(tests=("identical", "size"), identical=("identical", "sum")))
