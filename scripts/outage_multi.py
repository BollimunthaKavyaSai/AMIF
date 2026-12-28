"""Two evidence views unavailable at the same time (oracle feedback, inference-time outage). usage: outage_multi.py <data set> <seed>"""
import sys, warnings
from itertools import combinations
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from amifx.config import AGENTS, TABLES
from amifx.data.loader import Dataset, load
from amifx.evaluate import load_run, tag
from amifx.models.learners import Tabular, make_agents
from amifx.outage import CTX_SOURCE, DEPENDS
from amifx.planner import fit_final

ds, seed = sys.argv[1], int(sys.argv[2]); D = load(ds); df, _ = load_run(tag(ds, "main", "oracle", seed)); rows = []
stp, yy = df.step.values, df.y.values.astype(int); Zh = D.ctx()[df.row.values]
for t in {"elliptic": (38, 42, 46), "amlsim10k": (13, 17)}[ds]:
    lab = np.where((D.y >= 0) & (D.step < t))[0]; cases = np.where((D.y >= 0) & (D.step == t))[0]; y = D.y[cases].astype(int)
    A = make_agents(seed); [a.fit(D, lab, D.y[lab], t) for a in A.values()]
    L = Tabular("all", "all", "lgbm", seed); L.fit(D, lab, D.y[lab], t); sub = D.frame.step.values == t
    for vs in combinations(("tx", "nb", "tp", "ac", "gs"), 2):
        cols = [c for v in vs for c in D.views[v]]; cx = [c for v in vs for c in CTX_SOURCE[ds].get(v, [])]
        old = D.frame.loc[sub, cols + cx].copy(); means = {c: D.frame.loc[lab, c].mean() for c in cx}
        D.frame.loc[sub, cols] = np.nan
        for c in cx: D.frame.loc[sub, c] = means[c]
        i = np.where(sub)[0]; pos = -np.ones(D.n, int); pos[i] = np.arange(len(i)); e = sub[D.src]              # only step t is needed
        Dm = Dataset(D.name, D.frame.iloc[i].reset_index(drop=True), pos[D.src[e]], pos[D.dst[e]], D.views, D.meta); q = pos[cases]
        keep = [a for a in AGENTS if not (set(vs) & DEPENDS[a])]
        r = np.full(len(q), 0.5)
        if keep:
            P = np.column_stack([df["c:" + a].values for a in keep]); h = (stp < t) & ~np.isnan(P).any(1)
            r = fit_final(P[h], yy[h], stp[h], t).score(np.column_stack([A[a].predict(Dm, q) for a in keep]), Dm.ctx()[q])
        rows.append(dict(Data=ds, seed=seed, step=t, missing="+".join(vs), agents_left=len(keep), AMIFX=100 * ap(y, r), AllViews=100 * ap(y, L.predict(Dm, q)), base=100 * y.mean()))
        D.frame.loc[sub, cols + cx] = old
    print(t, flush=True)
pd.DataFrame(rows).to_csv(TABLES / f"{ds}_outage_multi_s{seed}.csv", index=False); print(pd.DataFrame(rows).round(1).to_string())
