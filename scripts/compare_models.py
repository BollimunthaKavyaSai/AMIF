"""All models under one protocol: mean and s.d. over seeds, and a paired bootstrap over whole test steps (AMIF-X minus model).
usage: compare_models.py <elliptic | amlsim10k | amlsim100k> <static | oracle | realistic>"""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from amifx import stats as st
from amifx.config import PRED_DIR, TABLES
from amifx.evaluate import group_arrays, load_run, per_seed_metrics

ds, sc = sys.argv[1:3]; B = 400; G = set()
for f in PRED_DIR.glob(f"{ds}__main__{sc}*__s0.json"):
    if f.name[len(f"{ds}__main__{sc}"):-len("__s0.json")] in ("", "+base", "+base2", "+gnn", "+stack", "+self", "+graph"):
        G |= set(json.loads(f.read_text())["groups"])
A = {g: group_arrays(ds, "main", sc, g) for g in sorted(G)}; load_run.cache_clear(); A = {g: a for g, a in A.items() if a is not None}
y, _, _, q = A["AMIF-X"]; assert all((a[0] == y).all() and (a[3] == q).all() for a in A.values())
u, k = np.unique(q, return_inverse=True); one = np.random.default_rng(0)       # AMLSim-100K uses one random stream, the others one stream per resample
W = [np.bincount((one if ds == "amlsim100k" else np.random.default_rng(b)).integers(0, len(u), len(u)), minlength=len(u)).astype(float) for b in range(B)]


def boot(a):
    P = [st.Presorted(y, s, d) for s, d in zip(a[1], a[2])]
    return np.array([[np.mean([p.pr_auc(w[k]) for p in P]), np.mean([p.f1(w[k]) for p in P])] for w in W])


R0 = boot(A["AMIF-X"]); rows = []; ci = lambda v: f"[{np.percentile(v, 2.5):.2f}, {np.percentile(v, 97.5):.2f}]"
for g, a in A.items():
    m = per_seed_metrics(*a[:3]); r = dict(Model=g, seeds=len(a[1]), PR=m["PR-AUC"].mean(), PR_sd=m["PR-AUC"].std(), F1=m.F1.mean(), F1_sd=m.F1.std())
    if g != "AMIF-X":
        D = R0 - boot(a) if len(a[1]) == len(A["AMIF-X"][1]) else np.full((B, 2), np.nan); r.update(dPR=ci(D[:, 0]), dF1=ci(D[:, 1]))
    rows.append(r)
T = pd.DataFrame(rows).sort_values("PR", ascending=False); T.to_csv(TABLES / f"all_models_{sc}_{ds}.csv", index=False); print(T.round(2).to_string(index=False))
