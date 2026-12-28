"""Main comparison under realistic feedback: circular block bootstrap over neighbouring test steps (blocks of 1, 2 and 3 steps),
Holm correction over the baselines, and per-seed results. usage: block_bootstrap.py <elliptic | amlsim10k> [resamples]"""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from amifx import stats as st
from amifx.config import PRED_DIR, TABLES
from amifx.evaluate import group_arrays, load_run, per_seed_metrics

ds, sc = sys.argv[1], "realistic"; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; G = set()
for f in PRED_DIR.glob(f"{ds}__main__{sc}*__s0.json"):
    if f.name[len(f"{ds}__main__{sc}"):-len("__s0.json")] in ("", "+base", "+base2", "+gnn", "+stack", "+self", "+graph"):
        G |= set(json.loads(f.read_text())["groups"])
A = {g: group_arrays(ds, "main", sc, g) for g in sorted(G)}; load_run.cache_clear(); A = {g: a for g, a in A.items() if a is not None}
y, _, _, q = A["AMIF-X"]; assert all((a[0] == y).all() and (a[3] == q).all() for a in A.values())
pd.DataFrame([dict(Model=g, seed=i, **dict(zip(["PR-AUC", "F1"], r))) for g, a in A.items()
              for i, r in enumerate(per_seed_metrics(*a[:3])[["PR-AUC", "F1"]].values)]).to_csv(TABLES / f"per_seed_{sc}_{ds}.csv", index=False)
u, k = np.unique(q, return_inverse=True); n = len(u); P = {g: [st.Presorted(y, s, d) for s, d in zip(a[1], a[2])] for g, a in A.items()}; out = []
for L in (1, 2, 3):
    rng = np.random.default_rng(0); m = int(np.ceil(n / L)); D = {g: np.empty((B, 2)) for g in A}
    for b in range(B):
        i = ((rng.integers(0, n, m)[:, None] + np.arange(L)) % n).ravel()[:n]; w = np.bincount(i, minlength=n).astype(float)[k]
        for g, X in P.items():
            D[g][b] = np.mean([(p.pr_auc(w), p.f1(w)) for p in X], axis=0)
    for g in A:
        if g == "AMIF-X" or len(A[g][1]) != len(A["AMIF-X"][1]):
            continue
        for j, mt in enumerate(["PR-AUC", "F1"]):
            d = D["AMIF-X"][:, j] - D[g][:, j]; p = min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (B + 1))
            out.append(dict(block=L, metric=mt, Model=g, mean=d.mean(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=p))


def holm(p):
    o = np.argsort(p.values); a = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p.values[o])); r = np.empty(len(p)); r[o] = a
    return pd.Series(r, p.index)


T = pd.DataFrame(out); T["p_holm"] = T.groupby(["block", "metric"]).p.transform(holm)
T.to_csv(TABLES / f"block_bootstrap_{sc}_{ds}.csv", index=False); print(T.round(3).to_string(index=False))
