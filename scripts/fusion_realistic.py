"""Fusion layer under realistic feedback, replayed on the stored member scores and reviewed labels of AMIF-X.
The reviewed cases stay those chosen by AMIF-X (open loop). Also writes one worked example per data set."""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score as ap
from amifx.config import AGENTS, FEEDBACK, TABLES
from amifx.data.loader import load
from amifx.evaluate import load_run, tag
from amifx.planner import best_f1_threshold, fit_final, logit

fb = FEEDBACK["realistic"]; rows, ex = [], {}
wo = lambda *x: [a for a in AGENTS if a not in x]                  # name: (kind, context terms, recency weights, members)
VAR = {"final planner": ("nonneg", False, True, AGENTS), "with context terms": ("nonneg", True, True, AGENTS),
       "without recency weights": ("nonneg", False, False, AGENTS), "unconstrained weights": ("learned", False, True, AGENTS),
       "unconstrained, context, no recency": ("learned", True, False, AGENTS),
       "equal-weight log-odds": ("equal", False, False, AGENTS), "mean probability": ("mean_prob", False, False, AGENTS),
       "nonlinear (LightGBM, 50 trees, 7 leaves)": ("gbm", False, True, AGENTS),
       **{"without " + a: ("nonneg", False, True, wo(a)) for a in AGENTS},
       "without the three relational agents": ("nonneg", False, True, wo("Graph", "NeighbourRisk", "CollectiveRisk"))}
for ds in sys.argv[1:] or ("elliptic", "amlsim10k"):
    Z0 = load(ds).ctx().copy()
    for s in range(5):
        df, info = load_run(tag(ds, "main", "realistic", s)); sd = info["split_def"]; st, y = df.step.values, df.y.values
        Z = Z0[df.row.values]; init = st <= sd["initial_end"]; rev = df["r:AMIF-X"].values; yo = np.where(init, y, df.y_noisy.values)
        te = st >= sd["test_start"]
        for nm, (kind, ctx, dec, mem) in VAR.items():
            P = np.column_stack([df["c:AMIF-X/" + a].values for a in mem]).astype(float); r = np.full(len(df), np.nan); d = np.zeros(len(df), int)
            for t in range(sd["test_start"], sd["last"] + 1):
                h = init | (rev & (st + 1 + fb.delay <= t)); c = st == t; z = Z if ctx else None
                if kind == "gbm":
                    X = logit(P); m = LGBMClassifier(n_estimators=50, learning_rate=.1, num_leaves=7, min_child_samples=30, random_state=s, verbosity=-1, n_jobs=2).fit(X[h], yo[h], sample_weight=.5 ** ((t - 1 - st[h]).clip(min=0) / 5))
                    f = lambda i: m.predict_proba(X[i])[:, 1]
                else:
                    m = fit_final(P[h], yo[h], st[h], t, kind, dec, ctx, Z[h]); f = lambda i: m.score(P[i], Z[i] if ctx else None)
                r[c] = f(c); th = best_f1_threshold(yo[h], f(h)); d[c] = r[c] >= th
                if s == 0 and nm == "final planner" and t == sd["test_start"] + 4:
                    q = np.where(c & (y == 1) & (d == 1))[0]; q = q[np.argsort(r[q])[len(q) // 2]]            # median-risk detected case
                    phi, psi, b = m.contributions(P[[q]], None)
                    ex[ds] = dict(row=int(df.row[q]), step=t, risk=float(r[q]), threshold=float(th), rank=int((r[c] > r[q]).sum() + 1), cases=int(c.sum()), baseline=b, context=float(psi.sum()),
                                  agents={a: [float(P[q, j]), float(phi[0, j])] for j, a in enumerate(mem)}, logit=float(logit(r[q])))
            tp = (d[te] * y[te]).sum(); rows.append(dict(Data=ds, Fusion=nm, seed=s, **{"PR-AUC": 100 * ap(y[te], r[te]), "F1": 200 * tp / (d[te].sum() + y[te].sum())}))
        if s == 0:
            print(ds, "replay equals stored run:", float(np.abs(rows[0 if ds == rows[0]["Data"] else -len(VAR)]["PR-AUC"] - 100 * ap(y[te], df["g:AMIF-X"].values[te]))), flush=True)
    pd.DataFrame([r for r in rows if r["Data"] == ds]).to_csv(TABLES / f"{ds}_fusion_realistic.csv", index=False)
    (TABLES / f"{ds}_example_case.json").write_text(json.dumps(ex[ds], indent=1))
    print(pd.DataFrame(rows).query("Data==@ds").groupby("Fusion", sort=False)[["PR-AUC", "F1"]].agg(["mean", "std"]).round(2).to_string(), json.dumps(ex[ds]), flush=True)
