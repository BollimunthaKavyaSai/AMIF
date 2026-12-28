"""Agent sets and planners compared on the development splits, which end before the test periods (Section 5.8). The planners are
replayed on the stored agent scores of jobs.py stage 'dev'. usage: development_planners.py <elliptic | amlsim10k>"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from amifx import stats as st
from amifx.config import FEEDBACK, TABLES
from amifx.data.loader import load
from amifx.evaluate import load_run, tag, test_part
from amifx.planner import Planner, best_f1_threshold, logit, sigmoid

ds = sys.argv[1]; Z0 = load(ds).ctx(); dl = FEEDBACK["realistic"].delay; HL = (1, 2, 5, 10, None); NN = "non-negative, recency weights"; rows = []
wt = lambda q, t, h: None if h is None else .5 ** ((t - 1 - q).clip(min=0) / h)
loss = lambda y, p: -(y * np.log(np.clip(p, 1e-5, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-5, 1)))
FIXED = {"unconstrained, context": (dict(), 0), "unconstrained": (dict(context=False), 0), "unconstrained, strong penalty (C = 0.01), context": (dict(C=.01), 0),
         "non-negative": (dict(kind="nonneg", context=False), 0), "non-negative, context": (dict(kind="nonneg"), 0), "equal-weight log-odds": (dict(kind="equal"), 0),
         "mean probability": (dict(kind="mean_prob"), 0), "NeighbourRisk as anchor": (dict(kind="anchor"), 0), "unconstrained, context, recency weights": (dict(), 5)}
for sfx, name in (("+dev8", "eight agents"), ("+dev9", "nine agents"), ("+dev8full", "eight agents, FullProfile on all views")):
    for s in range(5):
        df, info = load_run(tag(ds, "dev", "realistic" + sfx, s)); sd = info["split_def"]; df = df[df.step <= sd["last"]].reset_index(drop=True); q = df.step.values; mem = info["groups"]["AMIF-X"]
        P = df[["c:AMIF-X/" + a for a in mem]].values.astype(float); Z = Z0[df.row.values]; init = q <= sd["initial_end"]; y = np.where(init, df.y.values, df.y_noisy.values)
        rev = df["r:AMIF-X"].values.astype(bool); ok = ~np.isnan(P).any(1); te = q >= sd["test_start"]; score, dec = {}, {}; k = P.shape[1] + 1
        past = {h: np.full(len(df), np.nan) for h in HL}; w = np.r_[.5, np.full(k - 1, .5 / (k - 1))]; seen = set()
        for t in np.unique(q[~init]):
            av = rev & ~init & (q + 1 + dl <= t); h = ok & (init | av); u = q == t; S, H = {}, {}
            for b in HL if sfx == "+dev9" else (2, 5, None):
                m = Planner(kind="nonneg", context=False).fit(P[h], y[h], None, wt(q[h], t, b)); H[b] = (m.score(P[h]), m.score(P[u])); past[b][u] = H[b][1]
            S[NN] = H[5]; S["mean log-odds of three half-lives (2, 5, none)"] = tuple(sigmoid(sum(logit(H[b][i]) for b in (2, 5, None)) / 3) for i in (0, 1))
            if sfx == "+dev8":
                for n, (kw, hl) in FIXED.items():
                    o = [mem.index("NeighbourRisk")] + [i for i, a in enumerate(mem) if a != "NeighbourRisk"] if kw.get("kind") == "anchor" else list(range(len(mem)))
                    m = Planner(**kw).fit(P[h][:, o], y[h], Z[h], wt(q[h], t, hl or None)); S[n] = (m.score(P[h][:, o], Z[h]), m.score(P[u][:, o], Z[u]))
            if sfx == "+dev9":
                c = [(sum(.8 ** (t - z) * loss(y[(q == z) & av], past[b][(q == z) & av]).sum() for z in np.unique(q[av])), n) for n, b in enumerate(HL)] if av.any() else [(0, 2)]
                S["half-life chosen by past loss"] = H[HL[min(c)[1]]]
                for z in np.unique(q[av]):
                    if z not in seen:
                        v = (q == z) & av & ok; seen.add(z); L = loss(y[v][:, None], np.c_[score[NN][v], P[v]]).sum(0); w = w * np.exp(-(L - L.min())); w /= w.sum(); w = .95 * w + .05 / k
                S["fixed-share mixture of planner and agents"] = (np.c_[H[5][0], P[h]] @ w, np.c_[H[5][1], P[u]] @ w)
                g = lgb.LGBMClassifier(n_estimators=100, num_leaves=7, learning_rate=.05, min_child_samples=20, n_jobs=2, random_state=s, verbose=-1).fit(logit(P[h]), y[h], sample_weight=wt(q[h], t, 5))
                S["boosted trees"] = (g.predict_proba(logit(P[h]))[:, 1], g.predict_proba(logit(P[u]))[:, 1])
                S["mean log-odds with boosted planner"] = tuple(sigmoid((logit(a) + logit(b)) / 2) for a, b in zip(H[5], S["boosted trees"]))
            for n, (a, b) in S.items():
                score.setdefault(n, np.full(len(df), np.nan))[u] = b; dec.setdefault(n, np.zeros(len(df), bool))[u] = b >= best_f1_threshold(y[h], a)
        yy = df.y.values[te]
        rows += [{"Data": ds, "agent_set": name, "planner": n, "seed": s, "PR-AUC": 100 * ap(yy, r[te]), "F1": 100 * st._prf(yy, dec[n][te])[2]} for n, r in score.items()]
T = pd.DataFrame(rows); f = TABLES / "development_candidates.csv"
if f.exists():
    old = pd.read_csv(f); T = pd.concat([old[old.Data != ds], T])
T.to_csv(f, index=False); print(T[T.Data == ds].groupby(["agent_set", "planner"])["PR-AUC"].agg(["mean", "std"]).round(2).to_string())
