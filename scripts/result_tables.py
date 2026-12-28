"""Review budget, planner weights, CVCL comparison, two-tier gating, individual agents and the shutdown analysis under oracle feedback.
usage: result_tables.py <elliptic | amlsim10k> [budget weights cvcl gating agents periods]"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from amifx import stats as st
from amifx.config import AGENTS, SHUTDOWN_STEP, TABLES, TIER1
from amifx.evaluate import available, group_arrays, load_run, per_seed_metrics, pooled_boot, replay_arrays, tag, test_part


def save(T, name):
    T.to_csv(TABLES / name, index=False); print(name); print(T.round(2).to_string(index=False), flush=True)


def budget(ds):
    rows = []
    for g in ["AMIF-X", "LightGBM-Collective", "Stacking", "LightGBM-AllViews", "LightGBM", "CatBoost"]:
        A = group_arrays(ds, "main", "oracle", g)
        for f in [0.01, 0.02, 0.05, 0.10, 0.20]:
            k = [st.topk(A[0], s, f) for s in A[1]]
            rows.append({"Model": g, "Budget": f"{f * 100:g}%", **{c: np.mean([x[c] for x in k]) for c in ("Precision@K", "Recall@K", "Lift@K")}})
    save(pd.DataFrame(rows), f"{ds}_budget.csv")


def weights(ds):
    W = [pd.DataFrame({int(t): v["beta"] for t, v in load_run(tag(ds, "main", "oracle", s))[1]["coefs"]["AMIF-X"].items()}).T for s in available(ds, "main", "oracle")]
    (sum(W) / len(W)).round(3).to_csv(TABLES / f"{ds}_planner_weights.csv"); print(f"{ds}_planner_weights.csv")


def cvcl(ds):
    a, b = (group_arrays(ds, "main", s, "AMIF-X") for s in ("realistic", "realistic+cvcl")); y, q = a[0], a[3]
    assert (y == b[0]).all() and (q == b[3]).all() and len(a[1]) == len(b[1])
    u, k = np.unique(q, return_inverse=True); rng = np.random.default_rng(0); P = [[st.Presorted(y, s, d) for s, d in zip(x[1], x[2])] for x in (a, b)]; D = []
    for _ in range(400):                                              # whole test steps
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)[k]
        m = [np.mean([(p.pr_auc(w), p.f1(w)) for p in x], 0) for x in P]; D.append(m[0] - m[1])
    lo, hi = np.percentile(D, [2.5, 97.5], axis=0); m = [per_seed_metrics(*x[:3]) for x in (a, b)]
    save(pd.DataFrame([dict(Data=ds, metric=c, AMIFX=m[0][c].mean(), AMIFX_sd=m[0][c].std(), CVCL=m[1][c].mean(), CVCL_sd=m[1][c].std(), lo=lo[i], hi=hi[i])
                       for i, c in enumerate(("PR-AUC", "F1"))]), f"{ds}_cvcl_steps.csv")
    rows = []
    for s in available(ds, "main", "realistic+cvcl"):
        for o, d in load_run(tag(ds, "main", "realistic+cvcl", s))[1]["cvcl"].items():
            if d:
                z = d[max(d, key=int)]; S = lambda c: sum(v[c] for v in d.values())
                rows.append({"Scenario": "realistic", "Owner": o, "pseudo_labels(final step)": z["pseudo"], "pseudo_accuracy(all refits)": 100 * (1 - S("pseudo_wrong") / S("pseudo")) if S("pseudo") else np.nan,
                             "dropped(final step)": z["dropped"], "dropped_that_were_noisy(%)": 100 * (1 - S("dropped_correct") / S("dropped")) if S("dropped") else np.nan})
    save(pd.DataFrame(rows).groupby(["Scenario", "Owner"]).mean().round(2).reset_index(), f"{ds}_cvcl_quality.csv")


def gating(ds):
    row = lambda b, act, n, A: {"Band": b, "Activation": 100 * act, "Agents/case": n, **{c: per_seed_metrics(*A[:3])[c].mean() for c in ("F1", "PR-AUC")}}
    rows = [row("all agents", 1., float(len(AGENTS)), replay_arrays(ds, "main", "oracle", AGENTS)), row("Tier-1 only", 0., 3., replay_arrays(ds, "main", "oracle", TIER1))]
    for band in [(0.1, 0.8), (0.05, 0.9), (0.02, 0.95), (0.01, 0.99)]:
        A = replay_arrays(ds, "main", "oracle", AGENTS, tier1=TIER1, band=band); act = np.mean([x.mean() for x in A[4]])
        rows.append(row(str(band), act, 3 + (len(AGENTS) - 3) * act, A))
    save(pd.DataFrame(rows), f"{ds}_gating.csv")


def agents(ds):
    v = {g: [] for g in AGENTS}
    for s in available(ds, "main", "realistic"):
        te = test_part(*load_run(tag(ds, "main", "realistic", s)))
        for g in AGENTS:
            c = te["c:AMIF-X/" + g]; v[g].append((100 * average_precision_score(te.y, c), 100 * roc_auc_score(te.y, c)))
    save(pd.DataFrame([{"Data": ds, "Agent": g, "PR-AUC": np.mean(x, 0)[0], "PR-AUC_sd": np.std(x, 0, ddof=1)[0], "ROC-AUC": np.mean(x, 0)[1], "ROC-AUC_sd": np.std(x, 0, ddof=1)[1]}
                       for g, x in v.items()]), f"agents_realistic_{ds}.csv")


def periods(ds):
    if ds != "elliptic":
        return
    rows = []
    for g in ["AMIF-X", "LightGBM-Collective", "Stacking", "LightGBM-AllViews", "LightGBM", "CatBoost", "GCN", "LightGBM-Decay"]:
        y, S, D, q = group_arrays(ds, "main", "oracle", g)
        for nm, m in [("pre-shutdown (36-42)", q < SHUTDOWN_STEP), ("post-shutdown (43-49)", q >= SHUTDOWN_STEP)]:
            ps = per_seed_metrics(y[m], S[:, m], D[:, m]); lo, hi, _ = pooled_boot(y[m], S[:, m], D[:, m], "PR-AUC", q[m], B=500)
            rows.append({"Model": g, "Period": nm, "n_illicit": int(y[m].sum()), "F1": ps.F1.mean(), "PR-AUC": ps["PR-AUC"].mean(), "PR-AUC_lo": lo, "PR-AUC_hi": hi, "ROC-AUC": ps["ROC-AUC"].mean()})
    save(pd.DataFrame(rows), "elliptic_periods.csv")


for w in sys.argv[2:] or ["budget", "weights", "cvcl", "gating", "agents", "periods"]:
    globals()[w](sys.argv[1])
