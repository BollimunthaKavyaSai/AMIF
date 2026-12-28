"""Diagnostics from stored realistic-feedback runs (no refitting).

review_coverage.csv     illicit cases found by the top-risk budget and by the audit, and never reviewed
review_by_step.csv      the same per test step, with the number of recorded illicit stream labels available at that step
prevalence.csv          prevalence, chance-level PR-AUC and positives per test step
agent_calibration.csv   ECE and mean score / prevalence of each agent on the test period, spread over steps
planner_stability.csv   planner coefficients: s.d. over seeds and over refits, sign agreement
agent_correlation.csv   Spearman correlation of agent log-odds on the test period
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from amifx.config import AGENTS, FEEDBACK, PRED_DIR, SHUTDOWN_STEP, TABLES
from amifx.data.loader import load
from amifx.evaluate import load_run, tag, test_part
from amifx.planner import logit

DS = tuple(sys.argv[1:]) or ("elliptic", "amlsim10k"); fb = FEEDBACK["realistic"]; out = {k: [] for k in ("cov", "step", "prev", "cal", "coef", "corr")}
SRC = {"AMIF-X": [""], "LightGBM-Collective": [""], "LightGBM-AllViews": [""], "Stacking": ["+stack"]}

def ece(y, p, k=10):
    b = np.minimum((p * k).astype(int), k - 1)
    return 100 * sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(k) if (b == i).any())

for ds in DS:
    n = load(ds).n
    for g, sfx in SRC.items():
        for s in range(5):
            if not any((PRED_DIR / f"{tag(ds, 'main', 'realistic' + x, s)}.parquet").exists() for x in sfx):
                print("missing", ds, g, s); continue
            for x in sfx:
                if (PRED_DIR / f"{tag(ds, 'main', 'realistic' + x, s)}.parquet").exists():
                    df, info = load_run(tag(ds, "main", "realistic" + x, s))
                    if "r:" + g in df: break
            rng = np.random.default_rng(10_000 + s); rng.random(n); u = rng.random(n)[df.row.values]      # same draws as the protocol
            rev = df["r:" + g].values; sc = df["g:" + g].values; y = df.y.values; st = df.step.values
            top = np.zeros(len(df), bool)
            for t in range(info["split_def"]["initial_end"] + 1, info["split_def"]["last"] + 1):
                i = np.where(st == t)[0]; top[i[np.argsort(-sc[i], kind="stable")[:int(np.ceil(fb.budget * len(i)))]]] = True
            assert (rev == ((top | (u < fb.audit)) & (st > info["split_def"]["initial_end"]))).all()
            te = st >= info["split_def"]["test_start"]; aud = rev & ~top
            for nm, m in [("test", te)] + ([("before", te & (st < SHUTDOWN_STEP)), ("after", st >= SHUTDOWN_STEP)] if ds == "elliptic" else []):
                q = m & (y == 1); out["cov"].append(dict(Data=ds, Period=nm, Model=g, seed=s, positives=q.sum(), top=(q & top).sum(), audit=(q & aud).sum(),
                                                    never=(q & ~rev).sum(), missed_label=(q & rev & (df.y_noisy.values == 0)).sum(), reviewed=(m & rev).sum(), cases=m.sum()))
            for t in np.unique(st[te]):
                q = (st == t) & (y == 1); a = rev & (st + 1 + fb.delay <= t)
                out["step"].append(dict(Data=ds, Model=g, seed=s, step=t, positives=q.sum(), top=(q & top).sum(), audit=(q & aud).sum(), never=(q & ~rev).sum(),
                                        available_recorded_illicit=(a & (df.y_noisy.values == 1)).sum(),
                                        available_after_shutdown=(a & (y == 1) & (df.y_noisy.values == 1) & (st >= SHUTDOWN_STEP)).sum() if ds == "elliptic" else -1))
    B, C, R = [], [], []
    for s in range(5):
        df, info = load_run(tag(ds, "main", "realistic", s)); te = test_part(df, info); y = te.y.values
        if s == 0:
            for t, h in te.groupby("step"): out["prev"].append(dict(Data=ds, step=t, cases=len(h), positives=int(h.y.sum()), prevalence=100 * h.y.mean()))
        for a in AGENTS + ["AMIF-X"]:
            p = te["g:AMIF-X" if a == "AMIF-X" else "c:AMIF-X/" + a].values.astype(float)
            out["cal"].append(dict(Data=ds, Agent=a, seed=s, ECE=ece(y, p), mean_ratio=p.mean() / y.mean(), median_logit_sd=pd.Series(logit(p)).groupby(te.step.values).median().std()))
        B.append([[info["coefs"]["AMIF-X"][str(t)]["beta"][a] for a in AGENTS] for t in sorted(te.step.unique())])
        R.append(pd.DataFrame({a: logit(te["c:AMIF-X/" + a].values) for a in AGENTS}).corr("spearman").values)
    B = np.array(B)                                                                     # seeds x refits x agents
    for j, a in enumerate(AGENTS):
        b = B[:, :, j]; out["coef"].append(dict(Data=ds, Agent=a, mean=b.mean(), sd_seeds=b.std(0, ddof=1).mean(), sd_refits=b.std(1, ddof=1).mean(), same_sign=100 * max((b > 0).mean(), (b < 0).mean())))
    out["corr"].append(pd.DataFrame(np.mean(R, 0), AGENTS, AGENTS).assign(Data=ds))
pd.DataFrame(out["cov"]).to_csv(TABLES / "review_coverage.csv", index=False); pd.DataFrame(out["step"]).to_csv(TABLES / "review_by_step.csv", index=False)
pd.DataFrame(out["prev"]).to_csv(TABLES / "prevalence.csv", index=False); pd.DataFrame(out["cal"]).to_csv(TABLES / "agent_calibration.csv", index=False)
pd.DataFrame(out["coef"]).to_csv(TABLES / "planner_stability.csv", index=False); pd.concat(out["corr"]).to_csv(TABLES / "agent_correlation.csv")
