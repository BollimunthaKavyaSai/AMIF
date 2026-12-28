"""Elliptic++ after the dark-market shutdown: illicit cases reviewed and usable per model, and PR-AUC of every agent."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from amifx.config import AGENTS, PRED_DIR, SHUTDOWN_STEP, TABLES

R, A = [], []
for s in range(5):
    x = pd.read_parquet(PRED_DIR / f"elliptic__main__realistic__s{s}.parquet"); p = x[x.step >= SHUTDOWN_STEP]
    for g in ["AMIF-X", "LightGBM-Collective", "LightGBM-AllViews"]:
        r = p["r:" + g] & (p.y == 1)                                       # usable: recorded as illicit and available by step 49 (two-step delay)
        R.append(dict(seed=s, model=g, found=int(r.sum()), usable=int((r & (p.y_noisy == 1) & (p.step <= 46)).sum()), PR=100 * ap(p.y, p["g:" + g])))
    o = pd.read_parquet(PRED_DIR / f"elliptic__main__oracle__s{s}.parquet"); o = o[o.step >= SHUTDOWN_STEP]
    R += [dict(seed=s, model=g + " (perfect feedback)", PR=100 * ap(o.y, o["g:" + g])) for g in ["AMIF-X", "LightGBM-Collective"]]
    A += [dict(seed=s, agent=a, PR=100 * ap(p.y, p["c:AMIF-X/" + a])) for a in AGENTS]
R, A = pd.DataFrame(R), pd.DataFrame(A); R.to_csv(TABLES / "shutdown_feedback.csv", index=False); A.to_csv(TABLES / "shutdown_agents.csv", index=False)
print(R.groupby("model")[["found", "usable", "PR"]].mean().round(2)); print(A.groupby("agent").PR.agg(["mean", "std"]).round(2))
