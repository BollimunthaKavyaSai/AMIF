"""Cross-fitting audit with the fixed diagnostic system (jobs.py stage 'audit'): forward or cyclic folds for the relational
agent and for the planner and threshold history, realistic feedback."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from amifx import stats as st
from amifx.config import SHUTDOWN_STEP, TABLES
from amifx.evaluate import available, decisions, load_run, tag, test_part

rows = []; F = {"c": "cyclic", "f": "forward"}
for ds in ("elliptic", "amlsim10k"):
    for v in ("cc", "fc", "cf", "ff"):
        for s in available(ds, "main", f"realistic+audit-{v}"):
            df, info = load_run(tag(ds, "main", f"realistic+audit-{v}", s)); t = test_part(df, info); y = t.y.values; g = t["g:AMIF-X"].values; pre = t.step.values < SHUTDOWN_STEP
            r = {"Data": ds, "relational_folds": F[v[0]], "history_folds": F[v[1]], "seed": s, "PR-AUC": 100 * ap(y, g),
                 "F1": 100 * st._prf(y, decisions(t, info["thresholds"]["AMIF-X"], "g:AMIF-X"))[2]}
            if ds == "elliptic":
                r.update({"PR_before": 100 * ap(y[pre], g[pre]), "PR_after": 100 * ap(y[~pre], g[~pre])})
            r["Collective PR-AUC"] = 100 * ap(y, t["g:LightGBM-Collective"]); rows.append(r)
T = pd.DataFrame(rows); T.to_csv(TABLES / "cross_fitting_audit.csv", index=False)
print(T.drop(columns="seed").groupby(["Data", "relational_folds", "history_folds"]).mean().round(2).to_string())
