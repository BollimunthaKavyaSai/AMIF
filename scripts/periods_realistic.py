"""Elliptic++ realistic feedback: performance before and after the dark-market shutdown (diagnostic, no model change)."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from amifx.config import TABLES, SHUTDOWN_STEP
from amifx.evaluate import group_arrays, pooled_boot, per_seed_metrics
G = ["AMIF-X", "LightGBM-Collective", "LightGBM-AllViews", "Stacking", "LightGBM", "XGBoost", "CatBoost"]
A = {g: group_arrays("elliptic", "main", "realistic", g) for g in G}; G = [g for g in G if A[g] is not None and len(A[g][1]) == len(A["AMIF-X"][1])]
y, _, _, stp = A["AMIF-X"]; rows = []
for nm, m in [("pre-shutdown (36-42)", stp < SHUTDOWN_STEP), ("post-shutdown (43-49)", stp >= SHUTDOWN_STEP)]:
    for g in G:
        _, S, D, _ = A[g]; ps = per_seed_metrics(y[m], S[:, m], D[:, m]); r = {"Period": nm, "Model": g, "Illicit": int(y[m].sum()),
             "PR-AUC": ps["PR-AUC"].mean(), "F1": ps.F1.mean()}
        if g != "AMIF-X":
            lo, hi, p = pooled_boot(y[m], A["AMIF-X"][1][:, m], A["AMIF-X"][2][:, m], "PR-AUC", stp[m], B=300, block=True, ref=(S[:, m], D[:, m]))
            r.update({"d_lo": lo, "d_hi": hi, "p": p})
        rows.append(r)
pd.DataFrame(rows).to_csv(TABLES / "elliptic_periods_realistic.csv", index=False)
from sklearn.metrics import average_precision_score as ap
steps = []
for s in sorted(np.unique(stp)):
    m = stp == s
    if y[m].sum() == 0:
        continue
    steps.append({"step": int(s), "illicit": int(y[m].sum()),
                  **{g: 100 * np.mean([ap(y[m], x[m]) for x in A[g][1]]) for g in ["AMIF-X", "LightGBM-Collective", "LightGBM-AllViews"]}})
pd.DataFrame(steps).to_csv(TABLES / "elliptic_steps_realistic.csv", index=False)
print("saved")
