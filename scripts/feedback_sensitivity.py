"""Feedback sensitivity: PR-AUC and F1 per setting (seeds 0 and 1, three models). usage: feedback_sensitivity.py <elliptic | amlsim10k>"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import pandas as pd
from amifx.config import TABLES
from amifx.evaluate import available, group_arrays, load_run, per_seed_metrics

ds = sys.argv[1]; rows = []
for sc in ["realistic", "r-delay0", "r-delay5", "r-budget1", "r-budget20", "r-audit0", "r-audit5", "r-fn0", "r-fn20", "r-fp0", "r-fp10",
           "delay2", "budget10", "noise10", "delay2-budget10", "realistic+random", "realistic+uncertainty"]:
    for s in available(ds, "main", sc, seeds=[0, 1]):
        for g in ("AMIF-X", "LightGBM-Collective", "LightGBM-AllViews"):
            m = per_seed_metrics(*group_arrays(ds, "main", sc, g, seeds=[s])[:3])
            rows.append(dict(Data=ds, scenario=sc, seed=s, Model=g, PR=m["PR-AUC"][0], F1=m.F1[0]))
        load_run.cache_clear()
T = pd.DataFrame(rows); T.to_csv(TABLES / f"sensitivity_{ds}.csv", index=False)
print(T.groupby(["scenario", "Model"], sort=False)[["PR", "F1"]].mean().unstack().round(1).to_string())
