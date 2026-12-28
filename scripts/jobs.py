"""Experiment grid of the paper. Finished runs are skipped, so an interrupted stage can simply be started again.

  python scripts/jobs.py <stage> [<stage> ...]        (AMIFX_WORKERS, default 2; AMIFX_THREADS, default 5)

dev        development splits: three agent sets, used by development_planners.py
cyclic     stream runs of the single-model, stacked and neural baselines -> results/predictions_cyclic
main       AMIF-X, the relational and drift-aware baselines and CVCL; converts the cyclic baseline runs to forward folds
static     no feedback after the historical period
audit      cross-fitting audit with the fixed diagnostic system (Section 6.5)
check      feedback sensitivity (Section 6.6), equal-weight closed loop
amlsim100k single confirmatory test
"""
import json, os, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; RES = Path(os.environ.get("AMIFX_RESULTS", ROOT / "results")); LOGS = ROOT / "logs"
DS, SEEDS, C = ["elliptic", "amlsim10k"], range(5), "LightGBM-Collective"
FIVE = "LR,RF,XGBoost,LightGBM,CatBoost"
DIAG = dict(nr_view="all", collective_agent=False, planner="learned", planner_decay=False, context=True)     # fixed diagnostic system
SETS = {"+dev8": DIAG, "+dev9": dict(DIAG, nr_view="tx", collective_agent=True), "+dev8full": dict(DIAG, full_view="all")}


def J(ds, scen, s, base="none", suffix="", split="main", amx=None, folds="forward", agents=True, static=False, more=(), out="predictions"):
    a = ["--dataset", ds, "--split", split, "--scenario", scen, "--seed", str(s), "--baselines", base, "--crossfit", folds]
    a += (["--suffix=" + suffix] if suffix else []) + (["--amx", json.dumps(amx)] if amx else []) + ([] if agents else ["--no-agents"]) + (["--static"] if static else [])
    return out, f"{ds}__{split}__{'static' if static else scen}{suffix}__s{s}", ["run_prequential.py"] + a + list(more)


def cyc(ds, scen, s, base, suffix):
    return J(ds, scen, s, base, suffix, folds="cyclic", agents=False, out="predictions_cyclic")


REST = "MLP,LightGBM-AllViews,LR-AllViews,XGBoost-AllViews,SGC,LightGBM-Window,LightGBM-Decay,LightGBM-DDM"
G = {"dev": [J(ds, "realistic", s, suffix=n, split="dev", amx=o) for s in SEEDS for n, o in SETS.items() for ds in DS]}
G["cyclic"] = [j for ds in DS for s in SEEDS for j in (cyc(ds, "realistic", s, FIVE, "+base"), cyc(ds, "realistic", s, "LightGBM-AllViews,LightGBM-Decay", "+base2"))]
G["cyclic"] += [j for ds, n in (("elliptic", 5), ("amlsim10k", 3)) for s in range(n) for j in (cyc(ds, "oracle", s, FIVE, "+base"), cyc(ds, "oracle", s, REST, "+base2"))]
G["cyclic"] += [cyc("elliptic", "oracle", s, "GCN,GraphSAGE,GAT", "+gnn") for s in range(3)] + [cyc("amlsim10k", "oracle", s, "GCN,GraphSAGE", "+gnn") for s in range(2)]
G["main"] = [J(ds, "realistic", s, C + ",LightGBM-AllViews") for s in SEEDS for ds in DS] + [J(ds, "oracle", s, C) for s in SEEDS for ds in DS]
G["main"] += [("", f"forward_baselines_{ds}_{s}", ["forward_baselines.py", ds, str(s)]) for s in SEEDS for ds in DS]
G["main"] += [j for s in SEEDS for ds in DS for j in (J(ds, "realistic", s, FIVE, "+stack", agents=False, more=("--only", "Stacking")),
                                                   J(ds, "realistic", s, "LightGBM-SelfTrain", "+self", agents=False), J(ds, "realistic", s, "SIGN,SGC", "+graph", agents=False),
                                                   J(ds, "realistic", s, suffix="+cvcl", amx=dict(clean_hist=True, explore=.2), more=("--cvcl",)))]
G["main"] += [J("amlsim10k", "oracle", s, FIVE + ",LightGBM-AllViews,SGC", "+base", agents=False) for s in (3, 4)]
G["static"] = [J(ds, "oracle", s, FIVE + ",LightGBM-AllViews,LR-AllViews,XGBoost-AllViews,SGC," + C, static=True) for s in SEEDS for ds in DS]
G["audit"] = [J(ds, "realistic", s, C, f"+audit-{n}", amx=DIAG, folds=f) for s in SEEDS for ds in DS
              for n, f in (("cc", "cyclic"), ("fc", "forward-relational"), ("cf", "forward-history"), ("ff", "forward"))]
SW = ["r-delay0", "r-delay5", "r-budget1", "r-budget20", "r-audit0", "r-audit5", "r-fn0", "r-fn20", "r-fp0", "r-fp10", "delay2", "budget10", "noise10", "delay2-budget10"]
G["check"] = [J(ds, sc, s, C + ",LightGBM-AllViews") for s in (0, 1) for sc in SW for ds in DS]
G["check"] += [J(ds, "realistic", s, C + ",LightGBM-AllViews", "+" + p, more=("--policy", p)) for s in (0, 1) for p in ("random", "uncertainty") for ds in DS]
G["check"] += [J(ds, "realistic", s, suffix="+equal", amx=dict(planner="equal")) for s in SEEDS for ds in DS]
G["amlsim100k"] = [J("amlsim100k", "realistic", s, C + ",LightGBM-AllViews") for s in SEEDS]


def done(j):
    return (LOGS / f"{j[1]}.done").exists() if not j[0] else (RES / j[0] / f"{j[1]}.json").exists()


if __name__ == "__main__":
    if len(sys.argv) < 2 or any(x not in G for x in sys.argv[1:]):
        sys.exit(__doc__)
    LOGS.mkdir(exist_ok=True); lock = threading.Lock(); failed = []
    for stage in sys.argv[1:]:
        todo = [j for j in G[stage] if not done(j)]; it = iter(todo); print(stage, len(todo), "of", len(G[stage]), "runs to do", flush=True)

        def work():
            while True:
                with lock:
                    j = next(it, None)
                if j is None:
                    return
                env = dict(os.environ, AMIFX_THREADS=os.environ.get("AMIFX_THREADS", "5"), PYTHONUNBUFFERED="1"); t = time.time()
                if j[0]:
                    env["AMIFX_PRED_DIR"] = j[0]
                with open(LOGS / f"{j[1]}.log", "w") as f:
                    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / j[2][0])] + j[2][1:], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
                if rc:
                    failed.append(j[1])
                elif not j[0]:
                    (LOGS / f"{j[1]}.done").touch()
                print(time.strftime("%H:%M:%S"), j[1], "rc", rc, f"{time.time() - t:.0f}s", flush=True)
        T = [threading.Thread(target=work) for _ in range(1 if stage == "amlsim100k" else int(os.environ.get("AMIFX_WORKERS", 2)))]
        [x.start() for x in T]; [x.join() for x in T]
    sys.exit(f"failed: {failed}" if failed else 0)
