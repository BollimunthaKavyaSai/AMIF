"""Forward cross-fitting for baselines whose stream scores do not depend on the historical out-of-fold scores.

For a single model only the historical part of its own score history changes, and with it the decision thresholds. Under
oracle feedback the same holds for the members of the stacks, whose fusion layer is replayed. The stored runs are read
from results/predictions_cyclic, the historical scores are recomputed with expanding windows, and complete runs are written to
results/predictions. Neural models (MLP, GCN, GraphSAGE, GAT) get no historical scores: their thresholds use the
prequential scores of the stream only, which are forward by construction.
usage: forward_baselines.py <data set> <seed> [check]      (check: reproduce the stored cyclic thresholds instead)"""
import json, os, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from amifx.config import CACHE, FEEDBACK, PRED_DIR, RESULTS
from amifx.data.loader import load
from amifx.models.learners import ENSEMBLES, forward_blocks, make_baselines
from amifx.planner import Planner, best_f1_threshold

ds, seed, check = sys.argv[1], int(sys.argv[2]), "check" in sys.argv
SRC, DST = RESULTS / "predictions_cyclic", PRED_DIR; DST.mkdir(exist_ok=True); OOF = CACHE / "oof"; OOF.mkdir(exist_ok=True, parents=True)
NEURAL, SKIP = {"MLP", "GCN", "GraphSAGE", "GAT"}, {"LightGBM-Collective", "LightGBM-SelfTrain"}       # SKIP: rerun in full by the protocol
D = load(ds); B = make_baselines(seed); y = D.y.astype(int); worst = 0

def oof(c, end, rows):
    f = OOF / f"{ds}_main_forward_{c}_s{seed}.npy"
    if not f.exists():
        init = np.where((y >= 0) & (D.step <= end))[0]; st = D.step[init]; out = np.full(len(init), np.nan, "float32")
        for b in forward_blocks(st)[1:]:
            past, cur = st < b[0], np.isin(st, b); L = B[c].clone(); L.fit(D, init[past], y[init[past]], int(b[0])); out[cur] = L.predict(D, init[cur])
        np.save(f, out); print("historical scores", c, flush=True)
    return np.load(f)

for scen in ("oracle", "realistic"):
    for sx in ("+base", "+base2", "+gnn"):
        f = SRC / f"{ds}__main__{scen}{sx}__s{seed}"
        if not Path(f"{f}.parquet").exists(): continue
        df = pd.read_parquet(f"{f}.parquet"); info = json.loads(Path(f"{f}.json").read_text()); fb = FEEDBACK[scen]
        end = info["split_def"]["initial_end"]; st = df.step.values; init = st <= end; yy = df.y.values; yo = np.where(init, yy, df.y_noisy.values); keep = {}
        shared = "r:shared" in df; key = lambda g, c: "c:" + (c if shared else f"{g}/{c}")
        for g, mem in info["groups"].items():
            if g in SKIP or (g in ENSEMBLES and not shared): continue
            for c in mem:
                if not check: df.loc[init, key(g, c)] = np.nan if c in NEURAL else oof(c, end, init)
            rev = df["r:shared" if shared else "r:" + g].values; P = np.column_stack([df[key(g, c)].values for c in mem]).astype(float); ok = ~np.isnan(P).any(1); thr, coef = {}, {}
            if g not in ENSEMBLES and not check: df["g:" + g] = df[key(g, mem[0])]
            for t in range(end + 1, info["split_def"]["last"] + 1):
                h = ok & (init | (rev & (st + 1 + fb.delay <= t)))
                if g in ENSEMBLES:
                    pl = Planner(context=False).fit(P[h], yo[h]); c_ = st == t; s_ = pl.score(P[c_])
                    if check: worst = max(worst, float(np.abs(s_ - df["g:" + g].values[c_]).max()))
                    else: df.loc[c_, "g:" + g] = s_.astype("float32")
                    thr[t] = best_f1_threshold(yo[h], pl.score(P[h])); coef[t] = {"beta": dict(zip(mem, map(float, pl.weights()[0])))}
                else: thr[t] = best_f1_threshold(yo[h], df["g:" + g].values[h])
            if check: worst = max(worst, max(abs(thr[t] - info["thresholds"][g][str(t)]) for t in thr))
            else:
                if g in ENSEMBLES: df.loc[init, "g:" + g] = np.nan; info["coefs"][g] = coef
                info["thresholds"][g] = thr; keep[g] = mem
        if check or not keep: continue
        cols = ["row", "step", "y", "y_noisy"] + list(dict.fromkeys([key(g, c) for g, m in keep.items() for c in m] + ["g:" + g for g in keep])) + (["r:shared"] if shared else ["r:" + g for g in keep])
        info.update(groups=keep, crossfit="forward", thresholds={g: info["thresholds"][g] for g in keep}); out = DST / f.name
        df[cols].to_parquet(f"{out}.parquet"); Path(f"{out}.json").write_text(json.dumps(info, indent=1)); print("saved", out.name, list(keep), flush=True)
if check: print(ds, seed, "largest deviation from the stored thresholds and fused scores:", worst)
