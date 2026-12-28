# AMIF-X

Code and result tables for *"Evidence-View Decomposition for Financial-Crime Detection under Delayed, Budgeted and Noisy
Analyst Feedback: An Explainable Relational Learning Framework"*.

AMIF-X decomposes a case into point-in-time evidence views, scores the views with specialist agents and fuses the agents with
a stacked planner. It is evaluated on Elliptic++ and on simulated money laundering (AMLSim). Analyst feedback is simulated, and
the results are benchmark evidence only.

## Model
* **Nine agents.** FullProfile (tx ∪ nb), Transaction, Neighbourhood, Temporal, Actor, Graph (two-hop propagated features),
  NeighbourRisk and CollectiveRisk (predicted risk of counterparties) use LightGBM. Anomaly is an isolation forest.
* **Planner.** Logistic stacking on out-of-sample agent log-odds with non-negative weights and recency weights (half-life of
  five steps). Its centred contributions are exact Shapley values of the planner score.
* **Thresholds** maximise F1 on each model's own out-of-sample history.
* **Forward cross-fitting.** Every historical score comes from a model fitted on earlier steps only.
* Cross-View Consensus Learning (`--cvcl`) is an optional extension and is not part of AMIF-X.

These settings are the defaults of `scripts/run_prequential.py`.

## Main results (PR-AUC, realistic feedback, five seeds)
| Data set | AMIF-X | LightGBM-Collective | LightGBM-AllViews |
|---|---|---|---|
| AMLSim-10K | 92.85 | 89.13 | 87.90 |
| AMLSim-100K | 93.53 | 90.56 | 88.71 |
| Elliptic++ | 76.08 | 76.89 | 79.30 |

On Elliptic++ AMIF-X is not better than the strongest baselines, and it loses most of its ranking ability after the
dark-market shutdown at step 43. The final configuration was selected on development data and fixed after earlier evaluations
on the Elliptic++ and AMLSim-10K test periods. AMLSim-100K was then evaluated once, with all settings fixed in advance.

## Evaluation protocols
| Protocol | Reviewed cases | Delay | Label error (FN / FP) |
|---|---|---|---|
| Static | none after the historical period | – | – |
| Oracle | all | 0 steps | 0 / 0 % |
| Realistic | top 10 % by the model's own risk + 1 % random audit | 2 steps | 10 / 2 % |

Test periods: Elliptic++ steps 36–49, AMLSim windows 11–20.

## Setup and data
```
pip install -r requirements.txt
```
Download Elliptic++ (https://github.com/git-disl/EllipticPlusPlus) and the 10K and 100K data sets of AMLSim
(https://github.com/IBM/AMLSim). Put the csv files in `data/elliptic`, `data/amlsim10k` and `data/amlsim100k`, or set
`AMIFX_ELLIPTIC`, `AMIFX_AMLSIM10K` and `AMIFX_AMLSIM100K` to their folders. PyTorch is needed only for the MLP, GCN,
GraphSAGE and GAT baselines.

## Reproduce
```
python -m amifx.data.elliptic                     # case tables
python -m amifx.data.amlsim amlsim10k
python -m amifx.data.amlsim amlsim100k
python scripts/leakage_test.py                    # point-in-time check of the features

python scripts/run_prequential.py --dataset elliptic --scenario realistic --seed 0 --baselines none     # one AMIF-X run
python scripts/jobs.py dev cyclic main static audit check amlsim100k                                  # all runs, resumable
```
Then, for `<ds>` = `elliptic` and `amlsim10k`:
```
python scripts/compare_models.py <ds> static      # also: oracle, realistic; and: amlsim100k realistic
python scripts/block_bootstrap.py <ds>
python scripts/feedback_sensitivity.py <ds>
python scripts/result_tables.py <ds>
python scripts/fusion_realistic.py <ds>
python scripts/outage_multi.py <ds> 0             # also: seeds 1 and 2
python scripts/chronology_test.py <ds>
python scripts/development_planners.py <ds>
```
and once:
```
python scripts/cross_fitting_audit.py
python scripts/diagnostics.py
python scripts/periods_realistic.py
python scripts/shutdown_feedback.py
python scripts/explain_runtime.py
python scripts/figure_architecture.py
python scripts/figures.py
```
Hardware used: 12-thread laptop CPU, 7.7 GB RAM, no GPU. All runs together take several days. Seeds are fixed, but XGBoost
scores can differ slightly with another number of threads.

The stage `cyclic` computes the stream scores of the baselines. `scripts/forward_baselines.py`, which the stage `main` calls,
then replaces their historical scores and thresholds with forward ones. Cyclic folds are used in the paper only in the audit of
Section 6.5.

## Where each result is stored
Files are in `results/tables/` unless a path is given.

| Paper | File |
|---|---|
| Table 4 | `results/leakage_test.json` |
| Tables 10, 11, 12, 14, 15, 16; Section 6.3 (static) | `all_models_<protocol>_<ds>.csv` |
| Tables 11, 12, 13 (intervals, Holm correction) | `block_bootstrap_realistic_<ds>.csv`; per seed: `per_seed_realistic_<ds>.csv` |
| Tables 17, 18 | `<ds>_fusion_realistic.csv` |
| Table 19 | `agents_realistic_<ds>.csv` |
| Section 6.5 | `chronology_blocks_<ds>.csv`, `chronology_test_<ds>.csv` |
| Table 20 | `cross_fitting_audit.csv` |
| Table 21 | `sensitivity_<ds>.csv` |
| Table 22 | `review_coverage.csv` |
| Tables 23, 24 | `elliptic_periods_realistic.csv`, `elliptic_periods.csv`; also `shutdown_*.csv` |
| Table 25 | `amlsim10k_budget.csv` |
| Table 26 | `<ds>_gating.csv`, `results/<ds>_runtime.json` |
| Tables 27, 28 | `<ds>_outage.csv` |
| Table 29 | `results/<ds>_explain.json`, `<ds>_explain_*.csv` |
| Table 30 | `amlsim10k_example_case.json` |
| Tables 31, 32 | `<ds>_cvcl_steps.csv`, `<ds>_cvcl_quality.csv` |
| Section 5.8 (configuration selection) | `development_candidates.csv` |
| Section 4 (prevalence), Section 6.8 (two missing views), further diagnostics | `prevalence.csv`, `planner_stability.csv` and `agent_calibration.csv`, `<ds>_outage_multi_s*.csv` |
| Figs. 1–4 | `results/figures/`; Fig. 3 data: `<ds>_planner_weights.csv` |

## Not included
The raw data, the feature cache and the per-run prediction files are not versioned because of their size. The commands above
regenerate them.

## Layout
```
amifx/config.py            paths, splits, seeds, feedback scenarios
amifx/data/                point-in-time case tables
amifx/models/learners.py   agents and baselines behind one fit/predict interface
amifx/planner.py           planner, contributions, threshold, two-tier gate
amifx/protocol.py          prequential protocol, feedback simulator, CVCL extension
amifx/evaluate.py, stats.py              metrics, bootstrap, replays of the fusion layer
amifx/explain.py, runtime.py, outage.py  explanation tests, timing, evidence outages
scripts/                   runs, analysis, figures
results/                   tables/, figures/, json summaries
```
