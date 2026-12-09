"""Score the Stage-2 encoder (frozen, 17 organ prompts) against the whole-scan models on the official
held-out split of CT-RATE, RAD-ChestCT and INSPECT, from the saved per-scan probe scores.
Prints aggregate statistics only (JSON); no per-scan data leaves the filesystem."""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata

import argparse
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data-dir", required=True, help="folder with <cohort>_direct_predictions_*.csv.gz (per-scan probe scores)")
D = ap.parse_args().data_dir
BASE = ["ctdinov3_cls", "gigaheart", "ctdinov2", "merlin"]
B = 2000


def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def run(cohort, held, ours, tasks_of):
    a = pd.read_csv(f"{D}/{cohort}_direct_predictions_ablations.csv.gz", low_memory=False)
    m = pd.read_csv(f"{D}/{cohort}_direct_predictions_all_models.csv.gz", low_memory=False)
    assert (a.study_id.values == m.study_id.values).all()
    keep = (a.split == held).values
    a, m = a[keep].reset_index(drop=True), m[keep].reset_index(drop=True)
    all_tasks = [c[2:] for c in a.columns if c.startswith("y|")]
    out = {"cohort": cohort, "split": held, "n_scans": int(keep.sum()), "sets": {}}
    for name, key, tasks in tasks_of(all_tasks, a):
        models = {"stage2": a[[f"split|{key}|{t}" for t in tasks]].values.astype(float)}
        if f"split|{key.replace('_matched', '_all')}|{tasks[0]}" in a.columns and key.endswith("_matched"):
            models["stage2_all_organs"] = a[[f"split|{key.replace('_matched', '_all')}|{t}" for t in tasks]].values.astype(float)
        for b in BASE:
            models[b] = m[[f"split|{b}|{t}" for t in tasks]].values.astype(float)
        Y = a[[f"y|{t}" for t in tasks]].values.astype(float)
        ok = ~np.isnan(Y)
        for v in models.values():
            ok &= ~np.isnan(v)           # paired: scans that every model scored and whose label is defined
        res = {"tasks": tasks, "n_per_task": ok.sum(0).tolist(), "n_pos_per_task": [int(Y[ok[:, j], j].sum()) for j in range(len(tasks))]}
        point = {k: [auc(Y[ok[:, j], j], v[ok[:, j], j]) for j in range(len(tasks))] for k, v in models.items()}
        rng = np.random.default_rng(0); n = len(Y)
        boot = {k: np.empty((B, len(tasks))) for k in models}
        i = 0
        while i < B:
            idx = rng.integers(0, n, n); good = True
            for j in range(len(tasks)):
                o = ok[idx, j]; y = Y[idx, j][o]
                if y.sum() == 0 or y.sum() == len(y):
                    good = False; break
                for k, v in models.items():
                    boot[k][i, j] = auc(y, v[idx, j][o])
            i += good
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        res["per_task"] = {k: [{"auroc": float(point[k][j]), "ci": ci(boot[k][:, j])} for j in range(len(tasks))] for k in models}
        res["macro"] = {k: {"auroc": float(np.mean(point[k])), "ci": ci(boot[k].mean(1))} for k in models}
        res["macro_diff_stage2_minus"] = {k: {"diff": float(np.mean(point["stage2"]) - np.mean(point[k])),
                                              "ci": ci(boot["stage2"].mean(1) - boot[k].mean(1))} for k in models if k != "stage2"}
        res["per_task_diff_stage2_minus"] = {k: [{"diff": float(point["stage2"][j] - point[k][j]), "ci": ci(boot["stage2"][:, j] - boot[k][:, j])}
                                                 for j in range(len(tasks))] for k in models if k != "stage2"}
        res["n_tasks_stage2_best_of_baselines"] = int(sum(point["stage2"][j] > max(point[b][j] for b in BASE) for j in range(len(tasks))))
        out["sets"][name] = res
    return out


def matched(all_tasks, a):
    t = [x for x in all_tasks if f"split|frozen_17organs_matched|{x}" in a.columns]
    return [("matched_organ", "frozen_17organs_matched", t)]


def inspect_sets(all_tasks, a):
    dr = ["1_month_mortality", "6_month_mortality", "12_month_mortality", "1_month_readmission", "6_month_readmission", "12_month_readmission"]
    return [("death_readmission_17organs", "frozen_17organs_all", dr)]


res = []
for cohort, held, fn in [("ctrate", None, matched), ("radchest", "test", matched), ("inspect", "test", inspect_sets)]:
    if held is None:
        s = pd.read_csv(f"{D}/{cohort}_direct_predictions_ablations.csv.gz", usecols=["split"]).split.unique().tolist()
        held = [x for x in s if x.startswith("val")][0]
    res.append(run(cohort, held, "frozen_17organs", fn))
json.dump(res, sys.stdout)
