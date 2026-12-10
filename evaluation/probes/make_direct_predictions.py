#!/usr/bin/env python3
"""Per-scan disease scores read directly from the Ageft organ embeddings (no age in between), for CT-RATE, RAD-ChestCT
and INSPECT.  One recipe for the three cohorts:

  features   matched organ: its 1,024-d embedding (standardised on the fitting rows)
             all organs:    the 17 organs' 64-d projections side by side (1,088-d; the projections of the paper's readout,
                            mean / SD / PCA from CT-RATE training studies)
  model      L2-regularised logistic regression, one per finding; the penalty is chosen on 15% of the fitting patients
  scores     (a) out of fold: five folds grouped by patient over ALL scans of the cohort (column `fold`)
             (b) official split: fitted on the official training split, given for the other scans only
Run on CPU:  python make_direct_predictions.py ctrate|radchest|inspect
"""
import os, sys, json, numpy as np, pandas as pd
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("CTRATE_EMB", "/path/to/cache/CTRATE/organct_organs17_v2_perorgan_g4b2_weighted_all_slice_g512_one_per_study")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
import cohorts as ex
from sklearn.metrics import roc_auc_score
OUT = Path(__file__).parent; LAMS = (1e-3, 1e-2, 1e-1); SEED = 0
REF = np.load("/path/to/outputs/organ_runs/organct_organs17_i199999/v2_perorgan_g4b2/external_eval/readout_reference_gen_d64_raw.npz", allow_pickle=True)


def fit(X, y, lam):
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + lam * (w ** 2).sum(); l.backward(); return l
    opt.step(closure); return w.detach().numpy(), float(b.detach())


def fit_predict(X, y, grp, fit_rows, out_rows):
    """Standardise on the fitting rows, choose the penalty on 15% of the fitting patients, refit, score the other rows."""
    if y[fit_rows].sum() < 20 or (1 - y[fit_rows]).sum() < 20:
        return np.full(out_rows.sum(), np.nan)
    mu, sd = X[fit_rows].mean(0), X[fit_rows].std(0) + 1e-6; Z = ((X - mu) / sd).astype(np.float32)
    g = pd.Series(grp[fit_rows]); u = g.unique(); held = set(np.random.default_rng(SEED).permutation(u)[: max(1, int(0.15 * len(u)))]); iv = g.isin(held).to_numpy()
    Zf, yf = Z[fit_rows], y[fit_rows]; best, lam_best = -1, LAMS[1]
    if 0 < yf[iv].sum() < iv.sum():
        for lam in LAMS:
            w, b = fit(Zf[~iv], yf[~iv], lam); a = roc_auc_score(yf[iv], Zf[iv] @ w + b)
            if a > best: best, lam_best = a, lam
    w, b = fit(Zf, yf, lam_best); return Z[out_rows] @ w + b


def auc(y, s):
    ok = np.isfinite(y) & np.isfinite(s); return roc_auc_score(y[ok], s[ok]) if ok.sum() and 0 < y[ok].sum() < ok.sum() else np.nan


def main(cohort):
    if cohort == "ctrate":
        from organct.heads import CT_RATE_MATCHED_ORGANS
        organs = [str(o) for o in REF["organs"]]; X, d = ex.load_ctrate_reference(); X = X[d.i.values]
        lab = pd.concat([pd.read_csv(f"/path/to/data/CTRATE/multi_abnormality_labels/{s}_predicted_labels.csv") for s in ("train", "valid")])
        lab["study"] = lab.VolumeName.str.split("_").str[:3].str.join("_"); tasks = [c for c in lab.columns if c not in ("VolumeName", "study")]
        Y = lab.groupby("study")[tasks].max().reindex(d.study).to_numpy(np.float32); M = np.isfinite(Y)
        df = pd.DataFrame({"study_id": d.study, "patient": d.study.str.rsplit("_", n=1).str[0], "split": d.split.replace({"valid": "validation"}), "age": d.age, "male": d.male})
        match = {t: ("lungs" if o == "lung" else o) for t, o in CT_RATE_MATCHED_ORGANS.items()}; official_fit = "train"
    else:
        X, d, Y, M, tasks, organs, match, _ = ex.load_radchest() if cohort == "radchest" else ex.load_inspect()
        df = pd.DataFrame({"study_id": d.study_id.to_numpy(), "patient": d.cluster.to_numpy().astype(str), "split": d.split.to_numpy()}); official_fit = "train"
    n = len(df); grp = df.patient.to_numpy(); u = pd.unique(grp); fold_of = dict(zip(np.random.default_rng(SEED).permutation(u), np.arange(len(u)) % 5)); df["fold"] = [fold_of[g] for g in grp]
    allf = np.concatenate([((X[:, o] - REF[f"{name}/mu"]) / REF[f"{name}/sd"]) @ REF[f"{name}/Pm"] for o, name in enumerate(organs)], 1).astype(np.float32)
    istr = (df.split == official_fit).to_numpy(); rows = []
    print(f"{cohort}: scans {n}, patients {len(u)}, tasks {len(tasks)}, official split {df.split.value_counts().to_dict()}", flush=True)
    for j, t in enumerate(tasks):
        y = np.where(M[:, j], Y[:, j], np.nan).astype(np.float32); ok = M[:, j]; df[f"y|{t}"] = y; r = {"cohort": cohort, "task": t, "matched_organ": match.get(t, ""), "n": int(ok.sum()), "n_pos": int(np.nansum(y))}
        for kind, F in (("matched", X[:, organs.index(match[t])] if t in match else None), ("all", allf)):
            if F is None: continue
            oof = np.full(n, np.nan); spl = np.full(n, np.nan)
            for k in range(5):
                te = ok & (df.fold.to_numpy() == k); trk = ok & (df.fold.to_numpy() != k); oof[te] = fit_predict(F, np.nan_to_num(y), grp, trk, te)
            o_rows = ok & ~istr; spl[o_rows] = fit_predict(F, np.nan_to_num(y), grp, ok & istr, o_rows)
            df[f"oof_{kind}|{t}"] = oof; df[f"split_{kind}|{t}"] = spl
            r[f"auroc_oof_{kind}"] = auc(y, oof)
            for s in sorted(set(df.split) - {official_fit}): r[f"auroc_split_{kind}_{s}"] = auc(np.where(df.split == s, y, np.nan), spl)
        rows.append(r); print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "cohort"}, flush=True)
    df.to_csv(OUT / "data" / f"{cohort}_direct_predictions.csv.gz", index=False, float_format="%.5g"); S = pd.DataFrame(rows); S.to_csv(OUT / "stats" / f"{cohort}_direct_auroc.csv", index=False)
    num = S.select_dtypes("number").drop(columns=["n", "n_pos"]); print(cohort, "macro AUROC, all tasks:", num.mean().round(3).to_dict(), "| matched tasks:", num[S.matched_organ != ""].mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
