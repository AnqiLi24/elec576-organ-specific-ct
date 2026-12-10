#!/usr/bin/env python3
"""Per-scan disease scores of the general CT foundation models, with the recipe and the folds of make_direct_predictions.py
(added 2026-11-26).  Each model has one whole-scan embedding per scan; the probe is the same L2 logistic regression.

  ctrate    CT-adapted DINOv3 (CLS), Merlin, SPECTRE, GigaHeart, CT-pretrained DINOv2 on the 25,674 studies of
            data/ctrate_direct_predictions.csv.gz (the identical volume of every study), same `fold` column
  radchest  Merlin and SPECTRE on the 3,630 scans of data/radchest_direct_predictions.csv.gz
  (the other general models on RAD-ChestCT and all of them on INSPECT: make_organ_model_predictions.py fm; `merge` here
   collects every model that has a part file)

Three sets of scores:
  oof        out of fold over ALL scans of the cohort (as in the Ageft file)
  split      fitted on the official training split, given for the other scans
  trainfold  (CT-RATE only) the official split kept apart: a training study is scored by the model fitted on the training
             studies of the other four folds; a validation study by the model fitted on all training studies (= split).
             No validation label enters any score of this set.  Also computed for Ageft (matched organ, all organs).

    python make_fm_direct_predictions.py ctrate <model>      one model -> parts/ctrate_<model>.pkl   (CPU)
    python make_fm_direct_predictions.py radchest <model>
    python make_fm_direct_predictions.py ctrate merge        -> data/ctrate_direct_predictions_all_models.csv.gz + stats
    python make_fm_direct_predictions.py radchest merge
"""
import glob, os, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
import make_direct_predictions as mdp                       # fit_predict, auc, REF (the same code as the Ageft file)

OUT = Path(__file__).parent; PARTS = OUT / "parts"; PARTS.mkdir(exist_ok=True)
BASE = Path("/path/to/outputs/organ_runs/baselines")
CT_MODELS = {"ctdinov3_cls": "CT-adapted DINOv3, CLS", "merlin": "Merlin", "spectre": "SPECTRE", "gigaheart": "GigaHeart", "ctdinov2": "CT-pretrained DINOv2"}
RAD = {"merlin": "/path/to/outputs/merlin/radchest_global_raw_v1/embeddings/merlin_global", "spectre": "/path/to/outputs/spectre_baseline/radchest/embeddings/spectre_large"}
LABEL = {"ageft_matched": "Ageft, matched organ", "ageft_all": "Ageft, 17 organs", **CT_MODELS}


def frame(cohort):
    df = pd.read_csv(OUT / "data" / f"{cohort}_direct_predictions.csv.gz")
    tasks = [c[2:] for c in df.columns if c.startswith("y|")]
    return df, tasks


def ctrate_volume_ids(df):
    """The volume of each study that the Ageft file used (the first completed volume with a valid age), ids only."""
    CT = Path(os.environ["CTRATE_EMB"]); sids = []
    for f in sorted(CT.glob("train_rank*.h5")) + sorted(CT.glob("test_rank*.h5")):
        with h5py.File(f, "r", locking=False) as h:
            sids += [s.decode() for s, ok in zip(h["study_ids"][:], h["completed"][:].astype(bool)) if ok]
    first = {}
    for s in sids: first.setdefault("_".join(s.split("_")[:3]), []).append(s)
    return first


def global_features(model, df, cohort):
    if cohort == "radchest":
        X, ids = [], []
        for s in ("train", "valid", "test"):
            for f in sorted(glob.glob(f"{RAD[model]}/{s}_feature_chunks/*.pt")):
                x = torch.load(f, map_location="cpu", weights_only=False); X.append(np.asarray(x["features"], np.float32)); ids += list(x["volume_stems"])
        X = np.concatenate(X); row = {s: i for i, s in enumerate(ids)}
        return X[[row[s] for s in df.study_id]]
    X, ids = [], []
    for f in (BASE / model / "ctrate" / "train_rank00.h5", BASE / model / "ctrate" / "test_rank00.h5"):
        with h5py.File(f, "r", locking=False) as h:
            ok = h["completed"][:].astype(bool); X.append(h["features"][:][ok][:, 0]); ids += [s.decode() for s in h["study_ids"][:][ok]]
    X = np.concatenate(X).astype(np.float32); row = {s: i for i, s in enumerate(ids)}
    vols = ctrate_volume_ids(df); pick = []
    for st in df.study_id:                                   # the Ageft volume; all volumes of a study must be there
        c = [v for v in vols[st] if v in row]
        assert c and c[0] == vols[st][0], (model, st)
        pick.append(row[c[0]])
    return X[pick]


def ageft_features():
    import cohorts as ex
    X, d = ex.load_ctrate_reference(); X = X[d.i.values]; organs = [str(o) for o in mdp.REF["organs"]]
    allf = np.concatenate([((X[:, o] - mdp.REF[f"{n}/mu"]) / mdp.REF[f"{n}/sd"]) @ mdp.REF[f"{n}/Pm"] for o, n in enumerate(organs)], 1).astype(np.float32)
    return X, d, organs, allf


def run(cohort, model):
    df, tasks = frame(cohort); n = len(df); grp = df.patient.astype(str).to_numpy(); fold = df.fold.to_numpy(); istr = (df.split == "train").to_numpy()
    out = {}
    if model == "ageft":                                  # only the new trainfold set; oof and split are in the file
        from organct.heads import CT_RATE_MATCHED_ORGANS
        X, d, organs, allf = ageft_features(); assert (d.study.to_numpy() == df.study_id.to_numpy()).all()
        match = {t: ("lungs" if o == "lung" else o) for t, o in CT_RATE_MATCHED_ORGANS.items()}
        feats = lambda t: ([("ageft_matched", X[:, organs.index(match[t])])] if t in match else []) + [("ageft_all", allf)]
        kinds = ("trainfold",)
    else:
        F = global_features(model, df, cohort); feats = lambda t: [(model, F)]
        kinds = ("oof", "split", "trainfold") if cohort == "ctrate" else ("oof", "split")
        print(f"{cohort} {model}: features {F.shape}", flush=True)
    for t in tasks:
        y = df[f"y|{t}"].to_numpy(np.float32); ok = np.isfinite(y); y0 = np.nan_to_num(y)
        for name, Fm in feats(t):
            spl = np.full(n, np.nan); o_rows = ok & ~istr
            if "split" in kinds or "trainfold" in kinds:
                spl[o_rows] = mdp.fit_predict(Fm, y0, grp, ok & istr, o_rows) if "split" in kinds else df[f"split_{name.split('_')[1]}|{t}"].to_numpy()[o_rows]
            if "split" in kinds: out[f"split|{name}|{t}"] = spl
            if "oof" in kinds:
                oof = np.full(n, np.nan)
                for k in range(5):
                    te = ok & (fold == k); oof[te] = mdp.fit_predict(Fm, y0, grp, ok & (fold != k), te)
                out[f"oof|{name}|{t}"] = oof
            if "trainfold" in kinds:
                tf = spl.copy()
                for k in range(5):
                    te = ok & istr & (fold == k); tf[te] = mdp.fit_predict(Fm, y0, grp, ok & istr & (fold != k), te)
                out[f"trainfold|{name}|{t}"] = tf
            va = (df.split != "train").to_numpy()
            print(f"  {name:18s} {t:38s} " + " ".join(f"{k} {mdp.auc(y, out[f'{k}|{name}|{t}']):.3f}" for k in kinds)
                  + (f" | split, not train {mdp.auc(np.where(va, y, np.nan), out[f'split|{name}|{t}']):.3f}" if "split" in kinds else ""), flush=True)
    pd.DataFrame(out).to_pickle(PARTS / f"{cohort}_{model}.pkl"); print("done", cohort, model, flush=True)


def merge(cohort):
    df, tasks = frame(cohort); base = ["study_id", "patient", "split", "fold"] + (["age", "male"] if cohort == "ctrate" else [])
    cols = {c: df[c] for c in base}; cols.update({f"y|{t}": df[f"y|{t}"] for t in tasks})
    for kind in ("matched", "all"):                           # Ageft's existing scores under the new column names
        for t in tasks:
            for s in ("oof", "split"):
                if f"{s}_{kind}|{t}" in df: cols[f"{s}|ageft_{kind}|{t}"] = df[f"{s}_{kind}|{t}"]
    models = (["ageft"] if cohort == "ctrate" else []) + [m for m in CT_MODELS if (PARTS / f"{cohort}_{m}.pkl").exists()]
    for m in models:
        p = pd.read_pickle(PARTS / f"{cohort}_{m}.pkl"); assert len(p) == len(df); cols.update({c: p[c].to_numpy() for c in p.columns})
    A = pd.DataFrame(cols); A.to_csv(OUT / "data" / f"{cohort}_direct_predictions_all_models.csv.gz", index=False, float_format="%.5g")
    rows = []; ev_splits = sorted(set(df.split) - {"train"})
    names = sorted({c.split("|")[1] for c in A.columns if c.count("|") == 2}, key=lambda m_: list(LABEL).index(m_))
    for t in tasks:
        y = A[f"y|{t}"].to_numpy(float)
        for m in names:
            if f"oof|{m}|{t}" not in A: continue
            r = {"task": t, "model": m, "model_label": LABEL[m], "n": int(np.isfinite(y).sum()), "n_pos": int(np.nansum(y)), "auroc_oof": mdp.auc(y, A[f"oof|{m}|{t}"].to_numpy(float))}
            for s in ev_splits: r[f"auroc_split_{s}"] = mdp.auc(np.where(A.split == s, y, np.nan), A[f"split|{m}|{t}"].to_numpy(float))
            if f"trainfold|{m}|{t}" in A: r["auroc_trainfold_train_studies"] = mdp.auc(np.where(A.split == "train", y, np.nan), A[f"trainfold|{m}|{t}"].to_numpy(float))
            rows.append(r)
    S = pd.DataFrame(rows); S.round(4).to_csv(OUT / "stats" / f"{cohort}_direct_auroc_by_model.csv", index=False)
    num = [c for c in S.columns if c.startswith("auroc")]
    matched = set(S[S.model == "ageft_matched"].task)
    print(f"{cohort}: {A.shape[0]} scans, {A.shape[1]} columns\nmacro AUROC over the {len(matched)} tasks with a matched organ:")
    print(S[S.task.isin(matched)].groupby("model_label", sort=False)[num].mean().round(3).to_string())
    print(f"macro AUROC over all {len(tasks)} tasks:"); print(S[S.model != "ageft_matched"].groupby("model_label", sort=False)[num].mean().round(3).to_string())


if __name__ == "__main__":
    merge(sys.argv[1]) if sys.argv[2] == "merge" else run(sys.argv[1], sys.argv[2])
