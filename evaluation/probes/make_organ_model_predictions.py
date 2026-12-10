#!/usr/bin/env python3
"""Second round (2026-11-26): per-scan scores of the frozen encoders and the adaptation variants, and the organ x task
matrix, with the logistic probe and the folds of make_direct_predictions.py.

Organ models (each gives one 1,024-d embedding per organ):
  ageft                       the main model (17 organs, age adaptation with per-organ heads)
  frozen_11organs                 the frozen encoder with 11 organ prompts
  frozen_17organs                 the frozen encoder with 17 organ prompts (Ageft before age adaptation)
  shared_head                     age adaptation with one shared head
  finding_supervision             age adaptation + finding supervision
  finding_supervision_converged   finding supervision, converged heads
Features as for Ageft: `matched` = the matched organ's embedding; `all` = every organ's 64-d projection side by side
(mean, SD and PCA of that model's own CT-RATE training studies; 11 x 64 for the 11-organ encoder).

    python make_organ_model_predictions.py ref <model>                  64-d projection of a model -> parts/ref64_<model>.npz
    python make_organ_model_predictions.py models <cohort> <model>      matched + all -> parts/<cohort>_<model>.pkl
    python make_organ_model_predictions.py fm <cohort> <model>          a general model's whole-scan embedding on RAD-ChestCT or
                                                                        INSPECT -> parts/<cohort>_<model>.pkl (merge with
                                                                        make_fm_direct_predictions.py <cohort> merge)
    python make_organ_model_predictions.py matrix <cohort> <i> <n>      Ageft, every organ x every task (organs i mod n)
    python make_organ_model_predictions.py merge-models <cohort>        -> data/<cohort>_direct_predictions_ablations.csv.gz
    python make_organ_model_predictions.py merge-matrix <cohort>        -> data/<cohort>_organ_task_scores.csv.gz + stats
cohort = ctrate | radchest | inspect.  CPU.
"""
import json, os, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd
import make_direct_predictions as mdp
import make_fm_direct_predictions as fm

OUT = Path(__file__).parent; PARTS = OUT / "parts"
SCR = Path("/path/to/cache/CTRATE"); EXT = Path("/path/to/outputs/organ_runs/external_embeddings")
MODELS = {
    "ageft": ("Ageft", SCR / "organct_organs17_v2_perorgan_g4b2_weighted_all_slice_g512_one_per_study"),
    "frozen_11organs": ("Frozen encoder, 11 organs", SCR / "organct_core11_weighted_all_slice_i199999_g512"),
    "frozen_17organs": ("Frozen encoder, 17 organs", SCR / "organct_organs17_weighted_all_slice_i199999_g512_one_per_study"),
    "shared_head": ("Age adaptation, shared head", SCR / "organct_organs17_ageft_ep5_weighted_all_slice_g512_one_per_study"),
    "finding_supervision": ("Age adaptation + finding supervision", SCR / "organct_organs17_v2_perorgan_concept_g4b2_weighted_all_slice_g512_one_per_study"),
    "finding_supervision_converged": ("Finding supervision, converged heads", SCR / "organct_organs17_v3_perorgan_concept_headinit_g4b2_weighted_all_slice_g512_one_per_study"),
}
GER_EXT = Path("/path/to/outputs/organ_runs/ageft_embeddings")
SETS = {"ctrate": ("oof", "split", "trainfold"), "radchest": ("oof", "split"), "inspect": ("oof", "split")}
norm = lambda o: "lungs" if o == "lung" else o


def shards(paths):
    X, ids, organs = [], [], None
    for p in paths:
        with h5py.File(p, "r", locking=False) as h:
            ok = h["completed"][:].astype(bool); X.append(h["features"][:][ok]); ids += [s.decode() for s in h["study_ids"][:][ok]]
            organs = [norm(o) for o in json.loads(h.attrs["organ_names_json"])]
    return np.concatenate(X).astype(np.float32), ids, organs


def organ_embeddings(cohort, model, df):
    """[n, organs, 1024] in the row order of the cohort's score file; `have` marks the scans the model has."""
    if cohort == "ctrate":
        d = MODELS[model][1]; X, ids, organs = shards(sorted(d.glob("train_rank*.h5")) + sorted(d.glob("test_rank*.h5")))
        vols = fm.ctrate_volume_ids(df); want = [vols[s][0] for s in df.study_id]            # the volume Ageft used
    else:
        d = (GER_EXT if model == "ageft" else EXT / model) / cohort
        if (cohort, model) == ("radchest", "frozen_11organs"): d = Path("/path/to/cache/RAD-ChestCT/organct_core11_geometryfix_v2_i199999_g512")   # lung
        X, ids, organs = shards(sorted(d.rglob("*_rank*.h5"))); want = list(df.study_id.astype(str))   # INSPECT: part*/all_rank00.h5
    row = {s: i for i, s in enumerate(ids)}; have = np.array([w in row for w in want])
    print(f"{cohort} {model}: {X.shape}, scans found {int(have.sum())} of {len(df)}", flush=True)
    return X[[row.get(w, 0) for w in want]], have, organs


S1 = Path("/path/to/outputs/organ_runs/stage1_ct_dinov3_i99999/embeddings"); AL = Path("/path/to/data/inspect/embeddings")
FM_SRC = {  # whole-scan embeddings of the general models outside CT-RATE: (format, location)
    "radchest": {"ctdinov3_cls": ("h5", S1 / "radchest"), "merlin": ("chunks", Path(fm.RAD["merlin"])), "spectre": ("chunks", Path(fm.RAD["spectre"])),
                 "gigaheart": ("chunks", Path("/path/to/outputs/radchestct/embeddings/baseline_heartaware")),
                 "ctdinov2": ("chunks", Path("/path/to/outputs/radchestct/embeddings/baseline_raw"))},
    "inspect": {"ctdinov3_cls": ("h5", S1 / "inspect"), "merlin": ("chunks", AL / "merlin_global_raw"), "spectre": ("npz", Path("/path/to/outputs/spectre_baseline/inspect/npz")),
                "gigaheart": ("chunks", AL / "iter524999_v2_baseline_heartaware"), "ctdinov2": ("chunks", AL / "iter524999_v2_baseline_raw")}}


def fm_features(cohort, model, df):
    """Whole-scan embedding of a general model in the row order of the cohort's score file; `have` marks the scans it has."""
    import torch
    kind, d = FM_SRC[cohort][model]
    if kind == "h5":
        X, ids, _ = shards(sorted(d.glob("*_rank*.h5"))); X = X[:, 0]                       # [:, 0] = CLS, [:, 1] = patch mean
    elif kind == "chunks":
        X, ids = [], []
        for f in sorted(d.rglob("*.pt")):
            x = torch.load(f, map_location="cpu", weights_only=False); X.append(np.asarray(x["features"], np.float32)); ids += [str(v) for v in x["volume_stems"]]
        X = np.concatenate(X)
    else:
        fs = sorted(d.glob("part*/inspect/*.npz")); ids = [f.stem for f in fs]; X = np.stack([np.load(f)["cls"].astype(np.float32) for f in fs])
    assert len(ids) == len(set(ids)), "duplicated scan ids"
    row = {s_: i for i, s_ in enumerate(ids)}; want = list(df.study_id.astype(str)); have = np.array([w in row for w in want])
    print(f"{cohort} {model}: {X.shape}, scans found {int(have.sum())} of {len(df)}", flush=True)
    return X[[row.get(w, 0) for w in want]].astype(np.float32), have


def run_fm(cohort, model):
    df, tasks = fm.frame(cohort); F, have = fm_features(cohort, model, df)
    score(df, tasks, lambda t: [(model, F)], SETS[cohort], have, cohort).to_pickle(PARTS / f"{cohort}_{model}.pkl"); print("done", cohort, model, flush=True)


def reference(model):
    """mean, SD and whitened PCA-64 of every organ on the CT-RATE training studies (the projection of the age readout)."""
    f = PARTS / f"ref64_{model}.npz"
    if model == "ageft":
        R = mdp.REF; return {o: (R[f"{o}/mu"], R[f"{o}/sd"], R[f"{o}/Pm"]) for o in map(str, R["organs"])}
    if not f.exists():
        df, _ = fm.frame("ctrate"); X, have, organs = organ_embeddings("ctrate", model, df); tr = (df.split == "train").to_numpy(); assert have.all()
        out = {}
        for k, o in enumerate(organs):
            A = X[tr, k].astype(np.float64); mu, sd = A.mean(0), A.std(0) + 1e-6
            _, s, Vt = np.linalg.svd((A - mu) / sd, full_matrices=False)
            out[f"{o}/mu"], out[f"{o}/sd"], out[f"{o}/Pm"] = mu, sd, Vt[:64].T / s[:64] * np.sqrt(len(A))
        np.savez(f, organs=np.array(organs), **out); print("reference", model, organs, flush=True)
    R = np.load(f, allow_pickle=True); return {o: (R[f"{o}/mu"], R[f"{o}/sd"], R[f"{o}/Pm"]) for o in map(str, R["organs"])}


def all_features(X, organs, ref):
    return np.concatenate([((X[:, k] - ref[o][0]) / ref[o][1]) @ ref[o][2] for k, o in enumerate(organs)], 1).astype(np.float32)


def matched_map(cohort):
    import cohorts as ex
    if cohort == "ctrate":
        from organct.heads import CT_RATE_MATCHED_ORGANS
        return {t: norm(o) for t, o in CT_RATE_MATCHED_ORGANS.items()}
    return dict(ex.RAD_MATCH if cohort == "radchest" else ex.INSPECT_MATCH)


def score(df, tasks, feats, kinds, have, tag):
    """feats(task) -> [(name, F)].  Scans the model lacks stay empty and are left out of every fit."""
    n = len(df); grp = df.patient.astype(str).to_numpy(); fold = df.fold.to_numpy(); istr = (df.split == "train").to_numpy(); out = {}
    for t in tasks:
        y = df[f"y|{t}"].to_numpy(np.float32); ok = np.isfinite(y) & have; y0 = np.nan_to_num(y)
        for name, F in feats(t):
            spl = np.full(n, np.nan); o_rows = ok & ~istr; spl[o_rows] = mdp.fit_predict(F, y0, grp, ok & istr, o_rows); res = {"split": spl}
            if "oof" in kinds:
                oof = np.full(n, np.nan)
                for k in range(5):
                    te = ok & (fold == k); oof[te] = mdp.fit_predict(F, y0, grp, ok & (fold != k), te)
                res["oof"] = oof
            if "trainfold" in kinds:
                tf = spl.copy()
                for k in range(5):
                    te = ok & istr & (fold == k); tf[te] = mdp.fit_predict(F, y0, grp, ok & istr & (fold != k), te)
                res["trainfold"] = tf
            for k in kinds: out[f"{k}|{name}|{t}"] = res[k]
            print(f"  {tag} {name:34s} {t:36s} " + " ".join(f"{k} {mdp.auc(y, res[k]):.3f}" for k in kinds)
                  + f" | split, not train {mdp.auc(np.where(~istr, y, np.nan), spl):.3f}", flush=True)
    return pd.DataFrame(out)


def run_models(cohort, model):
    df, tasks = fm.frame(cohort); X, have, organs = organ_embeddings(cohort, model, df); allf = all_features(X, organs, reference(model)); match = matched_map(cohort)
    feats = lambda t: ([(f"{model}_matched", X[:, organs.index(match[t])])] if t in match else []) + [(f"{model}_all", allf)]
    score(df, tasks, feats, SETS[cohort], have, cohort).to_pickle(PARTS / f"{cohort}_{model}.pkl"); print("done", cohort, model, flush=True)


def run_matrix(cohort, i, n):
    df, tasks = fm.frame(cohort); X, have, organs = organ_embeddings(cohort, "ageft", df)
    for k, o in enumerate(organs):
        if k % n != i: continue
        score(df, tasks, lambda t: [(o, X[:, k])], ("oof", "split"), have, cohort).to_pickle(PARTS / f"matrix_{cohort}_{o}.pkl")
    print("done matrix", cohort, i, flush=True)


def base(cohort):
    df, tasks = fm.frame(cohort); keep = ["study_id", "patient", "split", "fold"] + (["age", "male"] if cohort == "ctrate" else [])
    return df, tasks, {**{c: df[c] for c in keep}, **{f"y|{t}": df[f"y|{t}"] for t in tasks}}


def merge_models(cohort):
    df, tasks, cols = base(cohort); allm = pd.read_csv(OUT / "data" / f"{cohort}_direct_predictions_all_models.csv.gz") if (OUT / "data" / f"{cohort}_direct_predictions_all_models.csv.gz").exists() else None
    for kind in ("matched", "all"):                           # Ageft beside the variants
        for t in tasks:
            for s in SETS[cohort]:
                if allm is not None and f"{s}|ageft_{kind}|{t}" in allm: cols[f"{s}|ageft_{kind}|{t}"] = allm[f"{s}|ageft_{kind}|{t}"]
                elif f"{s}_{kind}|{t}" in df: cols[f"{s}|ageft_{kind}|{t}"] = df[f"{s}_{kind}|{t}"]
    models = [m for m in MODELS if m != "ageft" and (PARTS / f"{cohort}_{m}.pkl").exists()]
    for m in models:
        p = pd.read_pickle(PARTS / f"{cohort}_{m}.pkl"); assert len(p) == len(df); cols.update({c: p[c].to_numpy() for c in p.columns})
    A = pd.DataFrame(cols); A.to_csv(OUT / "data" / f"{cohort}_direct_predictions_ablations.csv.gz", index=False, float_format="%.5g")
    rows = []; ev = sorted(set(df.split) - {"train"})
    for m in ["ageft"] + models:
        for kind in ("matched", "all"):
            for t in tasks:
                if f"oof|{m}_{kind}|{t}" not in A: continue
                y = A[f"y|{t}"].to_numpy(float); r = {"task": t, "model": m, "model_label": MODELS[m][0], "features": kind, "auroc_oof": mdp.auc(y, A[f"oof|{m}_{kind}|{t}"].to_numpy(float))}
                for s in ev: r[f"auroc_split_{s}"] = mdp.auc(np.where(A.split == s, y, np.nan), A[f"split|{m}_{kind}|{t}"].to_numpy(float))
                rows.append(r)
    S = pd.DataFrame(rows); S.round(4).to_csv(OUT / "stats" / f"{cohort}_direct_auroc_ablations.csv", index=False)
    num = [c for c in S.columns if c.startswith("auroc")]; print(cohort, A.shape)
    print(S.groupby(["features", "model_label"], sort=False)[num].mean().round(3).to_string())


def merge_matrix(cohort):
    df, tasks, cols = base(cohort); match = matched_map(cohort); organs = [str(o) for o in mdp.REF["organs"]]; rows = []; ev = sorted(set(df.split) - {"train"})
    for o in organs:
        p = pd.read_pickle(PARTS / f"matrix_{cohort}_{o}.pkl"); assert len(p) == len(df); cols.update({c: p[c].to_numpy() for c in p.columns})
        for t in tasks:
            y = df[f"y|{t}"].to_numpy(float); r = {"organ": o, "task": t, "matched": int(match.get(t) == o), "auroc_oof": mdp.auc(y, p[f"oof|{o}|{t}"].to_numpy(float))}
            for s in ev: r[f"auroc_split_{s}"] = mdp.auc(np.where(df.split == s, y, np.nan), p[f"split|{o}|{t}"].to_numpy(float))
            rows.append(r)
    pd.DataFrame(cols).to_csv(OUT / "data" / f"{cohort}_organ_task_scores.csv.gz", index=False, float_format="%.5g")
    S = pd.DataFrame(rows); S.round(4).to_csv(OUT / "stats" / f"{cohort}_organ_task_auroc_logistic.csv", index=False)
    for c in [c for c in S.columns if c.startswith("auroc")]:
        M = S.pivot(index="organ", columns="task", values=c).loc[organs, tasks]; M.round(4).to_csv(OUT / "stats" / f"{cohort}_organ_task_matrix_{c}.csv")
        rk = [(M[t] > M.loc[match[t], t]).sum() + 1 for t in tasks if t in match]
        print(f"{cohort} {c}: matched organ is the best organ for {sum(r == 1 for r in rk)} of {len(rk)} routed tasks; macro matched {np.mean([M.loc[match[t], t] for t in tasks if t in match]):.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"ref": lambda: reference(a[1]), "fm": lambda: run_fm(a[1], a[2]), "models": lambda: run_models(a[1], a[2]), "matrix": lambda: run_matrix(a[1], int(a[2]), int(a[3])),
     "merge-models": lambda: merge_models(a[1]), "merge-matrix": lambda: merge_matrix(a[1])}[a[0]]()
