#!/usr/bin/env python3
"""Cohort loaders shared by the probe scripts: RAD-ChestCT and INSPECT organ embeddings with labels and splits, the
CT-RATE reference embeddings, and the finding-to-organ routing tables.

Copied unchanged from the loader section of the original evaluation module; only these functions and constants are kept.
env:   CTRATE_EMB  folder of the CT-RATE embedding shards (train_rank*.h5, test_rank*.h5)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

EMB = Path("/path/to/outputs/organ_runs/ageft_embeddings")

INSPECT_META = Path("/path/to/data/inspect/metadata/full")

INSPECT_TASKS = ["pe_positive", "1_month_mortality", "6_month_mortality", "12_month_mortality",
                 "1_month_readmission", "6_month_readmission", "12_month_readmission", "12_month_PH"]

INSPECT_MATCH = {"pe_positive": "lungs", "12_month_PH": "heart"}

RAD_MATCH = {"arterial_wall_calcification": "aorta", "atelectasis": "lungs", "bronchiectasis": "lungs", "cardiomegaly": "heart",
             "consolidation": "lungs", "coronary_artery_wall_calcification": "heart", "emphysema": "lungs", "hiatal_hernia": "esophagus",
             "septal_thickening": "lungs", "nodulegr1cm": "lungs", "opacity": "lungs", "bronchial_wall_thickening": "lungs",
             "pericardial_effusion": "heart", "pleural_effusion": "lungs", "fibrosis": "lungs", "groundglass": "lungs",
             "cancer_lung": "lungs", "infection_lung": "lungs", "scarring_lung": "lungs", "interstitial_lung_disease": "lungs",
             "calcification_lung": "lungs", "atherosclerosis_aorta": "aorta"}      # lymphadenopathy has no organ (22 routed labels)

SEED = 17

def read_shards(paths):
    X, ids, lab, extra = [], [], [], {}
    for p in paths:
        with h5py.File(p, "r") as h:
            ok = h["completed"][:].astype(bool)
            X.append(h["features"][:][ok]); ids += [s.decode() for s in h["study_ids"][:][ok]]
            if "labels" in h:
                lab.append(h["labels"][:][ok])
            if "patient_ids" in h:
                extra.setdefault("patient", []).extend(s.decode() for s in h["patient_ids"][:][ok])
            organs = json.loads(h.attrs["organ_names_json"])
            diseases = json.loads(h.attrs["disease_names_json"]) if "disease_names_json" in h.attrs else None
    return np.concatenate(X).astype(np.float32), ids, (np.concatenate(lab) if lab else None), extra.get("patient"), organs, diseases

def load_radchest():
    parts = {}
    for split in ("train", "valid", "test"):
        X, ids, lab, _, organs, diseases = read_shards(sorted((EMB / "radchest").glob(f"{split}_rank*.h5")))
        parts[split] = (X, pd.DataFrame({"study_id": ids, "cluster": ids, "split": split}), lab.astype(np.float32))
    X = np.concatenate([parts[s][0] for s in parts]); df = pd.concat([parts[s][1] for s in parts], ignore_index=True)
    Y = np.concatenate([parts[s][2] for s in parts]); M = np.ones_like(Y, bool)
    return X, df, Y, M, diseases, organs, RAD_MATCH, None

def load_inspect():
    X, ids, _, pats, organs, _ = read_shards(sorted((EMB / "inspect").glob("all_rank*.h5")))
    mp = pd.read_csv(INSPECT_META / "study_mapping_20250611.tsv", sep="\t").drop_duplicates("image_id")
    lab = pd.read_csv(INSPECT_META / "labels_20250611.tsv", sep="\t")
    spl = pd.read_csv(INSPECT_META / "splits_20250611.tsv", sep="\t")[["impression_id", "split"]]
    meta = mp[["impression_id", "image_id", "person_id"]].merge(lab, on="impression_id").merge(spl, on="impression_id").set_index("image_id")
    meta = meta[~meta.index.duplicated(keep=False)]                      # 12 label rows are duplicated per impression: those scans dropped
    keep = [i for i, s in enumerate(ids) if s in meta.index]
    X = X[keep]; meta = meta.loc[[ids[i] for i in keep]].reset_index()
    df = pd.DataFrame({"study_id": meta.image_id, "cluster": meta.person_id.astype(str), "split": meta.split})
    Y = np.full((len(df), len(INSPECT_TASKS)), np.nan, np.float32)
    for j, t in enumerate(INSPECT_TASKS):
        Y[:, j] = meta[t].astype(str).str.upper().map({"TRUE": 1.0, "FALSE": 0.0, "1": 1.0, "0": 0.0}).to_numpy(np.float32)   # "Censored" -> NaN (masked)
    M = np.isfinite(Y); Y = np.nan_to_num(Y)
    surv = pd.DataFrame({"time": meta.tte_mortality.astype(float), "event": (meta.is_censored_mortality.astype(str).str.upper() != "TRUE").astype(float)})
    tr, te = set(df.cluster[df.split == "train"]), set(df.cluster[df.split == "test"])
    print(f"INSPECT: {len(df)} scans, {df.cluster.nunique()} patients, splits {df.split.value_counts().to_dict()}, train/test patient overlap {len(tr & te)}", flush=True)
    return X, df, Y, M, INSPECT_TASKS, organs, INSPECT_MATCH, surv

def load_ctrate_reference():
    """CT-RATE Ageft embeddings with age/sex, one volume per study (same selection as nlst_zeroshot_generative.load_ctrate)."""
    CT = Path(os.environ["CTRATE_EMB"])
    X, sids = [], []
    for f in sorted(CT.glob("train_rank*.h5")) + sorted(CT.glob("test_rank*.h5")):
        with h5py.File(f, "r") as h:
            ok = h["completed"][:].astype(bool)
            X.append(h["features"][:][ok]); sids += [s.decode() for s in h["study_ids"][:][ok]]
    X = np.concatenate(X).astype(np.float32)
    meta = pd.concat([pd.read_csv(f"/path/to/data/CTRATE/metadata/{s}_metadata.csv") for s in ("train", "validation")]).drop_duplicates("VolumeName").set_index("VolumeName")
    rows = []
    for i, s in enumerate(sids):
        v = s + ".nii.gz"
        if v not in meta.index:
            continue
        a = str(meta.loc[v, "PatientAge"])
        if not a[:-1].isdigit():
            continue
        rows.append({"i": i, "sid": s, "study": "_".join(s.split("_")[:3]), "split": s.split("_")[0], "age": float(a[:-1]), "male": float(meta.loc[v, "PatientSex"] == "M")})
    df = pd.DataFrame(rows).drop_duplicates("study").reset_index(drop=True)
    return X, df
