# Linear probes on frozen embeddings

These scripts fit the probes behind every AUROC in the report and save per-scan scores; `../score_heldout.py` turns the
saved scores into the AUROCs, bootstrap intervals and paired differences in `../../results/heldout_scores.json`.

Recipe, identical for every model:

- Features. Our encoder, matched organ: that organ's 1,024-d embedding, standardised on the fitting scans. Our encoder,
  all organs: every organ's embedding projected to 64 dimensions (mean, SD and PCA fitted on CT-RATE training studies)
  and placed side by side, 17 × 64 = 1,088 features. Whole-scan baselines: their single embedding.
- Model. One L2-regularised logistic regression per finding or outcome (LBFGS). The penalty (1e-3, 1e-2 or 1e-1) is
  chosen on 15% of the fitting patients, then the model is refitted on all fitting scans.
- The `split_*` scores used in the report are fitted on the official training split and given for the held-out scans.

| script | what it does |
|---|---|
| `make_direct_predictions.py` | the probe (`fit_predict`) and the cohort folds; imported by the other two |
| `make_organ_model_predictions.py` | organ-prompted encoders: `models <cohort> frozen_17organs` gives the matched-organ and all-organ scores of the encoder in the report; `fm <cohort> <model>` gives the whole-scan baselines on RAD-ChestCT and INSPECT |
| `make_fm_direct_predictions.py` | whole-scan baselines on CT-RATE (`ctrate <model>`) and merging of their scores |
| `cohorts.py` | loaders of the RAD-ChestCT and INSPECT embeddings, labels and splits, and the finding-to-organ routing |

The scripts read embeddings and metadata from placeholder paths (`/path/to/...`, environment variable `CTRATE_EMB`); the
embeddings come from `../../training/scripts/extract_*.py`. They run on CPU.
