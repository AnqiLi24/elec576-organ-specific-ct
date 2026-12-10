# Organ-Specific Representation Learning for CT Foundation Models

ELEC/COMP 576 final project, Fall 2026, Rice University (Team 14: Anqi Li, Jiarong Qian, Kexin Geng).

One chest CT encoder that can be asked about a specific organ. Starting from DINOv3 ViT-L/16, we

1. continue self-supervised training (DINO + iBOT + KoLeo) on unlabelled CT-RATE slices
   (75k iterations at 256 px, then 25k at 512 px), and
2. add a learned organ prompt to the CLS token and a mask decoder trained against TotalSegmentator pseudo-masks,
   for 17 organ groups (200k iterations at 512 px; 75% present organ, 15% absent organ with an empty target, 10% no prompt).

At test time the frozen encoder predicts the requested organ's mask on each of 64 axial slices, averages patch tokens
under the mask, and weights slices by predicted organ area, giving one 1,024-d vector per organ (17 × 1,024 per scan).

## Results (frozen encoders, same logistic-regression probe for every model)

| | CT-RATE, 16 findings | RAD-ChestCT, 22 findings | INSPECT, 6 outcomes |
|---|---|---|---|
| **Ours** (matched organ; all 17 organs, 64-d each, for INSPECT) | **0.856** | **0.763** | **0.758** |
| Our CT-pretrained DINOv3 (earlier Stage-1 checkpoint), CLS token | 0.831 | 0.730 | 0.751 |
| GigaHeart | 0.811 | 0.710 | 0.738 |
| CT-pretrained DINOv2 | 0.808 | 0.699 | 0.736 |
| Merlin | 0.797 | 0.685 | 0.721 |

Mean AUROC on the official held-out splits; 95% bootstrap intervals (2,000 resamples of held-out scans) are in
`results/heldout_scores.json`.

## Repository layout

| Path | What it is |
|---|---|
| `training/` | Stage 1 and Stage 2 training, preprocessing and organ-embedding extraction (see `training/README.md`) |
| `evaluation/probes/` | The logistic-regression probes that produce the per-scan scores (see `evaluation/probes/README.md`) |
| `evaluation/score_heldout.py` | Computes per-finding and mean AUROC, bootstrap CIs and paired differences from saved per-scan probe scores |
| `results/heldout_scores.json` | Output of the script above for CT-RATE (validation), RAD-ChestCT (test) and INSPECT (test) |
| `figures/make_result_figures.py` | Report Fig. 3 (per-finding detection) and Fig. 5 (INSPECT) from the JSON |
| `figures/make_readout_ablation.py` | Report Fig. 4 (organ readout minus CLS readout, per finding) from the JSON |

Pipeline: `training/` (train the encoder, extract organ embeddings) → `evaluation/probes/` (fit probes, save per-scan
scores) → `evaluation/score_heldout.py` (AUROC and intervals) → `figures/`.

```bash
pip install numpy pandas scipy matplotlib
python evaluation/score_heldout.py --data-dir <folder with per-scan probe scores> > results/heldout_scores.json
python figures/make_result_figures.py
python figures/make_readout_ablation.py
```

The per-scan scores are derived from CT-RATE, RAD-ChestCT and INSPECT, which are available under their own data use
agreements; they are not redistributed here.

## Data

- CT-RATE: Hamamci et al., *Nature Biomedical Engineering*, 2026.
- RAD-ChestCT: Draelos et al., *Medical Image Analysis*, 2021.
- INSPECT: Huang et al., *NeurIPS*, 2023.
- Pseudo-masks: TotalSegmentator, Wasserthal et al., *Radiology: AI*, 2023.
