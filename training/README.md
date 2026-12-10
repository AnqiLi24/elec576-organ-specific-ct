# Training and organ readout

Code for the two training stages of the encoder and for extracting organ embeddings from it. Everything here runs from
inside this folder (`training/`). Python 3.11 and PyTorch >= 2.8; see `requirement.txt`.

The code is a modified DINOv3 code base (`dinov3/`) plus a small package for CT preprocessing and downstream helpers
(`organct/`). Launchers and analysis scripts are in `scripts/`; `run_records/` holds the resolved configurations and launch
scripts of the runs reported in the paper.

## Paths

The scripts were written for a GPU cluster and contain placeholder paths: `/path/to/data` (raw CT-RATE, RAD-ChestCT and
INSPECT files and metadata), `/path/to/cache` (preprocessed HU caches), `/path/to/outputs` (checkpoints and embeddings),
`/path/to/code` (label files), `/path/to/home` (shared root). Most shell launchers take these as environment variables
(`SHARED_ROOT`, `CACHE_ROOT`, `OUTPUT_DIR`, `CONFIG_PATH`, `PYTHON_BIN`; see the head of each script); Python scripts take
them as command-line arguments (`--help`).

## Stage 1: CT pretraining of DINOv3 (self-supervised, images only)

DINOv3 ViT-L/16 continued on CT-RATE training volumes with the DINO + iBOT + KoLeo objective, on greyscale HU slices from
three planes (axial / coronal / sagittal with probability 0.50 / 0.25 / 0.25).

| step | code | record of the run |
|---|---|---|
| HU cache (1 mm, 512 px, three planes, with TotalSegmentator labels) | `scripts/preprocess_stage1_hu.sh`, `scripts/preprocess_stage1_hu.py`, `organct/stage1_preprocessing.py` | |
| Phase A: 256-px global crops, from the official DINOv3 LVD-1689M weights | `scripts/train_stage1_dinov3.sh`, config `dinov3/configs/train/organct_vitl16_g0_p0.yaml` | `run_records/stage1/phase_a_256px_config.yaml`, `run_records/stage1/run_search.sh`; teacher of iteration 74,999 kept |
| Phase B: 512-px global crops, continued from that teacher | `scripts/train_stage1_dinov3_highres.sh`, config `dinov3/configs/train/organct_vitl16_g0_p0_highres.yaml` | `run_records/stage1/phase_b_512px_launch.sh`, `phase_b_512px_config.yaml`; teacher of iteration 99,999 (25,000 iterations at 512 px) starts Stage 2 |
| teacher export | `scripts/export_stage1_teacher.py` | |

Training code: `dinov3/train/train.py`, `dinov3/train/ssl_meta_arch.py`, `dinov3/data/datasets/ctrate_hu.py`,
`dinov3/data/ct_augmentations.py`.

## Stage 2: organ prompts and mask prediction

The Stage-1 teacher continued with a learned organ prompt added to the CLS token and a convolutional mask decoder trained
against TotalSegmentator masks, while the Stage-1 self-supervised loss continues. Prompt sampling: present organ 0.75,
absent organ with an empty target mask 0.15, no prompt 0.10. 200,000 iterations at 512 px; the teacher of iteration
199,999 is the frozen encoder used in the report.

| step | code | record of the run |
|---|---|---|
| index of the slices in which each organ is present | `scripts/build_stage2_organs17_clinical_index.sh`, `scripts/build_stage2_eligible_slice_index.py` | `run_records/stage2/slice_index_metadata.json` |
| training | `scripts/train_stage2_organs17_clinical_from_stage1.sh` (calls `scripts/train_stage2_organct.sh`), config `dinov3/configs/train/organct_stage2_organs17_clinical_gray_g512.yaml` | `run_records/stage2/config.yaml` (resolved) |
| the 17 organ groups | `dinov3/data/organ_concepts.py` (`ORGANS17_CLINICAL_CONCEPTS`) | `run_records/stage2/vocabulary_provenance.json` |
| 11-organ version (comparison in Table II) | `scripts/train_organct_dinov3_core11.sh`, config `dinov3/configs/train/organct_dinov3_core11_gray_g512.yaml` | |

Training code: `dinov3/train/organct_ssl_meta_arch.py` (objective, organ prompt and mask decoder),
`dinov3/data/datasets/ctrate_organ_h5.py`, `dinov3/data/organ_augmentations.py`, `dinov3/data/organ_collate.py`.

## Organ readout (frozen encoder)

64 axial slices per scan; for each organ prompt the patch tokens are averaged under the predicted mask, and slices are
averaged with weights equal to the predicted organ area, giving 17 × 1,024 per scan.

| step | code |
|---|---|
| HU caches of the evaluation cohorts (axial, 1 mm, 512 px) | `scripts/preprocess_radchest_h5_geometryfix_parallel.py`, `scripts/preprocess_inspect_axial_h5_parallel.py` |
| organ embeddings | `scripts/extract_organs17_h5.py` (CT-RATE; INSPECT through its `nlst` mode), `scripts/extract_organs17_radchest_h5.py` |
| whole-scan CLS of an encoder without prompts (baseline) | `scripts/extract_cls_h5.py`, `scripts/extract_cls_radchest_h5.py` |
| predicted masks against TotalSegmentator | `scripts/eval_stage2_per_concept_masks.py` |

Job scripts as they were run: `run_records/extraction/`. The "CT-pretrained DINOv3, CLS" baseline was extracted from an
earlier Stage-1 checkpoint (one 256-px run from the LVD-1689M weights), not from the Phase-B teacher that Stage 2 starts
from.

The probes fitted on these embeddings are in `../evaluation/probes/`.

## Licence

The DINOv3 code in `dinov3/` is distributed under the DINOv3 License (`DINOV3_LICENSE.md`); the rest is under the Apache
License 2.0 (`LICENSE`).
