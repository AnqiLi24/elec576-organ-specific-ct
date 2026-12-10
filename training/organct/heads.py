"""Portable CT-RATE and RAD-ChestCT head bundles for Organct."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F


ORGAN_LABELS = {
    "spleen": 1,
    "kidneys": 2,
    "liver": 5,
    "stomach": 6,
    "pancreas": 7,
    "lung": 10,
    "esophagus": 15,
    "trachea": 16,
    "intestine": 18,
    "heart": 51,
    "aorta": 52,
}
ORGAN_ORDER = tuple(ORGAN_LABELS)
CT_RATE_MATCHED_ORGANS = {
    "Arterial wall calcification": "aorta",
    "Coronary artery wall calcification": "heart",
    "Cardiomegaly": "heart",
    "Pericardial effusion": "heart",
    "Atelectasis": "lung",
    "Bronchiectasis": "lung",
    "Consolidation": "lung",
    "Emphysema": "lung",
    "Interlobular septal thickening": "lung",
    "Lung nodule": "lung",
    "Lung opacity": "lung",
    "Mosaic attenuation pattern": "lung",
    "Peribronchial thickening": "lung",
    "Pleural effusion": "lung",
    "Pulmonary fibrotic sequela": "lung",
    "Hiatal hernia": "esophagus",
}
RAD_CHEST_MATCHED_ORGANS = {
    "arterial_wall_calcification": "aorta",
    "atherosclerosis_aorta": "aorta",
    "coronary_artery_wall_calcification": "heart",
    "cardiomegaly": "heart",
    "pericardial_effusion": "heart",
    "atelectasis": "lung",
    "bronchiectasis": "lung",
    "bronchial_wall_thickening": "lung",
    "consolidation": "lung",
    "emphysema": "lung",
    "fibrosis": "lung",
    "groundglass": "lung",
    "interstitial_lung_disease": "lung",
    "septal_thickening": "lung",
    "scarring_lung": "lung",
    "opacity": "lung",
    "nodulegr1cm": "lung",
    "cancer_lung": "lung",
    "infection_lung": "lung",
    "pleural_effusion": "lung",
    "calcification_lung": "lung",
    "hiatal_hernia": "esophagus",
}
CTRATE_BUNDLE_FORMAT = "organct_ctrate_heads"
RADCHEST_BUNDLE_FORMAT = "organct_radchest_heads"
# Backward-compatible public name used by the first CT-RATE release.
BUNDLE_FORMAT = CTRATE_BUNDLE_FORMAT
BUNDLE_VERSION = 1


def _torch_load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch < 2.0
        return torch.load(path, map_location="cpu")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _head_tensors(
    state_dict: Mapping[str, torch.Tensor],
    num_diseases: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    first_weights = []
    first_biases = []
    second_weights = []
    second_biases = []
    for index in range(num_diseases):
        prefix = f"heads.{index}.net."
        first_weights.append(state_dict[prefix + "0.weight"].float())
        first_biases.append(state_dict[prefix + "0.bias"].float())
        second_weights.append(state_dict[prefix + "3.weight"].float().squeeze(0))
        second_biases.append(state_dict[prefix + "3.bias"].float().squeeze(0))
    return (
        torch.stack(first_weights),
        torch.stack(first_biases),
        torch.stack(second_weights),
        torch.stack(second_biases),
    )


def build_head_bundle(
    heads_root: Path | str,
    output_path: Path | str,
    teacher_checkpoint: Path | str | None = None,
) -> dict:
    """Combine the 11 per-organ multitask checkpoints into one tensor bundle."""
    heads_root = Path(heads_root).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    checkpoints = sorted(heads_root.glob("*/multitask_classifier.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no multitask_classifier.pt files below {heads_root}")

    by_organ = {}
    for checkpoint in checkpoints:
        payload = _torch_load(checkpoint)
        metadata = payload.get("metadata", {})
        organ = str(metadata.get("organ_name", "")).lower()
        if organ not in ORGAN_LABELS:
            raise ValueError(f"{checkpoint}: unknown organ_name={organ!r}")
        if organ in by_organ:
            raise ValueError(f"duplicate head checkpoint for organ {organ}")
        if int(metadata.get("organ_label", -1)) != ORGAN_LABELS[organ]:
            raise ValueError(f"{checkpoint}: organ name/label mismatch")
        by_organ[organ] = (checkpoint, payload)
    missing = [organ for organ in ORGAN_ORDER if organ not in by_organ]
    if missing:
        raise ValueError(f"missing organ heads: {missing}")

    reference_metadata = by_organ[ORGAN_ORDER[0]][1]["metadata"]
    disease_names = list(reference_metadata["disease_names"])
    feature_dim = int(reference_metadata["feature_dim"])
    hidden_dim = int(by_organ[ORGAN_ORDER[0]][1]["args"]["classifier_hidden_dim"])
    dropout = float(by_organ[ORGAN_ORDER[0]][1]["args"]["dropout"])
    organ_tensors = []
    sources = {}
    validation = {}
    for organ in ORGAN_ORDER:
        checkpoint, payload = by_organ[organ]
        metadata = payload["metadata"]
        args = payload["args"]
        if list(metadata["disease_names"]) != disease_names:
            raise ValueError(f"{checkpoint}: disease order differs from other heads")
        if int(metadata["feature_dim"]) != feature_dim:
            raise ValueError(f"{checkpoint}: feature_dim differs from other heads")
        if int(args["classifier_hidden_dim"]) != hidden_dim:
            raise ValueError(f"{checkpoint}: hidden_dim differs from other heads")
        if float(args["dropout"]) != dropout:
            raise ValueError(f"{checkpoint}: dropout differs from other heads")
        tensors = _head_tensors(payload["classifier"], len(disease_names))
        if tensors[0].shape != (len(disease_names), hidden_dim, feature_dim):
            raise ValueError(f"{checkpoint}: unexpected first-layer shape")
        organ_tensors.append(tensors)
        sources[organ] = str(checkpoint.relative_to(heads_root))
        validation[organ] = payload.get("valid_rows", [])

    state = {
        "w1": torch.stack([item[0] for item in organ_tensors]),
        "b1": torch.stack([item[1] for item in organ_tensors]),
        "w2": torch.stack([item[2] for item in organ_tensors]),
        "b2": torch.stack([item[3] for item in organ_tensors]),
    }
    teacher = None
    if teacher_checkpoint is not None:
        teacher_path = Path(teacher_checkpoint).expanduser().resolve()
        if not teacher_path.is_file():
            raise FileNotFoundError(teacher_path)
        teacher = {
            "filename": teacher_path.name,
            "sha256": sha256_file(teacher_path),
            "size_bytes": teacher_path.stat().st_size,
        }
    bundle = {
        "format": CTRATE_BUNDLE_FORMAT,
        "format_version": BUNDLE_VERSION,
        "dataset": "ctrate",
        "task": "ct-rate-multilabel-classification",
        "pooling": "mask_patch_area_weighted_all_slices",
        "preprocessing_mode": "training_legacy",
        "preprocessed_depth": 512,
        "planes": ["axial"],
        "frames_per_volume": 64,
        "recommended_inference_batch_size": 16,
        "feature_dim": feature_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "organ_names": list(ORGAN_ORDER),
        "organ_labels": [ORGAN_LABELS[name] for name in ORGAN_ORDER],
        "disease_names": disease_names,
        "matched_organs": dict(CT_RATE_MATCHED_ORGANS),
        "teacher_checkpoint": teacher,
        "source_checkpoints": sources,
        "validation_rows": validation,
        "state_dict": state,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)
    return bundle


def build_radchest_head_bundle(
    heads_root: Path | str,
    output_path: Path | str,
    teacher_checkpoint: Path | str | None = None,
) -> dict:
    """Combine the 11 released RAD-ChestCT ``classifier.pt`` checkpoints.

    Each source classifier is already assembled from the independently best
    validation-AUROC epoch for every disease.  The bundle deliberately reads
    ``classifier`` rather than a single global-best epoch or the duplicated
    ``best_head_states`` payload.
    """
    heads_root = Path(heads_root).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    checkpoints = sorted(heads_root.glob("*/classifier.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no classifier.pt files below {heads_root}")

    by_organ = {}
    for checkpoint in checkpoints:
        payload = _torch_load(checkpoint)
        metadata = payload.get("metadata", {})
        organ = str(metadata.get("organ_name", "")).lower()
        if organ not in ORGAN_LABELS:
            raise ValueError(f"{checkpoint}: unknown organ_name={organ!r}")
        if organ in by_organ:
            raise ValueError(f"duplicate head checkpoint for organ {organ}")
        if int(metadata.get("organ_label", -1)) != ORGAN_LABELS[organ]:
            raise ValueError(f"{checkpoint}: organ name/label mismatch")
        by_organ[organ] = (checkpoint, payload)
    missing = [organ for organ in ORGAN_ORDER if organ not in by_organ]
    if missing:
        raise ValueError(f"missing organ heads: {missing}")

    reference = by_organ[ORGAN_ORDER[0]][1]
    reference_metadata = reference["metadata"]
    embedding_contract = dict(reference_metadata.get("embedding_contract", {}))
    disease_names = list(reference_metadata["disease_names"])
    feature_dim = int(reference_metadata["feature_dim"])
    hidden_dim = int(
        reference_metadata.get(
            "hidden_dim",
            reference.get("args", {}).get("hidden_dim", -1),
        )
    )
    dropout = float(
        reference_metadata.get(
            "dropout",
            reference.get("args", {}).get("dropout", 0.0),
        )
    )
    if hidden_dim <= 0:
        raise ValueError("could not determine RAD-ChestCT classifier hidden_dim")

    organ_tensors = []
    sources = {}
    validation_selection = {}
    for organ in ORGAN_ORDER:
        checkpoint, payload = by_organ[organ]
        metadata = payload["metadata"]
        args = payload.get("args", {})
        organ_hidden_dim = int(metadata.get("hidden_dim", args.get("hidden_dim", -1)))
        organ_dropout = float(metadata.get("dropout", args.get("dropout", 0.0)))
        if list(metadata["disease_names"]) != disease_names:
            raise ValueError(f"{checkpoint}: disease order differs from other heads")
        if int(metadata["feature_dim"]) != feature_dim:
            raise ValueError(f"{checkpoint}: feature_dim differs from other heads")
        if organ_hidden_dim != hidden_dim:
            raise ValueError(f"{checkpoint}: hidden_dim differs from other heads")
        if organ_dropout != dropout:
            raise ValueError(f"{checkpoint}: dropout differs from other heads")
        if dict(metadata.get("embedding_contract", {})) != embedding_contract:
            raise ValueError(f"{checkpoint}: embedding contract differs from other heads")
        tensors = _head_tensors(payload["classifier"], len(disease_names))
        if tensors[0].shape != (len(disease_names), hidden_dim, feature_dim):
            raise ValueError(f"{checkpoint}: unexpected first-layer shape")
        organ_tensors.append(tensors)
        sources[organ] = str(checkpoint.relative_to(heads_root))
        validation_selection[organ] = {
            "epochs": int(metadata.get("epochs", -1)),
            "stopped_epoch": int(metadata.get("stopped_epoch", -1)),
            "best_mean_epoch": int(metadata.get("best_epoch", -1)),
            "best_mean_valid_auroc": float(metadata.get("best_val_auroc", float("nan"))),
            "best_task_epochs": list(metadata.get("best_task_epochs", [])),
            "best_task_valid_aurocs": list(metadata.get("best_task_val_aucs", [])),
        }

    state = {
        "w1": torch.stack([item[0] for item in organ_tensors]),
        "b1": torch.stack([item[1] for item in organ_tensors]),
        "w2": torch.stack([item[2] for item in organ_tensors]),
        "b2": torch.stack([item[3] for item in organ_tensors]),
    }
    teacher = None
    if teacher_checkpoint is not None:
        teacher_path = Path(teacher_checkpoint).expanduser().resolve()
        if not teacher_path.is_file():
            raise FileNotFoundError(teacher_path)
        teacher = {
            "filename": teacher_path.name,
            "sha256": sha256_file(teacher_path),
            "size_bytes": teacher_path.stat().st_size,
        }
    bundle = {
        "format": RADCHEST_BUNDLE_FORMAT,
        "format_version": BUNDLE_VERSION,
        "dataset": "radchest",
        "task": "rad-chestct-multilabel-classification",
        "pooling": "mask_patch_area_weighted_all_slices",
        "preprocessing_mode": embedding_contract.get("cache_profile", "unknown_radchest_preprocessing"),
        "preprocessed_depth": embedding_contract.get("input_size"),
        "input_size": embedding_contract.get("input_size"),
        "input_mode": embedding_contract.get("input_mode"),
        "planes": list(embedding_contract.get("planes", ["axial"])),
        "frames_per_volume": int(embedding_contract.get("frames_per_volume", 64)),
        "semantic_orientation": embedding_contract.get("semantic_orientation"),
        "embedding_contract": embedding_contract,
        "recommended_inference_batch_size": 64,
        "feature_dim": feature_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "organ_names": list(ORGAN_ORDER),
        "organ_labels": [ORGAN_LABELS[name] for name in ORGAN_ORDER],
        "disease_names": disease_names,
        # lymphadenopathy is intentionally absent: its source location is the
        # mediastinum, which is not one of the 11 modeled organs.
        "matched_organs": dict(RAD_CHEST_MATCHED_ORGANS),
        "teacher_checkpoint": teacher,
        "source_checkpoints": sources,
        "validation_selection": validation_selection,
        "selection_rule": "per_disease_best_validation_auroc_over_all_epochs",
        "test_usage": "evaluate_once_after_validation_selection",
        "state_dict": state,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)
    return bundle


class OrganctHeads:
    """Inference wrapper shared by all portable Organct head bundles."""

    expected_format: str | None = None

    def __init__(self, bundle_path: Path | str, device: torch.device | str = "cpu"):
        self.path = Path(bundle_path).expanduser().resolve()
        payload = _torch_load(self.path)
        supported = {CTRATE_BUNDLE_FORMAT, RADCHEST_BUNDLE_FORMAT}
        if payload.get("format") not in supported:
            raise ValueError(
                f"{self.path}: unsupported head bundle format {payload.get('format')!r}"
            )
        if self.expected_format and payload.get("format") != self.expected_format:
            raise ValueError(f"{self.path}: not an {self.expected_format} bundle")
        if int(payload.get("format_version", -1)) != BUNDLE_VERSION:
            raise ValueError(f"{self.path}: unsupported head bundle version")
        self.metadata = {key: value for key, value in payload.items() if key != "state_dict"}
        self.organ_names = list(payload["organ_names"])
        self.disease_names = list(payload["disease_names"])
        self.matched_organs = dict(payload.get("matched_organs", {}))
        self.device = torch.device(device)
        self.state = {
            key: tensor.to(self.device) for key, tensor in payload["state_dict"].items()
        }

    def predict_logits(
        self, embeddings: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        requested = list(embeddings)
        unknown = [organ for organ in requested if organ not in self.organ_names]
        if unknown:
            raise ValueError(f"head bundle has no organs: {unknown}")
        indices = [self.organ_names.index(organ) for organ in requested]
        features = torch.stack(
            [embeddings[organ].detach().float().to(self.device) for organ in requested]
        )
        if features.ndim != 2 or features.shape[1] != int(self.metadata["feature_dim"]):
            raise ValueError(
                f"expected embeddings [organs,{self.metadata['feature_dim']}], "
                f"got {tuple(features.shape)}"
            )
        w1 = self.state["w1"][indices]
        b1 = self.state["b1"][indices]
        w2 = self.state["w2"][indices]
        b2 = self.state["b2"][indices]
        hidden = F.gelu(torch.einsum("od,othd->oth", features, w1) + b1)
        logits = (hidden * w2).sum(dim=-1) + b2
        return {organ: logits[row].cpu() for row, organ in enumerate(requested)}

    def prediction_records(
        self,
        embeddings: Mapping[str, torch.Tensor],
        threshold: float = 0.5,
    ) -> dict:
        logits = self.predict_logits(embeddings)
        per_organ = {}
        for organ, organ_logits in logits.items():
            probabilities = torch.sigmoid(organ_logits)
            per_organ[organ] = [
                {
                    "disease": disease,
                    "probability": float(probability),
                    "positive": bool(float(probability) >= threshold),
                }
                for disease, probability in zip(self.disease_names, probabilities)
            ]
        matched = []
        for disease, organ in self.matched_organs.items():
            if organ not in logits:
                continue
            disease_index = self.disease_names.index(disease)
            probability = float(torch.sigmoid(logits[organ][disease_index]))
            matched.append(
                {
                    "disease": disease,
                    "organ": organ,
                    "probability": probability,
                    "positive": bool(probability >= threshold),
                }
            )
        return {
            "threshold": threshold,
            "per_organ": per_organ,
            "matched_organ_predictions": matched,
        }


class CtrRateHeads(OrganctHeads):
    """Inference wrapper around a combined CT-RATE head bundle."""

    expected_format = CTRATE_BUNDLE_FORMAT


class RadChestHeads(OrganctHeads):
    """Inference wrapper around a combined RAD-ChestCT head bundle."""

    expected_format = RADCHEST_BUNDLE_FORMAT
