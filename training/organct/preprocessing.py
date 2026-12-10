"""Header-aware NIfTI preprocessing used by Organct.

The Organct preprocessing recipe is:

1. interpret the NIfTI affine (never infer orientation from anatomy);
2. reorient to LPS and resample using either a physical grid or the released
   checkpoints' training-compatible interpolation;
3. clip CT values to [-1000, 1000] HU and divide by 1000;
4. center crop/pad to 512^3;
5. reduce to 256^3 (2 mm) using area averaging for CT;
6. resample a label map directly onto the final CT grid with nearest neighbor.

The saved 3-D NIfTI is always XYZ with a valid affine.  Slice layout is a
separate, explicit choice because the original project treated a transposed
DHW array as though its axes were named axial/coronal/sagittal.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output


TARGET_AXCODES = ("L", "P", "S")
DEFAULT_ORGAN_LABELS = (1, 2, 5, 6, 7, 10, 15, 16, 18, 51, 52)
TOTALSEGMENTATOR_V2_TO_ORGANCT = {
    1: 1,  # spleen
    2: 2,  # kidney_right
    3: 2,  # kidney_left
    5: 5,  # liver
    6: 6,  # stomach
    7: 7,  # pancreas
    10: 10,  # lung_upper_lobe_left
    11: 10,  # lung_lower_lobe_left
    12: 10,  # lung_upper_lobe_right
    13: 10,  # lung_middle_lobe_right
    14: 10,  # lung_lower_lobe_right
    15: 15,  # esophagus
    16: 16,  # trachea
    18: 18,  # small_bowel
    19: 18,  # duodenum
    20: 18,  # colon
    51: 51,  # heart
    52: 52,  # aorta
    80: 80,  # gluteus_maximus_left
    81: 80,  # gluteus_maximus_right
    82: 80,  # gluteus_medius_left
    83: 80,  # gluteus_medius_right
    84: 80,  # gluteus_minimus_left
    85: 80,  # gluteus_minimus_right
    86: 80,  # autochthon_left
    87: 80,  # autochthon_right
    88: 80,  # iliopsoas_left
    89: 80,  # iliopsoas_right
    90: 90,  # brain
}
CSV_FIELDS = (
    "patient_id",
    "volume_id",
    "axis",
    "slice_idx",
    "image_path",
    "mask_path",
    "selected_organ_label",
)


@dataclass(frozen=True)
class PreprocessConfig:
    """Numerical and output settings for one preprocessing run."""

    intermediate_spacing_mm: float = 1.0
    intermediate_size: int = 512
    downsample_factor: int = 2
    hu_min: float = -1000.0
    hu_max: float = 1000.0
    resampling_mode: str = "physical"
    legacy_resample_device: str = "cpu"
    slice_layout: str = "legacy"
    mask_schema: str = "auto"
    organ_labels: tuple[int, ...] = DEFAULT_ORGAN_LABELS
    save_volumes: bool = True
    save_slices: bool = True
    allow_affine_conflict: bool = False
    overwrite: bool = False

    def validate(self) -> None:
        if self.intermediate_spacing_mm <= 0:
            raise ValueError("intermediate_spacing_mm must be positive")
        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")
        if self.downsample_factor <= 0:
            raise ValueError("downsample_factor must be positive")
        if self.intermediate_size % self.downsample_factor:
            raise ValueError("intermediate_size must be divisible by downsample_factor")
        if self.hu_min >= self.hu_max:
            raise ValueError("hu_min must be smaller than hu_max")
        if self.resampling_mode not in {"physical", "training_legacy"}:
            raise ValueError(
                "resampling_mode must be 'physical' or 'training_legacy'"
            )
        if self.slice_layout not in {"legacy", "radiological"}:
            raise ValueError("slice_layout must be 'legacy' or 'radiological'")
        if self.mask_schema not in {
            "auto",
            "organct",
            "totalsegmentator-v2",
        }:
            raise ValueError(
                "mask_schema must be auto, organct, or totalsegmentator-v2"
            )

    @property
    def output_size(self) -> int:
        return self.intermediate_size // self.downsample_factor

    @property
    def output_spacing_mm(self) -> float:
        return self.intermediate_spacing_mm * self.downsample_factor


def nifti_stem(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def infer_patient_id(volume_id: str) -> str:
    parts = volume_id.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else volume_id


def merge_totalsegmentator_labels(
    labels: np.ndarray,
    *,
    preserve_unmapped: bool = False,
) -> np.ndarray:
    """Merge a TotalSegmentator v2 label array into Organct organ labels.

    Bilateral kidneys, five lung lobes, three bowel labels, and the historical
    muscle group are collapsed. By default, labels outside the Organct map
    become background; ``preserve_unmapped=True`` retains them.
    """
    source = np.asarray(labels)
    if not np.isfinite(source).all():
        raise ValueError("mask contains NaN or infinite values")
    if not np.allclose(source, np.rint(source), atol=1e-4):
        raise ValueError("mask must contain integer label values")
    source = np.rint(source).astype(np.int64)
    if source.min(initial=0) < 0 or source.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError("mask labels must be within the uint16 range")
    output = (
        source.astype(np.uint16, copy=True)
        if preserve_unmapped
        else np.zeros(source.shape, dtype=np.uint16)
    )
    for source_label, target_label in TOTALSEGMENTATOR_V2_TO_ORGANCT.items():
        output[source == source_label] = target_label
    return np.ascontiguousarray(output, dtype=np.uint16)


def _affine_audit(image: nib.spatialimages.SpatialImage, path: Path) -> dict:
    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError(f"{path}: affine must be a finite 4x4 matrix")
    if abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError(f"{path}: affine is singular")
    axcodes = nib.aff2axcodes(affine)
    if any(code is None for code in axcodes):
        raise ValueError(f"{path}: affine does not define three anatomical axes")

    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    conflict = bool(
        qcode
        and scode
        and not np.allclose(qform, sform, rtol=1e-5, atol=1e-4)
    )
    return {
        "path": str(path.resolve()),
        "shape": [int(x) for x in image.shape],
        "zooms_mm": [float(x) for x in image.header.get_zooms()[:3]],
        "axcodes": "".join(axcodes),
        "affine": affine.tolist(),
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform_conflict": conflict,
        "selected_affine": "sform" if scode else ("qform" if qcode else "fallback"),
    }


def load_nifti_checked(path: Path, allow_affine_conflict: bool) -> tuple[nib.Nifti1Image, dict]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"{path}: expected a 3-D NIfTI, got shape {image.shape}")
    audit = _affine_audit(image, path)
    if audit["qform_sform_conflict"] and not allow_affine_conflict:
        raise ValueError(
            f"{path}: qform and sform disagree. Fix the header or explicitly use "
            "--allow-affine-conflict to accept nibabel's selected affine."
        )
    return image, audit


def reorient(image: nib.Nifti1Image, target_axcodes: Sequence[str]) -> nib.Nifti1Image:
    source = nib.orientations.io_orientation(image.affine)
    target = nib.orientations.axcodes2ornt(tuple(target_axcodes))
    transform = nib.orientations.ornt_transform(source, target)
    data = nib.orientations.apply_orientation(np.asanyarray(image.dataobj), transform)
    affine = image.affine @ nib.orientations.inv_ornt_aff(transform, image.shape)
    return nib.Nifti1Image(data, affine)


def _axis_aligned_lps(
    image: nib.Nifti1Image,
    spacing_mm: float,
    order: int,
    cval: float,
) -> nib.Nifti1Image:
    # resample_to_output produces a world-axis-aligned RAS grid.  Reorienting
    # that grid to LPS is a lossless permutation/flip and gives deterministic
    # anatomical axes even when the source acquisition is oblique.
    ras = resample_to_output(
        image,
        voxel_sizes=(spacing_mm,) * 3,
        order=order,
        mode="constant",
        cval=cval,
    )
    lps = reorient(ras, TARGET_AXCODES)
    if nib.aff2axcodes(lps.affine) != TARGET_AXCODES:
        raise RuntimeError("internal error: failed to construct an LPS grid")
    return lps


def _training_legacy_lps(
    image: nib.Nifti1Image,
    spacing_mm: float,
    device: str,
    hu_min: float,
    hu_max: float,
) -> nib.Nifti1Image:
    """Reproduce training-time interpolation after header-based orientation.

    The historical pipeline treated the reoriented array as DHW and used
    ``torch.interpolate(..., align_corners=False)`` with integer-truncated
    output sizes.  Reorienting from the NIfTI affine first removes the old
    anatomy/organ-based flip heuristic while retaining numerical compatibility
    with released checkpoints.
    """
    import torch
    import torch.nn.functional as torch_f

    lps = reorient(image, TARGET_AXCODES)
    xyz = np.asarray(lps.dataobj, dtype=np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError("CT contains NaN or infinite values before resampling")

    zooms_xyz = np.linalg.norm(np.asarray(lps.affine)[:3, :3], axis=0)
    dhw = np.ascontiguousarray(np.transpose(xyz, (2, 0, 1)))
    zooms_dhw = (zooms_xyz[2], zooms_xyz[0], zooms_xyz[1])
    target_dhw = tuple(
        max(1, int(dhw.shape[axis] * zooms_dhw[axis] / spacing_mm))
        for axis in range(3)
    )
    try:
        torch_device = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(
            f"invalid legacy_resample_device {device!r}"
        ) from error
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "legacy_resample_device requests CUDA, but CUDA is unavailable"
        )
    resized_dhw = torch_f.interpolate(
        torch.from_numpy(dhw)[None, None].to(torch_device),
        size=target_dhw,
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    resized_dhw = torch.clamp(resized_dhw, hu_min, hu_max)
    if hu_min == -1000.0 and hu_max == 1000.0:
        # This is the exact operation order used to generate the retained
        # training arrays.
        resized_dhw = resized_dhw / 1000.0
    else:
        resized_dhw = (
            (resized_dhw - hu_min) / (hu_max - hu_min) * 2.0 - 1.0
        )
    resized_dhw = resized_dhw.cpu().numpy()
    output = np.ascontiguousarray(np.transpose(resized_dhw, (1, 2, 0)))

    # Match align_corners=False voxel centers in the output NIfTI affine.
    scale = np.asarray(lps.shape, dtype=np.float64) / np.asarray(
        output.shape, dtype=np.float64
    )
    source_offset = (scale - 1.0) / 2.0
    affine = np.asarray(lps.affine, dtype=np.float64).copy()
    affine[:3, 3] = nib.affines.apply_affine(lps.affine, source_offset)
    affine[:3, :3] = lps.affine[:3, :3] @ np.diag(scale)
    result = nib.Nifti1Image(output, affine)
    if nib.aff2axcodes(result.affine) != TARGET_AXCODES:
        raise RuntimeError("internal error: failed to construct an LPS grid")
    return result


def _center_grid(image: nib.Nifti1Image, size: int, pad_value: float) -> nib.Nifti1Image:
    data = np.asarray(image.dataobj)
    source_slices = []
    destination_slices = []
    offset = []
    for source_size in data.shape:
        if source_size >= size:
            source_start = (source_size - size) // 2
            destination_start = 0
            length = size
        else:
            source_start = 0
            destination_start = (size - source_size) // 2
            length = source_size
        source_slices.append(slice(source_start, source_start + length))
        destination_slices.append(slice(destination_start, destination_start + length))
        offset.append(source_start - destination_start)

    output = np.full((size, size, size), pad_value, dtype=data.dtype)
    output[tuple(destination_slices)] = data[tuple(source_slices)]
    affine = image.affine.copy()
    affine[:3, 3] = nib.affines.apply_affine(image.affine, np.asarray(offset))
    return nib.Nifti1Image(output, affine)


def _average_pool_3d(array: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return np.asarray(array, dtype=np.float32)
    n = array.shape[0] // factor
    reshaped = array.reshape(n, factor, n, factor, n, factor)
    return reshaped.mean(axis=(1, 3, 5), dtype=np.float32)


def _final_ct_grid(
    ct_image: nib.Nifti1Image, config: PreprocessConfig
) -> tuple[np.ndarray, np.ndarray]:
    if config.resampling_mode == "training_legacy":
        normalized_1mm = _training_legacy_lps(
            ct_image,
            config.intermediate_spacing_mm,
            config.legacy_resample_device,
            config.hu_min,
            config.hu_max,
        )
        normalized = np.asarray(normalized_1mm.dataobj, dtype=np.float32)
        normalized_affine = normalized_1mm.affine
    else:
        ct_1mm = _axis_aligned_lps(
            ct_image,
            config.intermediate_spacing_mm,
            order=1,
            cval=config.hu_min,
        )
        hu = np.asarray(ct_1mm.dataobj, dtype=np.float32)
        if not np.isfinite(hu).all():
            raise ValueError("CT contains NaN or infinite values after resampling")
        hu = np.clip(hu, config.hu_min, config.hu_max)
        normalized = (
            (hu - config.hu_min)
            / (config.hu_max - config.hu_min)
            * 2.0
            - 1.0
        )
        normalized_affine = ct_1mm.affine
    if not np.isfinite(normalized).all():
        raise ValueError("CT contains NaN or infinite values after resampling")
    centered = _center_grid(
        nib.Nifti1Image(normalized, normalized_affine),
        config.intermediate_size,
        pad_value=-1.0,
    )
    output = _average_pool_3d(
        np.asarray(centered.dataobj, dtype=np.float32),
        config.downsample_factor,
    )

    factor = config.downsample_factor
    affine = centered.affine.copy()
    # An area-averaged output voxel is centered between the pooled input
    # voxels, hence the half-block translation below.
    half_block = np.full(3, (factor - 1) / 2.0)
    affine[:3, 3] = nib.affines.apply_affine(centered.affine, half_block)
    affine[:3, :3] = centered.affine[:3, :3] * factor
    return np.ascontiguousarray(output, dtype=np.float32), affine


def _final_mask_grid(
    mask_image: nib.Nifti1Image,
    shape: tuple[int, int, int],
    affine: np.ndarray,
) -> np.ndarray:
    original = np.asanyarray(mask_image.dataobj)
    if not np.isfinite(original).all():
        raise ValueError("mask contains NaN or infinite values")
    if not np.allclose(original, np.rint(original), atol=1e-4):
        raise ValueError("mask must contain integer label values")
    resampled = resample_from_to(
        mask_image,
        (shape, affine),
        order=0,
        mode="constant",
        cval=0,
    )
    labels = np.rint(np.asarray(resampled.dataobj)).astype(np.int64)
    if labels.min(initial=0) < 0:
        raise ValueError("mask labels must be non-negative")
    if labels.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError("mask label exceeds uint16 range")
    if np.any(original != 0) and not np.any(labels):
        raise ValueError(
            "non-empty mask became empty on the CT output grid; CT/mask headers "
            "probably describe different physical spaces"
        )
    return np.ascontiguousarray(labels, dtype=np.uint16)


def _prepare_mask_labels(
    mask_image: nib.Nifti1Image,
    schema: str,
    organ_labels: Sequence[int],
) -> tuple[nib.Nifti1Image, str, list[int]]:
    source = np.asanyarray(mask_image.dataobj)
    if not np.isfinite(source).all():
        raise ValueError("mask contains NaN or infinite values")
    if not np.allclose(source, np.rint(source), atol=1e-4):
        raise ValueError("mask must contain integer label values")
    source = np.rint(source).astype(np.int64)
    if source.min(initial=0) < 0 or source.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError("mask labels must be within the uint16 range")
    source_labels = [int(x) for x in np.unique(source)]

    resolved_schema = schema
    if schema == "auto":
        nonzero = set(source_labels) - {0}
        resolved_schema = (
            "organct"
            if nonzero.issubset(set(int(x) for x in organ_labels))
            else "totalsegmentator-v2"
        )
    if resolved_schema == "organct":
        return mask_image, resolved_schema, source_labels

    # Preserve unrelated TotalSegmentator labels. The historical merged volume
    # only collapsed bilateral/multipart target organs (plus the historical
    # aggregate muscle label); the training CSV then selected the requested
    # Organct labels and treated every other value as background.
    remapped = merge_totalsegmentator_labels(source, preserve_unmapped=True)
    return (
        nib.Nifti1Image(remapped, mask_image.affine),
        resolved_schema,
        source_labels,
    )


def iter_slices(volume_xyz: np.ndarray, layout: str) -> Iterable[tuple[str, int, np.ndarray]]:
    """Yield deterministic 2-D slices from an LPS XYZ volume.

    ``radiological`` uses physical plane names and display directions:
      axial:    rows A->P, columns R->L
      coronal:  rows S->I, columns R->L
      sagittal: rows S->I, columns A->P

    ``legacy`` matches the original Organct DHW slicing names after fixing
    superior/inferior from the header:
      axial = DHW axis 0, coronal = DHW axis 1, sagittal = DHW axis 2.
    """
    if layout == "radiological":
        # LPS XYZ indices increase R->L, A->P, I->S.
        for index in range(volume_xyz.shape[2]):
            yield "axial", index, np.ascontiguousarray(volume_xyz[:, :, index].T)
        for index in range(volume_xyz.shape[1]):
            yield "coronal", index, np.ascontiguousarray(volume_xyz[:, index, :].T[::-1])
        for index in range(volume_xyz.shape[0]):
            yield "sagittal", index, np.ascontiguousarray(volume_xyz[index, :, :].T[::-1])
        return
    if layout != "legacy":
        raise ValueError(f"unknown slice layout: {layout}")
    dhw = np.transpose(volume_xyz, (2, 0, 1))
    for index in range(dhw.shape[0]):
        yield "axial", index, np.ascontiguousarray(dhw[index])
    for index in range(dhw.shape[1]):
        yield "coronal", index, np.ascontiguousarray(dhw[:, index, :][::-1])
    for index in range(dhw.shape[2]):
        yield "sagittal", index, np.ascontiguousarray(dhw[:, :, index][::-1])


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as handle:
        temporary = Path(handle.name)
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)


def _save_nifti(path: Path, data: np.ndarray, affine: np.ndarray, dtype: np.dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, str(path))


def _paths_for_slice(
    output_root: Path, volume_id: str, plane: str, index: int
) -> tuple[Path, Path]:
    name = f"{volume_id}_{plane}_{index:03d}.npy"
    return (
        output_root / "slices" / "images" / plane / volume_id / name,
        output_root / "slices" / "masks" / plane / volume_id / name,
    )


def preprocess_case(
    image_path: Path | str,
    output_root: Path | str,
    mask_path: Path | str | None = None,
    volume_id: str | None = None,
    config: PreprocessConfig | None = None,
) -> dict:
    """Preprocess one CT and optional label NIfTI and write public artifacts."""
    config = config or PreprocessConfig()
    config.validate()
    image_path = Path(image_path)
    output_root = Path(output_root).expanduser().resolve()
    volume_id = volume_id or nifti_stem(image_path)
    if not volume_id or "/" in volume_id or "\\" in volume_id:
        raise ValueError("volume_id must be a non-empty path-safe name")

    ct, ct_audit = load_nifti_checked(image_path, config.allow_affine_conflict)
    mask = None
    mask_audit = None
    resolved_mask_schema = None
    source_mask_labels: list[int] = []
    if mask_path is not None:
        mask, mask_audit = load_nifti_checked(
            Path(mask_path), config.allow_affine_conflict
        )
        mask, resolved_mask_schema, source_mask_labels = _prepare_mask_labels(
            mask, config.mask_schema, config.organ_labels
        )

    volume_image_path = output_root / "volumes" / "images" / f"{volume_id}.nii.gz"
    volume_mask_path = output_root / "volumes" / "masks" / f"{volume_id}.nii.gz"
    metadata_path = output_root / "metadata" / f"{volume_id}.json"
    sentinel_paths = [metadata_path]
    if config.save_volumes:
        sentinel_paths.append(volume_image_path)
        if mask is not None:
            sentinel_paths.append(volume_mask_path)
    if any(path.exists() for path in sentinel_paths) and not config.overwrite:
        raise FileExistsError(
            f"outputs already exist for {volume_id}; use --overwrite to replace them"
        )

    ct_array, output_affine = _final_ct_grid(ct, config)
    mask_array = (
        _final_mask_grid(mask, ct_array.shape, output_affine)
        if mask is not None
        else None
    )

    if config.save_volumes:
        _save_nifti(volume_image_path, ct_array, output_affine, np.float32)
        if mask_array is not None:
            _save_nifti(volume_mask_path, mask_array, output_affine, np.uint16)

    rows: list[dict] = []
    slice_counts: dict[str, int] = {}
    if config.save_slices:
        mask_slices: Mapping[tuple[str, int], np.ndarray] = {}
        if mask_array is not None:
            mask_slices = {
                (plane, index): array
                for plane, index, array in iter_slices(mask_array, config.slice_layout)
            }
        for plane, index, image_slice in iter_slices(ct_array, config.slice_layout):
            image_out, mask_out = _paths_for_slice(
                output_root, volume_id, plane, index
            )
            _atomic_save_npy(image_out, image_slice.astype(np.float32, copy=False))
            labels: list[int] = []
            if mask_array is not None:
                mask_slice = mask_slices[(plane, index)]
                _atomic_save_npy(mask_out, mask_slice.astype(np.uint16, copy=False))
                present = set(int(x) for x in np.unique(mask_slice) if x)
                labels = [label for label in config.organ_labels if label in present]
            if mask_array is None:
                labels = [0]
            for label in labels:
                rows.append(
                    {
                        "patient_id": infer_patient_id(volume_id),
                        "volume_id": volume_id,
                        "axis": plane,
                        "slice_idx": index,
                        "image_path": str(image_out.relative_to(output_root)),
                        "mask_path": (
                            str(mask_out.relative_to(output_root))
                            if mask_array is not None
                            else ""
                        ),
                        "selected_organ_label": label if label else "",
                    }
                )
            slice_counts[plane] = slice_counts.get(plane, 0) + 1

    metadata = {
        "schema_version": 1,
        "volume_id": volume_id,
        "source_ct": ct_audit,
        "source_mask": mask_audit,
        "config": asdict(config),
        "output": {
            "shape_xyz": list(ct_array.shape),
            "spacing_mm": [
                float(value)
                for value in np.linalg.norm(output_affine[:3, :3], axis=0)
            ],
            "axcodes": "".join(nib.aff2axcodes(output_affine)),
            "affine": output_affine.tolist(),
            "ct_dtype": "float32",
            "ct_range": [float(ct_array.min()), float(ct_array.max())],
            "mask_dtype": "uint16" if mask_array is not None else None,
            "mask_schema": resolved_mask_schema,
            "source_mask_labels": source_mask_labels,
            "labels": (
                [int(x) for x in np.unique(mask_array)] if mask_array is not None else []
            ),
            "slice_counts": slice_counts,
        },
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metadata["slice_rows"] = rows
    return metadata


def prepare_ct_volume(
    image_path: Path | str,
    config: PreprocessConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Preprocess one CT in memory without writing files.

    This is the public bridge used by inference. The returned array is
    normalized float32 XYZ on the same LPS grid used by :func:`preprocess_case`.
    """
    config = config or PreprocessConfig(save_volumes=False, save_slices=False)
    config.validate()
    image, audit = load_nifti_checked(
        Path(image_path), config.allow_affine_conflict
    )
    array, affine = _final_ct_grid(image, config)
    metadata = {
        "source": audit,
        "shape_xyz": [int(x) for x in array.shape],
        "spacing_mm": [
            float(value) for value in np.linalg.norm(affine[:3, :3], axis=0)
        ],
        "axcodes": "".join(nib.aff2axcodes(affine)),
        "affine": affine.tolist(),
        "ct_range": [float(array.min()), float(array.max())],
    }
    return array, affine, metadata


def prepare_radchest_volume(
    image_path: Path | str,
    *,
    device: str = "cpu",
    allow_affine_conflict: bool = False,
    target_spacing_mm: float = 2.0,
    target_size: int = 256,
    emulate_float16_slice_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reproduce the released RAD-ChestCT 256-slice input in memory.

    The historical RAD-ChestCT preprocessing used one trilinear 3-D resize
    directly to 2 mm, HU clipping/normalization, and a 256-cube center
    crop/pad.  This implementation retains that numerical order but first
    reorients the source to LPS from its NIfTI affine.  Consequently, mirrored
    or permuted inputs are handled from the header instead of anatomy.

    The returned array is true LPS XYZ.  ``array[:, :, z]`` is exactly the
    historical axial cache layout after its final ``(Z,Y,X)->(Z,X,Y)`` swap.
    """
    import torch
    import torch.nn.functional as torch_f

    if target_spacing_mm <= 0:
        raise ValueError("target_spacing_mm must be positive")
    if target_size <= 0:
        raise ValueError("target_size must be positive")
    image, audit = load_nifti_checked(
        Path(image_path), allow_affine_conflict
    )
    lps = reorient(image, TARGET_AXCODES)
    xyz = np.asarray(lps.dataobj, dtype=np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError("CT contains NaN or infinite values before resampling")
    zooms_xyz = np.linalg.norm(np.asarray(lps.affine)[:3, :3], axis=0)

    # This is the exact tensor axis order in preprocess_rad_chestct.py.
    zyx = np.ascontiguousarray(np.transpose(xyz, (2, 1, 0)))
    zooms_zyx = (zooms_xyz[2], zooms_xyz[1], zooms_xyz[0])
    target_zyx = tuple(
        max(1, int(zyx.shape[axis] * zooms_zyx[axis] / target_spacing_mm))
        for axis in range(3)
    )
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "RAD-ChestCT preprocessing requests CUDA, but CUDA is unavailable"
        )
    resized_zyx = torch_f.interpolate(
        torch.from_numpy(zyx)[None, None].to(torch_device),
        size=target_zyx,
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    resized_zyx = torch.clamp(resized_zyx, -1000.0, 1000.0) / 1000.0

    # Convert the numerical result to real XYZ before center crop/pad.  These
    # per-axis operations commute with the historical crop in ZYX followed by
    # its final (Z,Y,X)->(Z,X,Y) permutation.
    resized_xyz = (
        resized_zyx.permute(2, 1, 0).contiguous().cpu().numpy()
    )
    scale = np.asarray(lps.shape, dtype=np.float64) / np.asarray(
        resized_xyz.shape, dtype=np.float64
    )
    source_offset = (scale - 1.0) / 2.0
    affine = np.asarray(lps.affine, dtype=np.float64).copy()
    affine[:3, 3] = nib.affines.apply_affine(lps.affine, source_offset)
    affine[:3, :3] = lps.affine[:3, :3] @ np.diag(scale)
    centered = _center_grid(
        nib.Nifti1Image(resized_xyz, affine),
        target_size,
        pad_value=-1.0,
    )
    output = np.asarray(centered.dataobj, dtype=np.float32)
    if emulate_float16_slice_cache:
        # The released per-slice .npy files were float16.  Quantizing here,
        # before PIL uint8 conversion, reproduces the actual model input.
        output = output.astype(np.float16).astype(np.float32)
    output = np.ascontiguousarray(output, dtype=np.float32)
    metadata = {
        "source": audit,
        "profile": "radchest_legacy",
        "shape_xyz": [int(x) for x in output.shape],
        "spacing_mm": [
            float(value)
            for value in np.linalg.norm(centered.affine[:3, :3], axis=0)
        ],
        "axcodes": "".join(nib.aff2axcodes(centered.affine)),
        "affine": centered.affine.tolist(),
        "ct_range": [float(output.min()), float(output.max())],
        "historical_tensor_order": "ZYX_then_ZXY_slice_cache",
        "float16_slice_cache_emulated": bool(emulate_float16_slice_cache),
        "resample_device": str(torch_device),
    }
    return output, centered.affine, metadata


def write_slice_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
