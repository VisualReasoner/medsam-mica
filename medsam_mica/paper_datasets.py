from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence

import certifi
from huggingface_hub import snapshot_download
import nibabel as nib
import numpy as np
import requests
from requests import exceptions as requests_exceptions
from PIL import Image


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    modality: str
    anatomy: str
    archive_name: str
    url: str
    description: str
    license_note: str
    extraction_hint: Optional[str] = None
    hf_fallback_repo: Optional[str] = None


@dataclass(frozen=True)
class ModelAssetSpec:
    name: str
    output_name: str
    url: str
    description: str
    license_note: str


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "flare22_ct": DatasetSpec(
        name="flare22_ct",
        modality="CT",
        anatomy="abdomen",
        archive_name="FLARE22Train.zip",
        url="https://zenodo.org/records/7860267/files/FLARE22Train.zip?download=1",
        description="MICCAI FLARE22 abdomen CT organ segmentation training set.",
        license_note="Use according to FLARE22 / AbdomenCT-1K research terms and citations.",
        extraction_hint="FLARE22Train",
    ),
    "msd_hippocampus_mri": DatasetSpec(
        name="msd_hippocampus_mri",
        modality="MRI",
        anatomy="hippocampus",
        archive_name="Task04_Hippocampus.tar",
        url="https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar",
        description="Medical Segmentation Decathlon Task04 Hippocampus.",
        license_note="Use according to MSD / CC-BY-SA terms and citations.",
        extraction_hint="Task04_Hippocampus",
    ),
    "msd_heart_mri": DatasetSpec(
        name="msd_heart_mri",
        modality="MRI",
        anatomy="heart",
        archive_name="Task02_Heart.tar",
        url="https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar",
        description="Medical Segmentation Decathlon Task02 Heart MRI segmentation.",
        license_note="Use according to MSD / CC-BY-SA terms and citations.",
        extraction_hint="Task02_Heart",
    ),
    "msd_liver_ct": DatasetSpec(
        name="msd_liver_ct",
        modality="CT",
        anatomy="liver",
        archive_name="Task03_Liver.tar",
        url="https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar",
        description="Medical Segmentation Decathlon Task03 Liver CT segmentation derived from LiTS.",
        license_note="Use according to MSD / CC-BY-SA terms and citations.",
        extraction_hint="Task03_Liver",
    ),
    "msd_prostate_mri": DatasetSpec(
        name="msd_prostate_mri",
        modality="MRI",
        anatomy="prostate",
        archive_name="Task05_Prostate.tar",
        url="https://msd-for-monai.s3-us-west-2.amazonaws.com/Task05_Prostate.tar",
        description="Medical Segmentation Decathlon Task05 Prostate.",
        license_note="Use according to MSD / CC-BY-SA terms and citations.",
        extraction_hint="Task05_Prostate",
    ),
    "camus_us": DatasetSpec(
        name="camus_us",
        modality="ultrasound",
        anatomy="cardiac",
        archive_name="CAMUS.zip",
        url="https://humanheart-project.creatis.insa-lyon.fr/database/api/v1/folder/63fde55f73e9f004868fb7ac/download",
        description="CAMUS cardiac ultrasound segmentation dataset.",
        license_note="Use according to CAMUS challenge terms and citation requirements.",
        extraction_hint="database_nifti",
    ),
    "kvasir_seg_endoscopy": DatasetSpec(
        name="kvasir_seg_endoscopy",
        modality="endoscopy",
        anatomy="polyp",
        archive_name="kvasir-seg.zip",
        url="https://datasets.simula.no/downloads/kvasir-seg.zip",
        description="Kvasir-SEG polyp segmentation dataset.",
        license_note="Research and educational use only according to Simula Kvasir-SEG terms.",
        extraction_hint="Kvasir-SEG",
        hf_fallback_repo="Angelou0516/kvasir-seg",
    ),
    "cvc_clinicdb_endoscopy": DatasetSpec(
        name="cvc_clinicdb_endoscopy",
        modality="endoscopy",
        anatomy="polyp",
        archive_name="CVC-ClinicDB.zip",
        url="https://zenodo.org/records/5579392/files/PolypDataset.zip?download=1",
        description="CVC-ClinicDB colonoscopy polyp segmentation dataset.",
        license_note="Use according to CVC-ClinicDB research/educational terms and cite Bernal et al.",
        extraction_hint="CVC-ClinicDB",
        hf_fallback_repo="Angelou0516/CVC-ClinicDB",
    ),
}


STAGE1_EXACT_PLAN = [
    "flare22_ct",
    "msd_prostate_mri",
    "msd_hippocampus_mri",
    "camus_us",
    "kvasir_seg_endoscopy",
]


EXTENDED_VALIDATION_PLAN = [
    "msd_liver_ct",
    "msd_heart_mri",
    "cvc_clinicdb_endoscopy",
]


MODEL_ASSETS: Dict[str, ModelAssetSpec] = {
    "medsam_vit_b": ModelAssetSpec(
        name="medsam_vit_b",
        output_name="medsam_vit_b.pth",
        url="https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1",
        description="Official MedSAM ViT-B checkpoint from the MedSAM Zenodo record.",
        license_note="Use according to the MedSAM Zenodo / repository terms and cite MedSAM (Nature Communications 2024).",
    ),
}


HF_TOKEN_CANDIDATE_FILES = (
    "/home/xy274/scratch_pi_xl693/xy274/CMUCO/scripts/run_torchrun.sh",
    "/home/xy274/scratch_pi_xl693/xy274/CMUCO/scripts/run_torchrun_dw.sh",
)


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def reset_dir(path: str | Path) -> Path:
    target = Path(path)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def resolve_hf_token() -> Optional[str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        return token.strip()

    pattern = re.compile(r"HF_TOKEN=([\"']?)(hf_[A-Za-z0-9]+)\1")
    for candidate in HF_TOKEN_CANDIDATE_FILES:
        path = Path(candidate)
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        match = pattern.search(text)
        if match:
            return match.group(2).strip()
    return None


def download_url(url: str, destination: str | Path, *, force: bool = False) -> Path:
    destination = Path(destination)
    ensure_dir(destination.parent)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        return destination

    chunk_size = 1024 * 1024
    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        temporary.unlink()

    print(f"[download] {url} -> {destination}")
    with requests.get(url, stream=True, timeout=120, verify=certifi.where()) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = min(downloaded / total_size, 1.0) * 100.0
                    print(
                        f"[download] {destination.name}: {percent:5.1f}% ({downloaded}/{total_size} bytes)",
                        end="\r",
                    )
    temporary.replace(destination)
    print()
    return destination


def extract_archive(archive_path: str | Path, output_dir: str | Path) -> Path:
    archive_path = Path(archive_path)
    output_dir = ensure_dir(output_dir)
    print(f"[extract] {archive_path} -> {output_dir}")
    suffixes = archive_path.suffixes
    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as handle:
            handle.extractall(output_dir)
    elif suffixes[-2:] == [".tar", ".gz"] or archive_path.suffix == ".tar":
        with tarfile.open(archive_path, "r:*") as handle:
            handle.extractall(output_dir)
    else:
        raise ValueError(f"Unsupported archive type for {archive_path}")
    return output_dir


def _extraction_target_exists(dataset_root: Path, spec: DatasetSpec) -> bool:
    if spec.extraction_hint is None:
        return False
    extracted = dataset_root / spec.extraction_hint
    if extracted.is_dir():
        try:
            next(extracted.iterdir())
            return True
        except StopIteration:
            return False
    if extracted.is_file():
        return extracted.stat().st_size > 0
    return False


def _download_kvasir_from_hf(repo_id: str, dataset_root: Path) -> Path:
    extracted_root = ensure_dir(dataset_root / "Kvasir-SEG")
    images_dir = ensure_dir(extracted_root / "images")
    masks_dir = ensure_dir(extracted_root / "masks")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    hf_token = resolve_hf_token()
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    snapshot_root = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            token=hf_token,
            allow_patterns=[
                "train/**",
                "validation/**",
                "test/**",
                "README.md",
                ".gitattributes",
            ],
        )
    )

    seen_names: set[str] = set()
    for split_name in ("train", "validation", "test"):
        split_root = snapshot_root / split_name
        split_images_dir = split_root / "images"
        split_masks_dir = split_root / "masks"
        if not split_images_dir.exists() or not split_masks_dir.exists():
            continue
        for image_path in sorted(split_images_dir.iterdir()):
            if not image_path.is_file():
                continue
            mask_path = split_masks_dir / image_path.name
            if not mask_path.exists():
                mask_path = split_masks_dir / f"{image_path.stem}.png"
            if not mask_path.exists():
                continue

            target_name = image_path.name
            if target_name in seen_names:
                target_name = f"{split_name}_{target_name}"
            seen_names.add(target_name)

            shutil.copy2(image_path, images_dir / target_name)
            shutil.copy2(mask_path, masks_dir / target_name)

    return extracted_root


def _download_cvc_from_hf(repo_id: str, dataset_root: Path) -> Path:
    extracted_root = ensure_dir(dataset_root / "CVC-ClinicDB")
    images_dir = ensure_dir(extracted_root / "images")
    masks_dir = ensure_dir(extracted_root / "masks")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    hf_token = resolve_hf_token()
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    snapshot_root = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            token=hf_token,
            allow_patterns=[
                "train/**",
                "validation/**",
                "test/**",
                "README.md",
                ".gitattributes",
            ],
        )
    )

    seen_names: set[str] = set()
    for split_name in ("train", "validation", "test"):
        split_root = snapshot_root / split_name
        split_images_dir = split_root / "images"
        split_masks_dir = split_root / "masks"
        if not split_images_dir.exists() or not split_masks_dir.exists():
            continue
        for image_path in sorted(split_images_dir.iterdir()):
            if not image_path.is_file():
                continue
            mask_path = split_masks_dir / image_path.name
            if not mask_path.exists():
                mask_path = split_masks_dir / f"{image_path.stem}.png"
            if not mask_path.exists():
                continue
            target_name = image_path.name
            if target_name in seen_names:
                target_name = f"{split_name}_{target_name}"
            seen_names.add(target_name)
            shutil.copy2(image_path, images_dir / target_name)
            shutil.copy2(mask_path, masks_dir / target_name)
    return extracted_root


def _download_hf_fallback(dataset_name: str, repo_id: str, dataset_root: Path) -> Path:
    if dataset_name == "kvasir_seg_endoscopy":
        return _download_kvasir_from_hf(repo_id, dataset_root)
    if dataset_name == "cvc_clinicdb_endoscopy":
        return _download_cvc_from_hf(repo_id, dataset_root)
    raise ValueError(f"No Hugging Face fallback handler for {dataset_name}")


def download_dataset(dataset_name: str, raw_root: str | Path) -> Dict[str, str]:
    spec = DATASET_SPECS[dataset_name]
    raw_root = ensure_dir(raw_root)
    dataset_root = ensure_dir(raw_root / dataset_name)
    archive_path = dataset_root / spec.archive_name
    used_hf_fallback = False
    try:
        download_url(spec.url, archive_path)
    except requests_exceptions.SSLError:
        if spec.hf_fallback_repo is None:
            raise
        print(f"[download] SSL failed for {spec.url}; falling back to Hugging Face dataset {spec.hf_fallback_repo}")
        _download_hf_fallback(dataset_name, spec.hf_fallback_repo, dataset_root)
        used_hf_fallback = True
    except requests_exceptions.RequestException:
        if spec.hf_fallback_repo is None:
            raise
        print(f"[download] Request failed for {spec.url}; falling back to Hugging Face dataset {spec.hf_fallback_repo}")
        _download_hf_fallback(dataset_name, spec.hf_fallback_repo, dataset_root)
        used_hf_fallback = True
    if not used_hf_fallback and not _extraction_target_exists(dataset_root, spec):
        try:
            extract_archive(archive_path, dataset_root)
        except (zipfile.BadZipFile, tarfile.ReadError, EOFError):
            if archive_path.exists():
                archive_path.unlink()
            download_url(spec.url, archive_path, force=True)
            extract_archive(archive_path, dataset_root)
    return {
        "dataset_name": dataset_name,
        "raw_root": str(dataset_root),
        "archive_path": str(archive_path),
        "description": spec.description,
        "license_note": spec.license_note,
        "hf_fallback_repo": spec.hf_fallback_repo if used_hf_fallback else "",
    }


def download_stage1_plan(raw_root: str | Path, dataset_names: Optional[Sequence[str]] = None) -> List[Dict[str, str]]:
    dataset_names = list(dataset_names or STAGE1_EXACT_PLAN)
    return [download_dataset(name, raw_root) for name in dataset_names]


def download_model_asset(asset_name: str, output_path: str | Path) -> Dict[str, str]:
    spec = MODEL_ASSETS[asset_name]
    output_path = Path(output_path)
    download_url(spec.url, output_path)
    return {
        "asset_name": asset_name,
        "output_path": str(output_path),
        "description": spec.description,
        "license_note": spec.license_note,
    }


def _save_rgb_png(array: np.ndarray, output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    if array.ndim == 2:
        image = Image.fromarray(array.astype(np.uint8), mode="L")
    else:
        image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    image.save(output_path)


def _normalize_to_uint8(array: np.ndarray, lower: Optional[float] = None, upper: Optional[float] = None) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if lower is None:
        lower = float(np.nanpercentile(arr, 1))
    if upper is None:
        upper = float(np.nanpercentile(arr, 99))
    if upper <= lower:
        lower = float(np.nanmin(arr))
        upper = float(np.nanmax(arr))
    arr = np.clip(arr, lower, upper)
    arr = (arr - lower) / max(upper - lower, 1e-8)
    return (255.0 * arr).astype(np.uint8)


def normalize_ct_rgb(slice_2d: np.ndarray) -> np.ndarray:
    wl = 40.0
    ww = 400.0
    lower = wl - ww / 2.0
    upper = wl + ww / 2.0
    gray = _normalize_to_uint8(slice_2d, lower=lower, upper=upper)
    return np.repeat(gray[:, :, None], 3, axis=2)


def normalize_mri_rgb(slice_2d: np.ndarray) -> np.ndarray:
    gray = _normalize_to_uint8(slice_2d)
    return np.repeat(gray[:, :, None], 3, axis=2)


def normalize_multichannel_mri_rgb(slice_hw_c: np.ndarray) -> np.ndarray:
    channels = []
    for channel_idx in range(slice_hw_c.shape[-1]):
        channels.append(_normalize_to_uint8(slice_hw_c[..., channel_idx]))
    if len(channels) == 1:
        return np.repeat(channels[0][:, :, None], 3, axis=2)
    if len(channels) == 2:
        return np.stack([channels[0], channels[1], channels[0]], axis=-1)
    return np.stack(channels[:3], axis=-1)


def normalize_ultrasound_rgb(slice_2d: np.ndarray) -> np.ndarray:
    gray = _normalize_to_uint8(slice_2d)
    return np.repeat(gray[:, :, None], 3, axis=2)


def normalize_rgb_image(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = _normalize_to_uint8(image, lower=0.0, upper=255.0)
    if image.ndim == 2:
        return np.repeat(image[:, :, None], 3, axis=2)
    if image.shape[-1] == 4:
        return image[..., :3].astype(np.uint8)
    return image.astype(np.uint8)


def mask_bbox(mask: np.ndarray) -> List[int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def positive_point(mask: np.ndarray) -> List[int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return [0, 0]
    return [int(np.round(xs.mean())), int(np.round(ys.mean()))]


def negative_point(mask: np.ndarray) -> List[int]:
    h, w = mask.shape
    bbox = mask_bbox(mask)
    if bbox == [0, 0, 0, 0]:
        return [max(w - 1, 0), max(h - 1, 0)]
    x0, y0, x1, y1 = bbox
    candidates = [
        (max(x0 - 5, 0), max(y0 - 5, 0)),
        (min(x1 + 5, w - 1), max(y0 - 5, 0)),
        (max(x0 - 5, 0), min(y1 + 5, h - 1)),
        (min(x1 + 5, w - 1), min(y1 + 5, h - 1)),
    ]
    for x, y in candidates:
        if mask[y, x] == 0:
            return [int(x), int(y)]
    return [0, 0]


def _write_record(records: List[dict], record: dict) -> None:
    records.append(record)


def _write_records_jsonl(records: Iterable[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _iter_flare_pairs(raw_root: Path) -> Iterator[tuple[Path, Path]]:
    image_dir_candidates = [
        raw_root / "FLARE22Train" / "images",
        raw_root / "images",
    ]
    label_dir_candidates = [
        raw_root / "FLARE22Train" / "labels",
        raw_root / "labels",
    ]
    for image_dir, label_dir in zip(image_dir_candidates, label_dir_candidates):
        if not image_dir.exists() or not label_dir.exists():
            continue
        for image_path in sorted(image_dir.glob("*.nii.gz")):
            case_id = image_path.name.replace("_0000.nii.gz", "").replace(".nii.gz", "")
            mask_path = label_dir / f"{case_id}.nii.gz"
            if mask_path.exists():
                yield image_path, mask_path


def prepare_flare22(raw_root: str | Path, output_root: str | Path, *, max_cases: Optional[int] = None, max_slices_per_case: Optional[int] = None) -> Path:
    raw_root = Path(raw_root)
    output_root = ensure_dir(output_root)
    images_dir = reset_dir(output_root / "images")
    masks_dir = reset_dir(output_root / "masks")
    records: List[dict] = []

    pairs = list(_iter_flare_pairs(raw_root))
    if max_cases is not None:
        pairs = pairs[:max_cases]

    label_map = {
        1: "liver",
        2: "right_kidney",
        3: "spleen",
        4: "pancreas",
        5: "aorta",
        6: "inferior_vena_cava",
        7: "right_adrenal_gland",
        8: "left_adrenal_gland",
        9: "gallbladder",
        10: "esophagus",
        11: "stomach",
        12: "duodenum",
        13: "left_kidney",
    }

    for image_path, mask_path in pairs:
        image = nib.load(str(image_path)).get_fdata()
        mask = nib.load(str(mask_path)).get_fdata()
        case_id = image_path.stem.replace(".nii", "")
        slice_indices = [idx for idx in range(image.shape[-1]) if np.any(mask[..., idx] > 0)]
        if max_slices_per_case is not None:
            slice_indices = slice_indices[:max_slices_per_case]
        for slice_idx in slice_indices:
            image_rgb = normalize_ct_rgb(image[..., slice_idx])
            slice_mask = mask[..., slice_idx].astype(np.int32)
            for label_id in sorted(int(x) for x in np.unique(slice_mask) if x > 0):
                binary_mask = (slice_mask == label_id).astype(np.uint8) * 255
                sample_id = f"{case_id}_slice{slice_idx:03d}_label{label_id}"
                image_out = images_dir / f"{sample_id}.png"
                mask_out = masks_dir / f"{sample_id}.png"
                _save_rgb_png(image_rgb, image_out)
                _save_rgb_png(binary_mask, mask_out)
                _write_record(
                    records,
                    {
                        "sample_id": sample_id,
                        "case_id": case_id,
                        "slice_index": slice_idx,
                        "dataset": "flare22_ct",
                        "modality": "CT",
                        "anatomy": label_map.get(label_id, f"label_{label_id}"),
                        "label_id": label_id,
                        "image_path": str(image_out),
                        "mask_path": str(mask_out),
                        "box_xyxy": mask_bbox(binary_mask > 0),
                        "point_xy": positive_point(binary_mask > 0),
                        "negative_point_xy": negative_point(binary_mask > 0),
                        "prompt_types": ["box", "point"],
                        "split": "train_public",
                    },
                )

    _write_records_jsonl(records, output_root / "metadata.jsonl")
    return output_root


def prepare_msd_task(
    raw_root: str | Path,
    output_root: str | Path,
    *,
    dataset_name: str,
    anatomy_default: str,
    modality: str = "MRI",
    max_cases: Optional[int] = None,
    max_slices_per_case: Optional[int] = None,
) -> Path:
    raw_root = Path(raw_root)
    output_root = ensure_dir(output_root)
    images_dir = reset_dir(output_root / "images")
    masks_dir = reset_dir(output_root / "masks")
    records: List[dict] = []
    image_dir = raw_root / "imagesTr"
    mask_dir = raw_root / "labelsTr"
    image_paths = [path for path in sorted(image_dir.glob("*.nii.gz")) if not path.name.startswith("._")]
    if max_cases is not None:
        image_paths = image_paths[:max_cases]

    for image_path in image_paths:
        case_id = image_path.stem.replace(".nii", "").replace("_0000", "")
        mask_path = mask_dir / f"{case_id}.nii.gz"
        if not mask_path.exists():
            continue
        image = nib.load(str(image_path)).get_fdata()
        mask = nib.load(str(mask_path)).get_fdata()
        if image.ndim == 4:
            slice_getter: Callable[[int], np.ndarray] = lambda idx: image[:, :, idx, :]
        else:
            slice_getter = lambda idx: image[..., idx]
        slice_indices = [idx for idx in range(mask.shape[-1]) if np.any(mask[..., idx] > 0)]
        if max_slices_per_case is not None:
            slice_indices = slice_indices[:max_slices_per_case]
        for slice_idx in slice_indices:
            image_slice = slice_getter(slice_idx)
            if image_slice.ndim == 2:
                image_rgb = normalize_ct_rgb(image_slice) if modality == "CT" else normalize_mri_rgb(image_slice)
            else:
                image_rgb = normalize_multichannel_mri_rgb(image_slice)
            slice_mask = mask[..., slice_idx].astype(np.int32)
            for label_id in sorted(int(x) for x in np.unique(slice_mask) if x > 0):
                binary_mask = (slice_mask == label_id).astype(np.uint8) * 255
                sample_id = f"{case_id}_slice{slice_idx:03d}_label{label_id}"
                image_out = images_dir / f"{sample_id}.png"
                mask_out = masks_dir / f"{sample_id}.png"
                _save_rgb_png(image_rgb, image_out)
                _save_rgb_png(binary_mask, mask_out)
                _write_record(
                    records,
                    {
                        "sample_id": sample_id,
                        "case_id": case_id,
                        "slice_index": slice_idx,
                        "dataset": dataset_name,
                        "modality": modality,
                        "anatomy": anatomy_default,
                        "label_id": label_id,
                        "image_path": str(image_out),
                        "mask_path": str(mask_out),
                        "box_xyxy": mask_bbox(binary_mask > 0),
                        "point_xy": positive_point(binary_mask > 0),
                        "negative_point_xy": negative_point(binary_mask > 0),
                        "prompt_types": ["box", "point"],
                        "split": "train_public",
                    },
                )
    _write_records_jsonl(records, output_root / "metadata.jsonl")
    return output_root


def prepare_camus(raw_root: str | Path, output_root: str | Path, *, max_cases: Optional[int] = None) -> Path:
    raw_root = Path(raw_root)
    if (raw_root / "database_nifti").exists():
        raw_root = raw_root / "database_nifti"
    output_root = ensure_dir(output_root)
    images_dir = reset_dir(output_root / "images")
    masks_dir = reset_dir(output_root / "masks")
    records: List[dict] = []
    patient_dirs = sorted(path for path in raw_root.iterdir() if path.is_dir())
    if max_cases is not None:
        patient_dirs = patient_dirs[:max_cases]

    label_map = {
        1: "left_ventricle_endocardium",
        2: "left_ventricle_epicardium",
        3: "left_atrium",
    }

    for patient_dir in patient_dirs:
        case_id = patient_dir.name
        for image_path in sorted(patient_dir.glob("*.nii.gz")):
            if image_path.name.endswith("_gt.nii.gz"):
                continue
            mask_path = image_path.with_name(image_path.name.replace(".nii.gz", "_gt.nii.gz"))
            if not mask_path.exists():
                continue
            image = nib.load(str(image_path)).get_fdata()
            mask = nib.load(str(mask_path)).get_fdata()
            view_phase = image_path.stem.replace(".nii", "").replace(case_id + "_", "")
            image = np.squeeze(image)
            mask = np.squeeze(mask)

            frame_items: List[tuple[int, np.ndarray, np.ndarray]] = []
            if image.ndim == 2 and mask.ndim == 2:
                frame_items.append((0, image, mask))
            elif image.ndim == 3 and mask.ndim == 3 and image.shape[-1] == mask.shape[-1]:
                frame_indices = [idx for idx in range(mask.shape[-1]) if np.any(mask[..., idx] > 0)]
                if not frame_indices:
                    frame_indices = list(range(mask.shape[-1]))
                for frame_idx in frame_indices:
                    frame_items.append((frame_idx, image[..., frame_idx], mask[..., frame_idx]))
            else:
                raise ValueError(
                    f"Unsupported CAMUS tensor shapes for {image_path.name}: image {image.shape}, mask {mask.shape}"
                )

            for frame_idx, frame_image, frame_mask in frame_items:
                image_rgb = normalize_ultrasound_rgb(frame_image)
                slice_mask = frame_mask.astype(np.int32)
                for label_id in sorted(int(x) for x in np.unique(slice_mask) if x > 0):
                    binary_mask = (slice_mask == label_id).astype(np.uint8) * 255
                    sample_id = f"{case_id}_{view_phase}_frame{frame_idx:03d}_label{label_id}"
                    image_out = images_dir / f"{sample_id}.png"
                    mask_out = masks_dir / f"{sample_id}.png"
                    _save_rgb_png(image_rgb, image_out)
                    _save_rgb_png(binary_mask, mask_out)
                    _write_record(
                        records,
                        {
                            "sample_id": sample_id,
                            "case_id": case_id,
                            "slice_index": frame_idx,
                            "dataset": "camus_us",
                            "modality": "ultrasound",
                            "anatomy": label_map.get(label_id, f"label_{label_id}"),
                            "label_id": label_id,
                            "view_phase": view_phase,
                            "image_path": str(image_out),
                            "mask_path": str(mask_out),
                            "box_xyxy": mask_bbox(binary_mask > 0),
                            "point_xy": positive_point(binary_mask > 0),
                            "negative_point_xy": negative_point(binary_mask > 0),
                            "prompt_types": ["box", "point"],
                            "split": "train_public" if case_id < "patient0451" else "test_public",
                        },
                    )
    _write_records_jsonl(records, output_root / "metadata.jsonl")
    return output_root


def prepare_image_mask_folder_dataset(
    raw_root: str | Path,
    output_root: str | Path,
    *,
    dataset_name: str,
    modality: str,
    anatomy: str,
    extracted_hint: str,
) -> Path:
    raw_root = Path(raw_root)
    if (raw_root / extracted_hint).exists():
        raw_root = raw_root / extracted_hint
    output_root = ensure_dir(output_root)
    images_dir = reset_dir(output_root / "images")
    masks_dir = reset_dir(output_root / "masks")
    records: List[dict] = []
    image_dir_candidates = [raw_root / "images", raw_root / "Images", raw_root / "Original", raw_root / "original"]
    mask_dir_candidates = [raw_root / "masks", raw_root / "Masks", raw_root / "Ground Truth", raw_root / "ground truth", raw_root / "GT"]
    source_images_dir = next((path for path in image_dir_candidates if path.exists()), raw_root / "images")
    source_masks_dir = next((path for path in mask_dir_candidates if path.exists()), raw_root / "masks")
    image_paths = sorted(source_images_dir.glob("*"))
    for image_path in image_paths:
        mask_path = source_masks_dir / image_path.name
        if not mask_path.exists():
            continue
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        binary_mask = (mask > 0).astype(np.uint8) * 255
        sample_id = image_path.stem
        image_out = images_dir / f"{sample_id}.png"
        mask_out = masks_dir / f"{sample_id}.png"
        _save_rgb_png(normalize_rgb_image(image), image_out)
        _save_rgb_png(binary_mask, mask_out)
        _write_record(
            records,
            {
                "sample_id": sample_id,
                "case_id": sample_id,
                "slice_index": 0,
                "dataset": dataset_name,
                "modality": modality,
                "anatomy": anatomy,
                "label_id": 1,
                "image_path": str(image_out),
                "mask_path": str(mask_out),
                "box_xyxy": mask_bbox(binary_mask > 0),
                "point_xy": positive_point(binary_mask > 0),
                "negative_point_xy": negative_point(binary_mask > 0),
                "prompt_types": ["box", "point"],
                "split": "train_public",
            },
        )
    _write_records_jsonl(records, output_root / "metadata.jsonl")
    return output_root


def prepare_kvasir(raw_root: str | Path, output_root: str | Path) -> Path:
    return prepare_image_mask_folder_dataset(
        raw_root,
        output_root,
        dataset_name="kvasir_seg_endoscopy",
        modality="endoscopy",
        anatomy="polyp",
        extracted_hint="Kvasir-SEG",
    )


def prepare_cvc_clinicdb(raw_root: str | Path, output_root: str | Path) -> Path:
    return prepare_image_mask_folder_dataset(
        raw_root,
        output_root,
        dataset_name="cvc_clinicdb_endoscopy",
        modality="endoscopy",
        anatomy="polyp",
        extracted_hint="CVC-ClinicDB",
    )


def prepare_stage1_plan(
    raw_root: str | Path,
    processed_root: str | Path,
    *,
    dataset_names: Optional[Sequence[str]] = None,
    max_cases: Optional[int] = None,
    max_slices_per_case: Optional[int] = None,
) -> Dict[str, str]:
    raw_root = Path(raw_root)
    processed_root = ensure_dir(processed_root)
    outputs: Dict[str, str] = {}
    dataset_names = list(dataset_names or STAGE1_EXACT_PLAN)

    dispatch: Dict[str, Callable[[], Path]] = {
        "flare22_ct": lambda: prepare_flare22(
            raw_root / "flare22_ct",
            processed_root / "flare22_ct",
            max_cases=max_cases,
            max_slices_per_case=max_slices_per_case,
        ),
        "msd_prostate_mri": lambda: prepare_msd_task(
            raw_root / "msd_prostate_mri" / "Task05_Prostate",
            processed_root / "msd_prostate_mri",
            dataset_name="msd_prostate_mri",
            anatomy_default="prostate",
            max_cases=max_cases,
            max_slices_per_case=max_slices_per_case,
        ),
        "msd_heart_mri": lambda: prepare_msd_task(
            raw_root / "msd_heart_mri" / "Task02_Heart",
            processed_root / "msd_heart_mri",
            dataset_name="msd_heart_mri",
            anatomy_default="heart",
            modality="MRI",
            max_cases=max_cases,
            max_slices_per_case=max_slices_per_case,
        ),
        "msd_liver_ct": lambda: prepare_msd_task(
            raw_root / "msd_liver_ct" / "Task03_Liver",
            processed_root / "msd_liver_ct",
            dataset_name="msd_liver_ct",
            anatomy_default="liver",
            modality="CT",
            max_cases=max_cases,
            max_slices_per_case=max_slices_per_case,
        ),
        "msd_hippocampus_mri": lambda: prepare_msd_task(
            raw_root / "msd_hippocampus_mri" / "Task04_Hippocampus",
            processed_root / "msd_hippocampus_mri",
            dataset_name="msd_hippocampus_mri",
            anatomy_default="hippocampus",
            max_cases=max_cases,
            max_slices_per_case=max_slices_per_case,
        ),
        "camus_us": lambda: prepare_camus(raw_root / "camus_us", processed_root / "camus_us", max_cases=max_cases),
        "kvasir_seg_endoscopy": lambda: prepare_kvasir(raw_root / "kvasir_seg_endoscopy", processed_root / "kvasir_seg_endoscopy"),
        "cvc_clinicdb_endoscopy": lambda: prepare_cvc_clinicdb(
            raw_root / "cvc_clinicdb_endoscopy",
            processed_root / "cvc_clinicdb_endoscopy",
        ),
    }

    for dataset_name in dataset_names:
        if dataset_name not in dispatch:
            raise KeyError(f"Unsupported stage-1 dataset: {dataset_name}")
        outputs[dataset_name] = str(dispatch[dataset_name]())
    manifest = {"datasets": outputs}
    with (processed_root / "stage1_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return outputs
