from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import Image
import torch
from torch.utils.data import Dataset

from obr_dg.config.defaults import normalize_dataset_name
from obr_dg.data.transforms import maybe_shared_geometry, pil_to_tensor
from obr_dg.methods.augmix import apply_augmix_pair
from obr_dg.methods.mcpda import apply_mcpda
from obr_dg.methods.pedestrian import zoom_people


def find_dataset_dir(dataset_root: str, dataset_name: str) -> Path:
    root = Path(dataset_root)
    canonical = normalize_dataset_name(dataset_name)
    direct = root / canonical
    if (direct / canonical).exists():
        return direct / canonical
    if direct.exists():
        return direct
    for child in root.iterdir():
        if child.is_dir() and child.name.lower() == canonical.lower():
            nested = child / child.name
            return nested if nested.exists() else child
    raise FileNotFoundError(f"Cannot find dataset {dataset_name} under {dataset_root}")


def resolve_split_dir(root: Path, modality: str, split: str) -> Path:
    candidates = [
        root / modality / split,
        root / modality.capitalize() / split,
        root / modality.upper() / split,
        root / split / modality,
        root / split / modality.capitalize(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find {modality}/{split} in {root}")


def list_image_files(folder: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])


def label_candidates(root: Path, split: str, stem: str) -> List[Path]:
    return [
        root / "labels" / split / f"{stem}.txt",
        root / "labels" / f"{stem}.txt",
        root / "label" / split / f"{stem}.txt",
        root / "annotations" / split / f"{stem}.txt",
        root / "annotations" / f"{stem}.txt",
    ]


def read_yolo_labels(path: Optional[Path]) -> torch.Tensor:
    if path is None or not path.exists():
        return torch.zeros((0, 5), dtype=torch.float32)
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if cls != 0:
            continue
        cx, cy, width, height = (float(x) for x in parts[1:5])
        if 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1:
            rows.append([0.0, cx, cy, width, height])
    return torch.tensor(rows, dtype=torch.float32) if rows else torch.zeros((0, 5), dtype=torch.float32)


class RGBTDetectionDataset(Dataset):
    def __init__(
        self,
        dataset_root: str,
        dataset_name: str,
        split: str,
        image_size: int,
        max_samples: int = 0,
        mode: str = "rgbt",
        augment: bool = False,
        method: str = "source_only",
    ) -> None:
        self.root = find_dataset_dir(dataset_root, dataset_name)
        self.dataset_name = normalize_dataset_name(dataset_name)
        self.split = split
        self.image_size = image_size
        self.mode = mode
        self.augment = augment
        self.method = method

        vis_files = {p.stem: p for p in list_image_files(resolve_split_dir(self.root, "visible", split))}
        ir_files = {p.stem: p for p in list_image_files(resolve_split_dir(self.root, "infrared", split))}
        stems = sorted(set(vis_files) & set(ir_files))
        if max_samples > 0:
            stems = stems[:max_samples]
        self.samples = []
        for stem in stems:
            label_path = next((p for p in label_candidates(self.root, split, stem) if p.exists()), None)
            self.samples.append((vis_files[stem], ir_files[stem], label_path, stem))
        if not self.samples:
            raise RuntimeError(f"No paired RGB-T samples found for {self.dataset_name}/{split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        vis_path, ir_path, label_path, stem = self.samples[idx]
        rgb_pil = Image.open(vis_path)
        tir_pil = Image.open(ir_path)
        labels = read_yolo_labels(label_path)
        if self.augment:
            rgb_pil, tir_pil, labels = maybe_shared_geometry(
                rgb_pil, tir_pil, labels, scale_jitter=self.method == "obr_dg"
            )

        clean_rgb = pil_to_tensor(rgb_pil, self.image_size, rgb=True)
        clean_tir = pil_to_tensor(tir_pil, self.image_size, rgb=False)
        if self.augment and self.method == "obr_dg":
            pair, labels = zoom_people(torch.cat((clean_rgb, clean_tir)), labels)
            clean_rgb, clean_tir = pair.chunk(2)
        rgb, tir = clean_rgb.clone(), clean_tir.clone()
        augmix_rgb2, augmix_tir2 = clean_rgb.clone(), clean_tir.clone()
        relation_variants = {
            "object_relation", "obr_dg_no_ema", "obr_dg_no_object", "obr_dg_no_background",
            "relation_rgb_t_object", "relation_rgb_t_f_object", "relation_object_background",
        }
        if self.augment and self.method == "augmix":
            rgb, tir = apply_augmix_pair(rgb, tir)
            augmix_rgb2, augmix_tir2 = apply_augmix_pair(clean_rgb.clone(), clean_tir.clone())
        elif self.augment and self.method == "obr_dg":
            rgb, tir = apply_mcpda(rgb, tir, "mixed")
        elif self.augment and self.method == "mcpda_rgb_only":
            rgb, tir = apply_mcpda(rgb, tir, "rgb_only")
        elif self.augment and self.method == "mcpda_thermal_only":
            rgb, tir = apply_mcpda(rgb, tir, "thermal_only")
        elif self.augment and self.method == "mcpda_shared":
            rgb, tir = apply_mcpda(rgb, tir, "shared")
        elif self.augment and self.method in {"mcpda", "prediction_consistency", "feature_l1", "direct_rgbt", "full_gram"} | relation_variants:
            rgb, tir = apply_mcpda(rgb, tir, "independent")

        if self.mode == "rgb":
            clean_tir.zero_()
            tir.zero_()
        elif self.mode == "thermal":
            clean_rgb.zero_()
            rgb.zero_()
        return {
            "rgb": rgb,
            "tir": tir,
            "clean_rgb": clean_rgb,
            "clean_tir": clean_tir,
            "augmix_rgb2": augmix_rgb2,
            "augmix_tir2": augmix_tir2,
            "labels": labels,
            "stem": stem,
        }


def collate_fn(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    return {
        "rgb": torch.stack([item["rgb"] for item in batch]),
        "tir": torch.stack([item["tir"] for item in batch]),
        "clean_rgb": torch.stack([item["clean_rgb"] for item in batch]),
        "clean_tir": torch.stack([item["clean_tir"] for item in batch]),
        "augmix_rgb2": torch.stack([item["augmix_rgb2"] for item in batch]),
        "augmix_tir2": torch.stack([item["augmix_tir2"] for item in batch]),
        "labels": [item["labels"] for item in batch],
        "stem": [item["stem"] for item in batch],
    }
