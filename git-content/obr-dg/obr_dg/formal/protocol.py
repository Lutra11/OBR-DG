import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from obr_dg.formal import FORMAL_EPOCHS, FORMAL_IMAGE_SIZE, FORMAL_SEED


DATASET_NAMES = {
    "llvip": "LLVIP",
    "cvc": "CVC-14",
    "flir": "FLIR-align-3class",
}
PROTOCOLS = {
    "A": {"source": "llvip", "targets": ("cvc", "flir")},
    "B": {"source": "flir", "targets": ("llvip", "cvc")},
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def dataset_dir(dataset_root: Path, key: str) -> Path:
    name = DATASET_NAMES[key]
    direct = dataset_root / name
    nested = direct / name
    return nested if nested.exists() else direct


def paired_files(dataset_root: Path, key: str, split: str) -> List[Tuple[Path, Path]]:
    root = dataset_dir(dataset_root, key)
    rgb = {path.stem: path.resolve() for path in (root / "visible" / split).iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}
    infrared = {path.stem: path.resolve() for path in (root / "infrared" / split).iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}
    if set(rgb) != set(infrared):
        missing_rgb = sorted(set(infrared) - set(rgb))[:5]
        missing_ir = sorted(set(rgb) - set(infrared))[:5]
        raise RuntimeError(f"Unpaired {key}/{split}: missing_rgb={missing_rgb}, missing_ir={missing_ir}")
    return [(rgb[stem], infrared[stem]) for stem in sorted(rgb)]


def _group_key(stem: str) -> str:
    match = re.search(r"(\d+)", stem)
    if not match:
        return stem
    return str(int(match.group(1)) // 100)


def source_train_validation_split(pairs: Sequence[Tuple[Path, Path]], val_fraction: float = 0.1) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    groups: Dict[str, List[Tuple[Path, Path]]] = {}
    for pair in pairs:
        groups.setdefault(_group_key(pair[0].stem), []).append(pair)
    keys = sorted(groups)
    random.Random(FORMAL_SEED).shuffle(keys)
    target_count = max(1, round(len(pairs) * val_fraction))
    validation_keys, selected = set(), 0
    for key in keys:
        if selected >= target_count:
            break
        validation_keys.add(key)
        selected += len(groups[key])
    train = [pair for key in keys if key not in validation_keys for pair in groups[key]]
    validation = [pair for key in keys if key in validation_keys for pair in groups[key]]
    if not train or not validation:
        raise RuntimeError("Source split must contain non-empty train and validation partitions")
    if {pair[0].stem for pair in train} & {pair[0].stem for pair in validation}:
        raise RuntimeError("Source train/validation overlap detected")
    return sorted(train), sorted(validation)


def _write_list(path: Path, values: Iterable[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(value) for value in values) + "\n", encoding="utf-8")


def _write_yaml(path: Path, root: Path, train_rgb: Path, val_rgb: Path, train_ir: Path, val_ir: Path) -> None:
    content = (
        f"path: '{root.as_posix()}'\n"
        f"train_rgb: '{train_rgb.as_posix()}'\n"
        f"val_rgb: '{val_rgb.as_posix()}'\n"
        f"train_ir: '{train_ir.as_posix()}'\n"
        f"val_ir: '{val_ir.as_posix()}'\n"
        "nc: 1\n"
        "names: ['person']\n"
    )
    path.write_text(content, encoding="utf-8")


def _digest(paths: Iterable[Path]) -> str:
    payload = "\n".join(str(path) for path in paths).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prepare_protocols(dataset_root: str, output_root: str, val_fraction: float = 0.1) -> Dict[str, object]:
    dataset_path = Path(dataset_root).resolve()
    output_path = Path(output_root).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    protocol_manifest: Dict[str, object] = {
        "formal_seed": FORMAL_SEED,
        "formal_epochs": FORMAL_EPOCHS,
        "image_size": FORMAL_IMAGE_SIZE,
        "validation_fraction": val_fraction,
        "protocols": {},
    }
    for protocol, design in PROTOCOLS.items():
        protocol_dir = output_path / f"protocol_{protocol.lower()}"
        protocol_dir.mkdir(parents=True, exist_ok=True)
        source = design["source"]
        source_pairs = paired_files(dataset_path, source, "train")
        train_pairs, validation_pairs = source_train_validation_split(source_pairs, val_fraction)
        source_test_pairs = paired_files(dataset_path, source, "test")

        lists = {}
        for name, pairs in (("train", train_pairs), ("val", validation_pairs), ("source_test", source_test_pairs)):
            rgb_list = protocol_dir / f"{name}_rgb.txt"
            ir_list = protocol_dir / f"{name}_ir.txt"
            _write_list(rgb_list, (pair[0] for pair in pairs))
            _write_list(ir_list, (pair[1] for pair in pairs))
            lists[name] = (rgb_list, ir_list)

        train_yaml = protocol_dir / "source_train.yaml"
        _write_yaml(train_yaml, dataset_dir(dataset_path, source), lists["train"][0], lists["val"][0], lists["train"][1], lists["val"][1])
        source_test_yaml = protocol_dir / "source_test.yaml"
        _write_yaml(source_test_yaml, dataset_dir(dataset_path, source), lists["source_test"][0], lists["source_test"][0], lists["source_test"][1], lists["source_test"][1])

        target_yamls = {}
        target_counts = {}
        for target in design["targets"]:
            target_pairs = paired_files(dataset_path, target, "test")
            rgb_list = protocol_dir / f"target_{target}_rgb.txt"
            ir_list = protocol_dir / f"target_{target}_ir.txt"
            _write_list(rgb_list, (pair[0] for pair in target_pairs))
            _write_list(ir_list, (pair[1] for pair in target_pairs))
            target_yaml = protocol_dir / f"target_{target}.yaml"
            _write_yaml(target_yaml, dataset_dir(dataset_path, target), rgb_list, rgb_list, ir_list, ir_list)
            target_yamls[target] = str(target_yaml)
            target_counts[target] = len(target_pairs)

        protocol_manifest["protocols"][protocol] = {
            "source": source,
            "targets": list(design["targets"]),
            "source_train_count": len(train_pairs),
            "source_validation_count": len(validation_pairs),
            "source_test_count": len(source_test_pairs),
            "target_test_counts": target_counts,
            "train_stem_digest": _digest(pair[0] for pair in train_pairs),
            "validation_stem_digest": _digest(pair[0] for pair in validation_pairs),
            "source_train_yaml": str(train_yaml),
            "source_test_yaml": str(source_test_yaml),
            "target_yamls": target_yamls,
        }

    manifest_path = output_path / "formal_protocol_manifest.json"
    manifest_path.write_text(json.dumps(protocol_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return protocol_manifest
