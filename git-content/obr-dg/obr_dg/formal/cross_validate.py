import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

from obr_dg.formal.protocol import prepare_protocols


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = PROJECT_ROOT / "third_party" / "ICAFusion"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from utils.datasets import create_dataloader_rgb_ir  # noqa: E402


def read_lines(path: Path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def raw_person_count(image_paths) -> int:
    count = 0
    for image_path in image_paths:
        path = Path(image_path)
        parts = list(path.parts)
        modality_index = next(i for i, part in enumerate(parts) if part.lower() == "visible")
        parts[modality_index] = "labels"
        label_path = Path(*parts).with_suffix(".txt")
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            columns = line.split()
            if len(columns) >= 5 and int(float(columns[0])) == 0:
                count += 1
    return count


def write_subset(source: Path, destination: Path, count: int = 8) -> None:
    destination.write_text("\n".join(read_lines(source)[:count]) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check deterministic protocols and person-only official data loading")
    parser.add_argument("--dataset-root", default=r"E:\OBR-DG\dataset")
    parser.add_argument("--work-root", default=str(PROJECT_ROOT.parent.parent / "tmp_formal_cross_validation"))
    args = parser.parse_args()

    root = Path(args.work_root).resolve()
    first = prepare_protocols(args.dataset_root, str(root / "first"))
    second = prepare_protocols(args.dataset_root, str(root / "second"))
    deterministic = all(
        first["protocols"][protocol]["train_stem_digest"] == second["protocols"][protocol]["train_stem_digest"]
        and first["protocols"][protocol]["validation_stem_digest"] == second["protocols"][protocol]["validation_stem_digest"]
        for protocol in ("A", "B")
    )

    tiny = root / "tiny_flir"
    tiny.mkdir(parents=True, exist_ok=True)
    source = root / "first" / "protocol_b"
    write_subset(source / "train_rgb.txt", tiny / "rgb.txt")
    write_subset(source / "train_ir.txt", tiny / "ir.txt")
    opt = Namespace(single_cls=False, class_id=0, workers=0, world_size=1, quad=False)
    loader, dataset = create_dataloader_rgb_ir(
        str(tiny / "rgb.txt"),
        str(tiny / "ir.txt"),
        640,
        2,
        32,
        opt,
        augment=False,
        workers=0,
        prefix="cross-validation: ",
    )
    loaded_classes = sorted({int(row[0]) for labels in dataset.labels for row in labels})
    loaded_person_count = sum(len(labels) for labels in dataset.labels)
    expected_person_count = raw_person_count(read_lines(tiny / "rgb.txt"))
    batch = next(iter(loader))
    report = {
        "status": "PASS",
        "deterministic_split": deterministic,
        "protocol_a_digest": first["protocols"]["A"]["train_stem_digest"],
        "protocol_b_digest": first["protocols"]["B"]["train_stem_digest"],
        "flir_loaded_classes": loaded_classes,
        "flir_loaded_person_count": loaded_person_count,
        "flir_expected_person_count": expected_person_count,
        "paired_batch_channels": int(batch[0].shape[1]),
        "batch_target_classes": sorted({int(value) for value in batch[1][:, 1].tolist()}),
    }
    valid = (
        deterministic
        and loaded_classes in ([], [0])
        and loaded_person_count == expected_person_count
        and batch[0].shape[1] == 6
        and report["batch_target_classes"] in ([], [0])
    )
    report["status"] = "PASS" if valid else "FAIL"
    (root / "cross_validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not valid:
        raise RuntimeError("Formal cross-validation failed")


if __name__ == "__main__":
    main()
