import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

from obr_dg.formal import FORMAL_EPOCHS, FORMAL_IMAGE_SIZE, FORMAL_SEED
from obr_dg.formal.protocol import PROTOCOLS, prepare_protocols


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = PROJECT_ROOT / "third_party" / "ICAFusion"
PINNED_COMMIT = "6c06b831c70f484b7a434d51cd71e2a2586d1998"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_lines(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit(dataset_root: str, protocol_root: str, weights: str) -> Dict[str, object]:
    checks: List[Dict[str, object]] = []

    def check(name: str, condition: bool, detail: str) -> None:
        checks.append({"name": name, "pass": bool(condition), "detail": detail})
        if not condition:
            raise RuntimeError(f"AUDIT FAILED: {name}: {detail}")

    check("seed_locked", FORMAL_SEED == 100, f"seed={FORMAL_SEED}")
    check("epochs_locked", FORMAL_EPOCHS == 100, f"epochs={FORMAL_EPOCHS}")
    check("image_size_official", FORMAL_IMAGE_SIZE == 640, f"image_size={FORMAL_IMAGE_SIZE}")
    model_cfg = OFFICIAL_ROOT / "models" / "transformer" / "yolov5l_Transfusion_LLVIP.yaml"
    check("official_model_cfg_exists", model_cfg.exists(), str(model_cfg))
    cfg_text = model_cfg.read_text(encoding="utf-8")
    check("official_cross_attention", "TransformerFusionBlock" in cfg_text, "official TransformerFusionBlock present")
    check("official_multiscale_detect", "[[30, 33, 36], 1, Detect" in cfg_text, "P3/P4/P5 Detect head present")
    license_path = OFFICIAL_ROOT / "LICENSE"
    check("official_license_present", license_path.exists(), str(license_path))
    provenance_path = OFFICIAL_ROOT / "UPSTREAM_COMMIT.txt"
    provenance = provenance_path.read_text(encoding="utf-8") if provenance_path.exists() else ""
    check("official_commit_pinned", PINNED_COMMIT in provenance, f"commit={PINNED_COMMIT}")

    innovation_root = PROJECT_ROOT / "obr_dg" / "modules"
    for module_name in ("mcpda.py", "ema_teacher.py", "obrc.py"):
        module_path = innovation_root / module_name
        check(f"innovation_{module_path.stem}_present", module_path.exists(), str(module_path))
    bridge_source = (OFFICIAL_ROOT / "obr_dg_bridge.py").read_text(encoding="utf-8")
    check(
        "official_detector_uses_first_party_modules",
        "from obr_dg.modules import" in bridge_source,
        "ICAFusion bridge imports obr_dg/modules",
    )

    weights_path = Path(weights).resolve()
    check("pretrained_weights_present", weights_path.exists() and weights_path.stat().st_size > 50 * 1024 * 1024, str(weights_path))
    weight_digest = sha256(weights_path)

    manifest = prepare_protocols(dataset_root, protocol_root)
    for protocol in PROTOCOLS:
        folder = Path(protocol_root).resolve() / f"protocol_{protocol.lower()}"
        train_rgb = set(_read_lines(folder / "train_rgb.txt"))
        val_rgb = set(_read_lines(folder / "val_rgb.txt"))
        source_test_rgb = set(_read_lines(folder / "source_test_rgb.txt"))
        check(f"protocol_{protocol}_train_val_disjoint", not train_rgb & val_rgb, f"train={len(train_rgb)} val={len(val_rgb)}")
        check(f"protocol_{protocol}_train_test_disjoint", not train_rgb & source_test_rgb, f"source_test={len(source_test_rgb)}")
        training_yaml = (folder / "source_train.yaml").read_text(encoding="utf-8").lower()
        for target in PROTOCOLS[protocol]["targets"]:
            target_name = {"llvip": "llvip", "cvc": "cvc-14", "flir": "flir-align-3class"}[target]
            check(f"protocol_{protocol}_target_{target}_isolated", target_name not in training_yaml, "target path absent from training YAML")

    train_source = (OFFICIAL_ROOT / "train.py").read_text(encoding="utf-8")
    runner_source = Path(__file__).with_name("run_formal.py").read_text(encoding="utf-8")
    check("official_evaluator_used", "import test" in train_source and "test.test" in train_source, "official YOLOv5 evaluator")
    check("ema_buffers_updated", "ModelEMA" in train_source, "official ModelEMA updates parameters and floating buffers")
    check("progress_visible", "[FORMAL PROGRESS]" in train_source and "[EPOCH DONE]" in train_source, "30-second and epoch logs present")
    check("formal_seed_not_overridable", 'add_argument("--seed"' not in runner_source, "runner has no seed override")
    check("formal_epochs_not_overridable", 'add_argument("--epochs"' not in runner_source, "runner has no epoch override")

    report = {
        "status": "PASS",
        "official_icafusion_commit": PINNED_COMMIT,
        "weights_sha256": weight_digest,
        "formal_seed": FORMAL_SEED,
        "formal_epochs": FORMAL_EPOCHS,
        "formal_image_size": FORMAL_IMAGE_SIZE,
        "checks": checks,
        "protocol_manifest": manifest,
    }
    report_path = Path(protocol_root).resolve() / "formal_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the locked official ICAFusion formal experiment pipeline")
    parser.add_argument("--dataset-root", default=r"E:\OBR-DG\dataset")
    parser.add_argument("--protocol-root", default=r"E:\OBR-DG\formal_protocols")
    parser.add_argument("--weights", default=r"E:\OBR-DG\weights\yolov5l.pt")
    args = parser.parse_args()
    report = audit(args.dataset_root, args.protocol_root, args.weights)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
