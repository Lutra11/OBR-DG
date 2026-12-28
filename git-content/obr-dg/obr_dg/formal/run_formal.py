import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterable, List

from obr_dg.formal import FORMAL_EPOCHS, FORMAL_IMAGE_SIZE, FORMAL_SEED
from obr_dg.formal.audit import audit
from obr_dg.formal.protocol import PROTOCOLS
from obr_dg.full_v4 import FULL_V4


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = PROJECT_ROOT / "third_party" / "ICAFusion"
MODEL_CFG = OFFICIAL_ROOT / "models" / "transformer" / "yolov5l_Transfusion_LLVIP.yaml"
HYP_CFG = OFFICIAL_ROOT / "data" / "hyp.scratch.yaml"
FORMAL_METHODS = ("source_only", "augmix", "mixstyle", "mcpda", "object_relation", "obr_dg")


def run_visible(command: List[str], cwd: Path, heartbeat_seconds: int = 30) -> None:
    print(f"[COMMAND] {subprocess.list2cmdline(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    last_output = time.time()

    def reader() -> None:
        nonlocal last_output
        assert process.stdout is not None
        for line in process.stdout:
            print(line.rstrip(), flush=True)
            last_output = time.time()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    started = time.time()
    while process.poll() is None:
        time.sleep(1)
        if time.time() - last_output >= heartbeat_seconds:
            print(f"[HEARTBEAT] running elapsed_sec={time.time() - started:.1f}", flush=True)
            last_output = time.time()
    thread.join()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def selected_protocols(value: str) -> Iterable[str]:
    return PROTOCOLS.keys() if value == "all" else (value,)


def selected_methods(value: str) -> Iterable[str]:
    return FORMAL_METHODS if value == "all" else (value,)


def run_experiments(*, pilot: bool = False) -> None:
    epochs = 12 if pilot else FORMAL_EPOCHS
    schedule = "pilot12" if pilot else "formal"
    parser = argparse.ArgumentParser(description=f"ICAFusion OBR-DG {schedule} ({epochs} epochs)")
    parser.add_argument("--protocol", choices=("A", "B", "all"), default="all")
    parser.add_argument("--method", choices=(*FORMAL_METHODS, "all"), default="obr_dg")
    parser.add_argument("--dataset-root", default=r"E:\OBR-DG\dataset")
    parser.add_argument("--protocol-root", default=r"E:\OBR-DG\formal_protocols")
    parser.add_argument("--output-root", default=r"E:\OBR-DG\pilot_results" if pilot else r"E:\OBR-DG\formal_results")
    parser.add_argument("--weights", default=r"E:\OBR-DG\weights\yolov5l.pt")
    parser.add_argument("--python", default=r"E:\Project\pcnet-py310\python.exe")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    python = Path(args.python)
    weights = Path(args.weights)
    if not python.exists():
        raise FileNotFoundError(f"Formal Python environment not found: {python}")
    if not weights.exists():
        raise FileNotFoundError(f"Official pretrained weights not found: {weights}")
    if not MODEL_CFG.exists() or not HYP_CFG.exists():
        raise FileNotFoundError("Pinned official ICAFusion configuration is incomplete")

    # The audit describes the locked formal reference. Record the actual budget separately.
    report = audit(args.dataset_root, args.protocol_root, args.weights)
    manifest = report["protocol_manifest"]
    if args.prepare_only:
        preview = {"schedule": schedule, "epochs": epochs, "split": manifest["protocols"]} if pilot else manifest
        print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)
        return

    output_root = Path(args.output_root).resolve()
    for protocol in selected_protocols(args.protocol):
        protocol_info = manifest["protocols"][protocol]
        protocol_dir = Path(args.protocol_root).resolve() / f"protocol_{protocol.lower()}"
        for method in selected_methods(args.method):
            run_name = f"protocol_{protocol.lower()}/{method}_seed{FORMAL_SEED}"
            if pilot:
                run_name = f"pilot12/{run_name}"
            run_dir = output_root / run_name
            if (pilot or method == "obr_dg") and run_dir.exists() and any(run_dir.iterdir()):
                raise FileExistsError(f"Results already exist in {run_dir}. Set a new --output-root.")
            run_dir.mkdir(parents=True, exist_ok=True)
            metadata = {
                "schedule": schedule, "epochs": epochs, "seed": FORMAL_SEED,
                "image_size": FORMAL_IMAGE_SIZE, "batch_size": args.batch_size,
                "protocol": protocol, "method": method, "weights_sha256": report["weights_sha256"],
                "train_stem_digest": protocol_info["train_stem_digest"],
                "validation_stem_digest": protocol_info["validation_stem_digest"],
            }
            if method == "obr_dg":
                metadata.update(full_version="V4", full_overrides=FULL_V4)
            (run_dir / "run_settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            train_command = [
                str(python), "-u", str(OFFICIAL_ROOT / "train.py"),
                "--weights", str(weights),
                "--cfg", str(MODEL_CFG),
                "--data", str(protocol_dir / "source_train.yaml"),
                "--hyp", str(HYP_CFG),
                "--epochs", str(epochs),
                "--batch-size", str(args.batch_size),
                "--img-size", str(FORMAL_IMAGE_SIZE), str(FORMAL_IMAGE_SIZE),
                "--seed", str(FORMAL_SEED),
                "--method", method,
                "--class-id", "0",
                "--device", args.device,
                "--workers", str(args.workers),
                "--project", str(output_root),
                "--name", run_name,
                "--exist-ok",
                "--progress-interval-sec", "30",
                "--no-plots",
                "--skip-requirements-check",
            ]
            run_visible(train_command, OFFICIAL_ROOT)
            checkpoint = output_root / run_name / "weights" / "best.pt"
            if not checkpoint.exists():
                raise RuntimeError(f"Best checkpoint missing after training: {checkpoint}")

            evaluations = {"source": protocol_info["source_test_yaml"], **protocol_info["target_yamls"]}
            for dataset_name, data_yaml in evaluations.items():
                metrics_path = output_root / run_name / f"metrics_{dataset_name}.json"
                eval_command = [
                    str(python), "-u", "-m", "obr_dg.formal.official_eval",
                    "--weights", str(checkpoint),
                    "--data", str(data_yaml),
                    "--output", str(metrics_path),
                    "--device", args.device,
                    "--batch-size", str(args.batch_size),
                    "--image-size", str(FORMAL_IMAGE_SIZE),
                ]
                run_visible(eval_command, PROJECT_ROOT)
            print(f"[{schedule.upper()} RUN DONE] protocol={protocol} method={method} seed={FORMAL_SEED} epochs={epochs}", flush=True)


def main() -> None:
    run_experiments()


if __name__ == "__main__":
    main()
