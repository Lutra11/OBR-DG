import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = PROJECT_ROOT / "third_party" / "ICAFusion"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import test as official_test  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an official ICAFusion checkpoint with the official YOLOv5 evaluator")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--class-id", type=int, default=0)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    opt = Namespace(
        device=args.device,
        project=str(output.parent / "official_eval_artifacts"),
        name=output.stem,
        exist_ok=True,
        task="val",
        workers=0,
        single_cls=False,
        class_id=args.class_id,
    )
    results, maps, mr_result, times = official_test.test(
        data=args.data,
        weights=args.weights,
        batch_size=args.batch_size,
        imgsz=args.image_size,
        conf_thres=0.001,
        iou_thres=0.6,
        save_json=False,
        single_cls=False,
        augment=False,
        verbose=True,
        save_txt=False,
        save_hybrid=False,
        save_conf=False,
        plots=False,
        opt=opt,
        labels_list=None,
    )
    # ICAFusion prepends TP, FP, FN and F1 to the YOLO metrics.
    tp, fp, fn, f1, precision, recall, ap50, mean_ap = results[:8]
    metrics = {
        "precision": float(precision) * 100,
        "recall": float(recall) * 100,
        "F1": float(f1) * 100,
        "AP50": float(ap50) * 100,
        "AP50:95": float(mean_ap) * 100,
        "maps": [float(value) * 100 for value in maps],
        "mr": mr_result,
        "times_ms": [float(value) for value in times],
        "weights": str(Path(args.weights).resolve()),
        "data": str(Path(args.data).resolve()),
        "official_evaluator": True,
    }
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OFFICIAL EVAL DONE] {json.dumps(metrics, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
