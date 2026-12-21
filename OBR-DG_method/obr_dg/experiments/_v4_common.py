import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from obr_dg.config.defaults import normalize_dataset_name
from obr_dg.models import make_model


EXPERIMENTS_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = EXPERIMENTS_DIR.parent
PROJECT_DIR = PACKAGE_DIR.parent
CODE_DIR = PROJECT_DIR.parent
OTHER_METHOD_DIR = CODE_DIR / "other_method"
RUNS_ROOT = PACKAGE_DIR / "runs"

PROTOCOLS: Tuple[Tuple[str, str, Tuple[str, str]], ...] = (
    ("Protocol A", "llvip", ("cvc", "flir")),
    ("Protocol B", "flir", ("llvip", "cvc")),
)

METHOD_DIRS = {
    "augmix": "augmix",
    "mixstyle": "mixstyle",
    "swad": "swad",
    "oa_dg": "oa_dg",
    "l2a_ot": "l2a_ot",
    "single_dgod": "single_dgod",
    "divalign": "divalign",
    "modality_dropout": "modality_dropout",
    "feature_l1": "feature_l1",
    "baanet": "baanet",
    "c2former": "c2former",
    "daff": "daff",
    "tfdet": "tfdet",
    "mmpedet": "mmpedet",
    "e2e_mfd": "e2e_mfd",
    "m_specgene": "m_specgene",
}


def canonical(name: str) -> str:
    return normalize_dataset_name(name)


def protocol_for_source(source: str) -> Optional[str]:
    canonical_source = canonical(source)
    for protocol, protocol_source, _ in PROTOCOLS:
        if canonical(protocol_source) == canonical_source:
            return protocol
    return None


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _coerce(value: str):
    value = value.strip()
    if not value:
        return value
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def read_external_results(methods: Sequence[str]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for method in methods:
        folder = OTHER_METHOD_DIR / METHOD_DIRS.get(method, method)
        for row in read_csv(folder / "results.csv"):
            normalized = {key: _coerce(value) for key, value in row.items() if key}
            normalized["method"] = method
            if normalized.get("source"):
                normalized["source"] = canonical(str(normalized["source"]))
            rows.append(normalized)
    return rows


def write_csv(rows: Sequence[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["status"])
        writer.writeheader()
        writer.writerows(rows)


def write_json(data: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def find_checkpoint(root: Path, method: str, source: str, seed: int, detector: Optional[str] = None) -> Optional[Path]:
    canonical_source = canonical(source)
    for path in root.rglob("model.pt"):
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        cfg = checkpoint.get("cfg", {})
        checkpoint_detector = str(cfg.get("detector", "icafusion"))
        if (
            cfg.get("method") == method
            and canonical(str(cfg.get("source", ""))) == canonical_source
            and int(cfg.get("seed", -1)) == seed
            and (detector is None or checkpoint_detector == detector)
        ):
            return path
    return None


def load_checkpoint_model(path: Path, method: str, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = checkpoint.get("cfg", {})
    model = make_model(method, "rgbt", str(cfg.get("detector", "icafusion")), state_dict=checkpoint["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, cfg


def numeric(row: Dict[str, object], key: str) -> Optional[float]:
    value = row.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(value) for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


def display(value: Optional[float], digits: int = 3):
    return round(value, digits) if value is not None else "待填"
