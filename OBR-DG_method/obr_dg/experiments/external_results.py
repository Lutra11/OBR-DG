import math
from typing import Dict, List, Sequence, Tuple

from obr_dg.experiments._v4_common import PROTOCOLS, canonical, read_external_results


PLACEHOLDERS = {"", "待填", "【代填】", "none", "nan", "null", "--"}


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def is_placeholder(value: object) -> bool:
    return value is None or str(value).strip().lower() in PLACEHOLDERS


def _validate_row(row: Dict[str, object], targets: Sequence[str]) -> List[str]:
    issues: List[str] = []
    if is_placeholder(row.get("detector")):
        issues.append("detector missing")
    if str(row.get("same_split", "")).strip().lower() not in {"yes", "true", "1", "是"}:
        issues.append("same_split must be yes")

    metric_keys = ["source_AP50", "source_AP50:95"]
    for target in targets:
        metric_keys.extend((f"{canonical(target)}_AP50", f"{canonical(target)}_AP50:95"))
    for key in metric_keys:
        value = row.get(key)
        if not is_number(value):
            issues.append(f"{key} missing")
        elif not 0.0 <= float(value) <= 100.0:
            issues.append(f"{key} outside [0, 100]")

    for key in ("params_m", "gflops", "train_seconds"):
        value = row.get(key)
        if not is_number(value) or float(value) <= 0:
            issues.append(f"{key} missing or non-positive")
    return issues


def validate_external_results(
    methods: Sequence[str], seeds: Sequence[int]
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rows = read_external_results(methods)
    valid_rows: List[Dict[str, object]] = []
    report: List[Dict[str, object]] = []
    expected = {(method, canonical(source), int(seed)): targets for method in methods for _, source, targets in PROTOCOLS for seed in seeds}

    for (method, source, seed), targets in expected.items():
        selected = [
            row
            for row in rows
            if row.get("method") == method
            and canonical(str(row.get("source", ""))) == source
            and row.get("seed") == seed
        ]
        issues: List[str] = []
        if len(selected) != 1:
            issues.append(f"expected exactly one row, found {len(selected)}")
        if selected:
            issues.extend(_validate_row(selected[0], targets))
        status = "complete" if not issues else "incomplete"
        report.append(
            {
                "Method": method,
                "Source": source,
                "Seed": seed,
                "Status": status,
                "Issues": "; ".join(issues),
            }
        )
        if not issues:
            normalized = dict(selected[0])
            target_ap50 = [float(normalized[f"{canonical(target)}_AP50"]) for target in targets]
            normalized["Target Avg"] = sum(target_ap50) / len(target_ap50)
            normalized["Target Worst"] = min(target_ap50)
            valid_rows.append(normalized)

    expected_keys = set(expected)
    for row in rows:
        key = (str(row.get("method", "")), canonical(str(row.get("source", ""))), row.get("seed"))
        if key not in expected_keys:
            report.append(
                {
                    "Method": row.get("method", ""),
                    "Source": row.get("source", ""),
                    "Seed": row.get("seed", ""),
                    "Status": "unexpected",
                    "Issues": "row is outside the requested methods, protocols, or seeds",
                }
            )
    return valid_rows, report


def require_complete(report: Sequence[Dict[str, object]]) -> None:
    incomplete = [row for row in report if row.get("Status") != "complete"]
    if incomplete:
        preview = "\n".join(
            f"- {row.get('Method')} source={row.get('Source')} seed={row.get('Seed')}: {row.get('Issues')}"
            for row in incomplete[:12]
        )
        suffix = "" if len(incomplete) <= 12 else f"\n... and {len(incomplete) - 12} more"
        raise RuntimeError(f"External results are incomplete:\n{preview}{suffix}")
