import argparse
import itertools
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import collect_result_rows
from obr_dg.experiments._v4_common import PROTOCOLS, RUNS_ROOT, canonical, display, numeric, read_external_results, write_csv, write_json


LOG_NAME = "21_log"
TABLE_NAME = "statistical_significance"


def parse_args():
    parser = argparse.ArgumentParser(description="V4 Table 10: paired significance, confidence intervals, and effect sizes")
    parser.add_argument("--metrics-roots", default=str(RUNS_ROOT / "18_log"))
    parser.add_argument("--reference", default="obr_dg")
    parser.add_argument("--methods", default="source_only,augmix,mixstyle,modality_dropout,feature_l1,swad,l2a_ot,single_dgod,divalign")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def target_avg(row: Dict[str, object], targets: Sequence[str]):
    direct = numeric(row, "Target Avg")
    if direct is not None:
        return direct
    values = [numeric(row, f"{canonical(target)}_AP50") for target in targets]
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def values_by_seed(rows: Sequence[Dict[str, object]], method: str) -> Dict[Tuple[str, int], float]:
    values = {}
    for protocol, source, targets in PROTOCOLS:
        for row in rows:
            if row.get("method") != method or canonical(str(row.get("source", ""))) != canonical(source):
                continue
            seed = row.get("seed")
            value = target_avg(row, targets)
            if isinstance(seed, int) and value is not None:
                values[(protocol, seed)] = value
    return values


def bootstrap_ci(values: Sequence[float], iterations: int, rng: random.Random):
    if not values:
        return None, None
    estimates = [statistics.fmean(rng.choice(values) for _ in values) for _ in range(iterations)]
    estimates.sort()
    return estimates[int(0.025 * (iterations - 1))], estimates[int(0.975 * (iterations - 1))]


def exact_sign_flip_p(differences: Sequence[float]) -> float:
    if not differences:
        return float("nan")
    observed = abs(statistics.fmean(differences))
    exceed = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        statistic = abs(statistics.fmean(sign * diff for sign, diff in zip(signs, differences)))
        exceed += statistic >= observed - 1e-12
        total += 1
    return exceed / total


def holm_adjust(raw: Sequence[Tuple[int, float]]) -> Dict[int, float]:
    ordered = sorted(raw, key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    count = len(ordered)
    for rank, (index, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * p_value))
        adjusted[index] = running
    return adjusted


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, object]] = []
    for root in [Path(item.strip()) for item in args.metrics_roots.split(",") if item.strip()]:
        rows.extend(collect_result_rows(str(root), "public_dg_baselines"))
        rows.extend(collect_result_rows(str(root), "final_main_table"))
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    rows.extend(read_external_results(methods))
    reference = values_by_seed(rows, args.reference)
    rng = random.Random(args.seed)
    output = []
    raw_p = []
    for method in methods:
        candidate = values_by_seed(rows, method)
        paired_keys = sorted(set(reference) & set(candidate))
        ref_values = [reference[key] for key in paired_keys]
        candidate_values = [candidate[key] for key in paired_keys]
        differences = [ref - base for ref, base in zip(ref_values, candidate_values)]
        ci_low, ci_high = bootstrap_ci(differences, args.bootstrap, rng)
        p_value = exact_sign_flip_p(differences) if differences else float("nan")
        effect = statistics.fmean(differences) / statistics.stdev(differences) if len(differences) > 1 and statistics.stdev(differences) > 0 else None
        row = {
            "Reference": args.reference,
            "Comparator": method,
            "Paired Runs": len(paired_keys),
            "Reference Mean": display(statistics.fmean(ref_values) if ref_values else None),
            "Comparator Mean": display(statistics.fmean(candidate_values) if candidate_values else None),
            "Mean Difference": display(statistics.fmean(differences) if differences else None),
            "95% CI Low": display(ci_low),
            "95% CI High": display(ci_high),
            "Exact Sign-Flip p": round(p_value, 6) if math.isfinite(p_value) else "待填",
            "Holm-adjusted p": "待填",
            "Cohen dz": display(effect),
        }
        if math.isfinite(p_value):
            raw_p.append((len(output), p_value))
        output.append(row)
    adjusted = holm_adjust(raw_p)
    for index, value in adjusted.items():
        output[index]["Holm-adjusted p"] = round(value, 6)

    out_dir = RUNS_ROOT / LOG_NAME / TABLE_NAME
    write_csv(output, out_dir / "table10_statistical_significance.csv")
    write_json(
        {
            "table": 10,
            "reference": args.reference,
            "methods": methods,
            "test": "two-sided exact paired sign-flip test",
            "multiplicity": "Holm correction",
            "confidence_interval": f"paired bootstrap, {args.bootstrap} resamples",
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
