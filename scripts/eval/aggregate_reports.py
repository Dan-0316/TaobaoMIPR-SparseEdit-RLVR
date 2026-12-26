"""Aggregate frozen vLLM JSONL runs into the three acceptance tables.

This script only reads already-completed runs. It never selects a checkpoint or
threshold and therefore keeps test evaluation separate from calibration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from taobao_mipr.adapters.mipr_loader import load_mipr_dataset
from taobao_mipr.domain.schemas import InferenceRecord, RankingEntry, SplitAssignment
from taobao_mipr.domain.splits import assert_no_leakage
from taobao_mipr.evaluation.suite import (
    build_seen_unseen_table,
    build_visual_credit_audit,
    evaluate_arm_scoreboard,
    evaluate_permutation_robustness,
    sanitize_json,
)


def load_records(path: Path, qids: list[str]) -> dict[str, InferenceRecord]:
    records: dict[str, InferenceRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = InferenceRecord.model_validate_json(line)
        if rec.qid in records:
            raise ValueError(f"Duplicate qid {rec.qid!r} in {path}")
        records[rec.qid] = rec
    expected = set(qids)
    if set(records) != expected:
        raise ValueError(
            f"Run {path} has qids={len(records)}, expected={len(expected)} "
            f"(missing={len(expected - set(records))}, extra={len(set(records) - expected)})"
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--partition", choices=("dev", "test"), default="test")
    parser.add_argument("--normal-jsonl", type=Path, required=True)
    parser.add_argument("--blank-jsonl", type=Path, default=None)
    parser.add_argument("--blur-jsonl", type=Path, default=None)
    parser.add_argument("--mismatch-jsonl", type=Path, default=None)
    parser.add_argument(
        "--permutation",
        action="append",
        default=[],
        metavar="SEED=JSONL",
        help="Repeat for supplementary permutation runs, for example 1=run.jsonl.",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_mipr_dataset(args.data_dir, check_manifest=True)
    split = SplitAssignment.model_validate_json(args.split_json.read_bytes())
    assert_no_leakage(dataset, split)
    qids = list(getattr(split, args.partition))
    normal = load_records(args.normal_jsonl, qids)
    normal_run = {q: RankingEntry(qid=q, ranked=normal[q].ranked) for q in qids}

    report: dict = {
        "partition": args.partition,
        "core_table_1": evaluate_arm_scoreboard(dataset, split, qids=qids, records=normal),
        "core_table_2_seen_unseen": build_seen_unseen_table(
            dataset, split, normal_run, partition=args.partition, top_k=20
        ),
    }

    for label, path in (("blank", args.blank_jsonl), ("blur", args.blur_jsonl), ("mismatch", args.mismatch_jsonl)):
        if path is None:
            continue
        perturbed = load_records(path, qids)
        report.setdefault("core_table_3_visual_credit_audit", {})[label] = build_visual_credit_audit(
            dataset, qids, normal, perturbed, perturbation_name=label
        )

    if args.permutation:
        runs_by_seed: dict[int, dict[str, InferenceRecord]] = {}
        for spec in args.permutation:
            if "=" not in spec:
                raise ValueError(f"Invalid --permutation {spec!r}, expected SEED=JSONL")
            seed_text, raw_path = spec.split("=", 1)
            seed = int(seed_text)
            runs_by_seed[seed] = load_records(Path(raw_path), qids)
        report["supplementary_permutation"] = evaluate_permutation_robustness(
            dataset, qids, runs_by_seed
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(sanitize_json(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(sanitize_json(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
