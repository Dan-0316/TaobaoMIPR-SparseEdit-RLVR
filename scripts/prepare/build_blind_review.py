"""Supplementary Audit 2: Build an 80-query stratified blind A/B human review bundle.

Stratifies over deictic, Top-1 N2, multi-category L1, and All-L1-Unseen test queries,
randomizing A/B slot assignments and writing a sealed key separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from taobao_mipr.adapters.mipr_loader import load_mipr_dataset
from taobao_mipr.domain.schemas import InferenceRecord, RankingEntry, SplitAssignment
from taobao_mipr.domain.splits import assert_no_leakage, make_split
from taobao_mipr.evaluation.suite import classify_seen_unseen_subsets, is_deictic_query


def _load_run(path: Path | None, default_run: dict[str, RankingEntry]) -> dict[str, RankingEntry]:
    if path is None:
        return default_run
    out: dict[str, RankingEntry] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = InferenceRecord.model_validate_json(line)
        out[rec.qid] = RankingEntry(qid=rec.qid, ranked=rec.ranked)
    return out


def build_blind_review_bundle(
    dataset,
    split: SplitAssignment,
    run_left: dict[str, RankingEntry],
    run_right: dict[str, RankingEntry],
    *,
    left_name: str,
    right_name: str,
    sample_size: int = 80,
    cross_check_size: int = 25,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    assert_no_leakage(dataset, split)
    subsets = classify_seen_unseen_subsets(dataset, split, partition="test", top_k=20)
    unseen_set = set(subsets["all_l1_unseen"])
    rng = random.Random(seed)

    # Sample from the full test population. Disagreement is retained as an
    # analysis field, rather than becoming a selection condition.
    test_qids = [q for q in split.test if q in run_left and q in run_right]
    diff_qids = [
        q for q in test_qids if [x.did for x in run_left[q].ranked[:5]] != [x.did for x in run_right[q].ranked[:5]]
    ]
    diff_set = set(diff_qids)
    pool = test_qids

    strata: dict[str, list[str]] = {
        "all_l1_unseen": [],
        "top1_n2": [],
        "deictic": [],
        "multi_category_l1": [],
        "other": [],
    }
    for q in pool:
        grades = dataset.annotations[q]
        l1_cates = {
            dataset.corpus[d].treecate_full_path
            for d, g in grades.items()
            if g == "L1" and d in dataset.corpus
        }
        if q in unseen_set:
            strata["all_l1_unseen"].append(q)
        elif grades.get(dataset.embedding_run[q].ranked[0].did) == "N2":
            strata["top1_n2"].append(q)
        elif is_deictic_query(dataset.queries[q].query):
            strata["deictic"].append(q)
        elif len(l1_cates) >= 2:
            strata["multi_category_l1"].append(q)
        else:
            strata["other"].append(q)

    for items in strata.values():
        rng.shuffle(items)

    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    target = min(sample_size, len(pool))
    keys = ["all_l1_unseen", "top1_n2", "deictic", "multi_category_l1", "other"]
    idx = 0
    while len(selected) < target:
        progressed = False
        for k in keys:
            if idx < len(strata[k]):
                q = strata[k][idx]
                if q not in seen:
                    seen.add(q)
                    selected.append((q, k))
                    progressed = True
                    if len(selected) >= target:
                        break
        if not progressed:
            break
        idx += 1

    cross_qids = {q for q, _ in selected[: min(cross_check_size, len(selected))]}
    bundle: list[dict] = []
    key_map: dict[str, dict] = {}
    for bundle_idx, (qid, stratum) in enumerate(selected, start=1):
        swap = rng.random() < 0.5
        slot_a, slot_b = (run_right[qid], run_left[qid]) if swap else (run_left[qid], run_right[qid])
        a_model, b_model = (right_name, left_name) if swap else (left_name, right_name)

        def _fmt(entry: RankingEntry) -> list[dict]:
            return [
                {
                    "rank": r,
                    "title": dataset.corpus[it.did].title,
                    "category": dataset.corpus[it.did].treecate_full_path,
                }
                for r, it in enumerate(entry.ranked[:5], start=1)
            ]

        bid = f"B{bundle_idx:03d}"
        bundle.append(
            {
                "bundle_id": bid,
                "query": dataset.queries[qid].query,
                "image_ref": f"image_{bundle_idx:03d}.jpg",
                "list_A_top5": _fmt(slot_a),
                "list_B_top5": _fmt(slot_b),
                "rater1_choice": "",  # Fill with "A", "B", or "TIE"
                # The cross-check assignment lives only in sealed_key so it
                # cannot cue the primary rater.
                "rater2_choice": "",
            }
        )
        key_map[bid] = {
            "qid": qid,
            "stratum": stratum,
            "disagrees_top5": qid in diff_set,
            "cross_check": qid in cross_qids,
            "image_url": dataset.queries[qid].image_url,
            "image_ref": f"image_{bundle_idx:03d}.jpg",
            "A_model": a_model,
            "B_model": b_model,
            "A_top1_did": slot_a.ranked[0].did,
            "B_top1_did": slot_b.ranked[0].did,
            "A_top1_mipr_grade": dataset.annotations[qid].get(slot_a.ranked[0].did, "UNK"),
            "B_top1_mipr_grade": dataset.annotations[qid].get(slot_b.ranked[0].did, "UNK"),
        }

    sealed_key = {
        "left_name": left_name,
        "right_name": right_name,
        "sample_size": len(bundle),
        "cross_check_size": len(cross_qids),
        "cross_check_bundles": [f"B{i:03d}" for i, (q, _) in enumerate(selected, start=1) if q in cross_qids],
        "items": key_map,
    }
    return bundle, sealed_key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--left-jsonl", type=Path, default=None, help="Defaults to Embedding baseline.")
    parser.add_argument("--right-jsonl", type=Path, default=None, help="Defaults to Official Reranker.")
    parser.add_argument("--left-name", type=str, default="baseline")
    parser.add_argument("--right-name", type=str, default="candidate")
    parser.add_argument("--sample-size", type=int, default=80)
    parser.add_argument("--cross-check-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/blind_review")
    args = parser.parse_args()

    ds = load_mipr_dataset(args.data_dir, check_manifest=True)
    split = (
        SplitAssignment.model_validate_json(args.split_json.read_bytes())
        if args.split_json
        else make_split(ds, seed=args.seed)
    )
    left_run = _load_run(args.left_jsonl, ds.embedding_run)
    right_run = _load_run(args.right_jsonl, ds.reranker_run)
    bundle, sealed_key = build_blind_review_bundle(
        ds,
        split,
        left_run,
        right_run,
        left_name=args.left_name,
        right_name=args.right_name,
        sample_size=args.sample_size,
        cross_check_size=args.cross_check_size,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "blind_review_sheet.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "blind_key_SEALED.json").write_text(
        json.dumps(sealed_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Created {len(bundle)} blind review bundles in {args.output_dir}")


if __name__ == "__main__":
    main()
