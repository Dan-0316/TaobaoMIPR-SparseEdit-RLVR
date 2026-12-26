"""Export leak-free Stage 1 A-lite, Stage 2 SFT, and Stage 2 DPO JSONL datasets on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from taobao_mipr.adapters.mipr_loader import load_mipr_dataset
from taobao_mipr.domain.splits import assert_no_leakage, make_split
from taobao_mipr.evaluation.reward import RewardConfig
from taobao_mipr.pipeline.data_builder import (
    build_stage1_alite_examples,
    build_stage2_dpo_pairs,
    build_stage2_sft_examples,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/post_train_data")
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alite-max-packs", type=int, default=2)
    parser.add_argument("--dpo-max-pairs", type=int, default=2)
    parser.add_argument("--dpo-min-margin", type=float, default=0.08)
    parser.add_argument("--safety-penalty", type=float, default=-0.35)
    parser.add_argument("--edit-cost-lambda", type=float, default=0.02)
    parser.add_argument("--candidate-images-top-k", type=int, default=0)
    args = parser.parse_args()

    dataset = load_mipr_dataset(args.data_dir, check_manifest=True)
    split = make_split(dataset, seed=args.seed)
    assert_no_leakage(dataset, split)
    reward_cfg = RewardConfig(
        safety_penalty=args.safety_penalty,
        edit_cost_lambda=args.edit_cost_lambda,
        top_k=args.top_k,
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(split.model_dump_json(indent=2) + "\n", encoding="utf-8")

    stage1_train = build_stage1_alite_examples(
        dataset,
        split,
        partition="train",
        top_k=args.top_k,
        max_packs_per_query=args.alite_max_packs,
        seed=args.seed,
        images_dir=args.images_dir,
    )
    stage1_dev = build_stage1_alite_examples(
        dataset,
        split,
        partition="dev",
        top_k=args.top_k,
        max_packs_per_query=1,
        seed=args.seed,
        images_dir=args.images_dir,
    )
    stage2_sft_train = build_stage2_sft_examples(
        dataset,
        split,
        partition="train",
        top_k=args.top_k,
        seed=args.seed,
        randomize_indices=True,
        reward_cfg=reward_cfg,
        images_dir=args.images_dir,
        candidate_images_top_k=args.candidate_images_top_k,
    )
    stage2_sft_dev = build_stage2_sft_examples(
        dataset,
        split,
        partition="dev",
        top_k=args.top_k,
        seed=args.seed,
        randomize_indices=False,
        reward_cfg=reward_cfg,
        images_dir=args.images_dir,
        candidate_images_top_k=args.candidate_images_top_k,
    )
    stage2_dpo_train = build_stage2_dpo_pairs(
        dataset,
        split,
        partition="train",
        top_k=args.top_k,
        max_pairs_per_query=args.dpo_max_pairs,
        min_reward_margin=args.dpo_min_margin,
        seed=args.seed,
        randomize_indices=True,
        reward_cfg=reward_cfg,
        images_dir=args.images_dir,
        candidate_images_top_k=args.candidate_images_top_k,
    )

    write_jsonl(stage1_train, out / "stage1_alite_train.jsonl")
    write_jsonl(stage1_dev, out / "stage1_alite_dev.jsonl")
    write_jsonl(stage2_sft_train, out / "stage2_sft_train.jsonl")
    write_jsonl(stage2_sft_dev, out / "stage2_sft_dev.jsonl")
    write_jsonl(stage2_dpo_train, out / "stage2_dpo_train.jsonl")

    summary = {
        "data_dir": str(args.data_dir),
        "num_queries": len(dataset.queries),
        "split_sizes": {"train": len(split.train), "dev": len(split.dev), "test": len(split.test)},
        "stage1_alite_train": {
            "count": len(stage1_train),
            "unique_qids": len({r["qid"] for r in stage1_train}),
            "missing_qids": sorted(set(split.train) - {r["qid"] for r in stage1_train}),
            "pack_types": dict(Counter(r["pack_type"] for r in stage1_train)),
            "total_out_of_top20_items": sum(r["out_of_top20_items"] for r in stage1_train),
            "zero_outside_packs": sum(r["out_of_top20_items"] == 0 for r in stage1_train),
        },
        "stage1_alite_dev": {
            "count": len(stage1_dev),
            "unique_qids": len({r["qid"] for r in stage1_dev}),
            "missing_qids": sorted(set(split.dev) - {r["qid"] for r in stage1_dev}),
            "zero_outside_packs": sum(r["out_of_top20_items"] == 0 for r in stage1_dev),
        },
        "stage2_sft_train": {
            "count": len(stage2_sft_train),
            "mode_counts": dict(Counter(r["action"]["mode"] for r in stage2_sft_train)),
            "base_top1_l1_preserved": sum(r["base_top1_grade"] == "L1" for r in stage2_sft_train),
            "mean_oracle_reward": round(
                sum(r["oracle_reward"] for r in stage2_sft_train) / max(1, len(stage2_sft_train)), 4
            ),
        },
        "stage2_dpo_train": {
            "count": len(stage2_dpo_train),
            "unique_qids": len({r["qid"] for r in stage2_dpo_train}),
            "pair_types": dict(Counter(r["pair_type"] for r in stage2_dpo_train)),
            "mean_margin": round(
                sum(r["reward_margin"] for r in stage2_dpo_train) / max(1, len(stage2_dpo_train)), 4
            ),
        },
    }
    if summary["stage1_alite_train"]["zero_outside_packs"] != 0 or summary["stage1_alite_dev"]["zero_outside_packs"] != 0:
        raise ValueError("A-lite export contains a pack with no out-of-Top-20 item")
    (out / "data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
