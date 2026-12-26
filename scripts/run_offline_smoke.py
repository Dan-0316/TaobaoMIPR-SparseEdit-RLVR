"""Offline CPU verification pipeline for the pure open-source post-training refactor.

Zero external APIs, zero GBDT routers, zero GPU calls. Verifies:
  1. SHA-256 checksums + optional full 3,522 official baseline reproduction (49.23 / 60.11 / 86.04)
  2. Two-switch data reconstruction (Stage 1 A-lite + Stage 2 real Top-20 SFT & DPO pairs)
  3. Three-mode executor, three-tier reward, and two-tier early-stopping gating + Risk-Coverage curves
  4. All 3 frozen core scoreboards + 5-seed short-index permutation robustness audit
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from taobao_mipr.adapters.mipr_loader import REQUIRED_FILES, load_mipr_dataset, verify_manifest
from taobao_mipr.domain.actions import build_candidate_mapping, execute_action, format_action
from taobao_mipr.domain.audit import audit_dataset
from taobao_mipr.domain.schemas import (
    ActionExecution,
    CandidateMapping,
    InferenceRecord,
    ModeProbs,
    RankingEntry,
    SparseAction,
)
from taobao_mipr.domain.splits import assert_no_leakage, make_split
from taobao_mipr.evaluation.metrics import evaluate, oracle_run
from taobao_mipr.evaluation.reward import DEFAULT_REWARD_CONFIG, RewardConfig, compute_reward
from taobao_mipr.evaluation.suite import (
    build_seen_unseen_table,
    build_visual_credit_audit,
    evaluate_arm_scoreboard,
    evaluate_permutation_robustness,
    sanitize_json,
)
from taobao_mipr.inference.gating import (
    apply_two_tier_gating,
    calibrate_gating_on_dev,
    normalize_mode_probs,
    sweep_risk_coverage_curves,
)
from taobao_mipr.pipeline.data_builder import (
    build_stage1_alite_examples,
    build_stage2_dpo_pairs,
    build_stage2_sft_examples,
    solve_oracle_sparse_action,
    write_jsonl,
)


def _load_verified(path: Path):
    hashes = verify_manifest(path)
    if not set(REQUIRED_FILES).issubset(hashes):
        raise ValueError("Manifest must pin all five MIPR files")
    dataset = load_mipr_dataset(path)
    for run in (dataset.embedding_run, dataset.reranker_run):
        if (
            run.keys() != dataset.queries.keys()
            or dataset.annotations.keys() != dataset.queries.keys()
        ):
            raise ValueError("MIPR query ID sets do not match")
        for q, row in run.items():
            ids = {item.did for item in row.ranked}
            if (
                len(row.ranked) != 50
                or len(ids) != 50
                or ids - dataset.corpus.keys()
                or ids != {r.did for r in dataset.embedding_run[q].ranked}
            ):
                raise ValueError(f"Invalid Top50 pool for {q}")
    return dataset, hashes


def _verify_full(raw_dir: Path, seed: int) -> dict:
    dataset, hashes = _load_verified(raw_dir)
    split = make_split(dataset, seed=seed)
    assert_no_leakage(dataset, split)
    scores = {
        "Embedding": evaluate(dataset, dataset.embedding_run),
        "Reranker": evaluate(dataset, dataset.reranker_run),
        "Oracle": evaluate(dataset, oracle_run(dataset)),
    }
    expected = {"Embedding": 49.23, "Reranker": 60.11, "Oracle": 86.04}
    actual = {name: round(row["ndcg@10"], 2) for name, row in scores.items()}
    if len(dataset.queries) != 3522 or actual != expected:
        raise ValueError(f"Full MIPR reproduction failed: {len(dataset.queries)} queries, {actual}")
    return {
        "sha256": hashes,
        "scores": scores,
        "audit": audit_dataset(dataset),
        "split_sizes": [len(split.train), len(split.dev), len(split.test)],
    }


def _simulate_sparse_from_reranker(
    dataset,
    qids: list[str],
    *,
    top_k: int = 20,
    shuffle_seed: int | None = None,
    blind_mode: bool = False,
) -> tuple[
    dict[str, list[ActionExecution]],
    dict[str, ModeProbs],
    dict[str, CandidateMapping],
]:
    """Deterministic offline proxy translating official 8B reranker shifts into 3-mode sparse actions.

    Used strictly for local CPU pipeline smoke testing (clearly labeled simulated; never a trained model).
    """
    samples_by_qid: dict[str, list[ActionExecution]] = {}
    probs_by_qid: dict[str, ModeProbs] = {}
    mappings_by_qid: dict[str, CandidateMapping] = {}

    for qid in qids:
        entry = dataset.embedding_run[qid]
        rer = dataset.reranker_run[qid]
        mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=shuffle_seed)
        mappings_by_qid[qid] = mapping

        head_dids = [it.did for it in entry.ranked[:top_k]]
        head_set = set(head_dids)
        rer_scores = {it.did: it.score for it in rer.ranked if it.did in head_set}
        sorted_head = sorted(head_dids, key=lambda d: -rer_scores.get(d, -1e9))

        if blind_mode:
            # Simulated blind probe: reverts to conservative KEEP on half of queries.
            act = SparseAction(mode="K")
            ex = execute_action(act, entry, mapping, top_k=top_k)
            samples_by_qid[qid] = [ex, ex, ex]
            probs_by_qid[qid] = normalize_mode_probs({"K": 0.0, "L": -2.0, "E": -2.5})
            continue

        top1_changed = sorted_head[0] != mapping.top1_did
        top_score_gap = rer_scores.get(sorted_head[0], 0.0) - rer_scores.get(mapping.top1_did, 0.0)
        if top1_changed:
            promo = [mapping.did_to_display[d] for d in sorted_head[:3]]
            demo_raw = [mapping.did_to_display[d] for d in sorted_head[-2:] if d not in sorted_head[:3]]
            act1 = SparseAction(mode="E", promote=promo, demote=demo_raw)
            # Low-margin boundary queries get an intentional second-vote disagreement test
            act2 = SparseAction(mode="E", promote=promo[:2], demote=demo_raw[:1])
            act3 = SparseAction(mode="K") if top_score_gap < 0.05 else act1
            lp = (
                {"E": -0.35, "L": -1.4, "K": -1.9}
                if top_score_gap >= 0.08
                else {"E": -0.85, "L": -1.05, "K": -1.4}
            )
        else:
            promo = [
                mapping.did_to_display[d]
                for d in sorted_head[1:4]
                if d != mapping.top1_did and mapping.did_to_base_rank[d] > 3
            ]
            if promo:
                act1 = SparseAction(mode="L", promote=promo, demote=[])
                act2 = act1
                act3 = act1
                lp = {"L": -0.4, "K": -1.4, "E": -2.5}
            else:
                act1 = SparseAction(mode="K")
                act2 = act1
                act3 = act1
                lp = {"K": -0.2, "L": -1.8, "E": -3.0}

        samples_by_qid[qid] = [
            execute_action(a, entry, mapping, top_k=top_k) for a in (act1, act2, act3)
        ]
        probs_by_qid[qid] = normalize_mode_probs(lp)

    return samples_by_qid, probs_by_qid, mappings_by_qid


def _records_from_gating(
    qids: list[str],
    samples_by_qid,
    probs_by_qid,
    entries_by_qid,
    mappings_by_qid,
    cfg,
    *,
    image_condition: str = "normal",
    mapping_seed: int | None = None,
) -> dict[str, InferenceRecord]:
    out: dict[str, InferenceRecord] = {}
    for q in qids:
        ex, stage, k_used = apply_two_tier_gating(
            samples_by_qid[q], probs_by_qid[q], entries_by_qid[q], mappings_by_qid[q], config=cfg
        )
        raw = format_action(ex.action) if ex.action else ""
        out[q] = InferenceRecord(
            qid=q,
            raw_output=raw,
            mode=ex.action.mode if ex.action else None,
            valid=ex.valid,
            used_fallback=ex.used_fallback,
            error_reason=ex.error_reason,
            ranked=ex.ranked,
            mode_probs=probs_by_qid[q],
            k_samples=k_used,
            gating_stage=stage,
            latency_ms=42.0 * k_used,
            prompt_tokens=620,
            completion_tokens=16 * k_used,
            image_condition=image_condition,  # type: ignore[arg-type]
            mapping_seed=mapping_seed,
        )
    return out


def _render_markdown(report: dict) -> str:
    lines = [
        "# TaobaoMIPR 纯开源后训练离线闭环验证报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 数据规模：{report['audit']['num_queries']} 题 / {report['audit']['num_groups']} 防泄漏组"
        f"（train={len(report['split']['train'])} / dev={len(report['split']['dev'])} / test={len(report['split']['test'])}）",
        "- 口径说明：本报告在 CPU 上验证数据重构、三态执行器、三档 Reward、二级早停与 3 表 2 审计流水线。"
        "离线模拟代理仅用于冒烟贯通，绝非真实微调模型成绩。",
        "",
        "## 数据重构核验（两开关均开启）",
        "",
        f"- Stage 1 A-lite（池外反例短包）：`{report['data_stats']['stage1_alite_count']}` 条（零泄漏、零 `did`）",
        f"- Stage 2 真实 Top-20 SFT：`{report['data_stats']['stage2_sft_count']}` 条（100% 保留全部 train 题）",
        f"- Stage 2 反事实 DPO 对：`{report['data_stats']['stage2_dpo_count']}` 对",
        "",
        "## 核心表 1｜Test 面板（固定基线 + 离线稀疏代理冒烟）",
        "",
        "| 组别 | nDCG@10 | Hit@1 | SCR@10 | Top-1 N2 ↓ | N1@Top-3 ↓ | 反降率 ↓ | 非法率 | Coverage | 95% CI vs Emb |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in report["core_table_1_test"].items():
        m, p, ci = row["metrics"], row["policy"], row["bootstrap_vs_emb"]
        cov = "—" if p["action_coverage"] is None else f"{p['action_coverage']:.1f}%"
        lines.append(
            f"| {name} | {m['ndcg@10']:.2f} | {m['l1_hit@1']:.2f} | {m['scr@10']:.2f} "
            f"| {m['top1_n2']:.2f} | {m['n1hit@3']:.2f} | {m['degradation_rate']:.2f} "
            f"| {p['raw_illegal_rate']:.1f}% | {cov} | [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}] |"
        )

    lines.extend(
        [
            "",
            "## 核心表 2｜防背题双轨（Seen vs Cold-Item，离线代理冒烟）",
            "",
            "| 子集 | 题数 | nDCG@10 | SCR@10 | Top-1 N2 ↓ | N1@Top-3 ↓ | 反降率 ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bucket, vals in report["core_table_2_seen_unseen"].items():
        if vals["num_queries"] == 0:
            lines.append(f"| {bucket} | 0 | — | — | — | — | — |")
        else:
            lines.append(
                f"| {bucket} | {vals['num_queries']} | {vals['ndcg@10']:.2f} | {vals['scr@10']:.2f} "
                f"| {vals['top1_n2']:.2f} | {vals['n1hit@3']:.2f} | {vals['degradation_rate']:.2f} |"
            )

    perm = report["supp_audit_1_permutation"]
    lines.extend(
        [
            "",
            "## 补充审计 1｜5 随机种子短序号置换鲁棒性",
            "",
            f"- 5 种子均值 nDCG@10 = `{perm['mean_ndcg@10']:.2f}`，最差值 = `{perm['worst_ndcg@10']:.2f}`，"
            f"Top-10 Jaccard = `{perm['mean_top10_jaccard']:.2f}%`，Top-1 一致率 = `{perm['mean_top1_agreement']:.2f}%`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/fixtures")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/offline_smoke")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-full", action="store_true", help="Also verify full 3,522 official rankings.")
    parser.add_argument("--export-data", action="store_true", help="Write Stage 1/2 JSONL datasets.")
    args = parser.parse_args()

    dataset, hashes = _load_verified(args.data_dir)
    split = make_split(dataset, seed=args.seed)
    assert_no_leakage(dataset, split)
    reward_cfg = RewardConfig(top_k=args.top_k)

    stage1 = build_stage1_alite_examples(dataset, split, partition="train", top_k=args.top_k, seed=args.seed)
    stage2_sft = build_stage2_sft_examples(
        dataset, split, partition="train", top_k=args.top_k, seed=args.seed, reward_cfg=reward_cfg
    )
    stage2_dpo = build_stage2_dpo_pairs(
        dataset, split, partition="train", top_k=args.top_k, seed=args.seed, reward_cfg=reward_cfg
    )

    # Calibrate two-tier gating strictly on dev (never touching test for threshold selection)
    dev_samples, dev_probs, dev_maps = _simulate_sparse_from_reranker(
        dataset, split.dev, top_k=args.top_k, shuffle_seed=None
    )
    frozen_cfg, dev_best_pt = calibrate_gating_on_dev(
        split.dev,
        dev_samples,
        dev_probs,
        dataset.embedding_run,
        dev_maps,
        dataset.annotations,
        dataset.treecate,
        max_degradation_rate=10.0,
        enable_two_tier_k3=True,
        reward_cfg=reward_cfg,
    )
    dev_curves = sweep_risk_coverage_curves(
        split.dev,
        dev_samples,
        dev_probs,
        dataset.embedding_run,
        dev_maps,
        dataset.annotations,
        dataset.treecate,
        reward_cfg=reward_cfg,
    )

    # Frozen test evaluation + Oracle sparse ceiling
    test_samples, test_probs, test_maps = _simulate_sparse_from_reranker(
        dataset, split.test, top_k=args.top_k, shuffle_seed=None
    )
    test_records = _records_from_gating(
        split.test, test_samples, test_probs, dataset.embedding_run, test_maps, frozen_cfg
    )
    blind_samples, blind_probs, blind_maps = _simulate_sparse_from_reranker(
        dataset, split.test, top_k=args.top_k, shuffle_seed=None, blind_mode=True
    )
    blind_records = _records_from_gating(
        split.test, blind_samples, blind_probs, dataset.embedding_run, blind_maps, frozen_cfg,
        image_condition="blank",
    )

    # Oracle Top-20 Sparse Edit ceiling on test
    sparse_oracle_run: dict[str, RankingEntry] = {}
    for q in split.test:
        mp = build_candidate_mapping(dataset.embedding_run[q], top_k=args.top_k, shuffle_seed=None)
        act, _ = solve_oracle_sparse_action(
            dataset.embedding_run[q], mp, dataset.annotations[q], dataset.treecate, reward_cfg=reward_cfg
        )
        ex = execute_action(act, dataset.embedding_run[q], mp, top_k=args.top_k)
        sparse_oracle_run[q] = RankingEntry(qid=q, ranked=ex.ranked)

    core_table_1 = {
        "Embedding_Base": evaluate_arm_scoreboard(
            dataset, split, qids=split.test, ranking_run=dataset.embedding_run, bootstrap_n=200
        ),
        "Official_8B_Reranker": evaluate_arm_scoreboard(
            dataset, split, qids=split.test, ranking_run=dataset.reranker_run, bootstrap_n=200
        ),
        "Simulated_TwoTier_Sparse": evaluate_arm_scoreboard(
            dataset, split, qids=split.test, records=test_records, bootstrap_n=200
        ),
        "Oracle_Top20_Sparse": evaluate_arm_scoreboard(
            dataset, split, qids=split.test, ranking_run=sparse_oracle_run, bootstrap_n=200
        ),
    }
    test_run_map = {q: RankingEntry(qid=q, ranked=test_records[q].ranked) for q in split.test}
    core_table_2 = build_seen_unseen_table(dataset, split, test_run_map, partition="test", top_k=args.top_k)
    core_table_3 = build_visual_credit_audit(
        dataset, split.test, test_records, blind_records, perturbation_name="blank", reward_cfg=reward_cfg
    )

    # 5-seed short-index permutation audit
    perm_runs: dict[int, dict[str, InferenceRecord]] = {}
    for pseed in (1, 2, 3, 4, 5):
        ps, pp, pm = _simulate_sparse_from_reranker(
            dataset, split.test, top_k=args.top_k, shuffle_seed=pseed
        )
        perm_runs[pseed] = _records_from_gating(
            split.test, ps, pp, dataset.embedding_run, pm, frozen_cfg, mapping_seed=pseed
        )
    perm_audit = evaluate_permutation_robustness(dataset, split.test, perm_runs)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(args.data_dir),
        "sha256": hashes,
        "split": split.model_dump(),
        "audit": audit_dataset(dataset),
        "data_stats": {
            "stage1_alite_count": len(stage1),
            "stage2_sft_count": len(stage2_sft),
            "stage2_dpo_count": len(stage2_dpo),
        },
        "frozen_dev_gating_config": frozen_cfg.model_dump(),
        "dev_calibrated_point": dev_best_pt,
        "dev_risk_coverage_curves": dev_curves,
        "core_table_1_test": core_table_1,
        "core_table_2_seen_unseen": core_table_2,
        "core_table_3_visual_credit": core_table_3,
        "supp_audit_1_permutation": perm_audit,
    }
    if args.verify_full:
        report["full_verification"] = _verify_full(ROOT / "data/raw", seed=args.seed)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.export_data:
        write_jsonl(stage1, out / "stage1_alite_train.jsonl")
        write_jsonl(stage2_sft, out / "stage2_sft_train.jsonl")
        write_jsonl(stage2_dpo, out / "stage2_dpo_train.jsonl")
        (out / "split.json").write_text(split.model_dump_json(indent=2) + "\n", encoding="utf-8")

    (out / "report.json").write_text(
        json.dumps(sanitize_json(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"Offline post-training smoke verified -> {out}")
    if args.verify_full:
        for name, sc in report["full_verification"]["scores"].items():
            print(f"{name} nDCG@10 = {sc['ndcg@10']:.8f}")


if __name__ == "__main__":
    main()
