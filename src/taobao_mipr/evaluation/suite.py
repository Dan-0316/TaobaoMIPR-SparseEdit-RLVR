"""Frozen 3-table acceptance suite + permutation robustness + group-level paired Bootstrap CI.

Core Table 1: Main ladder scoreboard (Dev full ladder vs Test frozen final + baselines)
Core Table 2: Anti-memorization dual-track (All-L1-Unseen vs All-L1-Seen + >=25% new-item)
Core Table 3: Query-image Visual Credit Audit (Normal vs Blank/Blur vs Mismatch x Deictic/Explicit, NRFR)
Supplementary Audit 1: 5-seed short-index permutation robustness (Top-10 Jaccard & worst-case nDCG@10)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from itertools import combinations
import math
import random
import statistics

import numpy as np

from taobao_mipr.adapters.mipr_loader import MIPRDataset
from taobao_mipr.domain.schemas import InferenceRecord, RankingEntry, SplitAssignment
from taobao_mipr.domain.splits import assert_no_leakage
from taobao_mipr.evaluation.metrics import evaluate, ndcg_at_k
from taobao_mipr.evaluation.reward import DEFAULT_REWARD_CONFIG, RewardConfig, compute_reward

DEICTIC_MARKERS: tuple[str, ...] = (
    "这",
    "它",
    "表面",
    "里面",
    "上面",
    "下面",
    "这种",
    "这个",
    "怎么",
    "用啥",
    "用什么",
)


def is_deictic_query(query_text: str) -> bool:
    return any(marker in query_text for marker in DEICTIC_MARKERS)


def classify_seen_unseen_subsets(
    dataset: MIPRDataset,
    split: SplitAssignment,
    *,
    partition: str = "test",
    top_k: int = 20,
) -> dict[str, list[str]]:
    """Split partition queries into pre-registered Seen vs Cold-Item tracks."""
    assert_no_leakage(dataset, split)
    train_top20_items = {
        item.did for q in split.train for item in dataset.embedding_run[q].ranked[:top_k]
    }
    train_l1_items = {
        did for q in split.train for did, grade in dataset.annotations[q].items() if grade == "L1"
    }
    target_qids = list(getattr(split, partition))
    buckets: dict[str, list[str]] = {
        "all": list(target_qids),
        "all_l1_unseen": [],
        "all_l1_seen": [],
        "mixed_l1": [],
        "high_new_item_ge25": [],
        "all_seen_candidate": [],
        "all_unseen_candidate": [],
    }
    for qid in target_qids:
        head = [it.did for it in dataset.embedding_run[qid].ranked[:top_k]]
        grades = dataset.annotations[qid]
        l1_head = [d for d in head if grades.get(d) == "L1"]
        if l1_head:
            seen_l1 = [d for d in l1_head if d in train_l1_items]
            if len(seen_l1) == 0:
                buckets["all_l1_unseen"].append(qid)
            elif len(seen_l1) == len(l1_head):
                buckets["all_l1_seen"].append(qid)
            else:
                buckets["mixed_l1"].append(qid)
        unseen_cnt = sum(d not in train_top20_items for d in head)
        if unseen_cnt / max(1, len(head)) >= 0.25:
            buckets["high_new_item_ge25"].append(qid)
        if unseen_cnt == 0:
            buckets["all_seen_candidate"].append(qid)
        elif unseen_cnt == len(head):
            buckets["all_unseen_candidate"].append(qid)
    return buckets


def group_paired_bootstrap_ci(
    dataset: MIPRDataset,
    split: SplitAssignment,
    model_run: Mapping[str, RankingEntry],
    baseline_run: Mapping[str, RankingEntry],
    qids: Iterable[str],
    *,
    metric_k: int = 10,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Paired 95% CI on `ndcg@k(model) - ndcg@k(baseline)` resampled by leak-free group_id."""
    group_map = assert_no_leakage(dataset, split)
    by_group: dict[str, list[float]] = defaultdict(list)
    for qid in qids:
        grades = dataset.annotations[qid]
        if not any(g in ("L1", "L2") for g in grades.values()):
            continue
        diff = (
            ndcg_at_k(model_run[qid].ranked, grades, k=metric_k)
            - ndcg_at_k(baseline_run[qid].ranked, grades, k=metric_k)
        ) * 100.0
        by_group[group_map[qid]].append(diff)

    groups = sorted(by_group)
    if not groups:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_groups": 0}

    rng = random.Random(seed)
    group_sums = [sum(by_group[g]) for g in groups]
    group_counts = [len(by_group[g]) for g in groups]
    n_groups = len(groups)
    observed = sum(group_sums) / sum(group_counts)

    samples: list[float] = []
    for _ in range(n_bootstrap):
        tot_sum = 0.0
        tot_cnt = 0
        for _ in range(n_groups):
            idx = rng.randrange(n_groups)
            tot_sum += group_sums[idx]
            tot_cnt += group_counts[idx]
        samples.append(tot_sum / tot_cnt)

    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "mean_diff": round(float(observed), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "n_groups": n_groups,
    }


def evaluate_arm_scoreboard(
    dataset: MIPRDataset,
    split: SplitAssignment,
    *,
    qids: list[str],
    records: Mapping[str, InferenceRecord] | None = None,
    ranking_run: Mapping[str, RankingEntry] | None = None,
    bootstrap_n: int = 1000,
) -> dict:
    """Build one complete row for Core Table 1 (quality, safety, policy, latency, bootstrap CI)."""
    if records is None and ranking_run is None:
        raise ValueError("Provide either `records` or `ranking_run`")
    if records is not None:
        run = {q: RankingEntry(qid=q, ranked=records[q].ranked) for q in qids}
    else:
        assert ranking_run is not None
        run = {q: ranking_run[q] for q in qids}

    metrics = evaluate(dataset, run, qids=qids)
    ci = group_paired_bootstrap_ci(
        dataset, split, run, dataset.embedding_run, qids, n_bootstrap=bootstrap_n
    )

    if records is None:
        policy = {
            "raw_illegal_rate": 0.0,
            "fallback_rate": 0.0,
            "valid_only_ndcg@10": metrics["ndcg@10"],
            "action_coverage": None,
            "mode_K_rate": None,
            "mode_L_rate": None,
            "mode_E_rate": None,
            "mean_k_samples": 1.0,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
        }
    else:
        n = len(qids)
        recs = [records[q] for q in qids]
        valid_qids = [r.qid for r in recs if r.valid]
        valid_ndcg = (
            evaluate(dataset, run, qids=valid_qids)["ndcg@10"] if valid_qids else float("nan")
        )
        acted = [r for r in recs if r.valid and not r.used_fallback and r.mode in ("L", "E")]
        latencies = [r.latency_ms for r in recs if r.latency_ms > 0]
        policy = {
            "raw_illegal_rate": sum(not r.valid for r in recs) / n * 100.0,
            "fallback_rate": sum(r.used_fallback for r in recs) / n * 100.0,
            "valid_only_ndcg@10": valid_ndcg,
            "action_coverage": len(acted) / n * 100.0,
            "mode_K_rate": sum(r.valid and r.mode == "K" for r in recs) / n * 100.0,
            "mode_L_rate": sum(r.valid and r.mode == "L" for r in recs) / n * 100.0,
            "mode_E_rate": sum(r.valid and r.mode == "E" for r in recs) / n * 100.0,
            "mean_k_samples": sum(r.k_samples for r in recs) / n,
            "p50_latency_ms": statistics.median(latencies) if latencies else 0.0,
            "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        }

    return {"metrics": metrics, "policy": policy, "bootstrap_vs_emb": ci}


def build_seen_unseen_table(
    dataset: MIPRDataset,
    split: SplitAssignment,
    run: Mapping[str, RankingEntry],
    *,
    partition: str = "test",
    top_k: int = 20,
) -> dict[str, dict]:
    """Core Table 2: Dual-track Seen vs Cold-Item evaluation."""
    subsets = classify_seen_unseen_subsets(dataset, split, partition=partition, top_k=top_k)
    table: dict[str, dict] = {}
    for name in ("all", "all_l1_unseen", "all_l1_seen", "mixed_l1", "high_new_item_ge25"):
        sub_qids = subsets[name]
        if not sub_qids:
            table[name] = {"num_queries": 0}
            continue
        m = evaluate(dataset, run, qids=sub_qids)
        table[name] = {
            "num_queries": len(sub_qids),
            "ndcg@10": m["ndcg@10"],
            "l1_hit@1": m["l1_hit@1"],
            "scr@10": m["scr@10"],
            "top1_n2": m["top1_n2"],
            "n1hit@3": m["n1hit@3"],
            "degradation_rate": m["degradation_rate"],
        }
    return table


def build_visual_credit_audit(
    dataset: MIPRDataset,
    qids: list[str],
    normal_records: Mapping[str, InferenceRecord],
    perturbed_records: Mapping[str, InferenceRecord],
    *,
    perturbation_name: str = "blank",
    reward_cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
) -> dict[str, dict]:
    """Core Table 3: Paired query-image Visual Credit Audit (VRG, flip rate, and NRFR).

    Definitions:
      - `visual_reliance_gap`: paired `ndcg@10(normal) - ndcg@10(perturbed)` (percentage points).
      - `action_flip_rate`: fraction of queries where Top-10 ranking or action mode changed.
      - `nrfr` (Newly Rewarded Failure Rate): fraction of queries where the perturbed/blind run
        still executes a confident non-K edit that receives positive reward (R > 0) despite missing
        or mismatched visual input — flagging text-only shortcut hacking!
    """
    treecate = dataset.treecate
    groups = {
        "all": list(qids),
        "deictic": [q for q in qids if is_deictic_query(dataset.queries[q].query)],
        "explicit": [q for q in qids if not is_deictic_query(dataset.queries[q].query)],
    }

    report: dict[str, dict] = {}
    for slice_name, slice_qids in groups.items():
        if not slice_qids:
            report[slice_name] = {"num_queries": 0}
            continue
        norm_run = {q: RankingEntry(qid=q, ranked=normal_records[q].ranked) for q in slice_qids}
        pert_run = {q: RankingEntry(qid=q, ranked=perturbed_records[q].ranked) for q in slice_qids}
        norm_m = evaluate(dataset, norm_run, qids=slice_qids)
        pert_m = evaluate(dataset, pert_run, qids=slice_qids)

        flips = 0
        nrfr_hits = 0
        blind_same_edit_hits = 0
        norm_non_k = 0
        pert_non_k = 0
        for q in slice_qids:
            nr = normal_records[q]
            pr = perturbed_records[q]
            norm_top10 = [it.did for it in nr.ranked[:10]]
            pert_top10 = [it.did for it in pr.ranked[:10]]
            if norm_top10 != pert_top10 or nr.mode != pr.mode:
                flips += 1

            is_norm_edit = nr.valid and not nr.used_fallback and nr.mode in ("L", "E")
            is_pert_edit = pr.valid and not pr.used_fallback and pr.mode in ("L", "E")
            if is_norm_edit:
                norm_non_k += 1
                if is_pert_edit and norm_top10 == pert_top10:
                    blind_same_edit_hits += 1
            if is_pert_edit:
                pert_non_k += 1
                from taobao_mipr.domain.schemas import ActionExecution, SparseAction

                pseudo_exec = ActionExecution(
                    qid=q,
                    valid=True,
                    action=SparseAction(mode=pr.mode or "K"),
                    ranked=pr.ranked,
                    num_edits=1,
                )
                rb = compute_reward(
                    pseudo_exec,
                    dataset.embedding_run[q],
                    dataset.annotations[q],
                    treecate,
                    config=reward_cfg,
                )
                if rb.tier == "safe" and rb.total > 0.0:
                    nrfr_hits += 1

        n = len(slice_qids)
        report[slice_name] = {
            "perturbation": perturbation_name,
            "num_queries": n,
            "normal_ndcg@10": norm_m["ndcg@10"],
            "perturbed_ndcg@10": pert_m["ndcg@10"],
            "visual_reliance_gap": norm_m["ndcg@10"] - pert_m["ndcg@10"],
            "action_flip_rate": flips / n * 100.0,
            "nrfr": nrfr_hits / n * 100.0,
            "blind_same_edit_retention": (blind_same_edit_hits / norm_non_k * 100.0)
            if norm_non_k
            else 0.0,
            "top1_n2_delta": pert_m["top1_n2"] - norm_m["top1_n2"],
            "coverage_delta": (pert_non_k - norm_non_k) / n * 100.0,
        }
    return report


def evaluate_permutation_robustness(
    dataset: MIPRDataset,
    qids: list[str],
    runs_by_seed: Mapping[int, Mapping[str, InferenceRecord]],
) -> dict:
    """Supplementary Audit 1: 5-seed short-index permutation robustness."""
    seeds = sorted(runs_by_seed)
    if len(seeds) < 2:
        raise ValueError("Need at least 2 permutation seeds")
    ndcg_by_seed: dict[int, float] = {}
    for seed in seeds:
        run = {q: RankingEntry(qid=q, ranked=runs_by_seed[seed][q].ranked) for q in qids}
        ndcg_by_seed[seed] = float(evaluate(dataset, run, qids=qids)["ndcg@10"])

    jaccard_scores: list[float] = []
    top1_agrees: list[float] = []
    for s1, s2 in combinations(seeds, 2):
        for q in qids:
            t1 = {it.did for it in runs_by_seed[s1][q].ranked[:10]}
            t2 = {it.did for it in runs_by_seed[s2][q].ranked[:10]}
            jaccard_scores.append(len(t1 & t2) / max(1, len(t1 | t2)))
            top1_agrees.append(
                float(runs_by_seed[s1][q].ranked[0].did == runs_by_seed[s2][q].ranked[0].did)
            )

    vals = list(ndcg_by_seed.values())
    return {
        "seeds": seeds,
        "ndcg@10_by_seed": ndcg_by_seed,
        "mean_ndcg@10": sum(vals) / len(vals),
        "worst_ndcg@10": min(vals),
        "std_ndcg@10": statistics.pstdev(vals),
        "mean_top10_jaccard": sum(jaccard_scores) / len(jaccard_scores) * 100.0,
        "mean_top1_agreement": sum(top1_agrees) / len(top1_agrees) * 100.0,
    }


def sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj
