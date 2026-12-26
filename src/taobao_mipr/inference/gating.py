"""Zero-external-model two-tier early-stopping inference risk control.

Tier 1 (Zero-cost single pass):
  Read raw logprobs strictly over the equal-length 1-token `<mode>` labels {K, L, E},
  softmax-normalize into (P(K), P(L), P(E)) and top1-top2 margin.
  High-confidence predictions execute immediately.

Tier 2 (Compute-optimal early-stopping K=3 self-consistency):
  Only low-confidence boundary queries trigger 2 extra shared-prefix KV-cache samples
  (total K=3). Consensus votes strictly on the FINAL Top-1 product `did` reaching
  >= 2/3 majority. Split votes automatically demote to `L` (if valid after stripping
  orig Top-1) or `K` (baseline).

All thresholds are calibrated strictly on `dev` and frozen before `test`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
import math
from pathlib import Path

from pydantic import BaseModel

from taobao_mipr.domain.actions import execute_action, project_to_lock_action
from taobao_mipr.domain.schemas import (
    ActionExecution,
    CandidateMapping,
    GatingStage,
    ModeProbs,
    RankingEntry,
    SparseAction,
)
from taobao_mipr.evaluation.metrics import ndcg_at_k
from taobao_mipr.evaluation.reward import DEFAULT_REWARD_CONFIG, RewardConfig, compute_reward


class GatingConfig(BaseModel):
    mode_margin_threshold: float = 0.25
    edit_prob_threshold: float = 0.55
    lock_prob_threshold: float = 0.45
    k3_majority_min: int = 2
    enable_two_tier_k3: bool = True


DEFAULT_GATING_CONFIG = GatingConfig()


def save_gating_manifest(path: Path, config: GatingConfig, calibration: Mapping[str, float]) -> Path:
    """Persist the dev-selected gate so test evaluation cannot recalibrate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "config": config.model_dump(),
        "calibration": {str(k): float(v) for k, v in calibration.items()},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_gating_manifest(path: Path) -> tuple[GatingConfig, dict[str, float]]:
    """Load a frozen dev gate manifest for test-time inference."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported gating manifest schema: {payload.get('schema_version')}")
    config = GatingConfig.model_validate(payload["config"])
    calibration = {str(k): float(v) for k, v in payload.get("calibration", {}).items()}
    return config, calibration


def normalize_mode_probs(raw_logprobs: Mapping[str, float]) -> ModeProbs:
    """Softmax-normalize logprobs over the dedicated 1-token mode tags {K, L, E}."""
    vals = {m: float(raw_logprobs.get(m, -1e9)) for m in ("K", "L", "E")}
    max_v = max(vals.values())
    exps = {m: math.exp(v - max_v) if v > -1e8 else 0.0 for m, v in vals.items()}
    total = sum(exps.values())
    if total <= 0.0:
        probs = {"K": 1.0 / 3.0, "L": 1.0 / 3.0, "E": 1.0 / 3.0}
    else:
        probs = {m: exps[m] / total for m in ("K", "L", "E")}
    ordered = sorted(probs.values(), reverse=True)
    return ModeProbs(K=probs["K"], L=probs["L"], E=probs["E"], margin=ordered[0] - ordered[1])


def _keep_execution(entry: RankingEntry, mapping: CandidateMapping) -> ActionExecution:
    return execute_action(SparseAction(mode="K"), entry, mapping, top_k=mapping.top_k)


def decide_single_pass(
    first_exec: ActionExecution,
    mode_probs: ModeProbs,
    entry: RankingEntry,
    mapping: CandidateMapping,
    *,
    config: GatingConfig = DEFAULT_GATING_CONFIG,
) -> tuple[bool, ActionExecution, GatingStage]:
    """Return `(needs_k3_review, execution_if_released, gating_stage)`."""
    if not first_exec.valid or first_exec.action is None:
        if config.enable_two_tier_k3:
            return True, first_exec, "fallback"
        return False, first_exec, "fallback"

    mode = first_exec.action.mode
    if mode == "K":
        if mode_probs.margin >= config.mode_margin_threshold or not config.enable_two_tier_k3:
            return False, first_exec, "single_pass"
        return True, first_exec, "single_pass"

    if mode == "E":
        confident = (
            mode_probs.E >= config.edit_prob_threshold
            and mode_probs.margin >= config.mode_margin_threshold
        )
        if confident:
            return False, first_exec, "single_pass"
        if config.enable_two_tier_k3:
            return True, first_exec, "single_pass"
        # Single-pass conservative demotion: project E -> L if valid, else K.
        proj = project_to_lock_action(first_exec.action, mapping)
        if proj is not None:
            lock_exec = execute_action(proj, entry, mapping, top_k=mapping.top_k)
            if lock_exec.valid:
                return False, lock_exec, "k3_demoted_L"
        return False, _keep_execution(entry, mapping), "k3_demoted_K"

    # mode == "L"
    confident = (
        mode_probs.L >= config.lock_prob_threshold
        and mode_probs.margin >= config.mode_margin_threshold
    )
    if confident:
        return False, first_exec, "single_pass"
    if config.enable_two_tier_k3:
        return True, first_exec, "single_pass"
    return False, _keep_execution(entry, mapping), "k3_demoted_K"


def resolve_k3_consensus(
    samples: list[ActionExecution],
    entry: RankingEntry,
    mapping: CandidateMapping,
    *,
    majority_min: int = 2,
) -> tuple[ActionExecution, GatingStage]:
    """Vote over K=3 executed actions strictly by final Top-1 product `did` (>=2/3 majority).

    On split vote (no Top-1 `did` reaches majority), deterministically demote to a valid
    `L` action (preserving zero Top-1 degradation) if available, otherwise fall back to `K`.
    """
    valid_samples = [s for s in samples if s.valid and s.action is not None]
    if len(valid_samples) < majority_min:
        return _keep_execution(entry, mapping), "k3_demoted_K"

    top1_counts = Counter(s.ranked[0].did for s in valid_samples)
    winner_did, winner_count = top1_counts.most_common(1)[0]

    if winner_count >= majority_min:
        agreeing = [s for s in valid_samples if s.ranked[0].did == winner_did]
        if winner_did != mapping.top1_did:
            # Consensus to replace Top-1 with `winner_did`: pick cleanest representative.
            rep = min(agreeing, key=lambda s: (s.num_edits, s.displacement))
            return rep, "k3_consensus"
        # Consensus that original Top-1 stays at rank 1: check if majority prefer L over K.
        lock_votes = [s for s in agreeing if s.action is not None and s.action.mode == "L"]
        if len(lock_votes) >= majority_min:
            rep = min(lock_votes, key=lambda s: (s.num_edits, s.displacement))
            return rep, "k3_consensus"
        return _keep_execution(entry, mapping), "k3_consensus"

    # Split Top-1 vote -> never force a disputed E! Try safe L demotion, else K.
    lock_candidates = [s for s in valid_samples if s.action is not None and s.action.mode == "L"]
    if lock_candidates:
        return min(lock_candidates, key=lambda s: s.num_edits), "k3_demoted_L"
    for s in valid_samples:
        if s.action is None:
            continue
        proj = project_to_lock_action(s.action, mapping)
        if proj is not None:
            lock_exec = execute_action(proj, entry, mapping, top_k=mapping.top_k)
            if lock_exec.valid:
                return lock_exec, "k3_demoted_L"
    return _keep_execution(entry, mapping), "k3_demoted_K"


def apply_two_tier_gating(
    samples: list[ActionExecution],
    mode_probs: ModeProbs,
    entry: RankingEntry,
    mapping: CandidateMapping,
    *,
    config: GatingConfig = DEFAULT_GATING_CONFIG,
) -> tuple[ActionExecution, GatingStage, int]:
    """Run full single-pass + optional K=3 early-stopping gating. Returns `(exec, stage, k_used)`."""
    if not samples:
        raise ValueError(f"Expected at least 1 sample for qid={entry.qid}")
    needs_k3, first_res, stage = decide_single_pass(
        samples[0], mode_probs, entry, mapping, config=config
    )
    if not needs_k3 or len(samples) < 2:
        return first_res, stage, 1
    final_exec, k3_stage = resolve_k3_consensus(
        samples[:3], entry, mapping, majority_min=config.k3_majority_min
    )
    return final_exec, k3_stage, min(3, len(samples))


def evaluate_gating_point(
    qids: list[str],
    samples_by_qid: Mapping[str, list[ActionExecution]],
    probs_by_qid: Mapping[str, ModeProbs],
    entries_by_qid: Mapping[str, RankingEntry],
    mappings_by_qid: Mapping[str, CandidateMapping],
    annotations: Mapping[str, Mapping[str, str]],
    treecate: Mapping[str, str],
    *,
    config: GatingConfig,
    reward_cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
) -> dict[str, float]:
    """Evaluate one operating point on the Risk-Coverage curve."""
    n = len(qids)
    if n == 0:
        raise ValueError("Empty qids for gating evaluation")
    executed_non_k = 0
    edit_count = 0
    lock_count = 0
    safety_failures = 0
    quality_drops = 0
    fallback_count = 0
    k_total = 0
    ndcg_vals: list[float] = []
    deg_num = 0
    deg_den = 0

    for qid in qids:
        entry = entries_by_qid[qid]
        mapping = mappings_by_qid[qid]
        grades = annotations[qid]
        ex, stage, k_used = apply_two_tier_gating(
            samples_by_qid[qid], probs_by_qid[qid], entry, mapping, config=config
        )
        k_total += k_used
        rb = compute_reward(ex, entry, grades, treecate, config=reward_cfg)
        ndcg_vals.append(ndcg_at_k(ex.ranked, grades, k=10) * 100.0)
        if ex.used_fallback:
            fallback_count += 1
        if grades.get(entry.ranked[0].did) == "L1":
            deg_den += 1
            if grades.get(ex.ranked[0].did) != "L1":
                deg_num += 1
        # Fallback to baseline is NEVER counted in action coverage.
        if ex.valid and not ex.used_fallback and ex.action is not None and ex.action.mode != "K":
            executed_non_k += 1
            if ex.action.mode == "E":
                edit_count += 1
            elif ex.action.mode == "L":
                lock_count += 1
            if rb.tier == "safety_violation":
                safety_failures += 1
            if rb.delta_q < -1e-9:
                quality_drops += 1

    return {
        "mode_margin_threshold": config.mode_margin_threshold,
        "enable_two_tier_k3": float(config.enable_two_tier_k3),
        "action_coverage": executed_non_k / n * 100.0,
        "edit_coverage": edit_count / n * 100.0,
        "lock_coverage": lock_count / n * 100.0,
        "safety_risk_on_acted": (safety_failures / executed_non_k * 100.0) if executed_non_k else 0.0,
        "quality_risk_on_acted": (quality_drops / executed_non_k * 100.0) if executed_non_k else 0.0,
        "fallback_rate": fallback_count / n * 100.0,
        "overall_ndcg@10": sum(ndcg_vals) / len(ndcg_vals),
        "overall_degradation_rate": (deg_num / deg_den * 100.0) if deg_den else 0.0,
        "mean_k_samples": k_total / n,
    }


def sweep_risk_coverage_curves(
    qids: list[str],
    samples_by_qid: Mapping[str, list[ActionExecution]],
    probs_by_qid: Mapping[str, ModeProbs],
    entries_by_qid: Mapping[str, RankingEntry],
    mappings_by_qid: Mapping[str, CandidateMapping],
    annotations: Mapping[str, Mapping[str, str]],
    treecate: Mapping[str, str],
    *,
    margins: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9),
    reward_cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
) -> dict[str, list[dict[str, float]]]:
    """Generate both Single-Pass and Two-Tier Early-Stopping Risk-Coverage curves."""
    single_curve: list[dict[str, float]] = []
    two_tier_curve: list[dict[str, float]] = []
    for m in margins:
        single_cfg = GatingConfig(
            mode_margin_threshold=m,
            edit_prob_threshold=max(0.5, 0.5 + m * 0.25),
            lock_prob_threshold=max(0.4, 0.4 + m * 0.25),
            enable_two_tier_k3=False,
        )
        two_cfg = single_cfg.model_copy(update={"enable_two_tier_k3": True})
        single_curve.append(
            evaluate_gating_point(
                qids, samples_by_qid, probs_by_qid, entries_by_qid, mappings_by_qid,
                annotations, treecate, config=single_cfg, reward_cfg=reward_cfg,
            )
        )
        two_tier_curve.append(
            evaluate_gating_point(
                qids, samples_by_qid, probs_by_qid, entries_by_qid, mappings_by_qid,
                annotations, treecate, config=two_cfg, reward_cfg=reward_cfg,
            )
        )
    return {"single_pass": single_curve, "two_tier_k3": two_tier_curve}


def calibrate_gating_on_dev(
    dev_qids: list[str],
    samples_by_qid: Mapping[str, list[ActionExecution]],
    probs_by_qid: Mapping[str, ModeProbs],
    entries_by_qid: Mapping[str, RankingEntry],
    mappings_by_qid: Mapping[str, CandidateMapping],
    annotations: Mapping[str, Mapping[str, str]],
    treecate: Mapping[str, str],
    *,
    max_degradation_rate: float = 5.0,
    max_safety_risk: float = 5.0,
    max_fallback_rate: float = 50.0,
    enable_two_tier_k3: bool = True,
    reward_cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
) -> tuple[GatingConfig, dict[str, float]]:
    """Select the highest-nDCG gating threshold strictly on `dev` under a degradation cap."""
    best_cfg = GatingConfig(mode_margin_threshold=0.25, enable_two_tier_k3=enable_two_tier_k3)
    best_pt: dict[str, float] | None = None
    fallback_cfg = best_cfg
    fallback_pt: dict[str, float] | None = None

    for m in (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7):
        cfg = GatingConfig(
            mode_margin_threshold=m,
            edit_prob_threshold=max(0.5, 0.5 + m * 0.25),
            lock_prob_threshold=max(0.4, 0.4 + m * 0.25),
            enable_two_tier_k3=enable_two_tier_k3,
        )
        pt = evaluate_gating_point(
            dev_qids, samples_by_qid, probs_by_qid, entries_by_qid, mappings_by_qid,
            annotations, treecate, config=cfg, reward_cfg=reward_cfg,
        )
        if fallback_pt is None or pt["overall_degradation_rate"] < fallback_pt["overall_degradation_rate"]:
            fallback_cfg, fallback_pt = cfg, pt
        if (
            pt["overall_degradation_rate"] <= max_degradation_rate
            and pt["safety_risk_on_acted"] <= max_safety_risk
            and pt["fallback_rate"] <= max_fallback_rate
        ):
            if best_pt is None or pt["overall_ndcg@10"] > best_pt["overall_ndcg@10"]:
                best_cfg, best_pt = cfg, pt

    if best_pt is not None:
        return best_cfg, best_pt
    assert fallback_pt is not None
    return fallback_cfg, fallback_pt
