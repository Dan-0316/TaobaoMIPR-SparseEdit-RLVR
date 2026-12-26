"""Three-tier verifiable reward strictly normalized inside the real Top-20 pool.

Tiers:
  1. Invalid format / bounds / duplicate / overlap / mode-binding violation -> -1.0
  2. Valid format but breaches safety redline:
       - orig Top-1 is L1 and new Top-1 is not L1 (degradation)
       - newly added N1 in Top-3 relative to base
       - newly added N2 at Top-1 relative to base
     -> mild heavy penalty (-0.35 default, configurable in [-0.40, -0.35])
  3. Safe -> ΔQ - λ * C_edit, where:
       ΔQ = (2/3) * Δndcg@10_pool_norm + (1/3) * Δscr@10_pool_norm
       C_edit = (|promote| + |demote|) / 8
     KEEP naturally scores 0.0; unjudged items (UNK) are never treated as negatives.
"""

from __future__ import annotations

from collections.abc import Mapping
from pydantic import BaseModel

from taobao_mipr.domain.schemas import ActionExecution, RankingEntry, RewardBreakdown
from taobao_mipr.evaluation.metrics import ndcg_at_k_in_pool, scr_at_k_in_pool


class RewardConfig(BaseModel):
    invalid_penalty: float = -1.0
    safety_penalty: float = -0.35
    ndcg_weight: float = 2.0 / 3.0
    scr_weight: float = 1.0 / 3.0
    edit_cost_lambda: float = 0.02
    top_k: int = 20
    eval_k: int = 10
    max_edits_denom: int = 8


DEFAULT_REWARD_CONFIG = RewardConfig()


def compute_reward(
    execution: ActionExecution,
    base_entry: RankingEntry,
    grades: Mapping[str, str],
    treecate: Mapping[str, str],
    *,
    config: RewardConfig = DEFAULT_REWARD_CONFIG,
) -> RewardBreakdown:
    """Compute the 3-tier verifiable reward for a single executed sparse action."""
    if not execution.valid or execution.action is None:
        return RewardBreakdown(total=config.invalid_penalty, tier="invalid")

    base_ndcg, oracle_ndcg = ndcg_at_k_in_pool(
        base_entry.ranked, grades, k=config.eval_k, pool_k=config.top_k
    )
    new_ndcg, _ = ndcg_at_k_in_pool(
        execution.ranked, grades, k=config.eval_k, pool_k=config.top_k
    )
    base_scr, oracle_scr = scr_at_k_in_pool(
        base_entry.ranked, grades, treecate, k=config.eval_k, pool_k=config.top_k
    )
    new_scr, _ = scr_at_k_in_pool(
        execution.ranked, grades, treecate, k=config.eval_k, pool_k=config.top_k
    )

    delta_ndcg = new_ndcg - base_ndcg
    delta_scr = new_scr - base_scr
    delta_q = config.ndcg_weight * delta_ndcg + config.scr_weight * delta_scr

    base_top1 = base_entry.ranked[0].did
    new_top1 = execution.ranked[0].did
    base_top1_grade = grades.get(base_top1)
    new_top1_grade = grades.get(new_top1)

    violations: list[str] = []
    if base_top1_grade == "L1" and new_top1_grade != "L1":
        violations.append("top1_l1_degradation")

    base_n1_top3 = sum(grades.get(item.did) == "N1" for item in base_entry.ranked[:3])
    new_n1_top3 = sum(grades.get(item.did) == "N1" for item in execution.ranked[:3])
    if new_n1_top3 > base_n1_top3:
        violations.append("added_n1_top3")

    if new_top1_grade == "N2" and base_top1_grade != "N2":
        violations.append("added_n2_top1")

    edit_cost = (
        0.0
        if execution.action.mode == "K"
        else config.edit_cost_lambda * (execution.num_edits / max(1, config.max_edits_denom))
    )

    if violations:
        return RewardBreakdown(
            total=config.safety_penalty,
            tier="safety_violation",
            safety_violations=violations,
            delta_ndcg_norm=delta_ndcg,
            delta_scr_norm=delta_scr,
            delta_q=delta_q,
            edit_cost=edit_cost,
            oracle_ndcg10_pool=oracle_ndcg,
            oracle_scr10_pool=oracle_scr,
        )

    total = 0.0 if execution.action.mode == "K" else (delta_q - edit_cost)
    return RewardBreakdown(
        total=total,
        tier="safe",
        delta_ndcg_norm=delta_ndcg,
        delta_scr_norm=delta_scr,
        delta_q=delta_q,
        edit_cost=edit_cost,
        oracle_ndcg10_pool=oracle_ndcg,
        oracle_scr10_pool=oracle_scr,
    )
