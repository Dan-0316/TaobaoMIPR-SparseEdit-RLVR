from __future__ import annotations

import pytest

from taobao_mipr.domain.actions import (
    build_candidate_mapping,
    execute_action,
    format_action,
    parse_action,
    project_to_lock_action,
)
from taobao_mipr.domain.schemas import RankedItem, RankingEntry, SparseAction
from taobao_mipr.evaluation.reward import RewardConfig, compute_reward


def _make_entry(n: int = 25) -> RankingEntry:
    return RankingEntry(
        qid="q1",
        ranked=[RankedItem(did=f"item_{i:02d}", score=1.0 - i * 0.01) for i in range(1, n + 1)],
    )


def _make_grades_and_cates():
    # Base Top-20:
    # 1: N2 (trap), 2: N3, 3: N3, 4: N1, 5: L2, 6..11: N3, 12: L1 (cat A), 15: L1 (cat B), 18: UNK
    grades = {f"item_{i:02d}": "N3" for i in range(1, 26)}
    grades["item_01"] = "N2"
    grades["item_04"] = "N1"
    grades["item_05"] = "L2"
    grades["item_12"] = "L1"
    grades["item_15"] = "L1"
    del grades["item_18"]  # UNK unjudged
    grades["outside_l1"] = "L1"  # Outside Top-20: must NOT inflate Top-20 Oracle norm!
    treecate = {f"item_{i:02d}": f"cat_{i}" for i in range(1, 26)}
    treecate["item_12"] = "tools-wrench"
    treecate["item_15"] = "tools-pliers"
    return grades, treecate


def test_parse_and_format_roundtrip_and_causal_think_check():
    a = SparseAction(mode="E", promote=[12, 15], demote=[1, 4])
    raw = format_action(a)
    assert raw == "<mode>E</mode><promote>12,15</promote><demote>1,4</demote>"
    parsed, err = parse_action(raw, allow_think=False)
    assert err is None and parsed == a

    # Think allowed BEFORE mode
    a_think = SparseAction(mode="E", promote=[12], demote=[1], think="图中是管卡，需要扳手，排除卡箍")
    raw_t = format_action(a_think)
    parsed_t, err_t = parse_action(raw_t, allow_think=True, max_think_tokens=64)
    assert err_t is None and parsed_t == a_think

    # Think disallowed in 0-token mode
    _, err_no_think = parse_action(raw_t, allow_think=False)
    assert err_no_think == "think_disallowed"

    # Causal invariant: think AFTER mode MUST be rejected
    bad_causal = "<mode>E</mode><think>先模式后思考</think><promote>12</promote>"
    _, err_causal = parse_action(bad_causal, allow_think=True)
    assert err_causal == "think_after_mode_causal_violation"

    # Think exceeding budget rejected
    long_think = "<think>" + "词" * 80 + "</think><mode>K</mode>"
    _, err_budget = parse_action(long_think, allow_think=True, max_think_tokens=64)
    assert err_budget == "think_budget_exceeded"

    # Raw 16-hex did leaked in think rejected
    hex_leak = "<think>选 4f0114c9a825e418</think><mode>K</mode>"
    _, err_hex = parse_action(hex_leak, allow_think=True)
    assert err_hex == "raw_did_leak_in_think"


def test_three_mode_hard_binding_and_randomized_mapping():
    entry = _make_entry(25)
    # Shuffled mapping: top1_did ("item_01") lands on a randomized display idx != 1
    mapping = build_candidate_mapping(entry, top_k=20, shuffle_seed=7)
    assert mapping.top1_did == "item_01"
    assert mapping.display_to_did[mapping.top1_display_idx] == "item_01"
    assert mapping.did_to_base_rank["item_01"] == 1
    idx_12 = mapping.did_to_display["item_12"]
    idx_15 = mapping.did_to_display["item_15"]
    idx_01 = mapping.top1_display_idx
    idx_04 = mapping.did_to_display["item_04"]

    # Mode K: untouched ranking
    ex_k = execute_action("<mode>K</mode>", entry, mapping, top_k=20)
    assert ex_k.valid and not ex_k.used_fallback
    assert [r.did for r in ex_k.ranked] == [r.did for r in entry.ranked]

    # Mode K with edits -> invalid
    ex_k_bad = execute_action(f"<mode>K</mode><promote>{idx_12}</promote>", entry, mapping, top_k=20)
    assert not ex_k_bad.valid and ex_k_bad.error_reason == "keep_with_edits"

    # Mode L touching orig Top-1 (even under shuffled index!) -> INVALID
    ex_l_bad = execute_action(f"<mode>L</mode><promote>{idx_01}</promote>", entry, mapping, top_k=20)
    assert not ex_l_bad.valid and ex_l_bad.error_reason == "lock_touched_top1"
    ex_l_bad2 = execute_action(f"<mode>L</mode><demote>{idx_01}</demote>", entry, mapping, top_k=20)
    assert not ex_l_bad2.valid and ex_l_bad2.error_reason == "lock_touched_top1"

    # Mode L editing ranks 2..20 only -> Top-1 physically locked, tail 21..25 untouched
    ex_l = execute_action(
        f"<mode>L</mode><promote>{idx_12},{idx_15}</promote><demote>{idx_04}</demote>",
        entry,
        mapping,
        top_k=20,
    )
    assert ex_l.valid and ex_l.num_edits == 3
    assert ex_l.ranked[0].did == "item_01"
    assert [r.did for r in ex_l.ranked[1:3]] == ["item_12", "item_15"]
    assert ex_l.ranked[19].did == "item_04"
    assert [r.did for r in ex_l.ranked[20:]] == [r.did for r in entry.ranked[20:]]

    # Mode E replacing Top-1 -> valid
    ex_e = execute_action(
        f"<mode>E</mode><promote>{idx_12},{idx_15}</promote><demote>{idx_01}</demote>",
        entry,
        mapping,
        top_k=20,
    )
    assert ex_e.valid
    assert [r.did for r in ex_e.ranked[:2]] == ["item_12", "item_15"]
    assert ex_e.ranked[19].did == "item_01"
    assert [r.did for r in ex_e.ranked[20:]] == [r.did for r in entry.ranked[20:]]

    # Mode E that fails to actually change rank 1 -> invalid mode binding
    ex_e_noop_top1 = execute_action(
        f"<mode>E</mode><promote>{idx_01},{idx_12}</promote>", entry, mapping, top_k=20
    )
    assert not ex_e_noop_top1.valid and ex_e_noop_top1.error_reason == "edit_did_not_change_top1"

    # Project E -> L strips orig Top-1 cleanly
    proj = project_to_lock_action(SparseAction(mode="E", promote=[idx_12], demote=[idx_01]), mapping)
    assert proj == SparseAction(mode="L", promote=[idx_12], demote=[])
    assert project_to_lock_action(SparseAction(mode="E", promote=[], demote=[idx_01]), mapping) is None


@pytest.mark.parametrize(
    "raw,expected_err",
    [
        ("<mode>E</mode><promote>1,2,3,4,5,6</promote>", "promote_cap_exceeded"),
        ("<mode>L</mode><demote>2,3,4,5</demote>", "demote_cap_exceeded"),
        ("<mode>E</mode><promote>2,2</promote>", "duplicate_promote_index"),
        ("<mode>L</mode><promote>2</promote><demote>2</demote>", "overlapping_promote_demote"),
        ("<mode>E</mode><promote>21</promote>", "index_out_of_bounds"),
        ("<mode>E</mode>", "empty_edit_action"),
    ],
)
def test_executor_validation_guards(raw, expected_err):
    entry = _make_entry(25)
    mapping = build_candidate_mapping(entry, top_k=20, shuffle_seed=None)
    ex = execute_action(raw, entry, mapping, top_k=20)
    assert not ex.valid and ex.used_fallback and ex.error_reason == expected_err
    assert [r.did for r in ex.ranked] == [r.did for r in entry.ranked]


def test_three_tier_reward_invariants():
    entry = _make_entry(25)
    mapping = build_candidate_mapping(entry, top_k=20, shuffle_seed=None)
    grades, treecate = _make_grades_and_cates()
    cfg = RewardConfig(invalid_penalty=-1.0, safety_penalty=-0.35, edit_cost_lambda=0.02)

    # Tier 1: Invalid output -> -1.0 (never treated as KEEP=0.0!)
    ex_bad = execute_action("garbage", entry, mapping)
    r_bad = compute_reward(ex_bad, entry, grades, treecate, config=cfg)
    assert r_bad.tier == "invalid" and r_bad.total == pytest.approx(-1.0)

    # KEEP -> strictly 0.0 (even when orig Top-1 is already N2: not "newly added")
    ex_k = execute_action("<mode>K</mode>", entry, mapping)
    r_k = compute_reward(ex_k, entry, grades, treecate, config=cfg)
    assert r_k.tier == "safe" and r_k.total == pytest.approx(0.0)

    # Tier 3: Good E action rescuing both L1 categories from ranks 12 & 15 -> strong positive reward
    ex_good = execute_action("<mode>E</mode><promote>12,15</promote><demote>1,4</demote>", entry, mapping)
    r_good = compute_reward(ex_good, entry, grades, treecate, config=cfg)
    assert r_good.tier == "safe"
    assert r_good.delta_ndcg_norm > 0.5
    assert r_good.delta_scr_norm == pytest.approx(1.0)  # 0/2 -> 2/2 L1 categories in Top-10
    assert r_good.edit_cost == pytest.approx(0.02 * 4 / 8)
    assert r_good.total == pytest.approx(r_good.delta_q - r_good.edit_cost)
    assert r_good.total > 0.6

    # Tier 2a: Newly added N1 into Top-3 -> -0.35 safety penalty
    ex_n1 = execute_action("<mode>L</mode><promote>4</promote>", entry, mapping)
    r_n1 = compute_reward(ex_n1, entry, grades, treecate, config=cfg)
    assert r_n1.tier == "safety_violation" and "added_n1_top3" in r_n1.safety_violations
    assert r_n1.total == pytest.approx(-0.35)

    # Tier 2b: Orig Top-1 = L1 degraded to non-L1 -> -0.35 safety penalty
    grades_l1_top1 = {**grades, "item_01": "L1", "item_02": "N2"}
    ex_deg = execute_action("<mode>E</mode><promote>2</promote>", entry, mapping)
    r_deg = compute_reward(ex_deg, entry, grades_l1_top1, treecate, config=cfg)
    assert r_deg.tier == "safety_violation"
    assert "top1_l1_degradation" in r_deg.safety_violations
    assert "added_n2_top1" in r_deg.safety_violations
    assert r_deg.total == pytest.approx(-0.35)

    # Replacing L1 with another L1 is NOT degradation
    ex_swap_l1 = execute_action("<mode>E</mode><promote>12</promote>", entry, mapping)
    r_swap = compute_reward(ex_swap_l1, entry, grades_l1_top1, treecate, config=cfg)
    assert r_swap.tier == "safe" and not r_swap.safety_violations

    # Unjudged item (UNK = item_18) promoted to rank 2 when orig Top-1 is N2: NOT a safety violation!
    ex_unk = execute_action("<mode>L</mode><promote>18</promote>", entry, mapping)
    r_unk = compute_reward(ex_unk, entry, grades, treecate, config=cfg)
    assert r_unk.tier == "safe" and r_unk.total < 0.0  # slight negative from edit cost only
