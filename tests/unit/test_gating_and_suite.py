from __future__ import annotations

from pathlib import Path
import pytest

from taobao_mipr.adapters.mipr_loader import load_mipr_dataset
from taobao_mipr.domain.actions import build_candidate_mapping, execute_action
from taobao_mipr.domain.schemas import InferenceRecord, RankedItem, RankingEntry
from taobao_mipr.domain.splits import make_split
from taobao_mipr.evaluation.suite import (
    build_seen_unseen_table,
    build_visual_credit_audit,
    classify_seen_unseen_subsets,
    evaluate_permutation_robustness,
    group_paired_bootstrap_ci,
)
from taobao_mipr.inference.gating import (
    GatingConfig,
    apply_two_tier_gating,
    load_gating_manifest,
    normalize_mode_probs,
    resolve_k3_consensus,
    save_gating_manifest,
)

DATA = Path(__file__).resolve().parents[2] / "data"


def _entry() -> RankingEntry:
    return RankingEntry(
        qid="q1",
        ranked=[RankedItem(did=f"d{i}", score=1.0 - i * 0.01) for i in range(1, 22)],
    )


def test_mode_probs_normalization_and_two_tier_early_stopping():
    entry = _entry()
    mapping = build_candidate_mapping(entry, top_k=20, shuffle_seed=None)
    cfg = GatingConfig(mode_margin_threshold=0.25, edit_prob_threshold=0.55, enable_two_tier_k3=True)

    # High-confidence E -> single-pass release (k_used == 1)
    ex_e1 = execute_action("<mode>E</mode><promote>9,5</promote><demote>1</demote>", entry, mapping)
    ex_e2 = execute_action("<mode>E</mode><promote>9</promote>", entry, mapping)
    ex_e3 = execute_action("<mode>E</mode><promote>7</promote>", entry, mapping)
    hi_probs = normalize_mode_probs({"E": -0.1, "L": -2.5, "K": -3.0})
    assert hi_probs.E > 0.85 and hi_probs.margin > 0.7
    res, stage, k_used = apply_two_tier_gating([ex_e1, ex_e2, ex_e3], hi_probs, entry, mapping, config=cfg)
    assert stage == "single_pass" and k_used == 1 and res.ranked[0].did == "d9"

    # Low-confidence boundary E -> triggers K=3, 2/3 agree on Top-1 "d9" -> k3_consensus!
    lo_probs = normalize_mode_probs({"E": -0.9, "L": -1.0, "K": -1.2})
    assert lo_probs.margin < 0.25
    res2, stage2, k_used2 = apply_two_tier_gating([ex_e1, ex_e2, ex_e3], lo_probs, entry, mapping, config=cfg)
    assert stage2 == "k3_consensus" and k_used2 == 3 and res2.ranked[0].did == "d9"

    # Split 3-way Top-1 disagreement (d9 vs d7 vs d12) -> safely demotes to L (physically locks d1)!
    ex_split3 = execute_action("<mode>E</mode><promote>12</promote>", entry, mapping)
    res_split, stage_split = resolve_k3_consensus([ex_e1, ex_e3, ex_split3], entry, mapping)
    assert stage_split == "k3_demoted_L"
    assert res_split.action is not None and res_split.action.mode == "L"
    assert res_split.ranked[0].did == "d1"  # physically locked!

    # Split vote with no salvageable L edit (only demote 1) -> demotes to K
    ex_only1 = execute_action("<mode>E</mode><demote>1</demote>", entry, mapping)
    ex_inv = execute_action("broken", entry, mapping)
    res_k, stage_k = resolve_k3_consensus([ex_only1, ex_inv, ex_inv], entry, mapping)
    assert stage_k == "k3_demoted_K"
    assert res_k.action is not None and res_k.action.mode == "K"


def test_gating_manifest_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "gating_manifest.json"
    cfg = GatingConfig(mode_margin_threshold=0.4, enable_two_tier_k3=True)
    save_gating_manifest(path, cfg, {"overall_ndcg@10": 61.2, "fallback_rate": 3.0})
    loaded, calibration = load_gating_manifest(path)
    assert loaded.mode_margin_threshold == pytest.approx(0.4)
    assert calibration["fallback_rate"] == pytest.approx(3.0)


def test_full_test_seen_unseen_exact_counts():
    if not (DATA / "raw" / "manifest.json").is_file():
        pytest.skip("Full MIPR dataset not downloaded under data/raw; run scripts/prepare/download_mipr.py first.")
    full = load_mipr_dataset(DATA / "raw", check_manifest=True)
    split = make_split(full, seed=42)
    subsets = classify_seen_unseen_subsets(full, split, partition="test", top_k=20)
    assert len(subsets["all"]) == 528
    # Exact locked Part 5 counts on 528 test split:
    assert len(subsets["all_l1_unseen"]) == 159
    assert len(subsets["all_l1_seen"]) == 172
    assert len(subsets["high_new_item_ge25"]) == 131
    tbl = build_seen_unseen_table(full, split, full.reranker_run, partition="test", top_k=20)
    assert tbl["all_l1_unseen"]["num_queries"] == 159
    assert tbl["all_l1_seen"]["num_queries"] == 172


def test_visual_credit_audit_permutation_and_blind_review_roundtrip(tmp_path: Path):
    ds = load_mipr_dataset(DATA / "fixtures", check_manifest=True)
    split = make_split(ds, seed=42)
    qids = split.test

    norm = {
        q: InferenceRecord(
            qid=q,
            raw_output="<mode>E</mode><promote>2</promote>",
            mode="E",
            valid=True,
            used_fallback=False,
            ranked=ds.reranker_run[q].ranked,
        )
        for q in qids
    }
    pert = {
        q: InferenceRecord(
            qid=q,
            raw_output="<mode>K</mode>",
            mode="K",
            valid=True,
            used_fallback=False,
            ranked=ds.embedding_run[q].ranked,
        )
        for q in qids
    }
    audit = build_visual_credit_audit(ds, qids, norm, pert, perturbation_name="blank")
    assert audit["all"]["num_queries"] == len(qids)
    assert audit["all"]["nrfr"] == 0.0  # perturbed stayed K -> zero blind shortcut reward
    assert audit["all"]["action_flip_rate"] == 100.0

    # Group-level paired bootstrap CI
    ci = group_paired_bootstrap_ci(ds, split, ds.reranker_run, ds.embedding_run, qids, n_bootstrap=200)
    assert ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"]
    assert ci["n_groups"] <= len(qids)

    # 5-seed identical ranking -> 100% Jaccard, zero std
    perm = evaluate_permutation_robustness(ds, qids, {s: norm for s in range(1, 6)})
    assert perm["mean_top10_jaccard"] == pytest.approx(100.0)
    assert perm["std_ndcg@10"] == pytest.approx(0.0)

    # Blind review bundle + scoring roundtrip
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/prepare"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/eval"))
    from build_blind_review import build_blind_review_bundle
    from score_blind_review import score_blind_review

    bundle, key = build_blind_review_bundle(
        ds, split, ds.embedding_run, ds.reranker_run,
        left_name="emb", right_name="reranker", sample_size=10, cross_check_size=4, seed=42,
    )
    assert len(bundle) == 10 and key["cross_check_size"] == 4
    assert all("stratum" not in row and "cross_check" not in row and "image_url" not in row for row in bundle)
    for row in bundle:
        row["rater1_choice"] = "A"
        bid = row["bundle_id"]
        if bid in key["cross_check_bundles"]:
            row["rater2_choice"] = "A"
    scored = score_blind_review(bundle, key)
    assert scored["rated_count"] == 10
    assert scored["inter_rater_agreement_pct"] == 100.0
    assert scored["cohens_kappa"] == 1.0

    from build_blind_review_ui import build_blind_review_html

    html = build_blind_review_html(bundle, key, images_dir=tmp_path)
    assert "B001" in html and "blind_review_rated.json" in html
    for secret in ("A_model", "B_model", "A_top1_mipr_grade", "all_l1_unseen", "emb", "reranker"):
        assert f'"{secret}"' not in html
