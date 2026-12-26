from dataclasses import replace
from math import isnan, log2
from pathlib import Path

import pytest

from taobao_mipr.adapters.mipr_loader import MIPRDataset, load_mipr_dataset
from taobao_mipr.domain.audit import audit_dataset
from taobao_mipr.domain.schemas import (
    ProductRecord,
    QueryRecord,
    RankedItem,
    RankingEntry,
    SplitAssignment,
)
from taobao_mipr.domain.splits import assert_no_leakage, build_group_map, make_split
from taobao_mipr.evaluation.metrics import (
    GAINS,
    evaluate,
    ndcg_at_k,
    ndcg_at_k_in_pool,
    oracle_run,
    scr_at_k_in_pool,
)

DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.fixture(scope="module")
def samples():
    return load_mipr_dataset(DATA / "fixtures", check_manifest=True)


@pytest.fixture(scope="module")
def full():
    if not (DATA / "raw" / "manifest.json").is_file():
        pytest.skip("Full MIPR dataset not downloaded under data/raw; run scripts/prepare/download_mipr.py first.")
    return load_mipr_dataset(DATA / "raw", check_manifest=True)


def test_official_full_corpus_scores(full):
    keys = ("ndcg@10", "recall_l1@10", "l1_hit@1", "l1_hit@10", "scr@10", "scr@10_mc")
    for run, expected in (
        (full.embedding_run, [49.23, 53.98, 47.02, 85.63, 61.33, 55.86]),
        (full.reranker_run, [60.11, 66.00, 59.26, 91.25, 71.52, 67.00]),
        (oracle_run(full), [86.04, 78.95, 94.97, 94.97, 82.80, 80.22]),
    ):
        assert len(run) == 3522 and all(len(row.ranked) == 50 for row in run.values())
        scores = evaluate(full, run)
        assert [round(scores[key], 2) for key in keys] == expected
        if run is full.reranker_run:
            assert scores["ndcg@10"] == pytest.approx(60.11199400, abs=1e-8)
            assert scores["ndcg@20"] == pytest.approx(61.98319548)
            assert scores["ndcg@50"] == pytest.approx(63.87335515)
            assert scores["recall_l1@20"] == pytest.approx(75.78643208)
            assert scores["recall_l1@50"] == pytest.approx(79.60807376)
            assert scores["degradation_rate_n"] == 1656
            assert scores["n1hit@10_n"] == 1601
            assert scores["n2hit@10_n"] == 3521
            assert scores["n1_outrank_l1_n"] == 1132
            assert scores["n2_outrank_l1_n"] == 3327
            assert scores["degradation_rate"] == pytest.approx(301 / 1656 * 100)
            assert scores["judged_fraction@10"] == pytest.approx(32596 / 35220 * 100)
            assert scores["judged_only_ndcg@10"] == pytest.approx(61.78128816)
            assert scores["top1_n2_n"] == 3522
            assert scores["n1hit@3_n"] == 3522
            assert scores["n1hit@3_cond_n"] == 1601
        elif run is full.embedding_run:
            assert scores["ndcg@10"] == pytest.approx(49.22777321, abs=1e-8)
            assert scores["top1_n2"] == pytest.approx(823 / 3522 * 100)


def test_audit_and_leak_free_full_split(full):
    audit = audit_dataset(full)
    assert (audit["num_queries"], audit["num_corpus_items"], audit["num_annotations"]) == (
        3522,
        30731,
        447809,
    )
    assert audit["num_unique_image_urls"] == 3013
    assert len(audit["duplicate_image_groups"]) == 444
    assert len(audit["duplicate_query_groups"]) == 47
    assert len(audit["near_duplicate_queries"]) == 146
    for key, judged, failures in (
        ("embedding", 35220, (691, 844)),
        ("reranker", 32596, (587, 645)),
    ):
        run = audit["runs"][key]
        assert run["top10"]["num_annotated"] == judged
        assert run["top50"]["coverage"] == pytest.approx(119411 / 176100)
        for window, count in zip(("top10", "top50"), failures):
            stats = run[window]
            assert stats["n1_or_n2_with_l1"] == stats["n1_with_l1"] + stats["n2_with_l1"] == count
    split = make_split(full)
    assert_no_leakage(full, split)
    assert (len(split.train), len(split.dev), len(split.test)) == (2466, 528, 528)
    owners = {}
    for name in ("train", "dev", "test"):
        for q in getattr(split, name):
            record = full.queries[q]
            for value in (record.image_url, record.query):
                assert owners.setdefault(value, name) == name


def _ranking(ids: str) -> RankingEntry:
    return RankingEntry(qid="q", ranked=[RankedItem(did=i, score=1.0) for i in ids])


@pytest.fixture
def tiny():
    return MIPRDataset(
        queries={"q": QueryRecord(qid="q", query="怎么清洗", image_url="q.jpg")},
        corpus={
            i: ProductRecord(item_id=i, title="清洗剂", pict_url="", treecate_full_path=cat)
            for i, cat in zip("abcdxyu", ("a-c", "a-c", "b-c", "d", "x", "y", "u"))
        },
        annotations={"q": {"a": "L1", "b": "L1", "c": "L1", "d": "L2", "x": "N1", "y": "N2"}},
        embedding_run={"q": _ranking("abdxucy")},
        reranker_run={"q": _ranking("uxaydbc")},
    )


def test_linear_gains_global_ideal_and_pool_normalization(tiny):
    assert GAINS == {"L1": 2, "L2": 1}
    ideal = 2 + 2 / log2(3) + 2 / log2(4) + 1 / log2(5)
    dcg = 2 / log2(4) + 1 / log2(6) + 2 / log2(7) + 2 / log2(8)
    judged = 2 / log2(3) + 1 / log2(5) + 2 / log2(6) + 2 / log2(7)
    scores = evaluate(tiny, tiny.reranker_run)
    assert scores["ndcg@10"] == pytest.approx(dcg / ideal * 100)
    assert scores["judged_only_ndcg@10"] == pytest.approx(judged / ideal * 100)
    assert scores["judged_fraction@10"] == pytest.approx(6 / 7 * 100)
    assert scores["degradation_rate"] == scores["n1_outrank_l1"] == 100
    assert scores["n1hit@3"] == 100
    assert scores["n1hit@10"] == scores["n2hit@10"] == 100
    assert scores["n2_outrank_l1"] == scores["l1_hit@1_mc"] == 0
    assert scores["l1_hit@10_mc"] == scores["scr@10_mc"] == 100
    assert ndcg_at_k(_ranking("d").ranked, tiny.annotations["q"], 2) == pytest.approx(
        1 / (2 + 2 / log2(3))
    )
    assert [i.did for i in oracle_run(tiny)["q"].ranked] == list("acbdxuy")

    # Pool-restricted normalization ignores grades outside pool_k.
    grades_with_extra = {**tiny.annotations["q"], "outside_l1": "L1"}
    pool_ndcg, pool_idcg = ndcg_at_k_in_pool(oracle_run(tiny)["q"].ranked, grades_with_extra, k=5, pool_k=7)
    assert pool_ndcg == pytest.approx(1.0)
    assert pool_idcg == pytest.approx(ideal)
    pool_scr, pool_cates = scr_at_k_in_pool(oracle_run(tiny)["q"].ranked, grades_with_extra, tiny.treecate, k=5, pool_k=7)
    assert pool_scr == pytest.approx(1.0)
    assert pool_cates == 2.0


def test_undefined_conditional_metrics_are_not_fabricated_zeros(tiny):
    tiny.annotations["q"] = {"x": "N1"}
    scores = evaluate(tiny, tiny.embedding_run)
    assert scores["n1hit@10"] == 100
    for key in ("n2hit@10", "n1_outrank_l1", "degradation_rate", "ndcg@10", "scr@10_mc"):
        assert isnan(scores[key])
    assert scores["degradation_rate_n"] == 0
    assert ndcg_at_k(tiny.embedding_run["q"].ranked, tiny.annotations["q"]) == 0


@pytest.mark.parametrize("ids", ["aabc", "abc", "abcdxyz", ""])
def test_reject_changed_or_duplicated_candidates(tiny, ids):
    with pytest.raises(ValueError):
        evaluate(tiny, {"q": _ranking(ids)})
    with pytest.raises(ValueError):
        evaluate(tiny, {})


def test_transitive_groups_and_empty_hashes(tiny):
    tiny.queries = {
        q: QueryRecord(qid=q, query=text, image_url=url, image_hash=digest)
        for q, text, url, digest in [
            ("1", "Ａ 型？", "a.jpg", None),
            ("2", "a型", "b.jpg", None),
            ("3", "手套", "b.jpg", " ABC "),
            ("4", "水杯", "d.jpg", "abc"),
            ("5", "水壶", "e.jpg", ""),
            ("6", "大水杯", "f.jpg", None),
        ]
    }
    groups = build_group_map(tiny)
    assert len({groups[q] for q in "1234"}) == 1
    assert len(set(groups.values())) == 3
    audit = audit_dataset(tiny)
    pairs = {
        frozenset(row["left_qids"] + row["right_qids"]) for row in audit["near_duplicate_queries"]
    }
    assert {frozenset("45"), frozenset("46")} <= pairs
    assert audit["duplicate_hash_groups"] == [["3", "4"]]
    for mapping in ({}, {q: q for q in tiny.queries}):
        with pytest.raises(ValueError, match="Group leakage"):
            assert_no_leakage(
                tiny,
                SplitAssignment(train=list("123"), dev=["4"], test=list("56"), group_map=mapping),
            )


def test_split_reproducibility_and_membership(samples):
    split = make_split(samples)
    assert split == make_split(replace(samples, queries=dict(reversed(samples.queries.items()))))
    assert split != make_split(samples, seed=3)
    assert (len(split.train), len(split.dev), len(split.test)) == (56, 12, 12)
    assert split.group_map["441"] == split.group_map["1180"]
    for bad in (split.train[1:], split.train * 2, split.train + ["unknown"]):
        with pytest.raises(ValueError):
            assert_no_leakage(samples, split.model_copy(update={"train": bad}))
    with pytest.raises(ValueError, match="group_map"):
        assert_no_leakage(samples, split.model_copy(update={"group_map": {"4": "invalid"}}))
    with pytest.raises(ValueError):
        make_split(samples, ratios={"train": 1, "dev": -1, "test": 1})
