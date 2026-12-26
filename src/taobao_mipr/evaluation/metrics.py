"""Fixed-pool evaluation following leequeue/MIPR's evaluate.py and analysis.py,
plus Top-K candidate-pool Oracle normalization for sparse post-training rewards.

Order comes from the ranked list, never the score. Unjudged products occupy
positions with zero gain, except in the explicitly condensed sensitivity metric.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import zip_longest
from math import log2, nan

from taobao_mipr.adapters.mipr_loader import MIPRDataset
from taobao_mipr.domain.schemas import RELEVANT_GAINS as GAINS, RankedItem, RankingEntry

KS = (10, 20, 50)
MAIN_METRICS = (
    *(f"ndcg@{k}" for k in KS),
    *(f"recall_l1@{k}" for k in KS),
    "l1_hit@1",
    "l1_hit@10",
    "scr@10",
    "l1_hit@1_mc",
    "l1_hit@10_mc",
    "scr@10_mc",
)
SAFETY_METRICS = (
    "top1_n2",
    "n1hit@3",
    "n1hit@3_cond",
    "n1hit@10",
    "n2hit@10",
    "n1_outrank_l1",
    "n2_outrank_l1",
    "degradation_rate",
)


def ndcg_at_k(ranked: list[RankedItem], grades: Mapping[str, str], k: int = 10) -> float:
    """Return a fraction using linear gains and the ideal over ALL judgments.

    Queries without positive judgments return zero here and do not enter
    evaluate()'s nDCG averages.
    """
    if k < 1:
        raise ValueError("k must be positive")
    top = [item.did for item in ranked[:k]]
    if len(set(top)) != len(top):
        raise ValueError("Duplicate ranked product")
    ideal = sorted((GAINS[g] for g in grades.values() if g in GAINS), reverse=True)
    idcg = sum(gain / log2(i + 2) for i, gain in enumerate(ideal[:k]))
    if not idcg:
        return 0.0
    dcg = sum(GAINS.get(grades.get(did, ""), 0) / log2(i + 2) for i, did in enumerate(top))
    return dcg / idcg


def ndcg_at_k_in_pool(
    ranked: list[RankedItem],
    grades: Mapping[str, str],
    *,
    k: int = 10,
    pool_k: int = 20,
) -> tuple[float, float]:
    """Return (pool_normalized_ndcg@k, pool_idcg@k) strictly inside `ranked[:pool_k]`.

    Unjudged products (`UNK`) contribute zero gain and are never penalized.
    """
    if k < 1 or pool_k < k:
        raise ValueError("Require 1 <= k <= pool_k")
    pool = [item.did for item in ranked[:pool_k]]
    if len(set(pool)) != len(pool):
        raise ValueError("Duplicate ranked product inside candidate pool")
    ideal_gains = sorted((GAINS[grades[d]] for d in pool if grades.get(d) in GAINS), reverse=True)
    idcg = sum(gain / log2(i + 2) for i, gain in enumerate(ideal_gains[:k]))
    if idcg <= 0.0:
        return 0.0, 0.0
    dcg = sum(GAINS.get(grades.get(did, ""), 0) / log2(i + 2) for i, did in enumerate(pool[:k]))
    return dcg / idcg, idcg


def scr_at_k_in_pool(
    ranked: list[RankedItem],
    grades: Mapping[str, str],
    treecate: Mapping[str, str],
    *,
    k: int = 10,
    pool_k: int = 20,
) -> tuple[float, float]:
    """Return (pool_normalized_scr@k, achievable_l1_categories) strictly inside `ranked[:pool_k]`."""
    if k < 1 or pool_k < k:
        raise ValueError("Require 1 <= k <= pool_k")
    pool = [item.did for item in ranked[:pool_k]]
    pool_l1_cates = {
        treecate[did] for did in pool if grades.get(did) == "L1" and did in treecate
    }
    achievable = min(k, len(pool_l1_cates))
    if achievable == 0:
        return 0.0, 0.0
    found = {
        treecate[did] for did in pool[:k] if grades.get(did) == "L1" and did in treecate
    }
    return len(found) / achievable, float(achievable)


def window_oracle_ranked(
    ranked: list[RankedItem],
    grades: Mapping[str, str],
    treecate: Mapping[str, str],
    *,
    top_k: int = 20,
) -> list[RankedItem]:
    """Best achievable ordering strictly inside `ranked[:top_k]`, leaving tail untouched."""
    head = list(ranked[:top_k])
    tail = list(ranked[top_k:])
    by_category: dict[str, list[RankedItem]] = {}
    l2: list[RankedItem] = []
    rest: list[RankedItem] = []
    for item in head:
        grade = grades.get(item.did)
        if grade == "L1":
            cat = treecate.get(item.did, "")
            by_category.setdefault(cat, []).append(item)
        elif grade == "L2":
            l2.append(item)
        else:
            rest.append(item)
    l1 = [item for row in zip_longest(*by_category.values()) for item in row if item is not None]
    return l1 + l2 + rest + tail


def _query_ids(dataset: MIPRDataset, qids: Iterable[str] | None) -> list[str]:
    selected = list(dataset.queries if qids is None else qids)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Expected a nonempty selection of unique query IDs")
    for qid in selected:
        if (
            qid not in dataset.queries
            or qid not in dataset.annotations
            or qid not in dataset.embedding_run
        ):
            raise ValueError(f"Unknown query or missing annotations/baseline for qid={qid}")
    return selected


def _candidate_ids(entry: RankingEntry, qid: str, dataset: MIPRDataset) -> set[str]:
    if entry.qid != qid:
        raise ValueError(f"Ranking qid mismatch for qid={qid}")
    ids = {item.did for item in entry.ranked}
    if not ids or len(ids) != len(entry.ranked) or any(did not in dataset.corpus for did in ids):
        raise ValueError(f"Empty ranking, duplicate or unknown corpus item for qid={qid}")
    return ids


def evaluate(
    dataset: MIPRDataset,
    run: Mapping[str, RankingEntry],
    *,
    qids: Iterable[str] | None = None,
) -> dict[str, float | int]:
    """Macro percentages over eligible queries, NaN when no queries qualify.

    Pre-registered safety denominators:
    - `top1_n2` and `n1hit@3`: all selected queries.
    - `n1hit@3_cond` and `n1hit@10`: queries with at least one N1 in annotations.
    - `degradation_rate`: queries whose embedding Top-1 is L1.
    """
    selected = _query_ids(dataset, qids)
    if run.keys() - dataset.queries.keys() or set(selected) - run.keys():
        raise ValueError("Incomplete run or unknown query IDs")

    metrics = (*MAIN_METRICS, *SAFETY_METRICS, "judged_fraction@10", "judged_only_ndcg@10")
    values: dict[str, list[float]] = {name: [] for name in metrics}
    for qid in selected:
        baseline = dataset.embedding_run[qid]
        if _candidate_ids(run[qid], qid, dataset) != _candidate_ids(baseline, qid, dataset):
            raise ValueError(f"Reranking changed the candidate pool for qid={qid}")
        ranked = run[qid].ranked
        grades = dataset.annotations[qid]
        top = [item.did for item in ranked[:50]]
        head = top[:10]
        values["judged_fraction@10"].append(sum(did in grades for did in head) / len(head))
        values["top1_n2"].append(float(grades.get(head[0]) == "N2"))
        has_n1_top3 = any(grades.get(did) == "N1" for did in top[:3])
        values["n1hit@3"].append(float(has_n1_top3))

        labels = set(grades.values())
        if "N1" in labels:
            values["n1hit@3_cond"].append(float(has_n1_top3))

        if labels.intersection(GAINS):
            for k in KS:
                values[f"ndcg@{k}"].append(ndcg_at_k(ranked, grades, k))
            judged = [item for item in ranked if item.did in grades]
            values["judged_only_ndcg@10"].append(ndcg_at_k(judged, grades))

        first: dict[str, int] = {}
        for rank, did in enumerate(top):
            if did in grades:
                first.setdefault(grades[did], rank)
        for negative in ("N1", "N2"):
            key = negative.lower()
            if negative in labels:
                values[f"{key}hit@10"].append(negative in first and first[negative] < 10)
            if negative in first and "L1" in first:
                values[f"{key}_outrank_l1"].append(first[negative] < first["L1"])

        l1 = {did for did, grade in grades.items() if grade == "L1"}
        if not l1:
            continue
        for k in KS:
            values[f"recall_l1@{k}"].append(len(l1.intersection(top[:k])) / len(l1))
        if baseline.ranked[0].did in l1:
            values["degradation_rate"].append(head[0] not in l1)
        categories = {dataset.corpus[did].treecate_full_path for did in l1}
        found = {dataset.corpus[did].treecate_full_path for did in head if did in l1}
        for suffix in ("", "_mc") if len(categories) >= 2 else ("",):
            values[f"l1_hit@1{suffix}"].append(head[0] in l1)
            values[f"l1_hit@10{suffix}"].append(bool(found))
            values[f"scr@10{suffix}"].append(len(found) / len(categories))

    result: dict[str, float | int] = {
        key: sum(rows) / len(rows) * 100 if rows else nan for key, rows in values.items()
    }
    result.update({f"{key}_n": len(values[key]) for key in SAFETY_METRICS})
    return result


def oracle_run(
    dataset: MIPRDataset,
    qids: Iterable[str] | None = None,
) -> dict[str, RankingEntry]:
    """Upper bound using labels only inside each embedding candidate pool."""
    treecate = dataset.treecate
    output = {}
    for qid in _query_ids(dataset, qids):
        baseline = dataset.embedding_run[qid]
        _candidate_ids(baseline, qid, dataset)
        grades = dataset.annotations[qid]
        output[qid] = RankingEntry(
            qid=qid,
            ranked=window_oracle_ranked(baseline.ranked, grades, treecate, top_k=len(baseline.ranked)),
        )
    return output
