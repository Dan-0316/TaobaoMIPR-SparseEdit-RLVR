"""Audit both public rankings without converting unjudged products to negatives."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from .schemas import ALL_GRADES, RankingEntry
from .splits import build_group_map, index_query_keys

if TYPE_CHECKING:
    from taobao_mipr.adapters.mipr_loader import MIPRDataset


def _near_duplicate_queries(texts: dict[str, list[str]]) -> list[dict]:
    """Find normalized strings one edit apart without comparing all query pairs."""
    pairs = set()
    substitutions = defaultdict(list)
    for text in sorted(texts):
        for i in range(len(text)):
            shorter = text[:i] + text[i + 1 :]
            if shorter in texts:
                pairs.add((shorter, text))
            # The same deletion position and remainder identify one substitution.
            bucket = substitutions[i, shorter]
            for other in bucket:
                pairs.add((other, text))
            bucket.append(text)
    return [{"left_qids": texts[left], "right_qids": texts[right]} for left, right in sorted(pairs)]


def _audit_run(dataset: MIPRDataset, run: dict[str, RankingEntry]) -> dict:
    common = dataset.queries.keys() & run.keys()
    top1 = Counter(dict.fromkeys((*ALL_GRADES, "unjudged"), 0))
    counts = {10: Counter(), 50: Counter()}
    empty = []
    for qid in sorted(common):
        grades = dataset.annotations.get(qid, {})
        ranked = run[qid].ranked
        if not ranked:
            empty.append(qid)
            continue
        labels = [grades.get(item.did) for item in ranked[:50]]
        first = labels[0] or "unjudged"
        top1[first] += 1
        for k, totals in counts.items():
            head = labels[:k]
            totals["num_items"] += len(head)
            totals["num_unjudged"] += head.count(None)
            if first in ("N1", "N2") and "L1" in head:
                totals[first] += 1

    result = {
        "num_queries": len(common),
        "missing_qids": sorted(dataset.queries.keys() - run.keys()),
        "extra_qids": sorted(run.keys() - dataset.queries.keys()),
        "empty_qids": empty,
        "top1_grade_counts": dict(top1),
    }
    for k, totals in counts.items():
        n = totals["num_items"]
        judged = n - totals["num_unjudged"]
        result[f"top{k}"] = {
            "num_items": n,
            "num_annotated": judged,
            "num_unjudged": totals["num_unjudged"],
            "coverage": judged / n if n else 0.0,
            "n1_with_l1": totals["N1"],
            "n2_with_l1": totals["N2"],
            "n1_or_n2_with_l1": totals["N1"] + totals["N2"],
        }
    return result


def audit_dataset(dataset: MIPRDataset) -> dict:
    """Coverage is micro-averaged over actual ranked positions, including unjudged."""
    keys = index_query_keys(dataset)
    grades = Counter(dict.fromkeys(ALL_GRADES, 0))
    for annotations in dataset.annotations.values():
        grades.update(annotations.values())
    return {
        "num_queries": len(dataset.queries),
        "num_corpus_items": len(dataset.corpus),
        "num_annotations": grades.total(),
        "grade_counts": dict(grades),
        "num_groups": len(set(build_group_map(dataset).values())),
        "num_unique_image_urls": len(keys["image_url"]),
        "num_image_hashes": len(keys["image_hash"]),
        "duplicate_image_groups": [q for q in keys["image_url"].values() if len(q) > 1],
        "duplicate_hash_groups": [q for q in keys["image_hash"].values() if len(q) > 1],
        "duplicate_query_groups": [q for q in keys["query"].values() if len(q) > 1],
        "near_duplicate_queries": _near_duplicate_queries(keys["query"]),
        "runs": {
            "embedding": _audit_run(dataset, dataset.embedding_run),
            "reranker": _audit_run(dataset, dataset.reranker_run),
        },
    }
