"""Project-defined MIPR partitions. Connected queries stay together."""

from __future__ import annotations

from collections import defaultdict
import math
import random
import unicodedata
from typing import TYPE_CHECKING

from .schemas import SplitAssignment

if TYPE_CHECKING:
    from taobao_mipr.adapters.mipr_loader import MIPRDataset


_DEFAULT_RATIOS = {"train": 0.70, "dev": 0.15, "test": 0.15}


def index_query_keys(dataset: MIPRDataset) -> dict[str, dict[str, list[str]]]:
    """Keep URLs case-sensitive and ignore missing keys, especially absent image hashes."""
    index = {key: defaultdict(list) for key in ("image_url", "image_hash", "query")}
    for qid in sorted(dataset.queries):
        record = dataset.queries[qid]
        text = unicodedata.normalize("NFKC", record.query).casefold()
        text = "".join(
            c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P")
        )
        if text:
            index["query"][text].append(qid)
        if url := record.image_url.strip():
            index["image_url"][url].append(qid)
        if digest := (record.image_hash or "").strip().lower():
            index["image_hash"][digest].append(qid)
    return index


def build_group_map(dataset: MIPRDataset) -> dict[str, str]:
    """Link each shared key to one anchor. The smallest qid names its component."""
    neighbors = defaultdict(list)
    for buckets in index_query_keys(dataset).values():
        for members in buckets.values():
            anchor = members[0]
            for qid in members[1:]:
                neighbors[anchor].append(qid)
                neighbors[qid].append(anchor)

    group_map = {}
    for root in sorted(dataset.queries):
        if root in group_map:
            continue
        pending = [root]
        while pending:
            qid = pending.pop()
            if qid not in group_map:
                group_map[qid] = root
                pending.extend(neighbors[qid])
    return group_map


def make_split(
    dataset: MIPRDataset, ratios: dict[str, float] | None = None, seed: int = 42
) -> SplitAssignment:
    """Assign groups by descending size, matching the target shares as we go."""
    if ratios is None:
        ratios = _DEFAULT_RATIOS
    if (
        ratios.keys() != _DEFAULT_RATIOS.keys()
        or any(not math.isfinite(value) or value < 0 for value in ratios.values())
        or not math.isclose(sum(ratios.values()), 1.0)
    ):
        raise ValueError("Expected non-negative train/dev/test ratios summing to 1")

    group_map = build_group_map(dataset)
    groups = defaultdict(list)
    for qid, group in group_map.items():
        groups[group].append(qid)
    members = list(groups.values())
    random.Random(seed).shuffle(members)
    members.sort(key=len, reverse=True)

    partitions = {name: [] for name in _DEFAULT_RATIOS}
    active = [name for name in partitions if ratios[name] > 0]
    assigned = 0
    for group in members:
        assigned += len(group)
        # Match cumulative shares so large duplicate groups also reach the holdouts.
        target = max(active, key=lambda name: assigned * ratios[name] - len(partitions[name]))
        partitions[target].extend(group)
    return SplitAssignment(**partitions, group_map=group_map)


def assert_no_leakage(dataset: MIPRDataset, split: SplitAssignment) -> dict[str, str]:
    """Validate membership against the current query data, never just a saved map."""
    group_map = build_group_map(dataset)
    seen = set()
    owners = {}
    for name in _DEFAULT_RATIOS:
        for qid in getattr(split, name):
            if qid not in group_map:
                raise ValueError(f"Unknown qid {qid!r} in {name}")
            if qid in seen:
                raise ValueError(f"Duplicate qid {qid!r} in split")
            seen.add(qid)
            group = group_map[qid]
            owner = owners.setdefault(group, name)
            if owner != name:
                raise ValueError(f"Group leakage: {group!r} occurs in {owner} and {name}")
    missing = group_map.keys() - seen
    if missing:
        raise ValueError(f"Missing qids from split: {sorted(missing)[:5]}")
    if split.group_map and split.group_map != group_map:
        raise ValueError("Split group_map does not match dataset")
    return group_map
