"""Two-switch post-training data reconstruction strictly isolated by leak-free split.

Default invariants (Part 2 consensus):
  1. Stage 2 sparse-action environment uses ONLY real Embedding Top-20 (no fake out-of-pool
     injections, no random full shuffles of the underlying base ranking, no mismatched training images).
  2. All 16-hex raw `did`s are hidden behind randomized local short indices 1..20 (with `base_rank`
     retained); `UNK` is never treated as negative; legacy templated fake `intent` is removed.
  3. All 2,466 `split.train` queries are retained (preserving the 47% orig Top-1=L1 safety anchors).
  4. Data layer stores verifiable canonical actions cleanly without hard-locking `<think>`.

Two enabled switches:
  - Switch 1 (A-lite): out-of-Top-20 minimal contrastive 2..4-item packs from 447k annotations
    (unlocking 7,072 out-of-pool L1 and 7,576 out-of-pool N1 items) for Stage 1 warmup ONLY.
  - Switch 2 (Counterfactual DPO pairs): 1..2 margin-filtered chosen/rejected local action pairs
    per query on real Embedding Top-20 for LoRA-DPO / RFT.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import random

from taobao_mipr.adapters.mipr_loader import MIPRDataset
from taobao_mipr.domain.actions import (
    MAX_DEMOTE_DEFAULT,
    MAX_PROMOTE_DEFAULT,
    build_candidate_mapping,
    execute_action,
    format_action,
)
from taobao_mipr.domain.schemas import (
    CandidateMapping,
    ProductRecord,
    RankingEntry,
    RewardBreakdown,
    SparseAction,
    SplitAssignment,
)
from taobao_mipr.domain.splits import assert_no_leakage
from taobao_mipr.evaluation.reward import DEFAULT_REWARD_CONFIG, RewardConfig, compute_reward
from taobao_mipr.pipeline.prompts import (
    STAGE1_SYSTEM_PROMPT,
    build_alite_user_text,
    build_stage2_messages,
    resolve_query_image_path,
)


def _sorted_qids(qids: list[str]) -> list[str]:
    return sorted(qids, key=lambda x: (int(x) if x.isdigit() else 10**9, x))


def _format_alite_target(best: list[int], n1: list[int], n2: list[int]) -> str:
    return (
        f"<best>{','.join(str(i) for i in sorted(best))}</best>"
        f"<n1>{','.join(str(i) for i in sorted(n1))}</n1>"
        f"<n2>{','.join(str(i) for i in sorted(n2))}</n2>"
    )


def _eval_action(
    action: SparseAction,
    entry: RankingEntry,
    mapping: CandidateMapping,
    grades: Mapping[str, str],
    treecate: Mapping[str, str],
    reward_cfg: RewardConfig,
) -> RewardBreakdown:
    ex = execute_action(action, entry, mapping, top_k=mapping.top_k, allow_think=False)
    return compute_reward(ex, entry, grades, treecate, config=reward_cfg)


def _greedy_optimize_mode(
    mode: str,
    entry: RankingEntry,
    mapping: CandidateMapping,
    grades: Mapping[str, str],
    treecate: Mapping[str, str],
    reward_cfg: RewardConfig,
    *,
    max_promote: int = MAX_PROMOTE_DEFAULT,
    max_demote: int = MAX_DEMOTE_DEFAULT,
) -> tuple[SparseAction | None, RewardBreakdown | None]:
    """Stepwise greedy search for the highest-reward sparse action under mode L or E."""
    head = entry.ranked[: mapping.top_k]
    start_pos = 1 if mode == "L" else 0

    # Candidate promote pool: judged L1 and L2 items in allowed positions.
    l1_cands = [item.did for item in head[start_pos:] if grades.get(item.did) == "L1"]
    l2_cands = [item.did for item in head[start_pos:] if grades.get(item.did) == "L2"]
    promo_pool = [mapping.did_to_display[d] for d in l1_cands + l2_cands]

    # Candidate demote pool: judged N1/N2/N3 items currently sitting inside Top-10 (never UNK!).
    bad_prio = {"N1": 0, "N2": 1, "N3": 2}
    demote_dids = sorted(
        [item.did for item in head[start_pos:10] if grades.get(item.did) in bad_prio],
        key=lambda d: (bad_prio[grades[d]], mapping.did_to_base_rank[d]),
    )
    demo_pool = [mapping.did_to_display[d] for d in demote_dids]

    if mode == "L":
        promo_pool = [i for i in promo_pool if i != mapping.top1_display_idx]
        demo_pool = [i for i in demo_pool if i != mapping.top1_display_idx]

    promote: list[int] = []
    demote: list[int] = []
    best_action: SparseAction | None = None
    best_rb: RewardBreakdown | None = None

    # For mode E, seed with the single best first move that legally changes rank 1.
    if mode == "E":
        seed_best: tuple[float, list[int], list[int], RewardBreakdown] | None = None
        for idx in promo_pool:
            if idx == mapping.top1_display_idx:
                continue
            cand = SparseAction(mode="E", promote=[idx], demote=[])
            rb = _eval_action(cand, entry, mapping, grades, treecate, reward_cfg)
            if rb.tier == "safe" and (seed_best is None or rb.total > seed_best[0]):
                seed_best = (rb.total, [idx], [], rb)
        if mapping.top1_display_idx in demo_pool:
            cand = SparseAction(mode="E", promote=[], demote=[mapping.top1_display_idx])
            rb = _eval_action(cand, entry, mapping, grades, treecate, reward_cfg)
            if rb.tier == "safe" and (seed_best is None or rb.total > seed_best[0]):
                seed_best = (rb.total, [], [mapping.top1_display_idx], rb)
        if seed_best is None:
            return None, None
        _, promote, demote, best_rb = seed_best
        best_action = SparseAction(mode="E", promote=list(promote), demote=list(demote))

    # Iteratively add whichever single promote or demote strictly improves reward.
    while len(promote) < max_promote or len(demote) < max_demote:
        used = set(promote) | set(demote)
        cur_score = best_rb.total if best_rb is not None else -1e9
        best_step: tuple[float, list[int], list[int], RewardBreakdown] | None = None

        if len(promote) < max_promote:
            for idx in promo_pool:
                if idx in used:
                    continue
                cand_p = promote + [idx]
                cand = SparseAction(mode=mode, promote=cand_p, demote=list(demote))  # type: ignore[arg-type]
                rb = _eval_action(cand, entry, mapping, grades, treecate, reward_cfg)
                if rb.tier == "safe" and rb.total > cur_score + 1e-9:
                    if best_step is None or rb.total > best_step[0]:
                        best_step = (rb.total, cand_p, list(demote), rb)

        if len(demote) < max_demote:
            for idx in demo_pool:
                if idx in used:
                    continue
                cand_d = demote + [idx]
                cand = SparseAction(mode=mode, promote=list(promote), demote=cand_d)  # type: ignore[arg-type]
                rb = _eval_action(cand, entry, mapping, grades, treecate, reward_cfg)
                if rb.tier == "safe" and rb.total > cur_score + 1e-9:
                    if best_step is None or rb.total > best_step[0]:
                        best_step = (rb.total, list(promote), cand_d, rb)

        if best_step is None:
            break
        _, promote, demote, best_rb = best_step
        best_action = SparseAction(mode=mode, promote=list(promote), demote=list(demote))  # type: ignore[arg-type]

    return best_action, best_rb


def solve_oracle_sparse_action(
    entry: RankingEntry,
    mapping: CandidateMapping,
    grades: Mapping[str, str],
    treecate: Mapping[str, str],
    *,
    reward_cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
    max_promote: int = MAX_PROMOTE_DEFAULT,
    max_demote: int = MAX_DEMOTE_DEFAULT,
) -> tuple[SparseAction, RewardBreakdown]:
    """Deterministically pick the highest-reward valid 3-mode sparse action (K / L / E)."""
    keep_action = SparseAction(mode="K")
    keep_rb = _eval_action(keep_action, entry, mapping, grades, treecate, reward_cfg)
    best_action, best_rb = keep_action, keep_rb

    for mode in ("L", "E"):
        cand_a, cand_rb = _greedy_optimize_mode(
            mode,
            entry,
            mapping,
            grades,
            treecate,
            reward_cfg,
            max_promote=max_promote,
            max_demote=max_demote,
        )
        if cand_a is not None and cand_rb is not None and cand_rb.total > best_rb.total + 1e-9:
            best_action, best_rb = cand_a, cand_rb

    return best_action, best_rb


def build_stage1_alite_examples(
    dataset: MIPRDataset,
    split: SplitAssignment,
    *,
    partition: str = "train",
    top_k: int = 20,
    max_packs_per_query: int = 2,
    seed: int = 42,
    images_dir: Path | None = None,
    require_image: bool = False,
) -> list[dict]:
    """Switch 1: Build out-of-Top-20 minimal contrastive 2..4-item packs from 447k annotations.

    Unlocks out-of-pool L1/N1/N2 labels without ever injecting fake items into Top-20 lists.
    """
    if partition not in ("train", "dev"):
        raise ValueError(f"Stage 1 A-lite only supports train/dev, got {partition!r}")
    group_map = assert_no_leakage(dataset, split)
    qids = _sorted_qids(getattr(split, partition))
    rng = random.Random(seed)
    examples: list[dict] = []

    for qid in qids:
        query = dataset.queries[qid]
        entry = dataset.embedding_run[qid]
        grades = dataset.annotations.get(qid, {})
        if not grades:
            continue

        resolved_image: str | None = None
        if images_dir is not None:
            found = resolve_query_image_path(images_dir, query.image_url)
            if found is None and require_image:
                raise FileNotFoundError(f"Missing image {query.image_url!r} under {images_dir}")
            resolved_image = str(found) if found else None

        top20_dids = {item.did for item in entry.ranked[:top_k]}
        # Prioritize out-of-Top-20 annotations; rank closer-to-boundary (21..50) ahead of distant ones.
        rank50 = {item.did: r for r, item in enumerate(entry.ranked, start=1)}

        def _by_grade(g: str) -> tuple[list[str], list[str]]:
            out_pool = [
                d for d, gr in grades.items() if gr == g and d in dataset.corpus and d not in top20_dids
            ]
            in_pool = [
                d for d, gr in grades.items() if gr == g and d in dataset.corpus and d in top20_dids
            ]
            out_pool.sort(key=lambda d: (rank50.get(d, 999), d))
            in_pool.sort(key=lambda d: (rank50.get(d, 999), d))
            return out_pool, in_pool

        l1_out, l1_in = _by_grade("L1")
        n1_out, n1_in = _by_grade("N1")
        n2_out, n2_in = _by_grade("N2")
        l1_all = l1_out + l1_in
        n1_all = n1_out + n1_in
        n2_all = n2_out + n2_in
        if not l1_all or (not n1_all and not n2_all):
            continue

        packs: list[tuple[str, list[str]]] = []

        # Pack 1: Minimal same-leaf / same-root (L1, N1) constraint-violation pack
        if n1_all:
            chosen_pair: tuple[str, str] | None = None
            # Prefer exact same leaf category with at least one item outside Top-20.
            for l1d in l1_all:
                l1_leaf = dataset.corpus[l1d].treecate_full_path
                for n1d in n1_all:
                    if dataset.corpus[n1d].treecate_full_path == l1_leaf and (
                        l1d not in top20_dids or n1d not in top20_dids
                    ):
                        chosen_pair = (l1d, n1d)
                        break
                if chosen_pair:
                    break
            if chosen_pair is None:
                for l1d in l1_all:
                    l1_root = dataset.corpus[l1d].treecate_full_path.split("-")[0]
                    for n1d in n1_all:
                        if dataset.corpus[n1d].treecate_full_path.split("-")[0] == l1_root:
                            chosen_pair = (l1d, n1d)
                            break
                    if chosen_pair:
                        break
            if chosen_pair is None:
                # A-lite is an outside-pool warmup. Prefer an outside item in
                # either grade rather than silently turning this into a Top-20
                # duplicate pack.
                outside_l1 = l1_out[0] if l1_out else l1_all[0]
                outside_n1 = n1_out[0] if n1_out else n1_all[0]
                chosen_pair = (outside_l1, outside_n1)

            pack_dids = [chosen_pair[0], chosen_pair[1]]
            extra_n1 = [d for d in n1_all if d not in pack_dids]
            if extra_n1:
                pack_dids.append(extra_n1[0])
            extra_n2 = [d for d in n2_all if d not in pack_dids]
            if extra_n2 and len(pack_dids) < 4:
                pack_dids.append(extra_n2[0])
            packs.append(("minimal_l1_n1", pack_dids[:4]))

        # Pack 2: Subject-vs-Tool (L1, N2) trap pack prioritizing outside-Top-20 items
        if len(packs) < max_packs_per_query and n2_all:
            used_first = set(packs[0][1]) if packs else set()
            l1_pick = next((d for d in l1_out if d not in used_first), None) or l1_all[0]
            n2_picks = [d for d in n2_out if d not in used_first][:2]
            if not n2_picks:
                n2_picks = [d for d in n2_all if d not in used_first][:2] or n2_all[:1]
            pack_dids = [l1_pick] + n2_picks
            extra_l1 = [d for d in l1_all if d not in pack_dids]
            if extra_l1 and len(pack_dids) < 4:
                pack_dids.append(extra_l1[0])
            elif n1_all:
                extra_n1 = [d for d in n1_all if d not in pack_dids]
                if extra_n1 and len(pack_dids) < 4:
                    pack_dids.append(extra_n1[0])
            if len(pack_dids) >= 2:
                packs.append(("contrastive_l1_n2", pack_dids[:4]))

        # Never emit a pure in-pool pack under the A-lite pool_source. This
        # keeps Stage 1 semantically separate from the real Top-20 action task.
        packs = [
            (pack_type, pack_dids)
            for pack_type, pack_dids in packs
            if any(did not in top20_dids for did in pack_dids)
        ]

        for pack_idx, (pack_type, pack_dids) in enumerate(packs[:max_packs_per_query]):
            shuffled = list(pack_dids)
            rng.shuffle(shuffled)
            pack_items: list[tuple[int, ProductRecord]] = [
                (i, dataset.corpus[d]) for i, d in enumerate(shuffled, start=1)
            ]
            best_idx = [i for i, d in enumerate(shuffled, start=1) if grades[d] == "L1"]
            n1_idx = [i for i, d in enumerate(shuffled, start=1) if grades[d] == "N1"]
            n2_idx = [i for i, d in enumerate(shuffled, start=1) if grades[d] == "N2"]
            out_of_pool_count = sum(d not in top20_dids for d in shuffled)

            user_text = build_alite_user_text(query, pack_items)
            assistant_text = _format_alite_target(best_idx, n1_idx, n2_idx)
            examples.append(
                {
                    "example_id": f"alite_{qid}_{pack_idx}",
                    "qid": qid,
                    "group_id": group_map[qid],
                    "partition": partition,
                    "pool_source": "out_of_top20_alite",
                    "pack_type": pack_type,
                    "num_items": len(shuffled),
                    "out_of_top20_items": out_of_pool_count,
                    "image_url": query.image_url,
                    "image_path": resolved_image,
                    "item_dids": shuffled,
                    "target_best": best_idx,
                    "target_n1": n1_idx,
                    "target_n2": n2_idx,
                    "messages": [
                        {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": resolved_image or query.image_url},
                                {"type": "text", "text": user_text},
                            ],
                        },
                        {"role": "assistant", "content": assistant_text},
                    ],
                }
            )

    return examples


def build_stage2_sft_examples(
    dataset: MIPRDataset,
    split: SplitAssignment,
    *,
    partition: str = "train",
    top_k: int = 20,
    seed: int = 42,
    randomize_indices: bool = True,
    reward_cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
    images_dir: Path | None = None,
    require_image: bool = False,
    candidate_images_top_k: int = 0,
) -> list[dict]:
    """Build Stage 2 real Embedding Top-20 3-mode sparse rerank SFT examples.

    Retains ALL queries in the partition (all 2,466 train queries, preserving the 47%
    orig Top-1=L1 safety anchors). Never hard-locks `<think>` in the data layer.
    """
    if partition not in ("train", "dev"):
        raise ValueError(f"Stage 2 SFT only supports train/dev, got {partition!r}")
    group_map = assert_no_leakage(dataset, split)
    treecate = dataset.treecate
    qids = _sorted_qids(getattr(split, partition))
    examples: list[dict] = []

    for qid in qids:
        query = dataset.queries[qid]
        entry = dataset.embedding_run[qid]
        grades = dataset.annotations[qid]
        shuffle_seed = seed if randomize_indices else None
        mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=shuffle_seed)
        action, rb = solve_oracle_sparse_action(
            entry, mapping, grades, treecate, reward_cfg=reward_cfg
        )
        assistant_text = format_action(action)
        messages = build_stage2_messages(
            query=query,
            entry_head=entry.ranked[:top_k],
            mapping=mapping,
            corpus=dataset.corpus,
            allow_think=False,
            images_dir=images_dir,
            require_image=require_image,
            candidate_images_top_k=candidate_images_top_k,
            for_openai_api=False,
        )
        messages.append({"role": "assistant", "content": assistant_text})

        base_top1_grade = grades.get(entry.ranked[0].did, "UNK")
        examples.append(
            {
                "example_id": f"sft_{qid}",
                "qid": qid,
                "group_id": group_map[qid],
                "partition": partition,
                "pool_source": "real_embedding_top20",
                "image_url": query.image_url,
                "base_top1_grade": base_top1_grade,
                "mapping": mapping.model_dump(),
                "action": action.model_dump(),
                "oracle_reward": round(rb.total, 6),
                "messages": messages,
            }
        )

    return examples


def build_stage2_dpo_pairs(
    dataset: MIPRDataset,
    split: SplitAssignment,
    *,
    partition: str = "train",
    top_k: int = 20,
    max_pairs_per_query: int = 2,
    min_reward_margin: float = 0.08,
    seed: int = 42,
    randomize_indices: bool = True,
    reward_cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
    images_dir: Path | None = None,
    require_image: bool = False,
    candidate_images_top_k: int = 0,
) -> list[dict]:
    """Switch 2: Build 1..2 margin-filtered chosen/rejected counterfactual action pairs on Top-20."""
    if partition not in ("train", "dev"):
        raise ValueError(f"Stage 2 DPO only supports train/dev, got {partition!r}")
    group_map = assert_no_leakage(dataset, split)
    treecate = dataset.treecate
    qids = _sorted_qids(getattr(split, partition))
    pairs: list[dict] = []

    for qid in qids:
        query = dataset.queries[qid]
        entry = dataset.embedding_run[qid]
        grades = dataset.annotations[qid]
        shuffle_seed = seed if randomize_indices else None
        mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=shuffle_seed)
        chosen, chosen_rb = solve_oracle_sparse_action(
            entry, mapping, grades, treecate, reward_cfg=reward_cfg
        )
        head = entry.ranked[:top_k]
        base_top1_grade = grades.get(head[0].did)

        candidates: list[tuple[str, SparseAction]] = []

        # 1. Anti-degradation counterfactual when base Top-1 is already L1
        if base_top1_grade == "L1":
            bad_dids = [
                it.did for it in head[1:] if grades.get(it.did) in ("N2", "N1", "N3")
            ]
            if bad_dids:
                bad_idx = mapping.did_to_display[bad_dids[0]]
                candidates.append(
                    (
                        "anti_degradation",
                        SparseAction(
                            mode="E", promote=[bad_idx], demote=[mapping.top1_display_idx]
                        ),
                    )
                )

        # 2. Anti-passivity counterfactual when chosen rescues Top-1 or improves back ranks
        if chosen.mode in ("E", "L"):
            candidates.append((f"anti_passive_{chosen.mode}_vs_K", SparseAction(mode="K")))

        # 3. Anti-N1-Top3 counterfactual when an N1 sits in ranks 4..20
        n1_outside_top3 = [
            it.did for it in head[3:] if grades.get(it.did) == "N1"
        ]
        if n1_outside_top3:
            n1_idx = mapping.did_to_display[n1_outside_top3[0]]
            candidates.append(
                ("anti_n1_top3", SparseAction(mode="L", promote=[n1_idx], demote=[]))
            )

        # 4. Wrong-target E counterfactual (promotes N2/N3 to Top-1 instead of L1)
        if base_top1_grade != "L1":
            wrong_dids = [
                it.did for it in head[1:] if grades.get(it.did) in ("N2", "N1", "N3")
            ]
            if wrong_dids:
                wrong_idx = mapping.did_to_display[wrong_dids[0]]
                candidates.append(
                    ("wrong_edit_target", SparseAction(mode="E", promote=[wrong_idx], demote=[]))
                )

        prompt_messages = build_stage2_messages(
            query=query,
            entry_head=head,
            mapping=mapping,
            corpus=dataset.corpus,
            allow_think=False,
            images_dir=images_dir,
            require_image=require_image,
            candidate_images_top_k=candidate_images_top_k,
            for_openai_api=False,
        )
        chosen_text = format_action(chosen)
        seen_rejected: set[str] = set()
        emitted = 0

        for pair_type, rej_action in candidates:
            if emitted >= max_pairs_per_query:
                break
            rej_text = format_action(rej_action)
            if rej_text == chosen_text or rej_text in seen_rejected:
                continue
            rej_rb = _eval_action(rej_action, entry, mapping, grades, treecate, reward_cfg)
            margin = chosen_rb.total - rej_rb.total
            if margin < min_reward_margin:
                continue
            seen_rejected.add(rej_text)
            pairs.append(
                {
                    "pair_id": f"dpo_{qid}_{emitted}",
                    "qid": qid,
                    "group_id": group_map[qid],
                    "partition": partition,
                    "pool_source": "real_embedding_top20",
                    "pair_type": pair_type,
                    "image_url": query.image_url,
                    "base_top1_grade": base_top1_grade or "UNK",
                    "mapping": mapping.model_dump(),
                    "prompt_messages": prompt_messages,
                    "chosen": chosen_text,
                    "rejected": rej_text,
                    "chosen_mode": chosen.mode,
                    "rejected_mode": rej_action.mode,
                    "chosen_reward": round(chosen_rb.total, 6),
                    "rejected_reward": round(rej_rb.total, 6),
                    "reward_margin": round(margin, 6),
                }
            )
            emitted += 1

    return pairs


def write_jsonl(rows: list[dict], out_path: Path | str) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return target
