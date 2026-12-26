"""Hard-bound 3-mode sparse reranking protocol, short-index permutation mapping,
and deterministic executor.

Modes use equal-length 1-token tags:
  - K: KEEP (original Top-K unchanged; no promote/demote allowed)
  - L: LOCK_TOP1_EDIT (physically locks base_rank==1 at slot 1; edits ranks 2..K only)
  - E: EDIT (must actually change rank 1; edits ranks 1..K)

Causal think invariant:
  When `allow_think=True`, `<think>...</think>` MUST strictly precede `<mode>`.
"""

from __future__ import annotations

from collections.abc import Callable
import random
import re

from taobao_mipr.domain.schemas import (
    ActionExecution,
    ActionMode,
    CandidateMapping,
    RankedItem,
    RankingEntry,
    SparseAction,
)

MAX_PROMOTE_DEFAULT = 5
MAX_DEMOTE_DEFAULT = 3
MAX_THINK_TOKENS_DEFAULT = 64

_FULL_RE = re.compile(
    r"^\s*"
    r"(?:<think>(?P<think>.*?)</think>\s*)?"
    r"<mode>(?P<mode>[KLE])</mode>"
    r"(?:\s*<promote>(?P<promote>[^<]*)</promote>)?"
    r"(?:\s*<demote>(?P<demote>[^<]*)</demote>)?"
    r"\s*$",
    flags=re.DOTALL,
)
_HEX_DID_RE = re.compile(r"\b[0-9a-f]{16}\b")


def build_candidate_mapping(
    entry: RankingEntry,
    *,
    top_k: int = 20,
    shuffle_seed: int | None = None,
) -> CandidateMapping:
    """Build local 1..K display indices for `entry.ranked[:top_k]`.

    When `shuffle_seed is None`, display indices match `base_rank` (1..K).
    When `shuffle_seed` is provided, presentation order is deterministically
    permuted and renumbered 1..K while recording each candidate's true `base_rank`.
    """
    head = list(entry.ranked[:top_k])
    if not head:
        raise ValueError(f"Empty candidate list for qid={entry.qid}")
    did_to_base_rank = {item.did: rank for rank, item in enumerate(head, start=1)}
    order = list(head)
    if shuffle_seed is not None:
        rng = random.Random(f"{entry.qid}:{shuffle_seed}:{top_k}")
        rng.shuffle(order)

    display_to_did = {idx: item.did for idx, item in enumerate(order, start=1)}
    did_to_display = {item.did: idx for idx, item in enumerate(order, start=1)}
    top1_did = head[0].did
    return CandidateMapping(
        qid=entry.qid,
        top_k=len(head),
        shuffle_seed=shuffle_seed,
        display_to_did=display_to_did,
        did_to_display=did_to_display,
        did_to_base_rank=did_to_base_rank,
        top1_did=top1_did,
        top1_display_idx=did_to_display[top1_did],
    )


def format_action(action: SparseAction) -> str:
    """Serialize a SparseAction into its canonical tag format."""
    parts: list[str] = []
    if action.think is not None:
        parts.append(f"<think>{action.think.strip()}</think>")
    body = f"<mode>{action.mode}</mode>"
    if action.promote:
        body += f"<promote>{','.join(str(i) for i in action.promote)}</promote>"
    if action.demote:
        body += f"<demote>{','.join(str(i) for i in action.demote)}</demote>"
    parts.append(body)
    return "\n".join(parts)


def _estimate_tokens(text: str) -> int:
    # Conservative Chinese/ASCII token estimator when no HF tokenizer is attached.
    cjk = sum("\u4e00" <= ch <= "\u9fff" for ch in text)
    ascii_words = len(re.findall(r"[A-Za-z0-9_]+", text))
    punct = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    return cjk + ascii_words + (punct + 1) // 2


def _parse_int_list(raw: str | None) -> tuple[list[int] | None, str | None]:
    if raw is None or not raw.strip():
        return [], None
    tokens = [tok.strip() for tok in raw.split(",")]
    out: list[int] = []
    for tok in tokens:
        if not tok or not re.fullmatch(r"\d+", tok):
            return None, f"non_integer_index:{tok!r}"
        out.append(int(tok))
    return out, None


def parse_action(
    raw_text: str,
    *,
    allow_think: bool = False,
    max_think_tokens: int = MAX_THINK_TOKENS_DEFAULT,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[SparseAction | None, str | None]:
    """Strictly parse raw model output into a SparseAction.

    Rejects:
    - `<think>` appearing when `allow_think=False`
    - `<think>` appearing after `<mode>` or unclosed/duplicated tags
    - `<think>` exceeding `max_think_tokens` or leaking raw 16-hex product IDs
    - non-integer indices or trailing/leading garbage
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_output"

    text = raw_text.strip()
    if "<think>" in text and "<mode>" in text and text.find("<think>") > text.find("<mode>"):
        return None, "think_after_mode_causal_violation"
    if text.count("<mode>") != 1 or text.count("</mode>") != 1:
        return None, "malformed_mode_tag"

    match = _FULL_RE.match(text)
    if not match:
        return None, "schema_mismatch"

    think = match.group("think")
    if think is not None:
        if not allow_think:
            return None, "think_disallowed"
        if "<think>" in think or "</think>" in think:
            return None, "nested_think_tag"
        if _HEX_DID_RE.search(think):
            return None, "raw_did_leak_in_think"
        counter = token_counter or _estimate_tokens
        if counter(think) > max_think_tokens:
            return None, "think_budget_exceeded"
        think = think.strip()

    promote, err = _parse_int_list(match.group("promote"))
    if err is not None or promote is None:
        return None, f"invalid_promote:{err}"
    demote, err = _parse_int_list(match.group("demote"))
    if err is not None or demote is None:
        return None, f"invalid_demote:{err}"

    mode: ActionMode = match.group("mode")  # type: ignore[assignment]
    return SparseAction(mode=mode, promote=promote, demote=demote, think=think), None


def project_to_lock_action(
    action: SparseAction,
    mapping: CandidateMapping,
    *,
    max_promote: int = MAX_PROMOTE_DEFAULT,
    max_demote: int = MAX_DEMOTE_DEFAULT,
) -> SparseAction | None:
    """Deterministically project an E/L action into a valid L action by stripping orig Top-1.

    Returns None when stripping orig Top-1 leaves no valid edit (caller should fall back to K).
    """
    if action.mode == "K":
        return None
    top1_idx = mapping.top1_display_idx
    promote = [i for i in action.promote if i != top1_idx and 1 <= i <= mapping.top_k]
    demote = [i for i in action.demote if i != top1_idx and 1 <= i <= mapping.top_k]
    # Deduplicate while preserving order and enforce disjointness.
    promote = list(dict.fromkeys(promote))[:max_promote]
    promote_set = set(promote)
    demote = [i for i in dict.fromkeys(demote) if i not in promote_set][:max_demote]
    if not promote and not demote:
        return None
    return SparseAction(mode="L", promote=promote, demote=demote, think=None)


def execute_action(
    raw_or_action: str | SparseAction,
    entry: RankingEntry,
    mapping: CandidateMapping,
    *,
    top_k: int = 20,
    max_promote: int = MAX_PROMOTE_DEFAULT,
    max_demote: int = MAX_DEMOTE_DEFAULT,
    allow_think: bool = False,
    max_think_tokens: int = MAX_THINK_TOKENS_DEFAULT,
    token_counter: Callable[[str], int] | None = None,
) -> ActionExecution:
    """Validate and apply a 3-mode sparse reranking action deterministically.

    Any format, range, duplication, overlap, cap, or mode-binding violation returns
    `valid=False, used_fallback=True` with the exact untouched original ranking.
    """
    head = list(entry.ranked[:top_k])
    tail = list(entry.ranked[top_k:])
    if len(head) != mapping.top_k or mapping.qid != entry.qid:
        raise ValueError(f"Mapping mismatch for qid={entry.qid}")

    def _fail(reason: str, parsed: SparseAction | None = None) -> ActionExecution:
        return ActionExecution(
            qid=entry.qid,
            valid=False,
            error_reason=reason,
            action=parsed,
            ranked=list(entry.ranked),
            used_fallback=True,
        )

    if isinstance(raw_or_action, str):
        action, err = parse_action(
            raw_or_action,
            allow_think=allow_think,
            max_think_tokens=max_think_tokens,
            token_counter=token_counter,
        )
        if err is not None or action is None:
            return _fail(err or "parse_error")
    else:
        action = raw_or_action
        if action.think is not None and not allow_think:
            return _fail("think_disallowed", action)

    if len(action.promote) > max_promote:
        return _fail("promote_cap_exceeded", action)
    if len(action.demote) > max_demote:
        return _fail("demote_cap_exceeded", action)
    if len(set(action.promote)) != len(action.promote):
        return _fail("duplicate_promote_index", action)
    if len(set(action.demote)) != len(action.demote):
        return _fail("duplicate_demote_index", action)
    if set(action.promote) & set(action.demote):
        return _fail("overlapping_promote_demote", action)
    if any(not (1 <= idx <= mapping.top_k) for idx in action.promote + action.demote):
        return _fail("index_out_of_bounds", action)

    if action.mode == "K":
        if action.promote or action.demote:
            return _fail("keep_with_edits", action)
        return ActionExecution(
            qid=entry.qid,
            valid=True,
            action=action,
            ranked=list(entry.ranked),
            used_fallback=False,
        )

    if not action.promote and not action.demote:
        return _fail("empty_edit_action", action)

    head_by_did = {item.did: item for item in head}
    promo_dids = [mapping.display_to_did[idx] for idx in action.promote]
    demo_dids = [mapping.display_to_did[idx] for idx in action.demote]
    promo_set = set(promo_dids)
    demo_set = set(demo_dids)

    if action.mode == "L":
        # Hard binding: L strictly forbids referencing original Top-1 (base_rank == 1).
        if mapping.top1_display_idx in action.promote or mapping.top1_display_idx in action.demote:
            return _fail("lock_touched_top1", action)
        orig_top1 = head[0]
        rest = head[1:]
        promoted_items = [head_by_did[d] for d in promo_dids]
        demoted_items = [head_by_did[d] for d in demo_dids]
        middle_items = [it for it in rest if it.did not in promo_set and it.did not in demo_set]
        new_head_items = [orig_top1] + promoted_items + middle_items + demoted_items
    else:
        # Mode E: edits ranks 1..K and MUST actually replace original Top-1.
        promoted_items = [head_by_did[d] for d in promo_dids]
        demoted_items = [head_by_did[d] for d in demo_dids]
        middle_items = [it for it in head if it.did not in promo_set and it.did not in demo_set]
        new_head_items = promoted_items + middle_items + demoted_items
        if new_head_items[0].did == mapping.top1_did:
            return _fail("edit_did_not_change_top1", action)

    # Monotonic synthetic head scores strictly above tail_max; evaluation uses list order.
    tail_max = max((item.score for item in tail), default=0.0)
    n_head = len(new_head_items)
    scored_head = [
        RankedItem(did=item.did, score=round(tail_max + 1.0 + (n_head - idx) / max(n_head, 1), 6))
        for idx, item in enumerate(new_head_items)
    ]
    displacement = sum(
        abs((new_pos + 1) - mapping.did_to_base_rank[item.did])
        for new_pos, item in enumerate(new_head_items)
    )
    return ActionExecution(
        qid=entry.qid,
        valid=True,
        action=action,
        ranked=scored_head + tail,
        used_fallback=False,
        promoted_dids=promo_dids,
        demoted_dids=demo_dids,
        num_edits=len(promo_dids) + len(demo_dids),
        displacement=displacement,
    )
