from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

Grade = Literal["L1", "L2", "N1", "N2", "N3"]
ActionMode = Literal["K", "L", "E"]
ImageCondition = Literal["normal", "blank", "blur", "mismatch"]
GatingStage = Literal[
    "single_pass",
    "k3_consensus",
    "k3_demoted_L",
    "k3_demoted_K",
    "fallback",
]

RELEVANT_GAINS: dict[str, int] = {"L1": 2, "L2": 1}
ALL_GRADES: tuple[str, ...] = ("L1", "L2", "N1", "N2", "N3")


class QueryRecord(BaseModel):
    qid: str
    query: str
    image_url: str
    image_hash: str | None = None


class ProductRecord(BaseModel):
    item_id: str
    title: str
    pict_url: str
    treecate_full_path: str


class RankedItem(BaseModel):
    did: str
    score: float


class RankingEntry(BaseModel):
    qid: str
    ranked: list[RankedItem]


class SplitAssignment(BaseModel):
    train: list[str]
    dev: list[str]
    test: list[str]
    group_map: dict[str, str] = Field(default_factory=dict)


class CandidateMapping(BaseModel):
    """Bijection between randomized local short indices (1..K) and real product IDs."""

    qid: str
    top_k: int = 20
    shuffle_seed: int | None = None
    display_to_did: dict[int, str]
    did_to_display: dict[str, int]
    did_to_base_rank: dict[str, int]
    top1_did: str
    top1_display_idx: int


class SparseAction(BaseModel):
    """Hard-bound 3-mode sparse reranking action with 1-token mode tags (K / L / E)."""

    mode: ActionMode
    promote: list[int] = Field(default_factory=list)
    demote: list[int] = Field(default_factory=list)
    think: str | None = None


class ActionExecution(BaseModel):
    qid: str
    valid: bool
    error_reason: str | None = None
    action: SparseAction | None = None
    ranked: list[RankedItem]
    used_fallback: bool = False
    promoted_dids: list[str] = Field(default_factory=list)
    demoted_dids: list[str] = Field(default_factory=list)
    num_edits: int = 0
    displacement: int = 0


class RewardBreakdown(BaseModel):
    total: float
    tier: Literal["invalid", "safety_violation", "safe"]
    safety_violations: list[str] = Field(default_factory=list)
    delta_ndcg_norm: float = 0.0
    delta_scr_norm: float = 0.0
    delta_q: float = 0.0
    edit_cost: float = 0.0
    oracle_ndcg10_pool: float = 0.0
    oracle_scr10_pool: float = 0.0


class ModeProbs(BaseModel):
    """Normalized probability over the 3 dedicated 1-token mode tags."""

    K: float
    L: float
    E: float
    margin: float


class InferenceRecord(BaseModel):
    qid: str
    raw_output: str
    mode: ActionMode | None = None
    valid: bool
    used_fallback: bool
    error_reason: str | None = None
    ranked: list[RankedItem]
    mode_probs: ModeProbs | None = None
    k_samples: int = 1
    gating_stage: GatingStage = "single_pass"
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    image_condition: ImageCondition = "normal"
    mapping_seed: int | None = None
