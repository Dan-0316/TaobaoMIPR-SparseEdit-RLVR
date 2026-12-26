"""Pure local open-source vLLM adapter for 3-mode sparse reranking and two-tier early stopping.

Deliberately rejects external commercial API endpoints (e.g. OpenAI / Gemini cloud hosts)
to guarantee this repository remains a 100% open-source post-training system.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import time
from typing import Mapping
from urllib.parse import urlparse

import httpx

from taobao_mipr.domain.actions import execute_action
from taobao_mipr.domain.schemas import (
    ActionExecution,
    CandidateMapping,
    ImageCondition,
    InferenceRecord,
    ModeProbs,
    ProductRecord,
    QueryRecord,
    RankingEntry,
)
from taobao_mipr.inference.gating import (
    DEFAULT_GATING_CONFIG,
    GatingConfig,
    decide_single_pass,
    normalize_mode_probs,
    resolve_k3_consensus,
)
from taobao_mipr.pipeline.prompts import DEFAULT_MAX_IMAGE_SIDE, build_stage2_messages

_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0", "mock.local"}


def assert_local_vllm_url(base_url: str, *, allow_private: bool = False) -> str:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    private_host = host.startswith(("10.", "172.", "192.168."))
    if host not in _ALLOWED_LOCAL_HOSTS and not (allow_private and private_host):
        raise ValueError(
            f"External API host {host!r} is forbidden in pure open-source mode. "
            "Use a local open-source vLLM server (e.g. http://127.0.0.1:8000/v1)."
        )
    return base_url.rstrip("/")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_local_model_ids(base_url: str, *, timeout_sec: float = 10.0) -> list[str]:
    """Read model identifiers from the local vLLM OpenAI-compatible endpoint."""
    url = f"{assert_local_vllm_url(base_url)}/models"
    response = httpx.get(url, timeout=timeout_sec)
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ValueError("Local vLLM /v1/models response has no data list")
    return [str(row["id"]) for row in data if isinstance(row, dict) and row.get("id")]


def extract_mode_probs_from_logprobs(choice: dict) -> ModeProbs | None:
    """Extract normalized (P(K), P(L), P(E)) at the exact 1-token `<mode>` position.

    Walks token logprobs to locate the token immediately following `<mode>` (or matching K/L/E).
    """
    lp_block = choice.get("logprobs")
    if not isinstance(lp_block, dict):
        return None
    content = lp_block.get("content")
    if not isinstance(content, list) or not content:
        return None

    seen_mode_prefix = ""

    def normalize_mode_token(token: str) -> str | None:
        stripped = token.strip()
        if stripped in ("K", "L", "E"):
            return stripped
        if stripped in (">K", ">L", ">E"):
            return stripped[-1]
        return None

    def at_mode_branch(prefix: str) -> bool:
        return prefix.endswith("<mode>") or prefix.endswith("<mode")

    for step in content:
        if not isinstance(step, dict):
            continue
        tok = str(step.get("token", ""))
        normalized = normalize_mode_token(tok)
        if at_mode_branch(seen_mode_prefix) and normalized is not None:
            top_lps = step.get("top_logprobs")
            raw_map: dict[str, float] = {}
            if isinstance(top_lps, list):
                for entry in top_lps:
                    if not isinstance(entry, dict):
                        continue
                    t = normalize_mode_token(str(entry.get("token", "")))
                    if t is not None and t not in raw_map:
                        raw_map[t] = float(entry.get("logprob", -1e9))
            if normalized not in raw_map and "logprob" in step and step["logprob"] is not None:
                raw_map[normalized] = float(step["logprob"])
            if raw_map:
                return normalize_mode_probs(raw_map)
        seen_mode_prefix += tok

    return None


class LocalVLLMSparseReranker:
    """Local open-source vLLM client supporting 1-token mode logprobs and shared-prefix K=3 review."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        *,
        images_dir: Path | None = None,
        require_image: bool = True,
        allow_think: bool = False,
        max_think_tokens: int = 64,
        candidate_images_top_k: int = 0,
        max_image_side: int | None = DEFAULT_MAX_IMAGE_SIDE,
        temperature_pass1: float = 0.0,
        temperature_k3: float = 0.6,
        max_tokens: int = 48,
        timeout_sec: float = 90.0,
        lora_name: str | None = None,
        guided_regex: str | None = None,
        chat_template_kwargs: dict | None = None,
        gating_config: GatingConfig = DEFAULT_GATING_CONFIG,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = assert_local_vllm_url(base_url)
        self.model_name = model_name
        self.images_dir = images_dir
        self.require_image = require_image
        self.allow_think = allow_think
        self.max_think_tokens = max_think_tokens
        self.candidate_images_top_k = candidate_images_top_k
        self.max_image_side = max_image_side
        self.temperature_pass1 = temperature_pass1
        self.temperature_k3 = temperature_k3
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.lora_name = lora_name
        self.guided_regex = guided_regex
        self.chat_template_kwargs = dict(chat_template_kwargs) if chat_template_kwargs else None
        self.gating_config = gating_config
        self._client = client

    def _post_chat(
        self,
        messages: list[dict],
        *,
        temperature: float,
        n: int = 1,
        want_logprobs: bool = False,
    ) -> tuple[list[dict], int, int, float]:
        payload: dict = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "n": n,
            "stop": ["\n\n"],
        }
        if self.lora_name:
            payload["model"] = self.lora_name
        if self.guided_regex:
            payload["guided_regex"] = self.guided_regex
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        if want_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5

        start = time.perf_counter()
        own_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_sec)
        try:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if not isinstance(data, dict):
                raise ValueError("Non-dict JSON from local vLLM")
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("Empty choices from local vLLM")
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            return choices, ptok, ctok, elapsed_ms
        finally:
            if own_client:
                client.close()

    def rerank(
        self,
        query: QueryRecord,
        entry: RankingEntry,
        mapping: CandidateMapping,
        corpus: Mapping[str, ProductRecord],
        *,
        image_condition: ImageCondition = "normal",
        mismatch_image_url: str | None = None,
    ) -> InferenceRecord:
        messages = build_stage2_messages(
            query=query,
            entry_head=entry.ranked[: mapping.top_k],
            mapping=mapping,
            corpus=corpus,
            allow_think=self.allow_think,
            images_dir=self.images_dir,
            require_image=self.require_image,
            image_condition=image_condition,
            mismatch_image_url=mismatch_image_url,
            candidate_images_top_k=self.candidate_images_top_k,
            max_image_side=self.max_image_side,
            for_openai_api=True,
        )

        total_ms = 0.0
        total_ptok = 0
        total_ctok = 0

        try:
            choices1, p1, c1, ms1 = self._post_chat(
                messages, temperature=self.temperature_pass1, n=1, want_logprobs=True
            )
            total_ms += ms1
            total_ptok += p1
            total_ctok += c1
            msg = choices1[0].get("message") if isinstance(choices1[0], dict) else None
            raw1 = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(raw1, str):
                raise ValueError("Null or non-string message content from local vLLM")
            probs = extract_mode_probs_from_logprobs(choices1[0])
            logprob_error = probs is None
            if probs is None:
                # Conservative neutral probs if server omitted logprobs -> triggers K=3 when enabled.
                probs = ModeProbs(K=1 / 3, L=1 / 3, E=1 / 3, margin=0.0)
        except Exception as exc:
            return InferenceRecord(
                qid=query.qid,
                raw_output="",
                mode=None,
                valid=False,
                used_fallback=True,
                error_reason=f"http_or_schema_error:{exc}",
                ranked=list(entry.ranked),
                k_samples=1,
                gating_stage="fallback",
                latency_ms=total_ms,
                prompt_tokens=total_ptok,
                completion_tokens=total_ctok,
                image_condition=image_condition,
                mapping_seed=mapping.shuffle_seed,
            )

        exec1 = execute_action(
            raw1,
            entry,
            mapping,
            top_k=mapping.top_k,
            allow_think=self.allow_think,
            max_think_tokens=self.max_think_tokens,
        )
        needs_k3, released_exec, stage = decide_single_pass(
            exec1, probs, entry, mapping, config=self.gating_config
        )
        if not needs_k3:
            return InferenceRecord(
                qid=query.qid,
                raw_output=raw1,
                mode=released_exec.action.mode if released_exec.action else None,
                valid=released_exec.valid,
                used_fallback=released_exec.used_fallback,
                error_reason=released_exec.error_reason or ("logprobs_missing" if logprob_error else None),
                ranked=released_exec.ranked,
                mode_probs=probs,
                k_samples=1,
                gating_stage=stage,
                latency_ms=total_ms,
                prompt_tokens=total_ptok,
                completion_tokens=total_ctok,
                image_condition=image_condition,
                mapping_seed=mapping.shuffle_seed,
            )

        # Tier 2: shared-prefix KV cache 2 extra samples (total K=3)
        samples: list[ActionExecution] = [exec1]
        raw_texts: list[str] = [raw1]
        try:
            extra_choices, p2, c2, ms2 = self._post_chat(
                messages, temperature=self.temperature_k3, n=2, want_logprobs=False
            )
            total_ms += ms2
            total_ptok += p2
            total_ctok += c2
            for ch in extra_choices[:2]:
                m_obj = ch.get("message") if isinstance(ch, dict) else None
                txt = m_obj.get("content") if isinstance(m_obj, dict) and isinstance(m_obj.get("content"), str) else ""
                raw_texts.append(txt)
                samples.append(
                    execute_action(
                        txt,
                        entry,
                        mapping,
                        top_k=mapping.top_k,
                        allow_think=self.allow_think,
                        max_think_tokens=self.max_think_tokens,
                    )
                )
        except Exception:
            # If extra sampling fails, fall back conservatively to K
            return InferenceRecord(
                qid=query.qid,
                raw_output=raw1,
                mode=None,
                valid=False,
                used_fallback=True,
                error_reason="k3_extra_sampling_failed",
                ranked=list(entry.ranked),
                mode_probs=probs,
                k_samples=len(samples),
                gating_stage="fallback",
                latency_ms=total_ms,
                prompt_tokens=total_ptok,
                completion_tokens=total_ctok,
                image_condition=image_condition,
                mapping_seed=mapping.shuffle_seed,
            )

        final_exec, k3_stage = resolve_k3_consensus(
            samples, entry, mapping, majority_min=self.gating_config.k3_majority_min
        )
        return InferenceRecord(
            qid=query.qid,
            raw_output=" ||| ".join(raw_texts),
            mode=final_exec.action.mode if final_exec.action else None,
            valid=final_exec.valid,
            used_fallback=final_exec.used_fallback,
            error_reason=final_exec.error_reason or ("logprobs_missing" if logprob_error else None),
            ranked=final_exec.ranked,
            mode_probs=probs,
            k_samples=len(samples),
            gating_stage=k3_stage,
            latency_ms=total_ms,
            prompt_tokens=total_ptok,
            completion_tokens=total_ctok,
            image_condition=image_condition,
            mapping_seed=mapping.shuffle_seed,
        )

    def sample_candidates(
        self,
        query: QueryRecord,
        entry: RankingEntry,
        mapping: CandidateMapping,
        corpus: Mapping[str, ProductRecord],
        *,
        n: int = 4,
        temperature: float = 0.7,
    ) -> list[tuple[str, ActionExecution]]:
        """Sample N candidate sparse actions for offline RFT rejection sampling."""
        messages = build_stage2_messages(
            query=query,
            entry_head=entry.ranked[: mapping.top_k],
            mapping=mapping,
            corpus=corpus,
            allow_think=self.allow_think,
            images_dir=self.images_dir,
            require_image=self.require_image,
            candidate_images_top_k=self.candidate_images_top_k,
            max_image_side=self.max_image_side,
            for_openai_api=True,
        )
        choices, _, _, _ = self._post_chat(messages, temperature=temperature, n=n, want_logprobs=False)
        out: list[tuple[str, ActionExecution]] = []
        for ch in choices:
            m_obj = ch.get("message") if isinstance(ch, dict) else None
            txt = m_obj.get("content") if isinstance(m_obj, dict) and isinstance(m_obj.get("content"), str) else ""
            ex = execute_action(
                txt,
                entry,
                mapping,
                top_k=mapping.top_k,
                allow_think=self.allow_think,
                max_think_tokens=self.max_think_tokens,
            )
            out.append((txt, ex))
        return out
