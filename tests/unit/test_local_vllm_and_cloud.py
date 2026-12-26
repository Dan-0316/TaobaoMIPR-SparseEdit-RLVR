from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "data/fixtures"
sys.path.insert(0, str(ROOT / "scripts/cloud"))

import train_dr_grpo  # noqa: E402
import train_sft  # noqa: E402
from arena_benchmark import _assert_mode_token_contract  # noqa: E402
from taobao_mipr.adapters.local_vllm import (  # noqa: E402
    LocalVLLMSparseReranker,
    assert_local_vllm_url,
    extract_mode_probs_from_logprobs,
)
from taobao_mipr.adapters.mipr_loader import load_mipr_dataset  # noqa: E402
from taobao_mipr.domain.actions import build_candidate_mapping  # noqa: E402
from taobao_mipr.domain.splits import make_split  # noqa: E402
from taobao_mipr.inference.gating import GatingConfig  # noqa: E402
from taobao_mipr.pipeline.data_builder import (  # noqa: E402
    build_stage1_alite_examples,
    build_stage2_dpo_pairs,
    build_stage2_sft_examples,
    write_jsonl,
)


def _mock_logprobs_for_mode(mode_tok: str, logprobs: dict[str, float]) -> dict:
    return {
        "content": [
            {"token": "<", "logprob": -0.01, "top_logprobs": [{"token": "<", "logprob": -0.01}]},
            {"token": "mode", "logprob": -0.01, "top_logprobs": [{"token": "mode", "logprob": -0.01}]},
            {"token": ">", "logprob": -0.01, "top_logprobs": [{"token": ">", "logprob": -0.01}]},
            {
                "token": mode_tok,
                "logprob": logprobs[mode_tok],
                "top_logprobs": [{"token": k, "logprob": v} for k, v in logprobs.items()],
            },
            {"token": "</mode>", "logprob": -0.01, "top_logprobs": [{"token": "</mode>", "logprob": -0.01}]},
        ]
    }


def test_assert_local_vllm_url_blocks_external_apis() -> None:
    assert assert_local_vllm_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1"
    assert assert_local_vllm_url("http://localhost:8000/v1") == "http://localhost:8000/v1"
    with pytest.raises(ValueError, match="External API host"):
        assert_local_vllm_url("http://192.168.1.50:8000/v1")
    assert assert_local_vllm_url("http://192.168.1.50:8000/v1", allow_private=True) == "http://192.168.1.50:8000/v1"
    for bad in (
        "https://api.openai.com/v1",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "https://api.anthropic.com/v1",
    ):
        with pytest.raises(ValueError, match="External API host"):
            assert_local_vllm_url(bad)


def test_flatten_adapter_files_contract(tmp_path: Path) -> None:
    exported = tmp_path / "exported"
    nested = exported / "stage2_action"
    nested.mkdir(parents=True)
    (nested / "adapter_config.json").write_text("{}", encoding="utf-8")
    (nested / "adapter_model.safetensors").write_bytes(b"weights")
    final_dir = tmp_path / "final_adapter"
    train_sft._flatten_adapter_files(exported, final_dir, "stage2_action")
    assert (final_dir / "adapter_config.json").is_file()
    assert (final_dir / "adapter_model.safetensors").read_bytes() == b"weights"


def test_guided_regex_is_top_level_vllm_payload() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "<mode>K</mode>"}}], "usage": {}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = LocalVLLMSparseReranker(
        "http://127.0.0.1:8000/v1",
        "local",
        guided_regex="<mode>[KLE]</mode>",
        chat_template_kwargs={"enable_thinking": False},
        client=client,
    )
    reranker._post_chat([], temperature=0.0)
    assert seen["guided_regex"] == "<mode>[KLE]</mode>"
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert "extra_body" not in seen


def test_extract_mode_probs_from_logprobs_ignores_think_tokens() -> None:
    choice = {
        "logprobs": {
            "content": [
                {"token": "<think>", "logprob": -0.05, "top_logprobs": []},
                {"token": "E", "logprob": -0.5, "top_logprobs": [{"token": "E", "logprob": -0.5}]},
                {"token": "</think>", "logprob": -0.05, "top_logprobs": []},
                *_mock_logprobs_for_mode("L", {"K": math.log(0.1), "L": math.log(0.75), "E": math.log(0.15)})["content"],
            ]
        }
    }
    probs = extract_mode_probs_from_logprobs(choice)
    assert probs is not None
    assert probs.L == pytest.approx(0.75, abs=1e-4)
    assert probs.E == pytest.approx(0.15, abs=1e-4)
    assert probs.K == pytest.approx(0.10, abs=1e-4)
    assert probs.margin == pytest.approx(0.60, abs=1e-4)


def test_extract_mode_probs_accepts_bpe_branch_token() -> None:
    probs = extract_mode_probs_from_logprobs(
        {
            "logprobs": {
                "content": [
                    {"token": "<", "logprob": -0.1, "top_logprobs": []},
                    {"token": "mode", "logprob": -0.1, "top_logprobs": []},
                    {
                        "token": ">E",
                        "logprob": math.log(0.7),
                        "top_logprobs": [
                            {"token": ">K", "logprob": math.log(0.1)},
                            {"token": ">L", "logprob": math.log(0.2)},
                            {"token": ">E", "logprob": math.log(0.7)},
                        ],
                    },
                ]
            }
        }
    )
    assert probs is not None
    assert probs.E == pytest.approx(0.7, abs=1e-4)


class _ModeTokenizer:
    def __init__(self, sequences: dict[str, list[int]], pieces: dict[int, str]):
        self.sequences = sequences
        self.pieces = pieces

    def encode(self, text: str, add_special_tokens: bool = False):
        return self.sequences[text]

    def decode(self, ids, clean_up_tokenization_spaces: bool = False):
        return "".join(self.pieces[i] for i in ids)


@pytest.mark.parametrize(
    "sequences,pieces,expected",
    [
        (
            {
                "<mode>K</mode>": [1, 2, 3, 6, 7, 8],
                "<mode>L</mode>": [1, 2, 4, 6, 7, 8],
                "<mode>E</mode>": [1, 2, 5, 6, 7, 8],
            },
            {1: "<", 2: "mode", 3: ">K", 4: ">L", 5: ">E", 6: "</", 7: "mode", 8: ">"},
            {"K": ">K", "L": ">L", "E": ">E"},
        ),
        (
            {
                "<mode>K</mode>": [1, 2, 3, 4, 6, 7, 8],
                "<mode>L</mode>": [1, 2, 3, 5, 6, 7, 8],
                "<mode>E</mode>": [1, 2, 3, 9, 6, 7, 8],
            },
            {1: "<", 2: "mode", 3: ">", 4: "K", 5: "L", 6: "</", 7: "mode", 8: ">", 9: "E"},
            {"K": "K", "L": "L", "E": "E"},
        ),
    ],
)
def test_mode_token_contract_accepts_bpe_shapes(sequences, pieces, expected) -> None:
    assert _assert_mode_token_contract(_ModeTokenizer(sequences, pieces)) == expected


def test_local_vllm_single_pass_high_confidence() -> None:
    ds = load_mipr_dataset(FIXTURES, check_manifest=False)
    qid = sorted(ds.queries)[0]
    entry = ds.embedding_run[qid]
    mapping = build_candidate_mapping(entry, top_k=20, shuffle_seed=None)

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        assert body["logprobs"] is True
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "<mode>E</mode><promote>2</promote>"},
                        "logprobs": _mock_logprobs_for_mode("E", {"K": -3.0, "L": -3.0, "E": -0.05}),
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = LocalVLLMSparseReranker(
        "http://127.0.0.1:8000/v1",
        "meta-models/Muse-Glimmer-1.5-30B",
        require_image=False,
        client=client,
    )
    rec = reranker.rerank(ds.queries[qid], entry, mapping, ds.corpus)
    assert calls == 1
    assert rec.valid is True
    assert rec.mode == "E"
    assert rec.k_samples == 1
    assert rec.gating_stage == "single_pass"
    assert rec.ranked[0].did == entry.ranked[1].did


def test_local_vllm_low_confidence_k3_consensus_and_split_demotion() -> None:
    ds = load_mipr_dataset(FIXTURES, check_manifest=False)
    qid = sorted(ds.queries)[0]
    entry = ds.embedding_run[qid]
    mapping = build_candidate_mapping(entry, top_k=20, shuffle_seed=None)

    # Case A: 2/3 agree on promoting index 3 to Top-1 -> k3_consensus
    calls_a = 0

    def handler_consensus(request: httpx.Request) -> httpx.Response:
        nonlocal calls_a
        calls_a += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls_a == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "<mode>E</mode><promote>3</promote>"},
                            "logprobs": _mock_logprobs_for_mode("E", {"K": -1.1, "L": -1.15, "E": -1.05}),
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12},
                },
            )
        assert body["n"] == 2
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "<mode>E</mode><promote>3,4</promote>"}},
                    {"message": {"content": "<mode>E</mode><promote>5</promote>"}},
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 24},
            },
        )

    reranker_a = LocalVLLMSparseReranker(
        "http://127.0.0.1:8000/v1",
        "Qwen/Qwen3.8-27B",
        require_image=False,
        gating_config=GatingConfig(mode_margin_threshold=0.25, enable_two_tier_k3=True),
        client=httpx.Client(transport=httpx.MockTransport(handler_consensus)),
    )
    rec_a = reranker_a.rerank(ds.queries[qid], entry, mapping, ds.corpus)
    assert calls_a == 2
    assert rec_a.k_samples == 3
    assert rec_a.gating_stage == "k3_consensus"
    assert rec_a.ranked[0].did == entry.ranked[2].did

    # Case B: 3 completely different Top-1 votes -> demoted to L (original Top-1 strictly locked)
    calls_b = 0

    def handler_split(request: httpx.Request) -> httpx.Response:
        nonlocal calls_b
        calls_b += 1
        if calls_b == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "<mode>E</mode><promote>2,6</promote>"},
                            "logprobs": _mock_logprobs_for_mode("E", {"K": -1.1, "L": -1.15, "E": -1.05}),
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "<mode>E</mode><promote>3</promote>"}},
                    {"message": {"content": "<mode>E</mode><promote>4</promote>"}},
                ]
            },
        )

    reranker_b = LocalVLLMSparseReranker(
        "http://127.0.0.1:8000/v1",
        "Qwen/Qwen3.8-27B",
        require_image=False,
        client=httpx.Client(transport=httpx.MockTransport(handler_split)),
    )
    rec_b = reranker_b.rerank(ds.queries[qid], entry, mapping, ds.corpus)
    assert calls_b == 2
    assert rec_b.k_samples == 3
    assert rec_b.gating_stage == "k3_demoted_L"
    assert rec_b.mode == "L"
    assert rec_b.ranked[0].did == entry.ranked[0].did


def test_local_vllm_malformed_200_and_rft_sampling() -> None:
    ds = load_mipr_dataset(FIXTURES, check_manifest=False)
    qid = sorted(ds.queries)[0]
    entry = ds.embedding_run[qid]
    mapping = build_candidate_mapping(entry, top_k=20, shuffle_seed=None)

    for bad_payload in (
        {"choices": []},
        {"choices": [{"message": {"content": None}}], "usage": None},
    ):
        reranker = LocalVLLMSparseReranker(
            "http://127.0.0.1:8000/v1",
            "local-model",
            require_image=False,
            client=httpx.Client(transport=httpx.MockTransport(lambda req, p=bad_payload: httpx.Response(200, json=p))),
        )
        rec = reranker.rerank(ds.queries[qid], entry, mapping, ds.corpus)
        assert rec.used_fallback is True
        assert rec.valid is False
        assert rec.ranked == entry.ranked

    # RFT multi-sample path
    def handler_rft(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "<mode>K</mode>"}},
                    {"message": {"content": "<mode>L</mode><promote>3</promote>"}},
                    {"message": {"content": "malformed garbage"}},
                ]
            },
        )

    reranker_rft = LocalVLLMSparseReranker(
        "http://127.0.0.1:8000/v1",
        "local-model",
        require_image=False,
        client=httpx.Client(transport=httpx.MockTransport(handler_rft)),
    )
    cands = reranker_rft.sample_candidates(ds.queries[qid], entry, mapping, ds.corpus, n=3)
    assert len(cands) == 3
    assert cands[0][1].valid is True and cands[0][1].action.mode == "K"
    assert cands[1][1].valid is True and cands[1][1].action.mode == "L"
    assert cands[2][1].valid is False


def test_dr_grpo_advantages_padding_mask_and_stop_conditions() -> None:
    assert train_dr_grpo.compute_dr_grpo_advantages([0.2, 0.2, 0.2, 0.2]) is None
    advs = train_dr_grpo.compute_dr_grpo_advantages([0.4, 0.0, 0.0, 0.0])
    assert advs == pytest.approx([0.3, -0.1, -0.1, -0.1])

    # Padding mask preserves first EOS token and masks subsequent pads even if pad_id == eos_id
    assert train_dr_grpo.completion_valid_mask([10, 11, 2, 2, 2], eos_token_id=2, pad_token_id=2) == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert train_dr_grpo.completion_valid_mask([10, 11, 0, 0], eos_token_id=2, pad_token_id=0) == [
        True,
        True,
        False,
        False,
    ]

    cfg = {
        "stop_max_keep_rate": 0.75,
        "stop_min_edit_rate": 0.05,
        "stop_max_degradation_rate": 8.0,
        "stop_max_nrfr": 35.0,
    }
    assert train_dr_grpo.check_rl_stop_conditions(
        keep_rate=0.30, edit_rate=0.40, degradation_rate=3.0, nrfr=10.0, cfg=cfg
    ) == []
    bad = train_dr_grpo.check_rl_stop_conditions(
        keep_rate=0.85, edit_rate=0.02, degradation_rate=10.0, nrfr=42.0, cfg=cfg
    )
    assert len(bad) == 4


def test_cloud_scripts_dry_run_and_guardrails(tmp_path: Path) -> None:
    ds = load_mipr_dataset(FIXTURES, check_manifest=False)
    split = make_split(ds, seed=42)
    split_path = tmp_path / "split.json"
    split_path.write_text(split.model_dump_json(indent=2), encoding="utf-8")

    s1_rows = build_stage1_alite_examples(ds, split, partition="train", seed=42)
    s2_rows = build_stage2_sft_examples(ds, split, partition="train", seed=42)
    dpo_rows = build_stage2_dpo_pairs(ds, split, partition="train", seed=42)
    s1_path = tmp_path / "s1.jsonl"
    s2_path = tmp_path / "s2.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    write_jsonl(s1_rows, s1_path)
    write_jsonl(s2_rows, s2_path)
    write_jsonl(dpo_rows, dpo_path)

    cfg = yaml.safe_load((ROOT / "configs/post_train.yaml").read_text(encoding="utf-8"))
    cfg["data_dir"] = str(FIXTURES)
    cfg["images_dir"] = str(tmp_path / "images")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # 1. arena_benchmark.py --dry-run
    r_arena = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/arena_benchmark.py"),
            "--config",
            str(cfg_path),
            "--split-json",
            str(split_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    arena_out = json.loads(r_arena.stdout)
    assert arena_out["dry_run"] is True
    assert {c["name"] for c in arena_out["candidates"]} == {"muse_glimmer_30b", "qwen3_8_27b"}

    # 2. train_sft.py --dry-run (Stage 1 & Stage 2)
    for stage, jpath in (("stage1_alite", s1_path), ("stage2_sft", s2_path)):
        r_sft = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/cloud/train_sft.py"),
                "--config",
                str(cfg_path),
                "--stage",
                stage,
                "--train-jsonl",
                str(jpath),
                "--split-json",
                str(split_path),
                "--output-dir",
                str(tmp_path / f"out_{stage}"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(r_sft.stdout)["dry_run"] is True

    # 3. Split leakage & raw 16-hex did leakage must both be rejected by train_sft.py
    leaked_row = dict(s2_rows[0])
    leaked_row["qid"] = split.dev[0]
    leaked_path = tmp_path / "leaked_s2.jsonl"
    write_jsonl([leaked_row], leaked_path)
    r_leak = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_sft.py"),
            "--config",
            str(cfg_path),
            "--stage",
            "stage2_sft",
            "--train-jsonl",
            str(leaked_path),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_leak"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_leak.returncode != 0
    assert "Split leakage" in r_leak.stderr

    did_row = json.loads(json.dumps(s2_rows[0]))
    did_row["messages"][-1]["content"] = "<mode>E</mode> 0123456789abcdef"
    did_path = tmp_path / "did_s2.jsonl"
    write_jsonl([did_row], did_path)
    r_did = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_sft.py"),
            "--config",
            str(cfg_path),
            "--stage",
            "stage2_sft",
            "--train-jsonl",
            str(did_path),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_did"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_did.returncode != 0
    assert "Raw 16-hex did leaked" in r_did.stderr

    # 4. train_dpo.py --dry-run (pass + leakage fail)
    fake_sft = tmp_path / "fake_sft"
    fake_sft.mkdir()
    (fake_sft / "adapter_manifest.json").write_text("{}\n", encoding="utf-8")
    r_dpo = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_dpo.py"),
            "--config",
            str(cfg_path),
            "--sft-adapter",
            str(fake_sft),
            "--dpo-jsonl",
            str(dpo_path),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_dpo"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_dpo.stdout)["use_disable_adapter_ref"] is True

    # 5. train_dr_grpo.py --dry-run
    r_rl = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_dr_grpo.py"),
            "--config",
            str(cfg_path),
            "--init-adapter",
            str(tmp_path / "fake_dpo"),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_rl"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rl_out = json.loads(r_rl.stdout)
    assert rl_out["fixed_length_norm"] == 32
    assert rl_out["group_size"] == 4

    # 6. run_eval_vllm.py --dry-run (pass + external API reject + RFT on test reject)
    r_eval = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/run_eval_vllm.py"),
            "--config",
            str(cfg_path),
            "--split-json",
            str(split_path),
            "--partition",
            "dev",
            "--out-jsonl",
            str(tmp_path / "eval.jsonl"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_eval.stdout)["dry_run"] is True

    r_ext = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/run_eval_vllm.py"),
            "--config",
            str(cfg_path),
            "--split-json",
            str(split_path),
            "--base-url",
            "https://api.openai.com/v1",
            "--out-jsonl",
            str(tmp_path / "eval_ext.jsonl"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_ext.returncode != 0
    assert "External API host" in r_ext.stderr

    r_rft_bad = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/run_eval_vllm.py"),
            "--config",
            str(cfg_path),
            "--split-json",
            str(split_path),
            "--partition",
            "test",
            "--rft-samples",
            "4",
            "--out-jsonl",
            str(tmp_path / "rft_bad.jsonl"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_rft_bad.returncode != 0


def test_render_chat_prompt_disables_native_thinking_channels() -> None:
    from common import render_chat_prompt

    class _FakeProcessor:
        def __init__(self, template: str, output: str):
            self.chat_template = template
            self.output = output
            self.last_kwargs: dict = {}

        def apply_chat_template(self, messages, **kwargs):
            self.last_kwargs = kwargs
            return self.output

    qwen = _FakeProcessor("{%- if enable_thinking is defined %}", "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    out_q = render_chat_prompt(qwen, [{"role": "user", "content": "hi"}], add_generation_prompt=True)
    assert qwen.last_kwargs["enable_thinking"] is False
    assert out_q.endswith("</think>\n\n")

    muse = _FakeProcessor(
        "{%- set reasoning_effort_map = {'low': 8} -%}<|start|>assistant to=",
        "<|start|>assistant",
    )
    out_m = render_chat_prompt(muse, [{"role": "user", "content": "hi"}], add_generation_prompt=True)
    assert muse.last_kwargs["reasoning_effort"] == "low"
    assert out_m == "<|start|>assistant to=user<|message|>"

    out_m_full = render_chat_prompt(muse, [{"role": "user", "content": "hi"}], add_generation_prompt=False)
    assert out_m_full == "<|start|>assistant"

    generic = _FakeProcessor("{{ messages }}", "USER: hi\nASSISTANT:")
    out_g = render_chat_prompt(generic, [{"role": "user", "content": "hi"}], add_generation_prompt=True)
    assert "enable_thinking" not in generic.last_kwargs
    assert "reasoning_effort" not in generic.last_kwargs
    assert out_g == "USER: hi\nASSISTANT:"


def test_export_stage1_merged_base_guards(tmp_path: Path) -> None:
    import export_stage1_merged_base as exp

    base = tmp_path / "base"
    base.mkdir()
    adapter = tmp_path / "stage1" / "final_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    sha = exp._sha256_adapter_dir(adapter)
    (adapter / "adapter_manifest.json").write_text(
        json.dumps(
            {
                "adapter_name": "stage1_alite",
                "stage": "stage1_alite",
                "base_model": str(base),
                "qlora_4bit": False,
                "sha256": sha,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="conflicts with --base-model"):
        exp._assert_disjoint_output_dir(base, str(base), adapter)
    with pytest.raises(ValueError, match="conflicts with --stage1-adapter"):
        exp._assert_disjoint_output_dir(adapter, str(base), adapter)
    exp._assert_disjoint_output_dir(tmp_path / "merged", str(base), adapter)

    meta = exp._validate_stage1_adapter_manifest(adapter, str(base))
    assert meta["sha256"] == sha

    # Tampered weights must fail sha256 verification
    (adapter / "adapter_model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        exp._validate_stage1_adapter_manifest(adapter, str(base))

    # QLoRA adapter must be rejected
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_manifest.json").write_text(
        json.dumps(
            {
                "adapter_name": "stage1_alite",
                "stage": "stage1_alite",
                "base_model": str(base),
                "qlora_4bit": True,
                "sha256": sha,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="4-bit QLoRA"):
        exp._validate_stage1_adapter_manifest(adapter, str(base))


def test_multimodal_sft_collator_single_pass_and_masking(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from PIL import Image

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (32, 32), (120, 40, 200)).save(img_dir / "q1.jpg")

    class _FakeTok:
        chat_template = ""

        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(c) for c in text]

    class _FakeProc:
        def __init__(self) -> None:
            self.tokenizer = _FakeTok()
            self.chat_template = ""
            self.call_count = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            parts = [f"{m['role']}:{m['content']}" for m in messages]
            out = "|".join(parts)
            return out + "|assistant:" if add_generation_prompt else out

        def __call__(self, text, images, padding=True, truncation=False, add_special_tokens=True, return_tensors="pt"):
            self.call_count += 1
            assert add_special_tokens is False
            assert len(images) == len(text)
            seqs = [[ord(c) for c in t] for t in text]
            max_l = max(len(s) for s in seqs)
            ids = [s + [0] * (max_l - len(s)) for s in seqs]
            mask = [[1] * len(s) + [0] * (max_l - len(s)) for s in seqs]
            return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

    proc = _FakeProc()
    collator = train_sft.MultimodalSFTCollator(
        proc, images_dir=img_dir, max_image_side=768, max_len=512, allow_think=False
    )
    rows = [
        {"qid": "1", "image_url": "q1.jpg", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<mode>K</mode>"}]},
        {"qid": "2", "image_url": "q1.jpg", "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "<mode>E</mode><promote>2</promote>"}]},
    ]
    batch = collator(rows)
    assert proc.call_count == 1  # single-pass image preprocessing only!
    for i, row in enumerate(rows):
        suffix_ids = [ord(c) for c in row["messages"][-1]["content"]]
        supervised = [int(x) for x in batch["labels"][i].tolist() if x != -100]
        assert supervised == suffix_ids


def test_lazy_vision_dpo_collator_hydrates_on_call(tmp_path: Path) -> None:
    import train_dpo
    from PIL import Image

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (64, 32), (10, 20, 30)).save(img_dir / "d1.jpg")
    seen: list[dict] = []

    def _base_collator(examples):
        seen.extend(examples)
        return {"ok": True}

    collator = train_dpo.LazyVisionDPOCollator(_base_collator, images_dir=img_dir, max_image_side=32)
    out = collator([{"prompt": "p", "chosen": "c", "rejected": "r", "images": ["d1.jpg"]}])
    assert out == {"ok": True}
    assert len(seen) == 1
    assert isinstance(seen[0]["images"][0], Image.Image)
    assert max(seen[0]["images"][0].size) == 32


def test_dr_grpo_repeat_vision_kwargs_handles_packed_and_batched() -> None:
    torch = pytest.importorskip("torch")
    vk = {
        "pixel_values": torch.randn(10, 8),
        "image_grid_thw": torch.tensor([[1, 2, 5]]),
    }
    rep = train_dr_grpo._repeat_vision_kwargs(vk, 4)
    assert tuple(rep["pixel_values"].shape) == (40, 8)
    assert tuple(rep["image_grid_thw"].shape) == (4, 3)


def test_schulman_k3_kl_nonnegative_and_zero_grad_at_identity() -> None:
    torch = pytest.importorskip("torch")
    ref_lp = torch.tensor([[-1.2, -0.5, -2.0]])
    pol_lp = ref_lp.clone().detach().requires_grad_(True)
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    kl_zero = train_dr_grpo.compute_schulman_k3_kl(pol_lp, ref_lp, mask, 32.0)
    assert float(kl_zero.item()) == pytest.approx(0.0, abs=1e-7)
    kl_zero.backward()
    assert torch.allclose(pol_lp.grad, torch.zeros_like(pol_lp.grad), atol=1e-7)

    # Shifted policy must yield strictly positive KL
    pol_shifted = (ref_lp + 0.5).detach().requires_grad_(True)
    kl_pos = train_dr_grpo.compute_schulman_k3_kl(pol_shifted, ref_lp, mask, 32.0)
    assert float(kl_pos.item()) > 0.0


def test_run_eval_vllm_dry_run_concurrency_validation(tmp_path: Path) -> None:
    ds = load_mipr_dataset(FIXTURES, check_manifest=False)
    split = make_split(ds, seed=42)
    split_path = tmp_path / "split.json"
    split_path.write_text(split.model_dump_json(indent=2), encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs/post_train.yaml").read_text(encoding="utf-8"))
    cfg["data_dir"] = str(FIXTURES)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    ok = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/run_eval_vllm.py"),
            "--config",
            str(cfg_path),
            "--split-json",
            str(split_path),
            "--partition",
            "dev",
            "--concurrency",
            "12",
            "--out-jsonl",
            str(tmp_path / "eval.jsonl"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(ok.stdout)
    assert payload["concurrency"] == 12
    assert payload["warmup_calls"] == 3

    bad = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/run_eval_vllm.py"),
            "--config",
            str(cfg_path),
            "--split-json",
            str(split_path),
            "--partition",
            "dev",
            "--concurrency",
            "0",
            "--out-jsonl",
            str(tmp_path / "eval_bad.jsonl"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0


def test_select_best_rft_candidate_anchor_vs_hard_query() -> None:
    import run_eval_vllm
    from taobao_mipr.domain.actions import execute_action
    from taobao_mipr.domain.schemas import RankedItem, RankingEntry
    from taobao_mipr.evaluation.reward import RewardConfig

    entry = RankingEntry(
        qid="q_test",
        ranked=[
            RankedItem(did="d1", score=1.0),
            RankedItem(did="d2", score=0.9),
            RankedItem(did="d3", score=0.8),
        ],
    )
    mapping = build_candidate_mapping(entry, top_k=3, shuffle_seed=None)
    treecate = {"d1": "c1", "d2": "c1", "d3": "c1"}
    cfg = RewardConfig(top_k=3, eval_k=3)

    ex_keep = execute_action("<mode>K</mode>", entry, mapping, top_k=3)
    ex_promote2 = execute_action("<mode>E</mode><promote>2</promote>", entry, mapping, top_k=3)

    # Hard query (orig Top-1 is N2, d2 is L1): lazy K (reward=0.0) MUST be rejected; positive edit accepted.
    hard_grades = {"d1": "N2", "d2": "L1", "d3": "N3"}
    assert (
        run_eval_vllm.select_best_rft_candidate(
            [("<mode>K</mode>", ex_keep)], entry=entry, grades=hard_grades, treecate=treecate, reward_cfg=cfg
        )
        is None
    )
    best_hard = run_eval_vllm.select_best_rft_candidate(
        [("<mode>K</mode>", ex_keep), ("<mode>E</mode><promote>2</promote>", ex_promote2)],
        entry=entry,
        grades=hard_grades,
        treecate=treecate,
        reward_cfg=cfg,
    )
    assert best_hard is not None
    assert best_hard[0] > 0.0
    assert best_hard[1] == "<mode>E</mode><promote>2</promote>"

    # Anchor query (orig Top-1 is L1): safe K (reward=0.0) MUST be retained.
    anchor_grades = {"d1": "L1", "d2": "N2", "d3": "N3"}
    best_anchor = run_eval_vllm.select_best_rft_candidate(
        [("<mode>K</mode>", ex_keep)], entry=entry, grades=anchor_grades, treecate=treecate, reward_cfg=cfg
    )
    assert best_anchor is not None
    assert best_anchor[0] == pytest.approx(0.0, abs=1e-9)
    assert best_anchor[1] == "<mode>K</mode>"


def test_rft_init_adapter_and_sota_dpo_dry_run_contracts(tmp_path: Path) -> None:
    ds = load_mipr_dataset(FIXTURES, check_manifest=False)
    split = make_split(ds, seed=42)
    split_path = tmp_path / "split.json"
    split_path.write_text(split.model_dump_json(indent=2), encoding="utf-8")

    s2_rows = build_stage2_sft_examples(ds, split, partition="train", seed=42)
    dpo_rows = build_stage2_dpo_pairs(ds, split, partition="train", seed=42)
    s2_path = tmp_path / "s2.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    write_jsonl(s2_rows, s2_path)
    write_jsonl(dpo_rows, dpo_path)

    cfg = yaml.safe_load((ROOT / "configs/post_train_h800_bf16.yaml").read_text(encoding="utf-8"))
    cfg["data_dir"] = str(FIXTURES)
    cfg["images_dir"] = str(tmp_path / "images")
    cfg_path = tmp_path / "cfg_h800.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    fake_s2 = tmp_path / "stage2_adapter"
    fake_s2.mkdir()
    (fake_s2 / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    (fake_s2 / "adapter_manifest.json").write_text("{}\n", encoding="utf-8")

    # 1. RFT --init-adapter dry-run uses rft_lr & rft_epochs
    r_rft = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_sft.py"),
            "--config",
            str(cfg_path),
            "--stage",
            "rft",
            "--init-adapter",
            str(fake_s2),
            "--train-jsonl",
            str(s2_path),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_rft"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rft_out = json.loads(r_rft.stdout)
    assert rft_out["learning_rate"] == pytest.approx(3.0e-5)
    assert rft_out["num_train_epochs"] == pytest.approx(1.0)
    assert rft_out["warmup_steps"] == 10
    assert rft_out["lr_scheduler_type"] == "cosine"
    assert rft_out["init_adapter"] == str(fake_s2)

    # 2. --init-adapter + --stage1-adapter must fail
    r_conflict = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_sft.py"),
            "--config",
            str(cfg_path),
            "--stage",
            "rft",
            "--init-adapter",
            str(fake_s2),
            "--stage1-adapter",
            str(fake_s2),
            "--train-jsonl",
            str(s2_path),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_conflict"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_conflict.returncode != 0
    assert "mutually exclusive" in r_conflict.stderr

    # 3. DPO SOTA fields surfaced in dry-run
    r_dpo = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_dpo.py"),
            "--config",
            str(cfg_path),
            "--sft-adapter",
            str(fake_s2),
            "--dpo-jsonl",
            str(dpo_path),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_dpo"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dpo_out = json.loads(r_dpo.stdout)
    assert dpo_out["loss_type"] == ["sigmoid", "sft"]
    assert dpo_out["loss_weights"] == [1.0, 0.1]
    assert dpo_out["ld_alpha"] == pytest.approx(0.5)
    assert dpo_out["warmup_steps"] == 20
    assert dpo_out["lr_scheduler_type"] == "cosine"


def test_dr_grpo_warmup_cosine_schedule() -> None:
    fn = train_dr_grpo.build_warmup_cosine_lr_lambda(
        base_lr=1.5e-5, min_lr=1.5e-6, warmup_updates=5, max_updates=64
    )
    assert fn(0) == pytest.approx(0.2, abs=1e-6)
    assert fn(4) == pytest.approx(1.0, abs=1e-6)
    assert fn(5) == pytest.approx(1.0, abs=1e-6)
    assert fn(64) == pytest.approx(0.1, abs=1e-6)
    assert 0.1 < fn(34) < 1.0


def test_dr_grpo_schulman_k3_kl_casts_bf16_to_fp32() -> None:
    torch = pytest.importorskip("torch")
    ref_lp = torch.tensor([[-1.2, -0.5]], dtype=torch.bfloat16)
    pol_lp = torch.tensor([[-0.9, -0.5]], dtype=torch.bfloat16)
    mask = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    kl = train_dr_grpo.compute_schulman_k3_kl(pol_lp, ref_lp, mask, 32.0)
    assert kl.dtype == torch.float32
    assert float(kl.item()) > 0.0


def test_dr_grpo_v2_balanced_anchors_no_hard_cap(tmp_path: Path) -> None:
    ds = load_mipr_dataset(FIXTURES, check_manifest=False)
    split = make_split(ds, seed=42)
    anchors, hard = train_dr_grpo.split_rl_anchor_hard_pools(ds, split, seed=42)
    assert len(anchors) + len(hard) == len(split.train)
    # Requesting 0.70 anchor ratio must NOT silently cap below 0.70 when anchors < hard.
    qids_70 = train_dr_grpo.select_rl_curriculum_qids(ds, split, anchor_ratio=0.70, seed=42)
    if anchors and hard:
        actual_ratio = sum(
            ds.annotations[q].get(ds.embedding_run[q].ranked[0].did) == "L1" for q in qids_70
        ) / len(qids_70)
        assert actual_ratio >= 0.55

    # Dry-run on Stage 4 v2 config confirms exact 50:50 target & tuned hyperparams
    split_path = tmp_path / "split.json"
    split_path.write_text(split.model_dump_json(indent=2), encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs/post_train_h800_dr_grpo_v2.yaml").read_text(encoding="utf-8"))
    cfg["data_dir"] = str(FIXTURES)
    cfg_path = tmp_path / "cfg_v2.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/cloud/train_dr_grpo.py"),
            "--config",
            str(cfg_path),
            "--init-adapter",
            str(tmp_path / "fake_rft"),
            "--split-json",
            str(split_path),
            "--output-dir",
            str(tmp_path / "out_v2"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    assert out["balanced_grad_anchors"] is True
    assert out["target_anchors_per_update"] == 2
    assert out["safety_penalty"] == pytest.approx(-0.55)
    assert out["kl_coef"] == pytest.approx(0.08)
    assert out["learning_rate"] == pytest.approx(8.0e-6)
    assert out["max_updates"] == 48
