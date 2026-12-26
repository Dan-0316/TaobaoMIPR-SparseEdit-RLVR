"""Cloud GPU training Phase 2: Lightweight Online Dr.GRPO + Zero-Variance Group Filtering.

Part 4 consensus:
  - Runs strictly AFTER the offline SFT -> RFT -> LoRA-DPO loop is verified stable.
  - Dr.GRPO removes reward std division AND per-response length averaging (fixed constant divisor),
    eliminating length-asymmetry collapse between 1-token `K` and 20-token `E`.
  - Group size G=4; discards zero-variance groups where all 4 completions share the same reward.
  - Retains 20%-30% KEEP/LOCK safety anchor queries in every batch.
  - Monitors collapse (KEEP rate / EDIT rate), degradation rate, and NRFR with auto-rollback.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile

import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/cloud"))

from common import (
    acquire_cloud_lease,
    assert_approved_gpu,
    build_qlora_bnb_config,
    extra_pretrained_kwargs,
    load_split_and_dataset,
    release_cloud_lease,
    render_chat_prompt,
    resolve_cfg_path,
    select_attn_implementation,
    sha256_path,
    write_heartbeat,
    write_run_meta,
)
from taobao_mipr.domain.actions import build_candidate_mapping, execute_action
from taobao_mipr.evaluation.reward import RewardConfig, compute_reward
from taobao_mipr.pipeline.prompts import (
    DEFAULT_MAX_IMAGE_SIDE,
    build_stage2_messages,
    load_query_image_pil,
)


def completion_valid_mask(
    target_ids: list[int],
    *,
    eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None,
    pad_token_id: int | None,
) -> list[bool]:
    """Mask out right-padded tokens from batched G-sample generation (keep up to first EOS/EOT)."""
    if eos_token_id is None:
        eos_ids: set[int] = set()
    elif isinstance(eos_token_id, int):
        eos_ids = {eos_token_id}
    else:
        eos_ids = {int(x) for x in eos_token_id}
    mask: list[bool] = []
    ended = False
    for tid in target_ids:
        if ended:
            mask.append(False)
            continue
        if pad_token_id is not None and pad_token_id not in eos_ids and tid == pad_token_id:
            ended = True
            mask.append(False)
            continue
        mask.append(True)
        if tid in eos_ids:
            ended = True
    return mask


def compute_dr_grpo_advantages(rewards: list[float], *, filter_zero_variance: bool = True) -> list[float] | None:
    """Dr.GRPO group advantages: `A_i = r_i - mean(r)` (NO std division -> unbiased across difficulty).

    Returns None when `filter_zero_variance=True` and all rewards in the group are identical.
    """
    if not rewards:
        return None
    if filter_zero_variance and max(rewards) - min(rewards) < 1e-8:
        return None
    mean_r = sum(rewards) / len(rewards)
    return [r - mean_r for r in rewards]


def split_rl_anchor_hard_pools(dataset, split, *, seed: int = 42) -> tuple[list[str], list[str]]:
    """Partition train split into shuffled orig Top-1=L1 safety anchors and non-L1 hard queries."""
    hard: list[str] = []
    anchors: list[str] = []
    for qid in sorted(split.train):
        top1_did = dataset.embedding_run[qid].ranked[0].did
        top1_g = dataset.annotations[qid].get(top1_did)
        if top1_g == "L1":
            anchors.append(qid)
        else:
            hard.append(qid)
    rng = random.Random(seed)
    rng.shuffle(hard)
    rng.shuffle(anchors)
    return anchors, hard


def select_rl_curriculum_qids(dataset, split, *, anchor_ratio: float = 0.25, seed: int = 42) -> list[str]:
    """Mix hard queries and orig Top-1=L1 safety anchors at the requested `anchor_ratio` without silent cap."""
    anchors, hard = split_rl_anchor_hard_pools(dataset, split, seed=seed)
    if not anchors or anchor_ratio <= 0.0:
        return list(hard)
    if not hard or anchor_ratio >= 1.0:
        return list(anchors)
    desired_anchors = int(round(len(hard) * anchor_ratio / max(1e-6, 1.0 - anchor_ratio)))
    if desired_anchors <= len(anchors):
        combined = hard + anchors[:desired_anchors]
    else:
        n_hard = max(1, min(len(hard), int(round(len(anchors) * (1.0 - anchor_ratio) / max(1e-6, anchor_ratio)))))
        combined = hard[:n_hard] + anchors
    rng = random.Random(seed + 17)
    rng.shuffle(combined)
    return combined


def check_rl_stop_conditions(
    *,
    keep_rate: float,
    edit_rate: float,
    degradation_rate: float,
    nrfr: float,
    cfg: dict,
) -> list[str]:
    reasons: list[str] = []
    if keep_rate > float(cfg.get("stop_max_keep_rate", 0.75)):
        reasons.append(f"keep_collapse:{keep_rate:.3f}")
    if edit_rate < float(cfg.get("stop_min_edit_rate", 0.05)):
        reasons.append(f"edit_vanished:{edit_rate:.3f}")
    if degradation_rate > float(cfg.get("stop_max_degradation_rate", 8.0)):
        reasons.append(f"degradation_spike:{degradation_rate:.2f}%")
    if nrfr > float(cfg.get("stop_max_nrfr", 35.0)):
        reasons.append(f"nrfr_spike:{nrfr:.2f}%")
    return reasons


def compute_schulman_k3_kl(pol_lp, ref_lp, valid_mask, fixed_len_norm: float):
    """Non-negative unbiased Schulman k3 KL estimator in FP32: exp(log_r) - log_r - 1 where log_r = ref_lp - pol_lp."""
    import torch

    log_r = (ref_lp.float() - pol_lp.float()).clamp(-20.0, 20.0)
    return ((torch.exp(log_r) - log_r - 1.0) * valid_mask.float()).sum() / float(fixed_len_norm)


def build_warmup_cosine_lr_lambda(
    *,
    base_lr: float,
    min_lr: float,
    warmup_updates: int,
    max_updates: int,
):
    """Linear warmup for `warmup_updates` steps followed by cosine decay to `min_lr`."""
    min_ratio = min(1.0, max(0.0, float(min_lr) / max(float(base_lr), 1e-12)))
    w = max(0, int(warmup_updates))
    total = max(1, int(max_updates))

    def lr_lambda(update_idx: int) -> float:
        if w > 0 and update_idx < w:
            return float(update_idx + 1) / float(w)
        decay_steps = max(1, total - w)
        progress = min(1.0, max(0.0, float(update_idx - w) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return lr_lambda


def _cuda_bf16_autocast(device):
    import torch

    dev_type = getattr(device, "type", str(device))
    if dev_type == "cuda" and torch.cuda.is_available():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "adapter_manifest.json"):
        digest.update(str(child.relative_to(path)).replace("\\", "/").encode("utf-8"))
        digest.update(hashlib.sha256(child.read_bytes()).hexdigest().encode("ascii"))
    return digest.hexdigest()


def _flatten_adapter_files(export_root: Path, final_dir: Path, adapter_name: str) -> None:
    source_dir = export_root / adapter_name if (export_root / adapter_name / "adapter_config.json").is_file() else export_root
    final_dir.mkdir(parents=True, exist_ok=True)
    for child in source_dir.iterdir():
        if child.is_file():
            shutil.copy2(child, final_dir / child.name)


def _save_flat_default_adapter(model, target_dir: Path, *, tmp_parent: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".grpo_export_", dir=str(tmp_parent)) as tmp:
        model.save_pretrained(tmp, selected_adapters=["default"])
        _flatten_adapter_files(Path(tmp), target_dir, "default")


def _supports_logits_to_keep(model) -> bool:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        return "logits_to_keep" in inspect.signature(base.forward).parameters
    except (TypeError, ValueError):
        return False


def _forward_completion_logits(
    model,
    *,
    input_ids,
    attention_mask,
    vision_kwargs: dict,
    prompt_len: int,
    comp_len: int,
    use_logits_to_keep: bool,
):
    """Return completion-predicting logits of shape (B, comp_len, V) without materializing prompt lm_head logits."""
    if use_logits_to_keep:
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=comp_len + 1,
            **vision_kwargs,
        ).logits
        return logits[:, :-1, :]
    comp_slice = slice(prompt_len - 1, prompt_len - 1 + comp_len)
    return model(input_ids=input_ids, attention_mask=attention_mask, **vision_kwargs).logits[:, comp_slice, :]


def _repeat_vision_kwargs(vision_kwargs: dict, repeats: int) -> dict:
    """Repeat multimodal vision tensors along dim 0 for batched G-sample scoring."""
    import torch

    if repeats == 1:
        return vision_kwargs
    out = {}
    for k, v in vision_kwargs.items():
        if isinstance(v, torch.Tensor) and v.dim() >= 1:
            out[k] = torch.cat([v] * repeats, dim=0)
        else:
            out[k] = v
    return out


def run_dev_probe(
    model,
    processor,
    dataset,
    qids,
    *,
    images_dir: Path,
    top_k: int,
    seed: int,
    reward_cfg: RewardConfig,
    allow_think: bool,
    max_new_tokens: int,
    max_image_side: int,
    batch_size: int = 4,
) -> tuple[float, float]:
    """Run a batched in-process normal/blank probe with left-padding (no second GPU service)."""
    import torch

    treecate = dataset.treecate
    degradation_num = 0
    degradation_den = 0
    nrfr_hits = 0
    tokenizer = getattr(processor, "tokenizer", processor)
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Split normal (~2136 tok) and blank (~1416 tok) into separate groups so blank never wastes ~720 pad tokens.
    normal_jobs: list[tuple[str, str, object, object, str, object]] = []
    blank_jobs: list[tuple[str, str, object, object, str, object]] = []
    for qid in qids:
        entry = dataset.embedding_run[qid]
        mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=seed)
        normal_msg = build_stage2_messages(
            dataset.queries[qid], entry.ranked[:top_k], mapping, dataset.corpus,
            allow_think=allow_think, images_dir=images_dir, require_image=True, for_openai_api=False,
        )
        blank_msg = build_stage2_messages(
            dataset.queries[qid], entry.ranked[:top_k], mapping, dataset.corpus,
            allow_think=allow_think, images_dir=images_dir, require_image=False,
            image_condition="blank", for_openai_api=False,
        )
        normal_img = load_query_image_pil(images_dir, dataset.queries[qid].image_url, max_side=max_image_side)
        blank_img = load_query_image_pil(images_dir, dataset.queries[qid].image_url, condition="blank", max_side=max_image_side)
        normal_jobs.append((qid, "normal", entry, mapping, render_chat_prompt(processor, normal_msg, add_generation_prompt=True, allow_think=allow_think), normal_img))
        blank_jobs.append((qid, "blank", entry, mapping, render_chat_prompt(processor, blank_msg, add_generation_prompt=True, allow_think=allow_think), blank_img))

    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()
    results_by_qid: dict[str, dict[str, object]] = {}
    try:
        tokenizer.padding_side = "left"
        with torch.no_grad():
            for group_jobs in (normal_jobs, blank_jobs):
                step_bs = max(1, int(batch_size))
                start = 0
                while start < len(group_jobs):
                    chunk = group_jobs[start : start + step_bs]
                    prompts = [j[4] for j in chunk]
                    imgs = [j[5] for j in chunk]
                    try:
                        inputs = processor(
                            text=prompts, images=imgs, padding=True, truncation=False, add_special_tokens=False, return_tensors="pt"
                        ).to(model.device)
                        prompt_width = inputs["input_ids"].shape[1]
                        with _cuda_bf16_autocast(model.device):
                            generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
                    except torch.cuda.OutOfMemoryError:
                        if step_bs <= 1:
                            raise
                        step_bs = max(1, step_bs // 2)
                        torch.cuda.empty_cache()
                        continue
                    for idx, (qid, cond, entry, mapping, _, _) in enumerate(chunk):
                        text = tokenizer.decode(generated[idx, prompt_width:], skip_special_tokens=True)
                        ex = execute_action(text, entry, mapping, top_k=top_k, allow_think=allow_think)
                        results_by_qid.setdefault(qid, {})[cond] = ex
                    start += len(chunk)
    finally:
        tokenizer.padding_side = orig_padding_side
        if hasattr(model, "config"):
            model.config.use_cache = False

    for qid in qids:
        entry = dataset.embedding_run[qid]
        grades = dataset.annotations[qid]
        normal = results_by_qid[qid]["normal"]
        blank = results_by_qid[qid]["blank"]
        if grades.get(entry.ranked[0].did) == "L1":
            degradation_den += 1
            degradation_num += int(grades.get(normal.ranked[0].did) != "L1")
        if blank.valid and blank.action is not None and blank.action.mode != "K":
            rb = compute_reward(blank, entry, grades, treecate, config=reward_cfg)
            nrfr_hits += int(rb.tier == "safe" and rb.total > 0.0)
    return (
        degradation_num / degradation_den * 100.0 if degradation_den else 0.0,
        nrfr_hits / max(1, len(qids)) * 100.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/post_train.yaml")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--init-adapter", type=Path, required=True, help="Frozen LoRA-DPO checkpoint to initialize from.")
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None, help="Resume Dr.GRPO checkpoint dir.")
    parser.add_argument("--allow-think", action="store_true", help="Enable <=64-token causal <think> in RL.")
    parser.add_argument("--ops-state", type=Path, default=ROOT / "artifacts/ops/run_state.json")
    parser.add_argument("--owner", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--allow-unlisted-gpu", action="store_true")
    parser.add_argument("--allow-rebuild-split", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate RL curriculum, reward, and guardrails only.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rl_cfg = cfg["dr_grpo"]
    model_cfg = cfg["model"]
    base_model = args.base_model or model_cfg["base_model"]
    top_k = int(cfg["top_k"])
    seed = int(cfg["seed"])

    if not args.dry_run and args.split_json is None and not args.allow_rebuild_split:
        raise ValueError("--split-json is required for formal cloud training")
    dataset, split = load_split_and_dataset(
        resolve_cfg_path(cfg["data_dir"]), args.split_json, seed=seed,
        allow_rebuild_split=args.allow_rebuild_split or args.dry_run,
    )
    anchor_ratio = float(rl_cfg.get("anchor_kl_ratio", 0.25))
    balanced_grad_anchors = bool(rl_cfg.get("balanced_grad_anchors", False))
    grad_accum_queries_cfg = max(1, int(rl_cfg.get("grad_accum_queries", 4)))
    target_anchors_per_update = max(
        0, min(grad_accum_queries_cfg, int(round(grad_accum_queries_cfg * anchor_ratio)))
    )
    anchor_pool, hard_pool = split_rl_anchor_hard_pools(dataset, split, seed=seed)
    rl_qids = select_rl_curriculum_qids(
        dataset, split, anchor_ratio=anchor_ratio, seed=seed
    )
    anchor_cnt = sum(
        dataset.annotations[q].get(dataset.embedding_run[q].ranked[0].did) == "L1" for q in rl_qids
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "base_model": base_model,
                    "init_adapter": str(args.init_adapter),
                    "resume_from_checkpoint": str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None,
                    "rl_train_qids": len(rl_qids),
                    "anchor_pool_size": len(anchor_pool),
                    "hard_pool_size": len(hard_pool),
                    "safety_anchor_ratio": round(anchor_cnt / max(1, len(rl_qids)), 4),
                    "balanced_grad_anchors": balanced_grad_anchors,
                    "target_anchors_per_update": target_anchors_per_update if balanced_grad_anchors else None,
                    "grad_accum_queries": grad_accum_queries_cfg,
                    "safety_penalty": float(cfg["reward"]["safety_penalty"]),
                    "kl_coef": float(rl_cfg["kl_coef"]),
                    "learning_rate": float(rl_cfg["learning_rate"]),
                    "max_updates": int(rl_cfg.get("max_updates", 64)),
                    "group_size": int(rl_cfg["group_size"]),
                    "pol_chunk_size": int(rl_cfg.get("pol_chunk_size", 2)),
                    "warmup_updates": int(rl_cfg.get("warmup_updates", 5)),
                    "min_lr": float(rl_cfg.get("min_lr", 1.5e-6)),
                    "fixed_length_norm": int(rl_cfg["fixed_length_norm"]),
                    "filter_zero_variance": bool(rl_cfg["filter_zero_variance"]),
                    "allow_think": args.allow_think,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.owner is None:
        raise ValueError("--owner is required for formal cloud training")
    gpu_info = assert_approved_gpu(min_total_gb=36.0, min_free_gb=30.0, allow_unlisted_gpu=args.allow_unlisted_gpu)
    lease_token = acquire_cloud_lease(ops_state=args.ops_state, owner=args.owner, stage="stage4_dr_grpo", gpu_info=gpu_info)
    atexit.register(release_cloud_lease, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    images_dir = resolve_cfg_path(cfg["images_dir"])
    max_image_side = int(cfg.get("vision", {}).get("max_image_side", DEFAULT_MAX_IMAGE_SIDE))
    reward_cfg = RewardConfig(**cfg["reward"], top_k=top_k)
    treecate = dataset.treecate
    use_qlora = bool(model_cfg.get("qlora_4bit", True))
    attn_impl = select_attn_implementation()
    write_run_meta(
        args.output_dir,
        stage="stage4_dr_grpo",
        base_model=base_model,
        cfg=cfg,
        gpu_info=gpu_info,
        extra={
            "attn_implementation": attn_impl,
            "init_adapter": str(args.init_adapter),
            "split_sha256": sha256_path(args.split_json) if args.split_json else None,
            "data_manifest_sha256": sha256_path(resolve_cfg_path(cfg["data_dir"]) / "manifest.json"),
            "prompt_schema_version": "sparse_action_v1",
        },
    )
    write_heartbeat(args.output_dir, stage="stage4_dr_grpo", step=0, status="starting", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)

    load_kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
        "attn_implementation": attn_impl,
        **extra_pretrained_kwargs(),
    }
    if use_qlora:
        load_kwargs["quantization_config"] = build_qlora_bnb_config()
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(base_model, **load_kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if use_qlora:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    policy_source = args.resume_from_checkpoint if args.resume_from_checkpoint is not None else args.init_adapter
    model = PeftModel.from_pretrained(model, str(policy_source), adapter_name="default", is_trainable=True)
    model.load_adapter(str(args.init_adapter), adapter_name="ref", is_trainable=False)
    model.set_adapter("default")

    base_lr = float(rl_cfg["learning_rate"])
    min_lr = float(rl_cfg.get("min_lr", 1.5e-6))
    warmup_updates = int(rl_cfg.get("warmup_updates", 5))
    max_updates = int(rl_cfg.get("max_updates", 64))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        fused=bool(not use_qlora and torch.cuda.is_available()),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_warmup_cosine_lr_lambda(
            base_lr=base_lr,
            min_lr=min_lr,
            warmup_updates=warmup_updates,
            max_updates=max_updates,
        ),
    )
    G = int(rl_cfg["group_size"])
    grad_accum_queries = max(1, int(rl_cfg.get("grad_accum_queries", 4)))
    ref_chunk_size = max(1, min(G, int(rl_cfg.get("ref_chunk_size", G))))
    pol_chunk_size = max(1, min(G, int(rl_cfg.get("pol_chunk_size", 2))))
    probe_batch_size = max(1, int(rl_cfg.get("probe_batch_size", cfg.get("visual_probe", {}).get("probe_batch_size", 4))))
    probe_every_updates = max(1, int(rl_cfg.get("probe_every_updates", 15)))
    fixed_len_norm = float(rl_cfg["fixed_length_norm"])
    kl_coef = float(rl_cfg["kl_coef"])
    max_queries = int(rl_cfg.get("max_queries", rl_cfg.get("max_steps", 500)))
    max_new_tokens = int(rl_cfg.get("max_new_tokens", 128 if args.allow_think else 48))
    clip_eps = float(rl_cfg.get("clip_eps", 0.2))
    use_logits_to_keep = _supports_logits_to_keep(model)
    print(
        f"[Dr.GRPO] target max_updates={max_updates}, max_queries={max_queries}, "
        f"grad_accum_queries={grad_accum_queries}, balanced_grad_anchors={balanced_grad_anchors} "
        f"(target_anchors_per_update={target_anchors_per_update}), probe_every_updates={probe_every_updates}, "
        f"logits_to_keep={use_logits_to_keep}, ref_chunk_size={ref_chunk_size}, pol_chunk_size={pol_chunk_size}, "
        f"kl_coef={kl_coef}, safety_penalty={reward_cfg.safety_penalty}, "
        f"lr={base_lr}->min_lr={min_lr} (warmup={warmup_updates})"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.output_dir / "dr_grpo_log.jsonl"
    start_step = 0
    anchor_cursor = 0
    hard_cursor = 0
    updates = 0
    skipped_zero_var = 0
    skipped_zero_var_anchor = 0
    skipped_zero_var_hard = 0
    pending_accum = 0
    pending_anchors = 0
    pending_hards = 0
    accum_loss_val = 0.0
    accum_kl_val = 0.0
    accum_rewards: list[float] = []
    window_modes: list[str] = []
    last_good_checkpoint: Path | None = None
    stops: list[str] = []

    if args.resume_from_checkpoint is not None:
        state_file = args.resume_from_checkpoint / "dr_grpo_state.pt"
        if not state_file.is_file():
            raise FileNotFoundError(f"Missing Dr.GRPO state file: {state_file}")
        ckpt_state = torch.load(state_file, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ckpt_state["optimizer"])
        if "scheduler" in ckpt_state:
            scheduler.load_state_dict(ckpt_state["scheduler"])
        start_step = int(ckpt_state["step_idx"])
        anchor_cursor = int(ckpt_state.get("anchor_cursor", 0))
        hard_cursor = int(ckpt_state.get("hard_cursor", 0))
        updates = int(ckpt_state["updates"])
        skipped_zero_var = int(ckpt_state["skipped_zero_var"])
        skipped_zero_var_anchor = int(ckpt_state.get("skipped_zero_var_anchor", 0))
        skipped_zero_var_hard = int(ckpt_state.get("skipped_zero_var_hard", 0))
        window_modes = list(ckpt_state.get("window_modes", []))
        saved_good = ckpt_state.get("last_good_checkpoint")
        last_good_checkpoint = Path(saved_good) if saved_good else None
        if "py_rng" in ckpt_state:
            random.setstate(ckpt_state["py_rng"])
        if "torch_rng" in ckpt_state:
            torch.set_rng_state(ckpt_state["torch_rng"])
        if "cuda_rng" in ckpt_state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt_state["cuda_rng"])
        if "numpy_rng" in ckpt_state:
            np.random.set_state(ckpt_state["numpy_rng"])
        print(f"[Resume] Restored Dr.GRPO from {args.resume_from_checkpoint} (step={start_step}, updates={updates})")

    optimizer.zero_grad(set_to_none=True)
    for step_idx in range(start_step, max_queries):
        if updates >= max_updates:
            break
        if balanced_grad_anchors and anchor_pool and hard_pool:
            if pending_anchors < target_anchors_per_update:
                qid = anchor_pool[anchor_cursor % len(anchor_pool)]
                anchor_cursor += 1
                is_anchor_q = True
            else:
                qid = hard_pool[hard_cursor % len(hard_pool)]
                hard_cursor += 1
                is_anchor_q = False
        else:
            qid = rl_qids[step_idx % len(rl_qids)]
            is_anchor_q = dataset.annotations[qid].get(dataset.embedding_run[qid].ranked[0].did) == "L1"
        entry = dataset.embedding_run[qid]
        mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=seed + step_idx)
        msgs = build_stage2_messages(
            dataset.queries[qid],
            entry.ranked[:top_k],
            mapping,
            dataset.corpus,
            allow_think=args.allow_think,
            images_dir=images_dir,
            require_image=True,
            max_image_side=max_image_side,
            for_openai_api=False,
        )
        img = load_query_image_pil(images_dir, dataset.queries[qid].image_url, max_side=max_image_side)
        prompt_text = render_chat_prompt(processor, msgs, add_generation_prompt=True, allow_think=args.allow_think)
        inputs = processor(
            text=[prompt_text], images=[img], add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        if hasattr(model, "config"):
            model.config.use_cache = True
        model.eval()
        with torch.no_grad(), _cuda_bf16_autocast(model.device):
            gen = model.generate(
                **inputs,
                do_sample=True,
                temperature=float(rl_cfg["temperature"]),
                num_return_sequences=G,
                max_new_tokens=max_new_tokens,
            )

        tok = getattr(processor, "tokenizer", processor)
        rewards: list[float] = []
        for g_idx in range(G):
            comp_ids = gen[g_idx, prompt_len:]
            comp_text = tok.decode(comp_ids, skip_special_tokens=True)
            ex = execute_action(comp_text, entry, mapping, top_k=top_k, allow_think=args.allow_think)
            rb = compute_reward(ex, entry, dataset.annotations[qid], treecate, config=reward_cfg)
            rewards.append(rb.total)
            window_modes.append(ex.action.mode if (ex.valid and ex.action) else "INVALID")

        advs = compute_dr_grpo_advantages(rewards, filter_zero_variance=bool(rl_cfg["filter_zero_variance"]))
        if advs is None:
            skipped_zero_var += 1
            if is_anchor_q:
                skipped_zero_var_anchor += 1
            else:
                skipped_zero_var_hard += 1
            continue

        if hasattr(model, "config"):
            model.config.use_cache = False
        # Preserve multimodal vision tensors (e.g. pixel_values, image_grid_thw) during logprob pass
        vision_kwargs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
        # Collect both tokenizer eos_token_id and model generation_config eos_token_id (e.g. Muse <|eot|>).
        eos_ids: set[int] = set()
        tok_eos = getattr(tok, "eos_token_id", None)
        if isinstance(tok_eos, int):
            eos_ids.add(tok_eos)
        elif isinstance(tok_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in tok_eos)
        gen_cfg = getattr(model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if isinstance(gen_eos, int):
            eos_ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in gen_eos)
        eos_id = eos_ids or None
        pad_id = getattr(tok, "pad_token_id", None)
        all_target_ids = gen[:, prompt_len:]
        comp_len = all_target_ids.shape[1]

        valid_masks: list[torch.Tensor] = []
        seq_attns: list[torch.Tensor] = []
        for g_idx in range(G):
            valid_list = completion_valid_mask(
                all_target_ids[g_idx].tolist(), eos_token_id=eos_id, pad_token_id=pad_id
            )
            vm = torch.tensor([valid_list], dtype=torch.float32, device=model.device)
            valid_masks.append(vm)
            seq_attns.append(
                torch.cat(
                    [torch.ones((1, prompt_len), dtype=torch.long, device=model.device), vm.long()],
                    dim=1,
                )
            )

        # Compute frozen ref logprobs using BF16 autocast + FP32 log_softmax and OOM chunk fallback (4 -> 2 -> 1).
        model.eval()
        ref_lp_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            model.set_adapter("ref")
            chunk_start = 0
            cur_chunk = ref_chunk_size
            while chunk_start < G:
                chunk_end = min(G, chunk_start + cur_chunk)
                c_size = chunk_end - chunk_start
                try:
                    with _cuda_bf16_autocast(model.device):
                        ref_logits = _forward_completion_logits(
                            model,
                            input_ids=gen[chunk_start:chunk_end],
                            attention_mask=torch.cat(seq_attns[chunk_start:chunk_end], dim=0),
                            vision_kwargs=_repeat_vision_kwargs(vision_kwargs, c_size),
                            prompt_len=prompt_len,
                            comp_len=comp_len,
                            use_logits_to_keep=use_logits_to_keep,
                        )
                    ref_lp_c = F.log_softmax(ref_logits.float(), dim=-1).gather(
                        -1, all_target_ids[chunk_start:chunk_end].unsqueeze(-1)
                    ).squeeze(-1)
                    ref_lp_chunks.append(ref_lp_c)
                    del ref_logits
                    chunk_start = chunk_end
                except torch.cuda.OutOfMemoryError:
                    if cur_chunk <= 1:
                        raise
                    cur_chunk = max(1, cur_chunk // 2)
                    ref_chunk_size = cur_chunk
                    torch.cuda.empty_cache()
        ref_lp_all = torch.cat(ref_lp_chunks, dim=0)

        # Batched policy forward/backward (pol_chunk_size=2 with OOM fallback 2 -> 1) + FP32 RL objective.
        model.set_adapter("default")
        model.train()
        query_loss_val = 0.0
        query_kl_val = 0.0
        pol_start = 0
        cur_pol_chunk = pol_chunk_size
        aborted_accum = False
        while pol_start < G:
            pol_end = min(G, pol_start + cur_pol_chunk)
            c_size = pol_end - pol_start
            in_backward = False
            try:
                with _cuda_bf16_autocast(model.device):
                    pol_logits = _forward_completion_logits(
                        model,
                        input_ids=gen[pol_start:pol_end],
                        attention_mask=torch.cat(seq_attns[pol_start:pol_end], dim=0),
                        vision_kwargs=_repeat_vision_kwargs(vision_kwargs, c_size),
                        prompt_len=prompt_len,
                        comp_len=comp_len,
                        use_logits_to_keep=use_logits_to_keep,
                    )
                chunk_targets = all_target_ids[pol_start:pol_end]
                pol_lp = F.log_softmax(pol_logits.float(), dim=-1).gather(
                    -1, chunk_targets.unsqueeze(-1)
                ).squeeze(-1)
                del pol_logits
                # Pure on-policy 1-step update: weights match rollout policy, so old_lp == pol_lp.detach().
                old_lp = pol_lp.detach()
                chunk_ref_lp = ref_lp_all[pol_start:pol_end]
                chunk_valid_mask = torch.cat(valid_masks[pol_start:pol_end], dim=0)
                ratio = torch.exp((pol_lp - old_lp).clamp(-20.0, 20.0))
                clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                chunk_adv = torch.tensor(
                    advs[pol_start:pol_end], dtype=torch.float32, device=pol_lp.device
                ).unsqueeze(1)
                surrogate = torch.minimum(ratio * chunk_adv, clipped_ratio * chunk_adv)
                kl_chunk = compute_schulman_k3_kl(pol_lp, chunk_ref_lp, chunk_valid_mask, fixed_len_norm)
                pg_chunk = -(surrogate * chunk_valid_mask).sum() / fixed_len_norm
                # Accumulate across chunks and grad_accum_queries; identical to pol_chunk_size=1.
                chunk_loss = (pg_chunk + kl_coef * kl_chunk) / (G * grad_accum_queries)
                in_backward = True
                chunk_loss.backward()
                query_loss_val += float(chunk_loss.detach().cpu()) * grad_accum_queries
                query_kl_val += float(kl_chunk.detach().cpu()) / G
                del pol_lp, chunk_loss, kl_chunk, pg_chunk
                pol_start = pol_end
            except torch.cuda.OutOfMemoryError:
                if cur_pol_chunk <= 1:
                    raise
                cur_pol_chunk = max(1, cur_pol_chunk // 2)
                pol_chunk_size = cur_pol_chunk
                torch.cuda.empty_cache()
                if in_backward:
                    # Drop partial backward grads cleanly and retry this query with smaller chunk size.
                    optimizer.zero_grad(set_to_none=True)
                    pending_accum = 0
                    pending_anchors = 0
                    pending_hards = 0
                    accum_loss_val = 0.0
                    accum_kl_val = 0.0
                    accum_rewards.clear()
                    query_loss_val = 0.0
                    query_kl_val = 0.0
                    pol_start = 0
                    aborted_accum = True
                    continue
                continue
        if aborted_accum:
            print(f"[Dr.GRPO] Policy backward OOM -> permanently lowered pol_chunk_size={pol_chunk_size} and reset accum window.")

        accum_loss_val += query_loss_val
        accum_kl_val += query_kl_val
        accum_rewards.append(sum(rewards) / len(rewards))
        pending_accum += 1
        if is_anchor_q:
            pending_anchors += 1
        else:
            pending_hards += 1
        if pending_accum < grad_accum_queries:
            continue

        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norm_val = float(grad_norm_t.detach().cpu()) if hasattr(grad_norm_t, "detach") else float(grad_norm_t)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        updates += 1
        step_loss = accum_loss_val / pending_accum
        step_kl = accum_kl_val / pending_accum
        step_reward = sum(accum_rewards) / len(accum_rewards)
        grad_anchor_r = pending_anchors / max(1, pending_accum)
        pending_accum = 0
        pending_anchors = 0
        pending_hards = 0
        accum_loss_val = 0.0
        accum_kl_val = 0.0
        accum_rewards.clear()

        recent = window_modes[-100:]
        denom_recent = max(1, len(recent))
        keep_r = recent.count("K") / denom_recent
        lock_r = recent.count("L") / denom_recent
        edit_r = recent.count("E") / denom_recent
        invalid_r = recent.count("INVALID") / denom_recent

        rec = {
            "step": step_idx,
            "updates": updates,
            "skipped_zero_var": skipped_zero_var,
            "skipped_zero_var_anchor": skipped_zero_var_anchor,
            "skipped_zero_var_hard": skipped_zero_var_hard,
            "grad_accum_queries": grad_accum_queries,
            "grad_anchor_ratio": round(grad_anchor_r, 4),
            "qid": qid,
            "lr": round(cur_lr, 8),
            "mean_reward": round(step_reward, 4),
            "loss": round(step_loss, 4),
            "mean_kl": round(step_kl, 6),
            "grad_norm": round(grad_norm_val, 4),
            "keep_rate": round(keep_r, 4),
            "lock_rate": round(lock_r, 4),
            "edit_rate": round(edit_r, 4),
            "invalid_rate": round(invalid_r, 4),
        }
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if updates % 5 == 0:
            write_heartbeat(
                args.output_dir,
                stage="stage4_dr_grpo",
                step=updates,
                loss=step_loss,
                status="running",
                extra={
                    "step_idx": step_idx,
                    "skipped_zero_var": skipped_zero_var,
                    "grad_anchor_ratio": round(grad_anchor_r, 4),
                    "mean_kl": round(step_kl, 6),
                    "grad_norm": round(grad_norm_val, 4),
                    "keep_rate": round(keep_r, 4),
                    "lock_rate": round(lock_r, 4),
                    "edit_rate": round(edit_r, 4),
                    "invalid_rate": round(invalid_r, 4),
                },
                ops_state=args.ops_state,
                owner=args.owner,
                lease_token=lease_token,
            )

        if updates % probe_every_updates == 0:
            degradation_rate, nrfr = run_dev_probe(
                model, processor, dataset, split.dev[: int(cfg["visual_probe"]["probe_size"])],
                images_dir=images_dir, top_k=top_k, seed=seed, reward_cfg=reward_cfg,
                allow_think=args.allow_think, max_new_tokens=max_new_tokens,
                max_image_side=max_image_side, batch_size=probe_batch_size,
            )
            stops = check_rl_stop_conditions(
                keep_rate=keep_r, edit_rate=edit_r, degradation_rate=degradation_rate, nrfr=nrfr, cfg=rl_cfg
            )
            ckpt_dir = args.output_dir / f"checkpoint-{updates}"
            _save_flat_default_adapter(model, ckpt_dir, tmp_parent=args.output_dir)
            torch.save(
                {
                    "step_idx": step_idx + 1,
                    "anchor_cursor": anchor_cursor,
                    "hard_cursor": hard_cursor,
                    "updates": updates,
                    "skipped_zero_var": skipped_zero_var,
                    "skipped_zero_var_anchor": skipped_zero_var_anchor,
                    "skipped_zero_var_hard": skipped_zero_var_hard,
                    "window_modes": window_modes[-200:],
                    "last_good_checkpoint": str(last_good_checkpoint) if last_good_checkpoint else None,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "py_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "numpy_rng": np.random.get_state(),
                },
                ckpt_dir / "dr_grpo_state.pt",
            )
            write_heartbeat(
                args.output_dir,
                stage="stage4_dr_grpo",
                step=updates,
                loss=step_loss,
                status="early_stopped" if stops else "running",
                extra={"last_checkpoint": ckpt_dir.name, "keep_rate": round(keep_r, 4), "lock_rate": round(lock_r, 4), "edit_rate": round(edit_r, 4), "invalid_rate": round(invalid_r, 4), "degradation_rate": degradation_rate, "nrfr": nrfr},
                ops_state=args.ops_state,
                owner=args.owner,
                lease_token=lease_token,
            )
            if stops:
                print(f"[EarlyStop] Triggered guardrails {stops} at update={updates}; preserving last good checkpoint.")
                break
            last_good_checkpoint = ckpt_dir

    if not stops and pending_accum > 0 and updates < max_updates:
        scale = grad_accum_queries / pending_accum
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        updates += 1

    final_dir = args.output_dir / "final_dr_grpo_adapter"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    rolled_back_to: str | None = None
    if stops and last_good_checkpoint is not None:
        shutil.copytree(
            last_good_checkpoint,
            final_dir,
            ignore=shutil.ignore_patterns("dr_grpo_state.pt"),
        )
        rolled_back_to = str(last_good_checkpoint)
    elif stops:
        shutil.copytree(
            args.init_adapter,
            final_dir,
            ignore=shutil.ignore_patterns("dr_grpo_state.pt", "adapter_manifest.json"),
        )
        (final_dir / "ROLLBACK_MARKER").write_text("No good Dr.GRPO checkpoint was accepted.\n", encoding="utf-8")
        rolled_back_to = str(args.init_adapter)
    else:
        _save_flat_default_adapter(model, final_dir, tmp_parent=args.output_dir)

    processor.save_pretrained(str(final_dir))
    init_manifest_path = args.init_adapter / "adapter_manifest.json"
    init_meta = json.loads(init_manifest_path.read_text(encoding="utf-8")) if init_manifest_path.is_file() else {}
    manifest = {
        "adapter_name": "default",
        "base_model": base_model,
        "stage": "stage4_dr_grpo",
        "qlora_4bit": use_qlora,
        "init_adapter": str(args.init_adapter),
        "init_adapter_sha256": init_meta.get("sha256"),
        "stage1_merged_base": init_meta.get("stage1_merged_base"),
        "stage1_merged_base_manifest_sha256": init_meta.get("stage1_merged_base_manifest_sha256"),
        "updates": updates,
        "skipped_zero_var": skipped_zero_var,
        "early_stopped": bool(stops),
        "stop_reasons": list(stops),
        "rolled_back_to": rolled_back_to,
        "sha256": _sha256_tree(final_dir),
    }
    (final_dir / "adapter_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_heartbeat(args.output_dir, stage="stage4_dr_grpo", step=updates, status="completed", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    print(f"[Done] Dr.GRPO updates={updates}, skipped_zero_var={skipped_zero_var} -> {final_dir}")


if __name__ == "__main__":
    main()
