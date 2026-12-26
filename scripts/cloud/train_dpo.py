"""Cloud GPU training: LoRA-DPO using a frozen Stage 2 `ref` adapter on the shared backbone.

Part 4 consensus + H800 BF16 optimization:
  - Keeps a single shared BF16 (or 4-bit QLoRA) backbone in VRAM while cloning the Stage 2
    SFT/RFT adapter into a frozen `"ref"` adapter (TRL `DPOTrainer` uses `use_adapter("ref")`),
    so the DPO reference is strictly the Stage 2 policy rather than reverting to Stage 1.
  - Lazily loads query images inside multi-worker DataLoader workers instead of decoding all
    PIL images into RAM up front.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile

import yaml

# Prevent HuggingFace Rust tokenizer deadlock inside multi-worker DataLoader forks.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/cloud"))

from common import (
    acquire_cloud_lease,
    assert_approved_gpu,
    build_checkpoint_probe_marker_callback,
    build_heartbeat_callback,
    build_qlora_bnb_config,
    extra_pretrained_kwargs,
    load_split_and_dataset,
    render_chat_prompt,
    resolve_cfg_path,
    release_cloud_lease,
    select_attn_implementation,
    sha256_path,
    validate_dpo_jsonl,
    write_heartbeat,
    write_run_meta,
)
from taobao_mipr.pipeline.prompts import DEFAULT_MAX_IMAGE_SIDE, load_query_image_pil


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


def _assistant_stop_suffix(processor) -> str:
    """Return the assistant turn stop token matching Stage 2 SFT supervision."""
    tok = getattr(processor, "tokenizer", processor)
    template = getattr(processor, "chat_template", None) or getattr(tok, "chat_template", "") or ""
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    if "assistant to=" in template and "<|eot|>" in vocab:
        return "<|eot|>"
    if "<|im_end|>" in template and "<|im_end|>" in vocab:
        return "<|im_end|>\n"
    return str(getattr(tok, "eos_token", None) or "")


class LazyVisionDPOCollator:
    """Wrap TRL's DataCollatorForVisionPreference to decode images lazily inside DataLoader workers."""

    def __init__(self, base_collator, *, images_dir: Path, max_image_side: int) -> None:
        self.base_collator = base_collator
        self.images_dir = images_dir
        self.max_image_side = max_image_side

    def __call__(self, examples: list[dict]) -> dict:
        hydrated = []
        for ex in examples:
            row = dict(ex)
            raw_imgs = row.get("images") or []
            row["images"] = [
                load_query_image_pil(self.images_dir, str(img), max_side=self.max_image_side)
                if isinstance(img, (str, Path))
                else img
                for img in raw_imgs
            ]
            hydrated.append(row)
        return self.base_collator(hydrated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/post_train.yaml")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--sft-adapter", type=Path, required=True, help="Stage 2 SFT/RFT adapter checkpoint.")
    parser.add_argument("--dpo-jsonl", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--smoke-steps", type=int, default=1, help="Run this many real multimodal reference/policy smoke forwards before DPO.")
    parser.add_argument("--ops-state", type=Path, default=ROOT / "artifacts/ops/run_state.json")
    parser.add_argument("--owner", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--allow-unlisted-gpu", action="store_true")
    parser.add_argument("--allow-rebuild-split", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate DPO pairs, split & config only.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    dpo_cfg = cfg["dpo"]
    base_model = args.base_model or model_cfg["base_model"]
    if not bool(dpo_cfg.get("use_disable_adapter_ref", True)):
        raise ValueError("use_disable_adapter_ref=false is not implemented. Provide an explicit ref_model path before disabling this guard.")
    adapter_manifest = args.sft_adapter / "adapter_manifest.json"
    if not args.dry_run and not adapter_manifest.is_file():
        raise FileNotFoundError(f"Missing adapter_manifest.json under {args.sft_adapter}")

    if not args.dry_run and args.split_json is None and not args.allow_rebuild_split:
        raise ValueError("--split-json is required for formal cloud training")
    dataset, split = load_split_and_dataset(
        resolve_cfg_path(cfg["data_dir"]), args.split_json, seed=int(cfg["seed"]),
        allow_rebuild_split=args.allow_rebuild_split or args.dry_run,
    )
    query_images = {q: r.image_url for q, r in dataset.queries.items()}
    del dataset

    rows = [json.loads(l) for l in args.dpo_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    images_dir = resolve_cfg_path(cfg["images_dir"])
    stats = validate_dpo_jsonl(
        rows,
        allowed_qids=set(split.train),
        query_images=query_images,
        images_dir=images_dir,
        check_image_files=not args.dry_run,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "base_model": base_model,
                    "sft_adapter": str(args.sft_adapter),
                    "use_disable_adapter_ref": bool(dpo_cfg.get("use_disable_adapter_ref", True)),
                    "beta": float(dpo_cfg["beta"]),
                    "loss_type": dpo_cfg.get("loss_type", ["sigmoid", "sft"]),
                    "loss_weights": dpo_cfg.get("loss_weights", [1.0, 0.1]),
                    "ld_alpha": float(dpo_cfg["ld_alpha"]) if dpo_cfg.get("ld_alpha") is not None else None,
                    "warmup_steps": int(dpo_cfg.get("warmup_steps", 20)),
                    "lr_scheduler_type": str(dpo_cfg.get("lr_scheduler_type", "cosine")),
                    "smoke_steps": args.smoke_steps,
                    **stats,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.owner is None:
        raise ValueError("--owner is required for formal cloud training")
    gpu_info = assert_approved_gpu(min_total_gb=36.0, min_free_gb=30.0, allow_unlisted_gpu=args.allow_unlisted_gpu)
    lease_token = acquire_cloud_lease(ops_state=args.ops_state, owner=args.owner, stage="stage3_dpo", gpu_info=gpu_info)
    atexit.register(release_cloud_lease, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer
    from trl.trainer.dpo_trainer import DataCollatorForVisionPreference

    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    use_qlora = bool(model_cfg.get("qlora_4bit", True))
    max_image_side = int(cfg.get("vision", {}).get("max_image_side", DEFAULT_MAX_IMAGE_SIDE))
    attn_impl = select_attn_implementation()
    write_run_meta(
        args.output_dir,
        stage="stage3_dpo",
        base_model=base_model,
        cfg=cfg,
        gpu_info=gpu_info,
        extra={
            "attn_implementation": attn_impl,
            "sft_adapter": str(args.sft_adapter),
            "split_sha256": sha256_path(args.split_json) if args.split_json else None,
            "data_manifest_sha256": sha256_path(resolve_cfg_path(cfg["data_dir"]) / "manifest.json"),
            "prompt_schema_version": "sparse_action_v1",
        },
    )
    write_heartbeat(args.output_dir, stage="stage3_dpo", step=0, status="starting", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)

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
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    elif hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, str(args.sft_adapter), adapter_name="default", is_trainable=True)

    allow_think = bool(cfg.get("vision", {}).get("allow_think", False))
    stop_suffix = _assistant_stop_suffix(processor)
    # Store lightweight string image refs instead of pre-decoding all PIL images into RAM.
    hf_records = []
    for row in rows:
        prompt_str = render_chat_prompt(
            processor, row["prompt_messages"], add_generation_prompt=True, allow_think=allow_think
        )
        chosen_str = str(row["chosen"])
        rejected_str = str(row["rejected"])
        if stop_suffix:
            if not chosen_str.endswith(stop_suffix):
                chosen_str += stop_suffix
            if not rejected_str.endswith(stop_suffix):
                rejected_str += stop_suffix
        hf_records.append(
            {
                "prompt": prompt_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
                "images": [str(row["image_url"])],
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    num_workers = int(dpo_cfg.get("dataloader_num_workers", 4))
    prefetch_factor = int(dpo_cfg.get("dataloader_prefetch_factor", 2)) if num_workers > 0 else None
    bf16_optim = "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"
    if bool(dpo_cfg.get("precompute_ref_log_probs", False)):
        raise ValueError("precompute_ref_log_probs=true is unsupported by TRL for multimodal vision DPO; set false.")
    dpo_kwargs: dict = {
        "output_dir": str(args.output_dir),
        "beta": float(dpo_cfg["beta"]),
        "loss_type": dpo_cfg.get("loss_type", ["sigmoid", "sft"]),
        "loss_weights": dpo_cfg.get("loss_weights", [1.0, 0.1]),
        "learning_rate": float(dpo_cfg["learning_rate"]),
        "warmup_steps": int(dpo_cfg.get("warmup_steps", 20)),
        "lr_scheduler_type": str(dpo_cfg.get("lr_scheduler_type", "cosine")),
        "num_train_epochs": float(dpo_cfg["num_train_epochs"]),
        "per_device_train_batch_size": int(dpo_cfg["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(dpo_cfg["gradient_accumulation_steps"]),
        "max_length": int(dpo_cfg.get("max_length", 4096)),
        "precompute_ref_log_probs": False,
        "optim": "paged_adamw_8bit" if use_qlora else bf16_optim,
        "bf16": True,
        "tf32": bool(torch.cuda.is_available()),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": num_workers,
        "dataloader_pin_memory": True,
        "dataloader_persistent_workers": num_workers > 0,
        "dataloader_prefetch_factor": prefetch_factor,
        "remove_unused_columns": False,
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": int(cfg["lora"].get("save_steps", 50)),
        "save_total_limit": int(cfg["lora"].get("save_total_limit", 3)),
        "seed": seed,
        "report_to": [],
    }
    if dpo_cfg.get("ld_alpha", 0.5) is not None:
        dpo_kwargs["ld_alpha"] = float(dpo_cfg.get("ld_alpha", 0.5))
    if "max_prompt_length" in getattr(DPOConfig, "__dataclass_fields__", {}):
        dpo_kwargs["max_prompt_length"] = int(dpo_cfg.get("max_prompt_length", 3968))
    dpo_args = DPOConfig(**dpo_kwargs)
    vision_collator = LazyVisionDPOCollator(
        DataCollatorForVisionPreference(
            processor=processor,
            max_length=int(dpo_cfg.get("max_length", 4096)),
            pad_to_multiple_of=8,
        ),
        images_dir=images_dir,
        max_image_side=max_image_side,
    )
    probe_cb = build_checkpoint_probe_marker_callback(
        dev_probe_qids=split.dev[: int(cfg["visual_probe"]["probe_size"])],
        output_dir=args.output_dir,
        max_nrfr_alert=float(cfg["visual_probe"]["max_nrfr_alert"]),
        min_vrg_alert=float(cfg["visual_probe"]["min_vrg_alert"]),
    )
    hb_cb = build_heartbeat_callback(args.output_dir, stage="stage3_dpo", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    # TRL DPOTrainer with an existing PeftModel + ref_model=None clones `"default"` (Stage 2 SFT/RFT)
    # into a frozen `"ref"` adapter on the shared backbone so reference logprobs track Stage 2, not Stage 1.
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        data_collator=vision_collator,
        train_dataset=Dataset.from_list(hf_records),
        processing_class=processor,
        callbacks=[probe_cb, hb_cb],
    )
    if "ref" not in getattr(trainer.model, "peft_config", {}):
        raise RuntimeError(
            "Fail-closed: TRL DPOTrainer did not create a frozen 'ref' adapter copy of Stage 2 SFT; "
            "refusing to fall back to Stage 1 base via disable_adapter()."
        )
    for pname, param in trainer.model.named_parameters():
        if ".ref." in pname:
            param.requires_grad = False

    if args.smoke_steps > 0:
        first = rows[0]
        image = load_query_image_pil(images_dir, str(first["image_url"]), max_side=max_image_side)
        prompt = render_chat_prompt(processor, first["prompt_messages"], add_generation_prompt=True, allow_think=allow_think)
        smoke_inputs = processor(
            text=[prompt], images=[image], add_special_tokens=False, return_tensors="pt"
        ).to(trainer.model.device)
        if not any(key not in {"input_ids", "attention_mask"} for key in smoke_inputs):
            raise RuntimeError("DPO smoke batch has no visual tensors")
        trainer.model.eval()
        with torch.no_grad():
            trainer.model.set_adapter("default")
            policy_logits = trainer.model(**smoke_inputs).logits
            trainer.model.set_adapter("ref")
            ref_logits = trainer.model(**smoke_inputs).logits
            with trainer.model.disable_adapter():
                base_logits = trainer.model(**smoke_inputs).logits
            trainer.model.set_adapter("default")
        if not (torch.isfinite(policy_logits).all() and torch.isfinite(ref_logits).all() and torch.isfinite(base_logits).all()):
            raise RuntimeError("DPO policy/reference/base smoke logit is non-finite")
        if not torch.allclose(policy_logits, ref_logits, atol=1e-3, rtol=1e-3):
            raise RuntimeError("DPO initial policy and frozen Stage 2 'ref' adapter logits do not match")
        if torch.equal(ref_logits, base_logits):
            raise RuntimeError("DPO 'ref' adapter matches pre-Stage-2 base identically; Stage 2 weights are not active")

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_dir = args.output_dir / "final_dpo_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dpo_export_", dir=str(args.output_dir)) as tmp:
        trainer.model.save_pretrained(tmp, selected_adapters=["default"])
        _flatten_adapter_files(Path(tmp), final_dir, "default")
    processor.save_pretrained(str(final_dir))
    sft_meta = json.loads(adapter_manifest.read_text(encoding="utf-8"))
    manifest = {
        "adapter_name": "default",
        "base_model": base_model,
        "stage": "stage3_dpo",
        "qlora_4bit": use_qlora,
        "ref_policy": "frozen_stage2_ref_adapter",
        "sft_adapter": str(args.sft_adapter),
        "sft_adapter_sha256": sft_meta.get("sha256"),
        "stage1_merged_base": sft_meta.get("stage1_merged_base"),
        "stage1_merged_base_manifest_sha256": sft_meta.get("stage1_merged_base_manifest_sha256"),
        "sha256": _sha256_tree(final_dir),
    }
    (final_dir / "adapter_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Done] Saved LoRA-DPO adapter to {final_dir}")


if __name__ == "__main__":
    main()
