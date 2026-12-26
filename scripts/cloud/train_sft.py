"""Cloud GPU training: Stage 1 A-lite warmup & Stage 2 decoupled dual-LoRA action SFT/RFT.

Architecture (Part 3 consensus):
  - Vision Encoder frozen; Projector trained in BF16; LLM all-linear LoRA.
  - Decoupled dual LoRA adapters: Stage 1 (A-lite) frozen -> Stage 2 stacked action adapter
    (with --stage1-mode stack | merge | replay10 fallback).
  - Refuses T4 GPUs immediately; verifies prompt-prefix alignment & non-empty labels;
    logs checkpoint blind-image/NRFR probe hooks every save interval.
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
    detect_multimodal_lora_targets,
    extra_pretrained_kwargs,
    load_split_and_dataset,
    release_cloud_lease,
    render_chat_prompt,
    resolve_cfg_path,
    select_attn_implementation,
    sha256_path,
    validate_sft_jsonl,
    write_heartbeat,
    write_run_meta,
)
from taobao_mipr.pipeline.prompts import DEFAULT_MAX_IMAGE_SIDE, load_query_image_pil


def _sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "adapter_manifest.json"):
        digest.update(str(child.relative_to(path)).replace("\\", "/").encode("utf-8"))
        file_hash = hashlib.sha256(child.read_bytes()).hexdigest()
        digest.update(file_hash.encode("ascii"))
    return digest.hexdigest()


def _flatten_adapter_files(export_root: Path, final_dir: Path, adapter_name: str) -> None:
    source_dir = export_root / adapter_name if (export_root / adapter_name / "adapter_config.json").is_file() else export_root
    final_dir.mkdir(parents=True, exist_ok=True)
    for child in source_dir.iterdir():
        if child.is_file():
            shutil.copy2(child, final_dir / child.name)


class MultimodalSFTCollator:
    """Single-pass multimodal collator: preprocesses each image once and masks prompt via exact suffix match."""

    def __init__(
        self,
        processor,
        *,
        images_dir: Path,
        max_image_side: int,
        max_len: int,
        allow_think: bool,
    ) -> None:
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.images_dir = images_dir
        self.max_image_side = max_image_side
        self.max_len = max_len
        self.allow_think = allow_think

    def __call__(self, batch_rows: list[dict]) -> dict:
        full_texts: list[str] = []
        assistant_suffixes: list[str] = []
        images = []
        for row in batch_rows:
            msgs = row["messages"]
            prompt_txt = render_chat_prompt(
                self.processor, msgs[:-1], add_generation_prompt=True, allow_think=self.allow_think
            )
            full_txt = render_chat_prompt(
                self.processor, msgs, add_generation_prompt=False, allow_think=self.allow_think
            )
            if not full_txt.startswith(prompt_txt):
                raise ValueError(f"Prompt prefix mismatch for qid={row['qid']}")
            suffix = full_txt[len(prompt_txt) :]
            if not suffix:
                raise ValueError(f"Empty assistant suffix for qid={row['qid']}")
            full_texts.append(full_txt)
            assistant_suffixes.append(suffix)
            images.append(load_query_image_pil(self.images_dir, str(row["image_url"]), max_side=self.max_image_side))

        full_enc = self.processor(
            text=full_texts, images=images, padding=True, truncation=False, add_special_tokens=False, return_tensors="pt"
        )
        if full_enc["input_ids"].shape[1] > self.max_len:
            raise ValueError(f"Batch exceeds max_seq_len={self.max_len}: {[r['qid'] for r in batch_rows]}")
        labels = full_enc["input_ids"].clone()
        labels[full_enc["attention_mask"] == 0] = -100
        for i, suffix in enumerate(assistant_suffixes):
            real_len = int(full_enc["attention_mask"][i].sum().item())
            real_ids = full_enc["input_ids"][i, :real_len].tolist()
            suf_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
            prompt_len = real_len - len(suf_ids)
            if not suf_ids or prompt_len <= 0 or real_ids[prompt_len:] != suf_ids:
                raise ValueError(f"Prompt/assistant boundary mismatch for qid={batch_rows[i]['qid']}")
            labels[i, :prompt_len] = -100
            if int((labels[i] != -100).sum().item()) == 0:
                raise ValueError(f"Zero supervised assistant tokens for qid={batch_rows[i]['qid']}")
        full_enc["labels"] = labels
        return full_enc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/post_train.yaml")
    parser.add_argument("--stage", choices=("stage1_alite", "stage2_sft", "rft"), required=True)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--no-qlora", action="store_true")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--stage1-adapter", type=Path, default=None, help="Frozen Stage 1 A-lite adapter.")
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Existing Stage 2 adapter to continue training from (e.g. incremental RFT on Stage 2 SFT).",
    )
    parser.add_argument("--stage1-mode", choices=("stack", "merge", "replay10"), default=None)
    parser.add_argument("--replay-jsonl", type=Path, default=None, help="Optional A-lite JSONL when stage1-mode=replay10.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--ops-state", type=Path, default=ROOT / "artifacts/ops/run_state.json")
    parser.add_argument("--owner", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--allow-unlisted-gpu", action="store_true")
    parser.add_argument("--allow-rebuild-split", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate data, split & config only (CPU).")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    base_model = args.base_model or model_cfg["base_model"]
    use_qlora = (
        False if args.no_qlora else (True if args.qlora else bool(model_cfg.get("qlora_4bit", True)))
    )
    stage1_mode = args.stage1_mode or lora_cfg.get("stage1_mode", "stack")
    if args.init_adapter is not None:
        if args.stage == "stage1_alite":
            raise ValueError("--init-adapter is only supported for --stage stage2_sft or --stage rft")
        if args.stage1_adapter is not None:
            raise ValueError("--init-adapter and --stage1-adapter are mutually exclusive")
        if not args.dry_run and not (args.init_adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing adapter_config.json under --init-adapter: {args.init_adapter}")

    if not args.dry_run and args.split_json is None and not args.allow_rebuild_split:
        raise ValueError("--split-json is required for formal cloud training")
    dataset, split = load_split_and_dataset(
        resolve_cfg_path(cfg["data_dir"]), args.split_json, seed=int(cfg["seed"]),
        allow_rebuild_split=args.allow_rebuild_split or args.dry_run,
    )
    query_images = {q: r.image_url for q, r in dataset.queries.items()}
    del dataset

    train_rows = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    images_dir = resolve_cfg_path(cfg["images_dir"])
    stage_key = "stage1_alite" if args.stage == "stage1_alite" else "stage2_sft"
    train_stats = validate_sft_jsonl(
        train_rows,
        allowed_qids=set(split.train),
        query_images=query_images,
        images_dir=images_dir,
        stage=stage_key,
        check_image_files=not args.dry_run,
    )

    val_rows = None
    if args.val_jsonl is not None:
        val_rows = [json.loads(l) for l in args.val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        validate_sft_jsonl(
            val_rows,
            allowed_qids=set(split.dev),
            query_images=query_images,
            images_dir=images_dir,
            stage=stage_key,
            check_image_files=not args.dry_run,
        )

    if stage1_mode == "replay10" and args.replay_jsonl is not None:
        replay_rows = [json.loads(l) for l in args.replay_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        validate_sft_jsonl(
            replay_rows,
            allowed_qids=set(split.train),
            query_images=query_images,
            images_dir=images_dir,
            stage="stage1_alite",
            check_image_files=not args.dry_run,
        )
        k_rep = max(1, int(len(train_rows) * 0.10))
        rng = random.Random(int(cfg["seed"]))
        train_rows = train_rows + rng.sample(replay_rows, min(k_rep, len(replay_rows)))

    if args.dry_run:
        if args.stage == "stage1_alite":
            dry_lr = float(lora_cfg["stage1_lr"])
            dry_epochs = float(lora_cfg["stage1_epochs"])
        elif args.stage == "rft":
            dry_lr = float(lora_cfg.get("rft_lr", 3.0e-5))
            dry_epochs = float(lora_cfg.get("rft_epochs", 1))
        else:
            dry_lr = float(lora_cfg["stage2_lr"])
            dry_epochs = float(lora_cfg["stage2_epochs"])
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "stage": args.stage,
                    "base_model": base_model,
                    "qlora_4bit": use_qlora,
                    "stage1_mode": stage1_mode,
                    "stage1_adapter": str(args.stage1_adapter) if args.stage1_adapter else None,
                    "init_adapter": str(args.init_adapter) if args.init_adapter else None,
                    "learning_rate": dry_lr,
                    "num_train_epochs": dry_epochs,
                    "warmup_steps": int(lora_cfg.get("warmup_steps", 10)),
                    "lr_scheduler_type": str(lora_cfg.get("lr_scheduler_type", "cosine")),
                    "train_stats": train_stats,
                    "val_rows": len(val_rows) if val_rows else 0,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.owner is None:
        raise ValueError("--owner is required for formal cloud training")
    gpu_info = assert_approved_gpu(min_total_gb=36.0, min_free_gb=30.0, allow_unlisted_gpu=args.allow_unlisted_gpu)
    lease_token = acquire_cloud_lease(ops_state=args.ops_state, owner=args.owner, stage=args.stage, gpu_info=gpu_info)
    atexit.register(release_cloud_lease, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    max_len = int(model_cfg.get("max_seq_len", 4096))
    max_image_side = int(cfg.get("vision", {}).get("max_image_side", DEFAULT_MAX_IMAGE_SIDE))
    attn_impl = select_attn_implementation()
    write_run_meta(
        args.output_dir,
        stage=args.stage,
        base_model=base_model,
        cfg=cfg,
        gpu_info=gpu_info,
        extra={
            "attn_implementation": attn_impl,
            "stage1_mode": stage1_mode,
            "init_adapter": str(args.init_adapter) if args.init_adapter else None,
            "split_sha256": sha256_path(args.split_json) if args.split_json else None,
            "data_manifest_sha256": sha256_path(resolve_cfg_path(cfg["data_dir"]) / "manifest.json"),
            "prompt_schema_version": "sparse_action_v1",
        },
    )
    write_heartbeat(args.output_dir, stage=args.stage, step=0, status="starting", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)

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
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(base_model, **load_kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if use_qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    elif hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if args.init_adapter is not None:
        model = PeftModel.from_pretrained(
            model, str(args.init_adapter), adapter_name="stage2_action", is_trainable=True
        )
        proj_save = list(getattr(model.peft_config["stage2_action"], "modules_to_save", None) or [])
    else:
        llm_targets, proj_save = detect_multimodal_lora_targets(
            model,
            freeze_vision_encoder=bool(lora_cfg.get("freeze_vision_encoder", True)),
            train_projector_bf16=bool(lora_cfg.get("train_projector_bf16", True)),
            unfreeze_vision_last_n=int(lora_cfg.get("unfreeze_vision_last_n", 0)),
        )

        r_val = int(lora_cfg["stage1_r"] if args.stage == "stage1_alite" else lora_cfg["stage2_r"])
        a_val = int(lora_cfg["stage1_alpha"] if args.stage == "stage1_alite" else lora_cfg["stage2_alpha"])
        peft_cfg = LoraConfig(
            r=r_val,
            lora_alpha=a_val,
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=llm_targets,
            modules_to_save=proj_save or None,
            bias="none",
            task_type="CAUSAL_LM",
        )

        if args.stage != "stage1_alite" and args.stage1_adapter is not None:
            if stage1_mode == "merge":
                if use_qlora:
                    raise RuntimeError("stage1-mode=merge is disabled for 4-bit QLoRA; use stack or replay10")
                model = PeftModel.from_pretrained(model, str(args.stage1_adapter))
                model = model.merge_and_unload()
                model = get_peft_model(model, peft_cfg, adapter_name="stage2_action")
            else:
                # Decoupled dual LoRA: load frozen stage1_alite adapter, stack trainable stage2_action on top.
                # If the backbone/PEFT version rejects simultaneous multi-adapter activation, degrade cleanly to merge.
                model = PeftModel.from_pretrained(
                    model, str(args.stage1_adapter), adapter_name="stage1_alite", is_trainable=False
                )
                try:
                    model.add_adapter("stage2_action", peft_cfg)
                    model.base_model.set_adapter(["stage1_alite", "stage2_action"])
                    for pname, param in model.named_parameters():
                        if "stage1_alite" in pname:
                            param.requires_grad = False
                except Exception as exc:
                    raise RuntimeError(
                        "PEFT adapter stacking failed. Use --stage1-mode replay10 explicitly, "
                        "or run BF16 with --stage1-mode merge."
                    ) from exc
        else:
            adapter_name = "stage1_alite" if args.stage == "stage1_alite" else "stage2_action"
            model = get_peft_model(model, peft_cfg, adapter_name=adapter_name)

    model.print_trainable_parameters()

    allow_think = bool(cfg.get("vision", {}).get("allow_think", False))
    collator = MultimodalSFTCollator(
        processor,
        images_dir=images_dir,
        max_image_side=max_image_side,
        max_len=max_len,
        allow_think=allow_think,
    )

    if args.stage == "stage1_alite":
        lr = float(lora_cfg["stage1_lr"])
        epochs = float(lora_cfg["stage1_epochs"])
    elif args.stage == "rft":
        lr = float(lora_cfg.get("rft_lr", 3.0e-5))
        epochs = float(lora_cfg.get("rft_epochs", 1))
    else:
        lr = float(lora_cfg["stage2_lr"])
        epochs = float(lora_cfg["stage2_epochs"])
    num_workers = int(lora_cfg.get("dataloader_num_workers", 4))
    prefetch_factor = int(lora_cfg.get("dataloader_prefetch_factor", 2)) if num_workers > 0 else None
    eval_bs = int(lora_cfg.get("per_device_eval_batch_size", 2))
    eval_steps = int(lora_cfg.get("eval_steps", lora_cfg.get("save_steps", 50)))
    bf16_optim = "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=int(lora_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=eval_bs,
        prediction_loss_only=True,
        gradient_accumulation_steps=int(lora_cfg["gradient_accumulation_steps"]),
        learning_rate=lr,
        warmup_steps=int(lora_cfg.get("warmup_steps", 10)),
        lr_scheduler_type=str(lora_cfg.get("lr_scheduler_type", "cosine")),
        optim="paged_adamw_8bit" if use_qlora else bf16_optim,
        bf16=True,
        tf32=bool(torch.cuda.is_available()),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=num_workers > 0,
        dataloader_prefetch_factor=prefetch_factor,
        remove_unused_columns=False,
        logging_steps=10,
        save_strategy="steps",
        save_steps=int(lora_cfg.get("save_steps", 50)),
        save_total_limit=int(lora_cfg.get("save_total_limit", 3)),
        eval_strategy="steps" if val_rows else "no",
        eval_steps=eval_steps if val_rows else None,
        seed=seed,
        report_to=[],
    )
    probe_cb = build_checkpoint_probe_marker_callback(
        dev_probe_qids=split.dev[: int(cfg["visual_probe"]["probe_size"])],
        output_dir=args.output_dir,
        max_nrfr_alert=float(cfg["visual_probe"]["max_nrfr_alert"]),
        min_vrg_alert=float(cfg["visual_probe"]["min_vrg_alert"]),
    )
    hb_cb = build_heartbeat_callback(args.output_dir, stage=args.stage, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=collator,
        callbacks=[probe_cb, hb_cb],
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_dir = args.output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    adapter_name = "stage1_alite" if args.stage == "stage1_alite" else "stage2_action"
    with tempfile.TemporaryDirectory(prefix=f".{adapter_name}_export_", dir=str(args.output_dir)) as tmp:
        try:
            model.save_pretrained(tmp, selected_adapters=[adapter_name])
        except TypeError as exc:
            raise RuntimeError("Installed PEFT lacks selected_adapters support required by the adapter contract") from exc
        _flatten_adapter_files(Path(tmp), final_dir, adapter_name)
    processor.save_pretrained(str(final_dir))
    required = [final_dir / "adapter_config.json"]
    if not any((final_dir / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        required.append(final_dir / "adapter_model.safetensors")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Adapter export incomplete: {missing}")
    merged_base_manifest = Path(base_model) / "merged_base_manifest.json"
    stage1_merged_info: dict = {}
    if args.stage != "stage1_alite" and merged_base_manifest.is_file():
        merged_meta = json.loads(merged_base_manifest.read_text(encoding="utf-8"))
        eq = merged_meta.get("equivalence_checks") or {}
        if not eq or not all(eq.values()):
            raise RuntimeError(f"Invalid stage1_merged_base manifest (failed equivalence_checks): {merged_base_manifest}")
        if not merged_meta.get("stage1_adapter_sha256") or not merged_meta.get("source_base_model"):
            raise RuntimeError(f"Incomplete stage1_merged_base manifest provenance: {merged_base_manifest}")
        stage1_merged_info = {
            "stage1_merged_base": str(Path(base_model).resolve()),
            "stage1_merged_base_manifest_sha256": sha256_path(merged_base_manifest),
            "stage1_source_base_model": merged_meta["source_base_model"],
            "stage1_adapter_sha256": merged_meta["stage1_adapter_sha256"],
        }
    init_adapter_info: dict = {}
    if args.init_adapter is not None:
        init_manifest_path = args.init_adapter / "adapter_manifest.json"
        init_meta = json.loads(init_manifest_path.read_text(encoding="utf-8")) if init_manifest_path.is_file() else {}
        init_adapter_info = {
            "init_adapter": str(args.init_adapter.resolve()),
            "init_adapter_sha256": init_meta.get("sha256"),
        }
    manifest = {
        "adapter_name": adapter_name,
        "base_model": base_model,
        "stage": args.stage,
        "qlora_4bit": use_qlora,
        "stage1_mode": stage1_mode,
        **stage1_merged_info,
        **init_adapter_info,
        "modules_to_save": proj_save,
        "sha256": _sha256_tree(final_dir),
    }
    (final_dir / "adapter_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Done] Saved {args.stage} adapter & processor to {args.output_dir / 'final_adapter'}")


if __name__ == "__main__":
    main()
