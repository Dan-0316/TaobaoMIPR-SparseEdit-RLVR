"""Cloud arena benchmark with real multimodal inference and a three-step stress test."""
from __future__ import annotations

import argparse
import atexit
import gc
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/cloud"))

from common import (
    acquire_cloud_lease,
    assert_approved_gpu,
    build_qlora_bnb_config,
    detect_multimodal_lora_targets,
    extra_pretrained_kwargs,
    load_split_and_dataset,
    render_chat_prompt,
    resolve_cfg_path,
    release_cloud_lease,
    select_attn_implementation,
    write_heartbeat,
)
from taobao_mipr.domain.actions import build_candidate_mapping, execute_action
from taobao_mipr.evaluation.metrics import evaluate
from taobao_mipr.pipeline.prompts import build_stage2_messages, load_query_image_pil


def _assert_mode_token_contract(tokenizer) -> dict[str, str]:
    modes = ("K", "L", "E")
    encoded = {
        mode: tokenizer.encode(f"<mode>{mode}</mode>", add_special_tokens=False)
        for mode in modes
    }
    prefix_len = 0
    while all(len(encoded[mode]) > prefix_len for mode in modes):
        tokens = {encoded[mode][prefix_len] for mode in modes}
        if len(tokens) != 1:
            break
        prefix_len += 1
    branch_ids = [encoded[mode][prefix_len] if len(encoded[mode]) > prefix_len else None for mode in modes]
    if any(token_id is None for token_id in branch_ids) or len(set(branch_ids)) != len(modes):
        raise RuntimeError(f"Mode tags do not have a single shared-prefix branch: {encoded}")
    suffixes = [encoded[mode][prefix_len + 1 :] for mode in modes]
    if not all(suffix == suffixes[0] for suffix in suffixes[1:]):
        raise RuntimeError(f"Mode tags do not share a common suffix: {encoded}")
    mode_token_map = {
        mode: tokenizer.decode([encoded[mode][prefix_len]], clean_up_tokenization_spaces=False)
        for mode in modes
    }
    return mode_token_map


def _assert_target_contract(llm_targets: list[str], projector_modules: list[str]) -> None:
    vision_words = ("vision", "visual", "vit", "siglip", "image_encoder", "vision_tower")
    if not projector_modules:
        raise RuntimeError("No multimodal projector was detected")
    if not llm_targets:
        raise RuntimeError("No language-model LoRA target was detected")
    overlap = [name for name in llm_targets if any(word in name.lower() for word in vision_words)]
    if overlap:
        raise RuntimeError(f"Vision modules leaked into LLM LoRA targets: {overlap[:5]}")


def _build_inputs(processor, model, messages, image):
    prompt = render_chat_prompt(processor, messages, add_generation_prompt=True, allow_think=False)
    return processor(text=[prompt], images=[image], add_special_tokens=False, return_tensors="pt").to(model.device)


def _run_zero_shot(model, processor, dataset, qids: list[str], *, top_k: int, seed: int, max_new_tokens: int, images_dir: Path, max_image_side: int) -> dict:
    from taobao_mipr.domain.schemas import RankingEntry
    records = {}
    latencies: list[float] = []
    invalid = 0
    sample_outputs: list[dict] = []
    for qid in qids:
        entry = dataset.embedding_run[qid]
        mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=seed)
        messages = build_stage2_messages(
            dataset.queries[qid], entry.ranked[:top_k], mapping, dataset.corpus,
            allow_think=False, images_dir=images_dir, require_image=True, for_openai_api=False,
        )
        image = load_query_image_pil(images_dir, dataset.queries[qid].image_url, max_side=max_image_side)
        inputs = _build_inputs(processor, model, messages, image)
        started = time.perf_counter()
        with __import__("torch").no_grad():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        latencies.append((time.perf_counter() - started) * 1000.0)
        tokenizer = getattr(processor, "tokenizer", processor)
        prompt_len = inputs["input_ids"].shape[1]
        text = tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True)
        execution = execute_action(text, entry, mapping, top_k=top_k, allow_think=False)
        invalid += int(not execution.valid)
        if len(sample_outputs) < 5:
            sample_outputs.append({"qid": qid, "valid": execution.valid, "error": execution.error_reason, "raw": text[:200]})
        records[qid] = execution.ranked
    run = {qid: RankingEntry(qid=qid, ranked=ranked) for qid, ranked in records.items()}
    metrics = evaluate(dataset, run, qids=qids)
    return {
        "metrics": {key: metrics[key] for key in ("ndcg@10", "top1_n2", "scr@10") if key in metrics},
        "raw_invalid_rate": invalid / max(1, len(qids)) * 100.0,
        "p50_latency_ms": statistics.median(latencies) if latencies else 0.0,
        "p95_latency_ms": float(__import__("numpy").percentile(latencies, 95)) if latencies else 0.0,
        "sample_outputs": sample_outputs,
    }


def _stress_three_steps(model, processor, dataset, qid: str, *, top_k: int, seed: int, steps: int, images_dir: Path, max_image_side: int) -> dict:
    import torch

    entry = dataset.embedding_run[qid]
    mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=seed)
    messages = build_stage2_messages(
        dataset.queries[qid], entry.ranked[:top_k], mapping, dataset.corpus,
        allow_think=False, images_dir=images_dir, require_image=True, for_openai_api=False,
    ) + [{"role": "assistant", "content": "<mode>K</mode>"}]
    image = load_query_image_pil(images_dir, dataset.queries[qid].image_url, max_side=max_image_side)
    full_text = render_chat_prompt(processor, messages, add_generation_prompt=False, allow_think=False)
    inputs = processor(text=[full_text], images=[image], add_special_tokens=False, return_tensors="pt").to(model.device)
    if not any(key not in {"input_ids", "attention_mask"} for key in inputs):
        raise RuntimeError("Multimodal stress batch has no visual tensors")
    labels = inputs["input_ids"].clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
    model.train()
    losses: list[float] = []
    started = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(**inputs, labels=labels)
        loss = output.loss
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("Non-finite stress loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return {"stress_steps": steps, "stress_loss_last": losses[-1], "stress_sec_per_step": (time.perf_counter() - started) / max(1, steps)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/post_train.yaml")
    parser.add_argument("--split-json", type=Path, required=False)
    parser.add_argument("--models", type=str, default=None, help="Comma-separated arena preset names.")
    parser.add_argument("--local-models-root", type=Path, default=None, help="Prefer local model directories named by repository basename.")
    parser.add_argument("--dev-sample-size", type=int, default=64)
    parser.add_argument("--stress-steps", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=ROOT / "artifacts/arena/arena_report.json")
    parser.add_argument("--ops-state", type=Path, default=ROOT / "artifacts/ops/run_state.json")
    parser.add_argument("--owner", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--allow-unlisted-gpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate arena plan & dev split only.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.split_json is None and not args.dry_run:
        raise ValueError("--split-json is required for a real arena run")
    ds, split = load_split_and_dataset(resolve_cfg_path(cfg["data_dir"]), args.split_json, seed=int(cfg["seed"]))
    presets = list(cfg["arena"]["primary_finalists"]) + list(cfg["arena"].get("optional_probes", []))
    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        presets = [p for p in presets if p["name"] in wanted]
    else:
        presets = list(cfg["arena"]["primary_finalists"])
    if not presets:
        raise ValueError("No arena candidate models selected")
    dev_subset = split.dev[: min(args.dev_sample_size, len(split.dev))]
    images_dir = resolve_cfg_path(cfg["images_dir"])
    max_image_side = int(cfg.get("vision", {}).get("max_image_side", 768))
    plan = {"candidates": presets, "dev_subset_size": len(dev_subset), "stress_steps": args.stress_steps, "top_k": int(cfg["top_k"]), "b1_only_query_image": int(cfg["vision"]["candidate_images_top_k"]) == 0}
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, ensure_ascii=False, indent=2))
        return

    if args.owner is None:
        raise ValueError("--owner is required for formal arena")
    gpu_info = assert_approved_gpu(min_total_gb=36.0, min_free_gb=30.0, allow_unlisted_gpu=args.allow_unlisted_gpu)
    lease_token = acquire_cloud_lease(ops_state=args.ops_state, owner=args.owner, stage="arena", gpu_info=gpu_info)
    atexit.register(release_cloud_lease, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    write_heartbeat(args.output_json.parent, stage="arena", step=0, status="starting", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    results = []
    for preset in presets:
        model = processor = None
        try:
            write_heartbeat(args.output_json.parent, stage="arena", step=0, status="running", extra={"candidate": preset["name"]}, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
            model_id = preset["model_id"]
            model_source = model_id
            if args.local_models_root is not None:
                local_candidate = args.local_models_root / model_id.rsplit("/", 1)[-1]
                if local_candidate.is_dir():
                    model_source = str(local_candidate)
            use_qlora = bool(preset.get("qlora_4bit", True))
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            load_kwargs: dict = {"torch_dtype": torch.bfloat16, "device_map": "auto", "trust_remote_code": True, "attn_implementation": select_attn_implementation(), **extra_pretrained_kwargs()}
            if use_qlora:
                load_kwargs["quantization_config"] = build_qlora_bnb_config()
            processor = AutoProcessor.from_pretrained(model_source, trust_remote_code=True)
            mode_token_map = _assert_mode_token_contract(getattr(processor, "tokenizer", processor))
            model = AutoModelForImageTextToText.from_pretrained(model_source, **load_kwargs)
            load_sec = round(time.perf_counter() - t0, 2)
            llm_targets, proj_save = detect_multimodal_lora_targets(model)
            _assert_target_contract(llm_targets, proj_save)
            zero_shot = _run_zero_shot(model, processor, ds, dev_subset, top_k=int(cfg["top_k"]), seed=int(cfg["seed"]), max_new_tokens=48, images_dir=images_dir, max_image_side=max_image_side)
            if use_qlora:
                model = prepare_model_for_kbit_training(model)
            else:
                if hasattr(model, "config"):
                    model.config.use_cache = False
                model.gradient_checkpointing_enable()
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
            model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=llm_targets, modules_to_save=proj_save, bias="none", task_type="CAUSAL_LM"))
            stress = _stress_three_steps(model, processor, ds, dev_subset[0], top_k=int(cfg["top_k"]), seed=int(cfg["seed"]), steps=args.stress_steps, images_dir=images_dir, max_image_side=max_image_side)
            with tempfile.TemporaryDirectory(prefix="arena_adapter_") as tmp:
                model.save_pretrained(tmp)
                processor.save_pretrained(tmp)
                model.load_adapter(tmp, adapter_name="reload_probe", is_trainable=False)
                model.set_adapter("default")
            results.append({"name": preset["name"], "model_id": model_id, "model_source": model_source, "mode_token_map": mode_token_map, "qlora_4bit": use_qlora, "load_sec": load_sec, "total_sec": round(time.perf_counter() - t0, 2), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2), "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad), "total_params": sum(p.numel() for p in model.parameters()), "llm_target_count": len(llm_targets), "projector_bf16_modules": len(proj_save), "zero_shot": zero_shot, "stress": stress})
        except Exception as exc:
            results.append({"name": preset["name"], "model_id": preset["model_id"], "status": "failed", "error": str(exc), "traceback": traceback.format_exc()})
        finally:
            del model, processor
            gc.collect()
            torch.cuda.empty_cache()

    write_heartbeat(args.output_json.parent, stage="arena", step=len(results), status="completed", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"gpu": gpu_info, "dev_subset_size": len(dev_subset), "arena_results": results}
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
