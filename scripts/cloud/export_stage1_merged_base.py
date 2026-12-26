"""Materialize a verified BF16 `stage1_merged_base` from original base + Stage 1 A-lite adapter.

Runs after Stage 1 A-lite BF16 LoRA completes:
  1. Loads original BF16 base + frozen Stage 1 A-lite adapter and records a fixed dev sample's
     top-1/full logits, vision tensor dtype, and greedy sparse-action output.
  2. Executes exact BF16 `merge_and_unload()` and exports `stage1_merged_base` + processor.
  3. Reloads `stage1_merged_base` from disk and verifies logits, `<mode>` token contract,
     vision dtype, and greedy action output match before writing `merged_base_manifest.json`.
"""
from __future__ import annotations

import argparse
import atexit
import gc
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/cloud"))

from arena_benchmark import _assert_mode_token_contract
from common import (
    acquire_cloud_lease,
    assert_approved_gpu,
    extra_pretrained_kwargs,
    load_split_and_dataset,
    release_cloud_lease,
    render_chat_prompt,
    resolve_cfg_path,
    select_attn_implementation,
    sha256_path,
)
from taobao_mipr.domain.actions import build_candidate_mapping, execute_action
from taobao_mipr.pipeline.prompts import DEFAULT_MAX_IMAGE_SIDE, build_stage2_messages, load_query_image_pil


def _probe_model(model, processor, dataset, qid: str, *, images_dir: Path, top_k: int, seed: int, max_image_side: int) -> dict:
    import torch

    entry = dataset.embedding_run[qid]
    mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=seed)
    messages = build_stage2_messages(
        dataset.queries[qid],
        entry.ranked[:top_k],
        mapping,
        dataset.corpus,
        allow_think=False,
        images_dir=images_dir,
        require_image=True,
        for_openai_api=False,
    )
    image = load_query_image_pil(images_dir, dataset.queries[qid].image_url, max_side=max_image_side)
    prompt = render_chat_prompt(processor, messages, add_generation_prompt=True, allow_think=False)
    inputs = processor(
        text=[prompt], images=[image], add_special_tokens=False, return_tensors="pt"
    ).to(model.device)
    vision_dtypes = {
        k: str(v.dtype)
        for k, v in inputs.items()
        if k not in {"input_ids", "attention_mask"} and hasattr(v, "dtype")
    }
    if not vision_dtypes:
        raise RuntimeError("Equivalence probe batch has no visual tensors")
    model.eval()
    with torch.no_grad():
        last_logits = model(**inputs).logits[0, -1, :].float().cpu()
        gen = model.generate(**inputs, do_sample=False, max_new_tokens=48)
    tok = getattr(processor, "tokenizer", processor)
    raw = tok.decode(gen[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    ex = execute_action(raw, entry, mapping, top_k=top_k, allow_think=False)
    return {
        "last_logits": last_logits,
        "vision_dtypes": vision_dtypes,
        "raw_output": raw,
        "valid": ex.valid,
        "mode": ex.action.mode if ex.action else None,
    }


def _sha256_adapter_dir(path: Path) -> str:
    """Recompute train_sft.py's adapter tree hash (all files except adapter_manifest.json)."""
    digest = hashlib.sha256()
    for child in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "adapter_manifest.json"):
        digest.update(str(child.relative_to(path)).replace("\\", "/").encode("utf-8"))
        digest.update(hashlib.sha256(child.read_bytes()).hexdigest().encode("ascii"))
    return digest.hexdigest()


def _collect_vision_param_dtypes(model) -> list[str]:
    vision_keys = ("vision_tower", "vision_adapter", "vision_projection", "visual", "merger", "vision_model", "projector")
    dtypes = sorted({
        str(p.dtype)
        for name, p in model.named_parameters()
        if any(k in name.lower() for k in vision_keys)
    })
    return dtypes


def _assert_disjoint_output_dir(output_dir: Path, base_model: str, stage1_adapter: Path, *, allow_existing: bool = False) -> None:
    out_r = output_dir.resolve()
    adapter_r = stage1_adapter.resolve()
    if out_r == adapter_r or out_r in adapter_r.parents or adapter_r in out_r.parents:
        raise ValueError(f"--output-dir ({out_r}) conflicts with --stage1-adapter ({adapter_r})")
    base_p = Path(base_model)
    if base_p.exists():
        base_r = base_p.resolve()
        if out_r == base_r or out_r in base_r.parents or base_r in out_r.parents:
            raise ValueError(f"--output-dir ({out_r}) conflicts with --base-model ({base_r})")
    if not allow_existing and out_r.exists() and any(out_r.iterdir()):
        raise ValueError(f"--output-dir ({out_r}) is non-empty; use a clean directory to avoid stale merged weights")


def _validate_stage1_adapter_manifest(stage1_adapter: Path, base_model: str) -> dict:
    manifest_path = stage1_adapter / "adapter_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing adapter_manifest.json under {stage1_adapter}")
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    if meta.get("adapter_name") != "stage1_alite" or meta.get("stage") != "stage1_alite":
        raise ValueError(f"Expected stage1_alite adapter manifest, got {meta.get('adapter_name')}/{meta.get('stage')}")
    recorded_base = str(meta.get("base_model") or "")
    if Path(recorded_base).exists() and Path(base_model).exists():
        if Path(recorded_base).resolve() != Path(base_model).resolve():
            raise ValueError(f"Adapter base_model {recorded_base!r} != --base-model {base_model!r}")
    elif recorded_base != base_model:
        raise ValueError(f"Adapter base_model {recorded_base!r} != --base-model {base_model!r}")
    qlora_flag = meta.get("qlora_4bit")
    if qlora_flag is True:
        raise RuntimeError("Stage 1 adapter was trained with 4-bit QLoRA; BF16 merge requires a BF16 adapter")
    run_meta_path = stage1_adapter.parent / "run_meta.json"
    run_meta_qlora = None
    if run_meta_path.is_file():
        run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        run_meta_qlora = run_meta.get("config", {}).get("model", {}).get("qlora_4bit")
        if run_meta_qlora is True:
            raise RuntimeError("Stage 1 run_meta.json indicates qlora_4bit=true; refusing BF16 merge")
    if qlora_flag is not False and run_meta_qlora is not False:
        raise RuntimeError("Fail-closed: neither adapter_manifest.json nor run_meta.json explicitly confirms qlora_4bit=false")
    actual_sha = _sha256_adapter_dir(stage1_adapter)
    expected_sha = meta.get("sha256")
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(f"Stage 1 adapter sha256 mismatch: expected={expected_sha}, actual={actual_sha}")
    return meta


def _sha256_index(model_dir: Path) -> str:
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        return sha256_path(index_file)
    single = model_dir / "model.safetensors"
    if single.is_file():
        return sha256_path(single)
    digest = hashlib.sha256()
    for p in sorted(model_dir.glob("*.safetensors")):
        digest.update(p.name.encode("utf-8"))
        digest.update(str(p.stat().st_size).encode("ascii"))
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/post_train_h800_bf16.yaml")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--stage1-adapter", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true", help="Verify an already-written merged dir without re-saving shards.")
    parser.add_argument("--max-logit-tol", type=float, default=1.5, help="Max abs logit diff across full vocab (64-layer BF16 ULP tolerance).")
    parser.add_argument("--max-mean-logit-tol", type=float, default=0.25, help="Mean abs logit diff tolerance across full vocab.")
    parser.add_argument("--ops-state", type=Path, default=ROOT / "artifacts/ops/run_state.json")
    parser.add_argument("--owner", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--allow-unlisted-gpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if bool(cfg["model"].get("qlora_4bit", False)):
        raise RuntimeError("export_stage1_merged_base requires native BF16 (qlora_4bit: false)")
    _assert_disjoint_output_dir(args.output_dir, args.base_model, args.stage1_adapter, allow_existing=args.dry_run or args.verify_existing)
    ds, split = load_split_and_dataset(resolve_cfg_path(cfg["data_dir"]), args.split_json, seed=int(cfg["seed"]))
    probe_qid = split.dev[0]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "base_model": args.base_model,
                    "stage1_adapter": str(args.stage1_adapter),
                    "output_dir": str(args.output_dir),
                    "probe_qid": probe_qid,
                    "max_logit_tol": args.max_logit_tol,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.owner is None:
        raise ValueError("--owner is required for cloud merge export")
    adapter_manifest = _validate_stage1_adapter_manifest(args.stage1_adapter, args.base_model)

    gpu_info = assert_approved_gpu(min_total_gb=36.0, min_free_gb=30.0, allow_unlisted_gpu=args.allow_unlisted_gpu)
    lease_token = acquire_cloud_lease(ops_state=args.ops_state, owner=args.owner, stage="export_stage1_merged_base", gpu_info=gpu_info)
    atexit.register(release_cloud_lease, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    images_dir = resolve_cfg_path(cfg["images_dir"])
    top_k = int(cfg["top_k"])
    seed = int(cfg["seed"])
    max_image_side = int(cfg.get("vision", {}).get("max_image_side", DEFAULT_MAX_IMAGE_SIDE))
    attn_impl = select_attn_implementation()
    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
        "attn_implementation": attn_impl,
        **extra_pretrained_kwargs(),
    }

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    mode_token_map_before = _assert_mode_token_contract(getattr(processor, "tokenizer", processor))
    base_model = AutoModelForImageTextToText.from_pretrained(args.base_model, **load_kwargs)
    peft_model = PeftModel.from_pretrained(base_model, str(args.stage1_adapter), is_trainable=False)
    before = _probe_model(
        peft_model, processor, ds, probe_qid, images_dir=images_dir, top_k=top_k, seed=seed, max_image_side=max_image_side
    )

    if not args.verify_existing:
        merged = peft_model.merge_and_unload()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(args.output_dir), safe_serialization=True, max_shard_size="5GB")
        processor.save_pretrained(str(args.output_dir))
        del merged
    del peft_model, base_model, processor
    gc.collect()
    torch.cuda.empty_cache()

    # Reload merged base from disk and verify exact behavioral & numerical equivalence
    reloaded_proc = AutoProcessor.from_pretrained(str(args.output_dir), trust_remote_code=True)
    mode_token_map_after = _assert_mode_token_contract(getattr(reloaded_proc, "tokenizer", reloaded_proc))
    reloaded_model = AutoModelForImageTextToText.from_pretrained(str(args.output_dir), **load_kwargs)
    after = _probe_model(
        reloaded_model, reloaded_proc, ds, probe_qid, images_dir=images_dir, top_k=top_k, seed=seed, max_image_side=max_image_side
    )
    param_dtypes = sorted({str(p.dtype) for p in reloaded_model.parameters()})
    vision_param_dtypes = _collect_vision_param_dtypes(reloaded_model)
    del reloaded_model, reloaded_proc
    gc.collect()
    torch.cuda.empty_cache()

    max_abs_diff = float((before["last_logits"] - after["last_logits"]).abs().max().item())
    mean_abs_diff = float((before["last_logits"] - after["last_logits"]).abs().mean().item())
    top1_before = int(before["last_logits"].argmax().item())
    top1_after = int(after["last_logits"].argmax().item())
    vision_params_bf16 = bool(vision_param_dtypes) and all(dt == "torch.bfloat16" for dt in vision_param_dtypes)
    checks = {
        "mode_token_match": mode_token_map_before == mode_token_map_after,
        "vision_input_dtype_match": before["vision_dtypes"] == after["vision_dtypes"],
        "vision_params_bf16": vision_params_bf16,
        "top1_token_match": top1_before == top1_after,
        "raw_output_match": before["raw_output"] == after["raw_output"],
        "mean_logit_within_tol": mean_abs_diff <= args.max_mean_logit_tol,
        "max_logit_within_tol": max_abs_diff <= args.max_logit_tol,
    }
    manifest = {
        "source_base_model": args.base_model,
        "stage1_adapter": str(args.stage1_adapter),
        "stage1_adapter_sha256": adapter_manifest.get("sha256"),
        "merged_index_sha256": _sha256_index(args.output_dir),
        "probe_qid": probe_qid,
        "mode_token_map": mode_token_map_after,
        "param_dtypes": param_dtypes,
        "vision_param_dtypes": vision_param_dtypes,
        "vision_dtypes": after["vision_dtypes"],
        "top1_token_before": top1_before,
        "top1_token_after": top1_after,
        "before_raw_output": before["raw_output"],
        "after_raw_output": after["raw_output"],
        "max_abs_logit_diff": round(max_abs_diff, 6),
        "mean_abs_logit_diff": round(mean_abs_diff, 6),
        "equivalence_checks": checks,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Merged base equivalence check failed: {checks} (max_abs_diff={max_abs_diff})")
    manifest_path = args.output_dir / "merged_base_manifest.json"
    tmp_path = args.output_dir / "merged_base_manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
