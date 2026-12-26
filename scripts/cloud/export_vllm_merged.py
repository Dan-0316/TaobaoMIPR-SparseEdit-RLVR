"""Export an ephemeral BF16 merged model for local vLLM serving (preserves BF16 Projector modules_to_save).

vLLM 0.35.0 `--enable-lora` restricts `modules_to_save` to `['classifier', 'score']`, rejecting
multimodal Projector weights. On H800 native BF16, lossless `merge_and_unload()` preserves both
LLM LoRA and BF16 Projector weights while running faster in vLLM with zero LoRA kernel overhead.
Delete the ephemeral output directory immediately after the vLLM evaluation / RFT block finishes.
"""
from __future__ import annotations

import argparse
import atexit
import gc
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/cloud"))

from common import (
    acquire_cloud_lease,
    assert_approved_gpu,
    extra_pretrained_kwargs,
    release_cloud_lease,
    select_attn_implementation,
)
from export_stage1_merged_base import _assert_disjoint_output_dir, _sha256_adapter_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/post_train_h800_bf16.yaml")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Clean existing ephemeral output-dir first.")
    parser.add_argument("--ops-state", type=Path, default=ROOT / "artifacts/ops/run_state.json")
    parser.add_argument("--owner", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--allow-unlisted-gpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if bool(cfg["model"].get("qlora_4bit", False)):
        raise RuntimeError("export_vllm_merged requires native BF16 (qlora_4bit: false)")
    _assert_disjoint_output_dir(args.output_dir, args.base_model, args.adapter, allow_existing=args.dry_run or args.overwrite)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "base_model": args.base_model,
                    "adapter": str(args.adapter),
                    "output_dir": str(args.output_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.owner is None:
        raise ValueError("--owner is required for ephemeral vLLM BF16 merge")
    manifest_path = args.adapter / "adapter_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing adapter_manifest.json under {args.adapter}")
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    if meta.get("qlora_4bit") is not False:
        raise RuntimeError(f"Adapter manifest does not confirm qlora_4bit=false: {manifest_path}")
    actual_sha = _sha256_adapter_dir(args.adapter)
    if meta.get("sha256") != actual_sha:
        raise ValueError(f"Adapter sha256 mismatch: expected={meta.get('sha256')}, actual={actual_sha}")

    gpu_info = assert_approved_gpu(min_total_gb=36.0, min_free_gb=30.0, allow_unlisted_gpu=args.allow_unlisted_gpu)
    lease_token = acquire_cloud_lease(ops_state=args.ops_state, owner=args.owner, stage="export_vllm_merged", gpu_info=gpu_info)
    atexit.register(release_cloud_lease, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if args.overwrite and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
        "attn_implementation": select_attn_implementation(),
        **extra_pretrained_kwargs(),
    }
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(args.base_model, **load_kwargs)
    peft_model = PeftModel.from_pretrained(base_model, str(args.adapter), is_trainable=False)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(args.output_dir), safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(str(args.output_dir))

    vllm_meta = {
        "ephemeral": True,
        "base_model": args.base_model,
        "source_adapter": str(args.adapter.resolve()),
        "source_adapter_sha256": actual_sha,
        "source_stage": meta.get("stage"),
        "stage1_merged_base": meta.get("stage1_merged_base"),
    }
    (args.output_dir / "vllm_merged_meta.json").write_text(
        json.dumps(vllm_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    del peft_model, merged, base_model, processor
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(vllm_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
