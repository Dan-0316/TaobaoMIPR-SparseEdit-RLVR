"""Shared cloud GPU utilities: real GPU/T4 guard, split validation, multimodal LoRA setup,
and checkpoint blind-image / NRFR probe callback.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from taobao_mipr.adapters.mipr_loader import load_mipr_dataset
from taobao_mipr.domain.actions import parse_action
from taobao_mipr.domain.schemas import SplitAssignment
from taobao_mipr.domain.splits import assert_no_leakage, make_split
from taobao_mipr.pipeline.prompts import resolve_query_image_path

HEX16_RE = re.compile(r"\b[0-9a-f]{16}\b")
_VISION_KEYWORDS = ("vision_tower", "visual", "vision_model", "image_encoder", "siglip", "vit")
_PROJECTOR_KEYWORDS = (
    "multi_modal_projector",
    "mm_projector",
    "merger",
    "vision_proj",
    "vision_adapter",
    "connector",
    "projector",
)
_QLORA_SKIP_MODULES = [
    "lm_head",
    "patch_embedding",
    "vision_tower",
    "model.vision_tower",
    "vision_adapter",
    "model.vision_adapter",
    "vision_projection",
    "model.vision_projection",
    "visual",
    "model.visual",
    "vision_model",
    "model.vision_model",
    "multi_modal_projector",
    "model.multi_modal_projector",
    "mm_projector",
    "merger",
    "model.visual.merger",
    "mtp",
]


def build_qlora_bnb_config():
    """Keep Vision Encoder, Projector, lm_head, and mtp in native BF16 while NF4-quantizing the LLM."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=list(_QLORA_SKIP_MODULES),
    )


def resolve_cfg_path(raw_path: str | Path, root: Path = ROOT) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else root / p


def select_attn_implementation(preferred: str = "flash_attention_2") -> str:
    """Use flash_attention_2 only when already installed; otherwise fall back to PyTorch SDPA."""
    if preferred == "flash_attention_2" and importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    if preferred == "flash_attention_2":
        print("[Attn] flash_attn not installed; falling back cleanly to attn_implementation='sdpa'.")
        return "sdpa"
    return preferred


def extra_pretrained_kwargs() -> dict:
    """Disable online community kernel fetches in transformers 5.x offline environments."""
    try:
        from transformers import PreTrainedModel

        if hasattr(PreTrainedModel, "set_use_kernels"):
            return {"use_kernels": False}
    except Exception:
        pass
    return {}


def render_chat_prompt(
    processor,
    messages: list[dict],
    *,
    add_generation_prompt: bool,
    allow_think: bool = False,
) -> str:
    """Render multimodal chat prompts with model-native thinking disabled when action-only.

    - Qwen3.8 templates default to `enable_thinking=True` (`<think>\\n`), which breaks SFT
      prompt-prefix alignment and exhausts the 48-token action budget in Arena/RL.
    - Muse-Glimmer templates default to `reasoning_effort='xhigh'` (512 private `to=self`
      tokens) and leave `<|start|>assistant` open without a recipient; setting `low` and
      prefilling ` to=user<|message|>` aligns generation prompts with supervised turns.
    """
    template = getattr(processor, "chat_template", None)
    if not template:
        tok = getattr(processor, "tokenizer", None)
        template = getattr(tok, "chat_template", "") or ""
    kwargs: dict = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    is_muse = "reasoning_effort_map" in template and "assistant to=" in template
    if "enable_thinking" in template:
        kwargs["enable_thinking"] = False
    elif is_muse:
        kwargs["reasoning_effort"] = "low" if not allow_think else "medium"
    rendered = processor.apply_chat_template(messages, **kwargs)
    if is_muse and add_generation_prompt and not allow_think and rendered.endswith("<|start|>assistant"):
        rendered += " to=user<|message|>"
    return rendered


def _safe_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or None
    except Exception:
        return None


def _pkg_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def write_run_meta(
    output_dir: Path,
    *,
    stage: str,
    base_model: str,
    cfg: dict,
    gpu_info: dict | None = None,
    extra: dict | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "utc_started": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "base_model": base_model,
        "git_commit": _safe_git_commit(),
        "python": sys.version.split()[0],
        "packages": _pkg_versions(("torch", "transformers", "peft", "trl", "bitsandbytes", "vllm")),
        "gpu": gpu_info,
        "config": cfg,
        "extra": extra or {},
    }
    target = output_dir / "run_meta.json"
    target.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def write_heartbeat(
    output_dir: Path,
    *,
    stage: str,
    step: int,
    loss: float | None = None,
    status: str = "running",
    extra: dict | None = None,
    ops_state: Path | None = None,
    owner: str | None = None,
    lease_token: str | None = None,
) -> Path:
    """Atomically write `heartbeat.json` for Antigravity/Codex dual watchdog inspection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(output_dir)
    payload: dict = {
        "utc_ts": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "stage": stage,
        "step": int(step),
        "loss": round(float(loss), 6) if loss is not None else None,
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "status": status,
    }
    if extra:
        payload.update(extra)
    tmp = output_dir / "heartbeat.json.tmp"
    target = output_dir / "heartbeat.json"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    if ops_state is not None:
        if not owner or not lease_token:
            raise ValueError("ops_state synchronization requires owner and lease_token")
        sync_ops_state(
            ops_state,
            owner=owner,
            lease_token=lease_token,
            stage=stage,
            step=step,
            loss=loss,
            status=status,
            extra=extra,
        )
    return target


def acquire_cloud_lease(*, ops_state: Path, owner: str, stage: str, gpu_info: dict) -> str:
    module_path = ROOT / "scripts" / "ops" / "watchdog.py"
    spec = importlib.util.spec_from_file_location("taobao_mipr_ops_watchdog", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load watchdog module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.acquire_gpu_owner(ops_state, owner=owner, gpu_model=str(gpu_info.get("gpu_name")), stage=stage)
    state = json.loads(ops_state.read_text(encoding="utf-8"))
    return str(state["lease_token"])


def release_cloud_lease(*, ops_state: Path, owner: str, lease_token: str) -> None:
    module_path = ROOT / "scripts" / "ops" / "watchdog.py"
    spec = importlib.util.spec_from_file_location("taobao_mipr_ops_watchdog", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load watchdog module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.release_gpu_owner(ops_state, owner=owner, lease_token=lease_token)


def sync_ops_state(
    state_path: Path,
    *,
    owner: str,
    lease_token: str,
    stage: str,
    step: int,
    loss: float | None = None,
    status: str = "running",
    extra: dict | None = None,
) -> dict:
    """Forward a heartbeat to the shared lease-aware watchdog state manager."""
    module_path = ROOT / "scripts" / "ops" / "watchdog.py"
    spec = importlib.util.spec_from_file_location("taobao_mipr_ops_watchdog", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load watchdog module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sync_run_state(
        state_path,
        owner=owner,
        lease_token=lease_token,
        stage=stage,
        step=step,
        loss=loss,
        status=status,
        extra=extra,
    )


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_heartbeat_callback(output_dir: Path, *, stage: str, ops_state: Path | None = None, owner: str | None = None, lease_token: str | None = None):
    """HF TrainerCallback updating `heartbeat.json` on log, save, and train completion."""
    from transformers import TrainerCallback

    class HeartbeatCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            loss = logs.get("loss") if isinstance(logs, dict) else None
            write_heartbeat(output_dir, stage=stage, step=int(state.global_step), loss=loss, status="running", ops_state=ops_state, owner=owner, lease_token=lease_token)
            return control

        def on_save(self, args, state, control, **kwargs):
            write_heartbeat(
                output_dir,
                stage=stage,
                step=int(state.global_step),
                status="running",
                extra={"last_checkpoint": f"checkpoint-{int(state.global_step)}"},
                ops_state=ops_state,
                owner=owner,
                lease_token=lease_token,
            )
            return control

        def on_train_end(self, args, state, control, **kwargs):
            write_heartbeat(output_dir, stage=stage, step=int(state.global_step), status="completed", ops_state=ops_state, owner=owner, lease_token=lease_token)
            return control

    return HeartbeatCallback()


APPROVED_GPU_MARKERS = (
    "H100", "H20", "H800", "A100", "A800", "L40S", "L40", "A6000", "4090", "L4", "A10"
)


def assert_approved_gpu(
    *, min_total_gb: float = 36.0, min_free_gb: float = 30.0, allow_unlisted_gpu: bool = False
) -> dict:
    """Verify real GPU model & free VRAM before training. Explicitly rejects T4 per AGENTS.md."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Refusing CPU execution for multimodal post-training.")
    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gb = total_bytes / (1024**3)
    free_gb = free_bytes / (1024**3)
    info = {
        "gpu_name": props.name,
        "total_vram_gb": round(total_gb, 2),
        "free_vram_gb": round(free_gb, 2),
    }
    print(f"[GPU Check] {info}")
    if "T4" in props.name.upper():
        raise RuntimeError(
            f"Detected T4 ({props.name}). Per AGENTS.md rules, release allocation immediately — "
            "do NOT downgrade model or launch formal training on T4."
        )
    if not allow_unlisted_gpu and not any(marker in props.name.upper() for marker in APPROVED_GPU_MARKERS):
        raise RuntimeError(
            f"Unlisted GPU {props.name!r}. Pass --allow-unlisted-gpu only after explicit hardware approval."
        )
    if total_gb < min_total_gb or free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient GPU VRAM ({info}). Require L40S 48GB or A800/H20 80GB "
            f"(>= {min_total_gb}GB total, >= {min_free_gb}GB free)."
        )
    return info


def load_split_and_dataset(
    data_dir: Path,
    split_json: Path | None,
    seed: int = 42,
    *,
    allow_rebuild_split: bool = True,
):
    dataset = load_mipr_dataset(data_dir, check_manifest=True)
    if split_json is None and not allow_rebuild_split:
        raise ValueError("Formal cloud runs require an explicit --split-json")
    split = SplitAssignment.model_validate_json(split_json.read_bytes()) if split_json else make_split(dataset, seed=seed)
    assert_no_leakage(dataset, split)
    return dataset, split


def validate_sft_jsonl(
    rows: list[dict],
    *,
    allowed_qids: set[str],
    query_images: dict[str, str],
    images_dir: Path | None,
    stage: str,
    check_image_files: bool = False,
) -> dict:
    """Validate Stage 1 A-lite or Stage 2 SFT JSONL strictly (runs even in --dry-run)."""
    if not rows:
        raise ValueError(f"Empty JSONL for stage={stage}")
    seen_ids: set[str] = set()
    missing_images = 0
    for idx, row in enumerate(rows):
        qid = str(row.get("qid", ""))
        eid = str(row.get("example_id", f"{qid}_{idx}"))
        if not qid or qid not in allowed_qids:
            raise ValueError(f"Split leakage detected at row {idx}: qid={qid!r} outside allowed split")
        if eid in seen_ids:
            raise ValueError(f"Duplicate example_id={eid!r}")
        seen_ids.add(eid)
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3 or msgs[-1].get("role") != "assistant":
            raise ValueError(f"Row {idx} (qid={qid}) malformed messages")
        img_url = str(row.get("image_url", ""))
        if query_images.get(qid) != img_url:
            raise ValueError(f"Query image mismatch for qid={qid}")
        user_content = msgs[-2].get("content")
        if not isinstance(user_content, list) or not any(
            isinstance(p, dict) and p.get("type") == "image" for p in user_content
        ):
            raise ValueError(f"Row {idx} (qid={qid}) missing image placeholder")
        user_text = "\n".join(
            p["text"] for p in user_content if isinstance(p, dict) and p.get("type") == "text"
        )
        asst_text = str(msgs[-1]["content"])
        if HEX16_RE.search(user_text) or HEX16_RE.search(asst_text):
            raise ValueError(f"Raw 16-hex did leaked in row {idx} (qid={qid})")
        if stage == "stage2_sft" and "<mode>" not in asst_text:
            raise ValueError(f"Stage 2 SFT row {idx} (qid={qid}) missing <mode> tag")
        if stage == "stage1_alite" and "<best>" not in asst_text:
            raise ValueError(f"Stage 1 A-lite row {idx} (qid={qid}) missing <best> tag")
        if check_image_files and images_dir is not None:
            if resolve_query_image_path(images_dir, img_url) is None:
                missing_images += 1
    if check_image_files and missing_images > 0:
        raise FileNotFoundError(f"{missing_images}/{len(rows)} query images missing under {images_dir}")
    return {"stage": stage, "num_rows": len(rows), "unique_qids": len({str(r['qid']) for r in rows})}


def validate_dpo_jsonl(
    rows: list[dict],
    *,
    allowed_qids: set[str],
    query_images: dict[str, str],
    images_dir: Path | None,
    check_image_files: bool = False,
) -> dict:
    if not rows:
        raise ValueError("Empty DPO JSONL")
    seen_pairs: set[str] = set()
    missing_images = 0
    for idx, row in enumerate(rows):
        qid = str(row.get("qid", ""))
        pid = str(row.get("pair_id", f"{qid}_{idx}"))
        if not qid or qid not in allowed_qids:
            raise ValueError(f"Split leakage in DPO row {idx}: qid={qid!r}")
        if pid in seen_pairs:
            raise ValueError(f"Duplicate pair_id={pid!r}")
        seen_pairs.add(pid)
        if row.get("chosen") == row.get("rejected") or not row.get("chosen") or not row.get("rejected"):
            raise ValueError(f"Invalid chosen/rejected pair at {pid}")
        prompt_messages = row.get("prompt_messages")
        if not isinstance(prompt_messages, list) or len(prompt_messages) < 2:
            raise ValueError(f"Missing prompt_messages at {pid}")
        user_messages = [m for m in prompt_messages if isinstance(m, dict) and m.get("role") == "user"]
        if not user_messages or not isinstance(user_messages[-1].get("content"), list):
            raise ValueError(f"Missing multimodal user content at {pid}")
        user_content = user_messages[-1]["content"]
        if not any(isinstance(part, dict) and part.get("type") == "image" for part in user_content):
            raise ValueError(f"Missing image placeholder at {pid}")
        serialized_prompt = json.dumps(prompt_messages, ensure_ascii=False)
        if HEX16_RE.search(serialized_prompt):
            raise ValueError(f"Raw 16-hex did leaked in prompt at {pid}")
        for label, text in (("chosen", str(row["chosen"])), ("rejected", str(row["rejected"]))):
            action, error = parse_action(text, allow_think=False)
            if error is not None or action is None:
                raise ValueError(f"Invalid {label} action at {pid}: {error}")
        if float(row.get("reward_margin", 0.0)) <= 0.0:
            raise ValueError(f"Non-positive reward_margin at {pid}")
        img_url = str(row.get("image_url", ""))
        if query_images.get(qid) != img_url:
            raise ValueError(f"Image mismatch for DPO qid={qid}")
        if check_image_files and images_dir is not None:
            if resolve_query_image_path(images_dir, img_url) is None:
                missing_images += 1
    if check_image_files and missing_images > 0:
        raise FileNotFoundError(f"{missing_images}/{len(rows)} DPO query images missing under {images_dir}")
    return {"num_pairs": len(rows), "unique_qids": len({str(r['qid']) for r in rows})}


def detect_multimodal_lora_targets(
    model,
    *,
    freeze_vision_encoder: bool = True,
    train_projector_bf16: bool = True,
    unfreeze_vision_last_n: int = 0,
) -> tuple[list[str], list[str]]:
    """Dynamically inspect named modules so Vision Encoder stays frozen, Projector trains in BF16,
    and LLM linear layers receive LoRA across any 2026 VLM (Muse-Glimmer / Qwen3.8 / Gemma4).
    """
    import torch.nn as nn

    llm_linear_names: list[str] = []
    projector_modules: list[str] = []
    vision_linear_names: list[str] = []

    for name, module in model.named_modules():
        low = name.lower()
        if low.startswith("mtp.") or ".mtp." in low:
            continue
        is_proj = any(k in low for k in _PROJECTOR_KEYWORDS)
        is_vis = any(k in low for k in _VISION_KEYWORDS) and not is_proj
        if is_proj and isinstance(module, nn.Linear):
            projector_modules.append(name)
        elif is_vis and isinstance(module, nn.Linear):
            vision_linear_names.append(name)
        elif not is_vis and not is_proj and isinstance(module, nn.Linear):
            if not low.endswith("lm_head"):
                llm_linear_names.append(name)

    if freeze_vision_encoder:
        for pname, param in model.named_parameters():
            low = pname.lower()
            is_proj = any(k in low for k in _PROJECTOR_KEYWORDS)
            is_vis = any(k in low for k in _VISION_KEYWORDS) and not is_proj
            if is_vis:
                param.requires_grad = False

    if unfreeze_vision_last_n > 0 and vision_linear_names:
        llm_linear_names.extend(vision_linear_names[-unfreeze_vision_last_n * 4 :])

    modules_to_save = projector_modules if train_projector_bf16 else []
    if not llm_linear_names:
        raise RuntimeError("No language-model linear LoRA targets detected")
    if train_projector_bf16 and not projector_modules:
        raise RuntimeError("No multimodal projector detected while train_projector_bf16=true")
    vision_overlap = [
        name for name in llm_linear_names
        if any(word in name.lower() for word in _VISION_KEYWORDS)
    ]
    if vision_overlap:
        raise RuntimeError(f"Vision modules leaked into LLM LoRA targets: {vision_overlap[:5]}")
    return llm_linear_names, modules_to_save


def build_checkpoint_probe_marker_callback(
    *,
    dev_probe_qids: list[str],
    output_dir: Path,
    max_nrfr_alert: float = 35.0,
    min_vrg_alert: float = 0.5,
):
    """Mark checkpoints for an external, serialized visual probe.

    A 48G card cannot run the training process and a vLLM probe concurrently. This callback
    records a pending probe instead of pretending to execute rollback in-process.
    """
    from transformers import TrainerCallback

    class CheckpointVisualProbeCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            log_path = output_dir / "visual_probe_checkpoints.jsonl"
            entry = {
                "global_step": int(state.global_step),
                "epoch": float(state.epoch or 0.0),
                "probe_qids_count": len(dev_probe_qids),
                "max_nrfr_alert": max_nrfr_alert,
                "min_vrg_alert": min_vrg_alert,
                "status": "pending_external_probe",
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return control

    return CheckpointVisualProbeCallback()


# Backwards-compatible import for older cloud entrypoints. New code should use the honest name.
build_blind_probe_callback = build_checkpoint_probe_marker_callback
