"""Pure local open-source vLLM evaluation, RFT sampling, Visual Credit Audit, and 5-seed permutation runner.

Zero external commercial APIs. Supports checkpoint resume and unified latency timing.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/cloud"))

from common import resolve_cfg_path
from common import acquire_cloud_lease, release_cloud_lease, write_heartbeat
from taobao_mipr.adapters.local_vllm import (
    LocalVLLMSparseReranker,
    assert_local_vllm_url,
    read_local_model_ids,
    sha256_path,
)
from taobao_mipr.adapters.mipr_loader import load_mipr_dataset
from taobao_mipr.domain.actions import build_candidate_mapping
from taobao_mipr.domain.schemas import ActionExecution, InferenceRecord, RankingEntry, SplitAssignment
from taobao_mipr.domain.splits import assert_no_leakage, make_split
from taobao_mipr.evaluation.reward import RewardConfig, compute_reward
from taobao_mipr.evaluation.suite import (
    build_seen_unseen_table,
    evaluate_arm_scoreboard,
    sanitize_json,
)
from taobao_mipr.inference.gating import GatingConfig
from taobao_mipr.pipeline.data_builder import write_jsonl
from taobao_mipr.pipeline.prompts import DEFAULT_MAX_IMAGE_SIDE, build_stage2_messages


def _pick_mismatch_url(dataset, group_map: dict[str, str], qid: str, pool_qids: list[str], seed: int) -> str:
    my_group = group_map[qid]
    my_img = dataset.queries[qid].image_url
    others = [
        dataset.queries[q].image_url
        for q in pool_qids
        if group_map[q] != my_group and dataset.queries[q].image_url != my_img
    ]
    if not others:
        raise ValueError(f"Cannot pick mismatched image outside group for qid={qid}")
    rng = random.Random(f"mismatch:{qid}:{seed}")
    return rng.choice(others)


def _sha256_tree(path: Path) -> str:
    if path.is_file():
        return sha256_path(path)
    digest = hashlib.sha256()
    for child in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(child.relative_to(path)).replace("\\", "/").encode("utf-8"))
        digest.update(bytes.fromhex(sha256_path(child)))
    return digest.hexdigest()


def select_best_rft_candidate(
    cands: list[tuple[str, ActionExecution]],
    *,
    entry: RankingEntry,
    grades: dict[str, str],
    treecate: dict[str, str],
    reward_cfg: RewardConfig,
) -> tuple[float, str, ActionExecution] | None:
    """Pick the best safe RFT trajectory without reinforcing 0-reward lazy K on hard queries.

    - Original Top-1 == L1 (safety anchor): accept safe trajectories with reward >= 0.0.
    - Original Top-1 != L1 (hard query): strictly require safe trajectories with reward > 0.0.
    """
    orig_top1_is_l1 = grades.get(entry.ranked[0].did) == "L1"
    best_pair: tuple[float, str, ActionExecution] | None = None
    for raw_txt, ex in cands:
        rb = compute_reward(ex, entry, grades, treecate, config=reward_cfg)
        if rb.tier != "safe":
            continue
        if orig_top1_is_l1:
            if rb.total < 0.0:
                continue
        else:
            if rb.total <= 0.0:
                continue
        if best_pair is None or rb.total > best_pair[0]:
            best_pair = (rb.total, raw_txt, ex)
    return best_pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/post_train.yaml")
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--partition", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--base-url", type=str, default=None, help="Local vLLM URL (localhost only).")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--lora-name", type=str, default=None)
    parser.add_argument("--allow-think", action="store_true")
    parser.add_argument("--candidate-images-top-k", type=int, default=None)
    parser.add_argument("--image-condition", choices=("normal", "blank", "blur", "mismatch"), default="normal")
    parser.add_argument("--permutation-seed", type=int, default=None)
    parser.add_argument("--rft-samples", type=int, default=0, help="If >0, sample N candidates per train query for RFT.")
    parser.add_argument("--rft-retries", type=int, default=2, help="Per-query retry count on transient RFT sampling errors.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Concurrent local vLLM HTTP requests (use 1 for unified single-request P50/P95 latency).",
    )
    parser.add_argument(
        "--warmup-calls",
        type=int,
        default=None,
        help="Unrecorded warmup calls before eval (defaults to local_vllm.warmup_calls in config).",
    )
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--ops-state", type=Path, default=ROOT / "artifacts/ops/run_state.json")
    parser.add_argument("--owner", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate local URL, split & settings only.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    vllm_cfg = cfg["local_vllm"]
    base_url = assert_local_vllm_url(args.base_url or vllm_cfg["base_url"])
    model_name = args.model or vllm_cfg["model_name"]
    served_model_name = args.lora_name or model_name
    top_k = int(cfg["top_k"])
    seed = int(cfg["seed"])
    cand_imgs_k = (
        args.candidate_images_top_k
        if args.candidate_images_top_k is not None
        else int(cfg["vision"].get("candidate_images_top_k", 0))
    )

    dataset = load_mipr_dataset(resolve_cfg_path(cfg["data_dir"]), check_manifest=True)
    split = (
        SplitAssignment.model_validate_json(args.split_json.read_bytes())
        if args.split_json
        else make_split(dataset, seed=seed)
    )
    group_map = assert_no_leakage(dataset, split)
    qids = list(getattr(split, args.partition))
    if args.rft_samples > 0 and args.partition != "train":
        parser.error("RFT sampling is only allowed on partition='train'")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    warmup_calls = (
        int(args.warmup_calls)
        if args.warmup_calls is not None
        else max(0, int(vllm_cfg.get("warmup_calls", 0)))
    )
    if warmup_calls < 0:
        parser.error("--warmup-calls must be >= 0")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "partition": args.partition,
                    "num_qids": len(qids),
                    "base_url": base_url,
                    "model": model_name,
                    "lora_adapter": str(args.lora_adapter) if args.lora_adapter else None,
                    "lora_name": args.lora_name,
                    "top_k": top_k,
                    "allow_think": args.allow_think,
                    "candidate_images_top_k": cand_imgs_k,
                    "image_condition": args.image_condition,
                    "permutation_seed": args.permutation_seed,
                    "rft_samples": args.rft_samples,
                    "rft_retries": args.rft_retries,
                    "concurrency": args.concurrency,
                    "warmup_calls": warmup_calls,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    gating_cfg = GatingConfig(**cfg["gating"])
    max_tok = int(
        vllm_cfg["max_tokens_with_think"] if args.allow_think else vllm_cfg["max_tokens_action_only"]
    )
    images_dir = resolve_cfg_path(cfg["images_dir"])
    max_image_side = int(cfg.get("vision", {}).get("max_image_side", DEFAULT_MAX_IMAGE_SIDE))
    if args.split_json is None:
        raise ValueError("--split-json is required for non-dry-run evaluation")
    if args.owner is None:
        raise ValueError("--owner is required for formal cloud evaluation")
    lease_token = acquire_cloud_lease(ops_state=args.ops_state, owner=args.owner, stage=f"eval_{args.partition}", gpu_info={"gpu_name": "vLLM-local"})
    atexit.register(release_cloud_lease, ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    write_heartbeat(args.out_jsonl.parent, stage=f"eval_{args.partition}", step=0, status="starting", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    if args.lora_adapter is not None:
        if not args.lora_adapter.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {args.lora_adapter}")
        if not args.lora_name:
            raise ValueError("--lora-name is required when --lora-adapter is provided")
    model_ids = read_local_model_ids(base_url)
    if served_model_name not in model_ids:
        raise RuntimeError(
            f"Local vLLM does not advertise requested model/adapter {served_model_name!r}; "
            f"available={model_ids}"
        )
    data_manifest = resolve_cfg_path(cfg["data_dir"]) / "manifest.json"
    if not data_manifest.is_file():
        raise FileNotFoundError(f"Missing data manifest: {data_manifest}")
    merged_meta_path = Path(model_name) / "vllm_merged_meta.json"
    merged_meta = json.loads(merged_meta_path.read_text(encoding="utf-8")) if merged_meta_path.is_file() else {}
    adapter_path_str = (
        str(args.lora_adapter.resolve())
        if args.lora_adapter
        else merged_meta.get("source_adapter")
    )
    adapter_sha = (
        _sha256_tree(args.lora_adapter)
        if args.lora_adapter
        else merged_meta.get("source_adapter_sha256")
    )
    manifest = {
        "base_model": model_name,
        "served_model": served_model_name,
        "adapter_path": adapter_path_str,
        "adapter_sha256": adapter_sha,
        "split_sha256": sha256_path(args.split_json),
        "data_manifest_sha256": sha256_path(data_manifest),
        "partition": args.partition,
        "image_condition": args.image_condition,
        "permutation_seed": args.permutation_seed,
        "allow_think": args.allow_think,
        "candidate_images_top_k": cand_imgs_k,
        "chat_template_kwargs": vllm_cfg.get("chat_template_kwargs"),
        "rft_samples": args.rft_samples,
        "concurrency": args.concurrency,
    }
    manifest_path = args.out_jsonl.with_suffix(args.out_jsonl.suffix + ".manifest.json")
    if args.out_jsonl.exists():
        if not manifest_path.is_file():
            raise RuntimeError(f"Existing output has no manifest: {manifest_path}")
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old_manifest != manifest:
            raise RuntimeError("Existing evaluation output manifest does not match this run")
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    http_client = httpx.Client(
        timeout=float(vllm_cfg["timeout_sec"]),
        limits=httpx.Limits(
            max_connections=args.concurrency + 4,
            max_keepalive_connections=args.concurrency,
        ),
    )
    try:
        reranker = LocalVLLMSparseReranker(
            base_url=base_url,
            model_name=served_model_name,
            images_dir=images_dir,
            require_image=args.image_condition != "blank",
            allow_think=args.allow_think,
            max_think_tokens=int(cfg["vision"]["max_think_tokens"]),
            candidate_images_top_k=cand_imgs_k,
            max_image_side=max_image_side,
            temperature_pass1=float(vllm_cfg["temperature_pass1"]),
            temperature_k3=float(vllm_cfg["temperature_k3"]),
            max_tokens=max_tok,
            timeout_sec=float(vllm_cfg["timeout_sec"]),
            lora_name=args.lora_name,
            guided_regex=vllm_cfg.get("guided_regex"),
            chat_template_kwargs=vllm_cfg.get("chat_template_kwargs"),
            gating_config=gating_cfg,
            client=http_client,
        )

        # RFT rejection sampling mode (train split only) with per-query retries & incremental resume
        if args.rft_samples > 0:
            reward_cfg = RewardConfig(**cfg["reward"], top_k=top_k)
            treecate = dataset.treecate
            qid_order = {q: idx for idx, q in enumerate(qids)}
            rft_retries = max(0, int(args.rft_retries))
            progress_path = args.out_jsonl.with_suffix(args.out_jsonl.suffix + ".done.jsonl")

            done_qids: set[str] = set()
            kept_count = 0
            if args.out_jsonl.exists():
                for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        done_qids.add(str(row["qid"]))
                        kept_count += 1
            if progress_path.exists():
                for line in progress_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        done_qids.add(str(json.loads(line)["qid"]))
            pending_qids = [qid for qid in qids if qid not in done_qids]

            def _sample_rft_one(qid: str) -> tuple[str, dict | None]:
                entry = dataset.embedding_run[qid]
                mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=seed)
                last_exc: Exception | None = None
                cands: list[tuple[str, ActionExecution]] | None = None
                for attempt in range(rft_retries + 1):
                    try:
                        cands = reranker.sample_candidates(
                            dataset.queries[qid], entry, mapping, dataset.corpus, n=args.rft_samples
                        )
                        break
                    except Exception as exc:
                        last_exc = exc
                        if attempt < rft_retries:
                            time.sleep(0.5 * (attempt + 1))
                if cands is None:
                    raise RuntimeError(f"RFT sampling failed for qid={qid} after {rft_retries + 1} attempts") from last_exc
                best_pair = select_best_rft_candidate(
                    cands,
                    entry=entry,
                    grades=dataset.annotations[qid],
                    treecate=treecate,
                    reward_cfg=reward_cfg,
                )
                if best_pair is None:
                    return qid, None
                train_msgs = build_stage2_messages(
                    dataset.queries[qid],
                    entry.ranked[:top_k],
                    mapping,
                    dataset.corpus,
                    allow_think=args.allow_think,
                    images_dir=images_dir,
                    require_image=False,
                    candidate_images_top_k=cand_imgs_k,
                    for_openai_api=False,
                ) + [{"role": "assistant", "content": best_pair[1]}]
                return qid, {
                    "example_id": f"rft_{qid}",
                    "qid": qid,
                    "group_id": group_map[qid],
                    "image_url": dataset.queries[qid].image_url,
                    "reward": round(best_pair[0], 6),
                    "raw_output": best_pair[1],
                    "action": best_pair[2].action.model_dump() if best_pair[2].action else None,
                    "messages": train_msgs,
                }

            args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            write_lock = threading.Lock()
            with args.out_jsonl.open("a", encoding="utf-8") as out_f, progress_path.open("a", encoding="utf-8") as prog_f:
                def _record_rft(qid: str, row: dict | None) -> None:
                    nonlocal kept_count
                    with write_lock:
                        if row is not None:
                            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            out_f.flush()
                            kept_count += 1
                        prog_f.write(json.dumps({"qid": qid, "kept": row is not None}, ensure_ascii=False) + "\n")
                        prog_f.flush()
                        done_qids.add(qid)
                        if len(done_qids) % 50 == 0:
                            write_heartbeat(
                                args.out_jsonl.parent,
                                stage="rft_sampling",
                                step=len(done_qids),
                                status="running",
                                extra={"kept": kept_count},
                                ops_state=args.ops_state,
                                owner=args.owner,
                                lease_token=lease_token,
                            )

                if args.concurrency == 1:
                    for qid in pending_qids:
                        _record_rft(*_sample_rft_one(qid))
                else:
                    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                        futures = [pool.submit(_sample_rft_one, qid) for qid in pending_qids]
                        for fut in as_completed(futures):
                            _record_rft(*fut.result())

            # Canonicalize final RFT output order atomically for deterministic training runs.
            dedup_rows: dict[str, dict] = {}
            if args.out_jsonl.exists():
                for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        dedup_rows[str(row["qid"])] = row
            sorted_rows = [dedup_rows[q] for q in sorted(dedup_rows, key=lambda k: qid_order.get(k, len(qids)))]
            tmp_out = args.out_jsonl.with_suffix(args.out_jsonl.suffix + ".tmp")
            write_jsonl(sorted_rows, tmp_out)
            os.replace(tmp_out, args.out_jsonl)
            print(f"Saved {len(sorted_rows)}/{len(qids)} safe RFT trajectories (concurrency={args.concurrency}) to {args.out_jsonl}")
            write_heartbeat(
                args.out_jsonl.parent,
                stage="rft_sampling",
                step=len(qids),
                status="completed",
                extra={"kept": len(sorted_rows)},
                ops_state=args.ops_state,
                owner=args.owner,
                lease_token=lease_token,
            )
            return

        # Standard / Visual-Audit / Permutation evaluation with checkpoint resume
        completed: dict[str, InferenceRecord] = {}
        if args.out_jsonl.exists():
            for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = InferenceRecord.model_validate_json(line)
                    completed[rec.qid] = rec

        pending_qids = [qid for qid in qids if qid not in completed]

        def _eval_one(qid: str) -> InferenceRecord:
            entry = dataset.embedding_run[qid]
            mapping = build_candidate_mapping(entry, top_k=top_k, shuffle_seed=args.permutation_seed)
            mismatch_url = (
                _pick_mismatch_url(dataset, group_map, qid, qids, seed)
                if args.image_condition == "mismatch"
                else None
            )
            return reranker.rerank(
                dataset.queries[qid],
                entry,
                mapping,
                dataset.corpus,
                image_condition=args.image_condition,
                mismatch_image_url=mismatch_url,
            )

        # Warm up vLLM CUDA graphs & vision pipeline using train qids (zero prefix-cache leakage into dev/test).
        if pending_qids and warmup_calls > 0:
            warmup_pool = list(split.train) if args.partition != "train" and split.train else list(pending_qids)
            for w_idx in range(warmup_calls):
                wq = warmup_pool[w_idx % len(warmup_pool)]
                w_entry = dataset.embedding_run[wq]
                w_mapping = build_candidate_mapping(w_entry, top_k=top_k, shuffle_seed=args.permutation_seed)
                reranker.rerank(
                    dataset.queries[wq],
                    w_entry,
                    w_mapping,
                    dataset.corpus,
                    image_condition="normal" if args.image_condition == "mismatch" else args.image_condition,
                    mismatch_image_url=None,
                )

        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        write_lock = threading.Lock()
        with args.out_jsonl.open("a", encoding="utf-8") as out:
            def _record_result(rec: InferenceRecord) -> None:
                with write_lock:
                    completed[rec.qid] = rec
                    out.write(rec.model_dump_json() + "\n")
                    out.flush()
                    if len(completed) % 10 == 0:
                        write_heartbeat(
                            args.out_jsonl.parent,
                            stage=f"eval_{args.partition}",
                            step=len(completed),
                            status="running",
                            ops_state=args.ops_state,
                            owner=args.owner,
                            lease_token=lease_token,
                        )

            if args.concurrency == 1:
                for qid in pending_qids:
                    _record_result(_eval_one(qid))
            else:
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futures = [pool.submit(_eval_one, qid) for qid in pending_qids]
                    for fut in as_completed(futures):
                        _record_result(fut.result())

        if args.report_dir is not None:
            args.report_dir.mkdir(parents=True, exist_ok=True)
            run_map = {q: RankingEntry(qid=q, ranked=completed[q].ranked) for q in qids}
            summary = {
                "concurrency": args.concurrency,
                "warmup_calls": warmup_calls,
                "core_table_1": evaluate_arm_scoreboard(dataset, split, qids=qids, records=completed),
                "core_table_2_seen_unseen": build_seen_unseen_table(
                    dataset, split, run_map, partition=args.partition, top_k=top_k
                ),
            }
            (args.report_dir / f"eval_{args.partition}_{args.image_condition}.json").write_text(
                json.dumps(sanitize_json(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(f"Completed {len(completed)}/{len(qids)} local vLLM evaluations (concurrency={args.concurrency}) -> {args.out_jsonl}")
        write_heartbeat(args.out_jsonl.parent, stage=f"eval_{args.partition}", step=len(completed), status="completed", ops_state=args.ops_state, owner=args.owner, lease_token=lease_token)
    finally:
        http_client.close()


if __name__ == "__main__":
    main()
