# TaobaoMIPR-SparseEdit-RLVR

[中文](README.md) | **English** | [Project Page (Auto-Language)](https://dan-0316.github.io/TaobaoMIPR-SparseEdit-RLVR/?lang=en)

> **Safe multimodal e-commerce reranking via an independent open-source 30B VLM (`Muse-Glimmer-1.5-30B`), tri-state hard-bound sparse editing (`K/L/E`), 50:50 quota-balanced Dr.GRPO (RLVR), and router-free test-time self-consistency gating** — reranking only **Top-20** candidates reaches **`nDCG@10 = 64.67`** on the frozen test set (`+3.14` over same-window Top-20 official baseline, `p < 0.0001`; `+2.85` over full Top-50 official baseline, `p = 0.0016`; `+1.47` over zero-shot, `p = 0.0056`), cuts Top-1 degradation to **`4.89%`** (`3.15×` safer than Top-50 official baseline), and reduces single-concurrency P95 latency by **`-38.5%`** (`1600 → 984 ms`).

A pure open-source VLM post-training project built on the real-world Chinese multimodal shopping benchmark [MIPR](https://arxiv.org/abs/2611.22509): zero commercial APIs in training or inference, and no external GBDT router. We intentionally pick a **third-party general-purpose VLM independent of the Alibaba/Taobao/Qwen ecosystem** (not retrieval-specialized) and constrain it strictly to **Embedding Top-20** candidates (query image + item title/category only) to perform sparse reranking and native two-tier risk control in a single model.

- **Interactive Project Page (Auto ZH/EN)**: [dan-0316.github.io/TaobaoMIPR-SparseEdit-RLVR](https://dan-0316.github.io/TaobaoMIPR-SparseEdit-RLVR/?lang=en)
- **Full Technical Handbook**: [docs/TECHNICAL_REPORT_EN.md](docs/TECHNICAL_REPORT_EN.md) ([中文版](docs/TECHNICAL_REPORT.md))
- **Offline PDF Report (Chinese)**: [docs/TaobaoMIPR_纯开源多模态后训练实验报告.pdf](docs/TaobaoMIPR_纯开源多模态后训练实验报告.pdf)
- **Pretrained LoRA Weights (`v1.0.0`)**: [GitHub Releases v1.0.0](https://github.com/Dan-0316/TaobaoMIPR-SparseEdit-RLVR/releases/tag/v1.0.0)
- **CPU 5-Second Verifiable Artifacts**: [results/](results/) (leak-free `split.json`, frozen gating manifests, paired bootstrap CIs, and 3 frozen-test prediction JSONLs)

![Frozen Test Main Results](docs/figures/en/fig1_main_test_results.png)

---

## Key Design Choices

1. **Tri-State Hard-Bound Sparse Editing (`K / L / E`)**: Replaces full-list rewriting with a 1-token mode tag plus sparse index edits (`promote <= 5, demote <= 3`). Mode `L` physically locks Rank 1 inside a deterministic executor, directly targeting the official reranking baseline's Top-1 degradation (`18.18%` on full 3,522 queries; `15.41%` on the 528-query test split), with `0.00%` raw format errors after post-training.
2. **Out-of-Pool Contrastive Warmup (`A-lite`)**: Uses 447k annotations outside Embedding Top-20 to construct 3,570 compact 2–4 item same-leaf contrastive packs for Stage 1 warmup, then losslessly merges Stage 1 into the base model—harvesting hard out-of-pool negatives without distorting Stage 2's real Top-20 distribution.
3. **Post-Filter 50:50 Quota-Balanced Dr.GRPO**: Fixes "safety-anchor starvation" in online RL where zero-variance group filtering skips most already-correct Top-1=`L1` queries and pushes >85% of effective updates onto aggressive edits. Enforcing exact `2 safety anchors + 2 hard queries` per optimizer step after filtering—paired with stronger risk guardrails (`safety_penalty = -0.55`, `KL = 0.08`, `lr = 8e-6`)—halves Dev degradation from `12.76%` to `5.76%`.
4. **Router-Free Two-Tier Early-Stopping Inference**: Reads the 1-token `<mode>` probability margin directly during Pass 1; high-confidence queries pass immediately, while boundary queries reuse the prefix KV cache for `K=3` Top-1 majority voting (mean `1.15–1.18×` samples), eliminating external GBDT routers.

---

## Main Results (528-Query Frozen Test, `concurrency = 1`)

| Model (Frozen Test, `n=528`, `c=1`) | nDCG@10 `↑` | L1@1 `↑` | Net L1@1 `↑` | Top1_N2 `↓` | Top-1 Deg `↓` | P50 / P95 `↓` |
|---|---:|---:|---:|---:|---:|---|
| Embedding Top-20 | 51.81 | 50.38% | +0 | 20.64% | 0.00% | — |
| Official Baseline (Same-Window Top-20) | 61.54 | 63.45% | +69 | 16.48% | 14.29% | — |
| Official Baseline (Full-Window Top-50) | 61.82 | 61.55% | +59 | 17.23% | 15.41% | — |
| Muse-30B Zero-Shot (3rd-Party General) | 63.20 | 64.77% | +76 | 16.10% | 0.75% | 875 / 1600 ms |
| **Stage 2.5 RFT (Ours, Top-20)** | 64.65 | **68.56%** | **+96** | 11.55% | 6.02% | **634** / 993 ms |
| **Stage 4 Dr.GRPO (Ours, Top-20)** | **64.67** | 67.99% | +93 | **10.80%** | **4.89%** | 635 / **984 ms** |

> Note: `Net L1@1` is net Top-1 `L1` gain over Embedding Top-20 (rescues minus degradations). Because the official baseline is a pointwise cross-encoder, restricting it to initial Embedding Top-20 is mathematically identical to running it directly on Top-20. Cluster-paired bootstrap (5,000 resamples, [results/metrics/paired_bootstrap_ci.json](results/metrics/paired_bootstrap_ci.json)): `Dr.GRPO` beats Official Top-20 by **`+3.14`** (`p < 0.0001`), Official Top-50 by **`+2.85`** (`p = 0.0016`), and Zero-Shot by **`+1.47`** (`p = 0.0056`); `Dr.GRPO vs RFT` ties on `nDCG@10` (`p = 0.9364`) while pushing degradation below 5%. Same-window `SCR@10` is `69.31 vs 70.30` (`25.2%` of Official Top-50's Top-10 items come from ranks 21–50; multi-category `L1@1_mc` reaches `71.54% vs 62.82%`).

### Core Hard-Scenario Breakdown (Frozen Test)

| Hard Scenario | Metric | Official (Top-20) | Official (Top-50) | Muse-30B Zero-Shot | Stage 2.5 RFT | **Stage 4 Dr.GRPO** |
|---|---|---:|---:|---:|---:|---:|
| **Deictic / Visual-Heavy** (56.6%) | nDCG@10 `↑` / L1@1 `↑` / Deg `↓` | 58.65 / 60.20% / 17.52% | 58.26 / 57.86% / 18.25% | 60.25 / 62.88% / 0.00% | 61.79 / **67.22%** / 5.84% | **62.18** / 66.56% / **3.65%** |
| **Orig Top-1 N2 Rescue** (20.6%) | nDCG@10 `↑` / L1@1 `↑` / N2 Left `↓` | 47.08 / 41.28% / 44.04% | 48.17 / 39.45% / 43.12% | 46.05 / 24.77% / 66.06% | **50.70** / **52.29%** / **30.28%** | 50.53 / 49.54% / 33.94% |

- **Generalization & Visual Grounding**: `All-L1-Unseen` reaches `71.60–72.06` (`L1@1 72.33%–74.84%`, outperforming `All-L1-Seen` `63.17–63.70`); mismatched-image perturbation `VRG = +5.01 / +5.28` (deictic `+5.68 / +5.70`); 5-seed short-index permutation mean `64.47 ± 0.13` / `64.15 ± 0.23`.
- **80-Query Blind Multimodal Eval** (`Dr.GRPO` Top-20 vs Official Top-50, judged by `Gemini Neon XHigh`): overall win rate **`66.25%`**, Top-1 disagreement subset **`73.21%`**, Top-1 N2 trap stratum **`87.5%`**; 25-query A/B-swapped re-check agreement **`96.0%`** ($\kappa = 0.9273$), `80.56%` agreement with official MIPR human annotations.
- **Compute & Next Step**: All four stages run on a single **NVIDIA H800-80G** in native BF16 LoRA (~**5.7 hours** total, `65–72 GB` peak VRAM). Next step: trigger the pre-reserved `<=64-token` causal `<think>` slot selectively on `Pass 1` low-margin queries (`margin < 0.20`); see [docs/TECHNICAL_REPORT_EN.md](docs/TECHNICAL_REPORT_EN.md) Section 5.

![Quality vs Safety Pareto Frontier](docs/figures/en/fig2_pareto_frontier.png)

---

## Pretrained Weights (`v1.0.0`)

Reproducible BF16 LoRA archives (including full BF16 `Projector` weights) are hosted at **[GitHub Releases `v1.0.0`](https://github.com/Dan-0316/TaobaoMIPR-SparseEdit-RLVR/releases/tag/v1.0.0)**. Because Stage 2.5 RFT and Stage 4 v2 Dr.GRPO are trained on top of the lossless Stage 1 merged base, always download **`stage1_alite_muse30b_bf16.tar.gz`** first:

| Archive | Role | Size | Adapter Subdir | SHA-256 |
|---|---|---:|---|---|
| `stage1_alite_muse30b_bf16.tar.gz` | **Stage 1 A-lite Prerequisite** | 478.70 MB | `final_adapter/` | `fe1037bb665512eacf34e194bfe7a160823dcc9789fd4b1b8f926699c3013700` |
| `stage2_rft_muse30b_bf16.tar.gz` | **Stage 2.5 RFT Accuracy Point** (`L1@1 68.56%`) | 478.53 MB | `final_adapter/` | `b31a93e365eb680f8bba10820569aed5ed13f831345d29afa97b91d2a79f00bb` |
| `stage4_dr_grpo_v2_muse30b_bf16.tar.gz` | **Stage 4 v2 Dr.GRPO Safety Champion** (`Deg 4.89%`) | 478.52 MB | `final_dr_grpo_adapter/` | `d102fa87d25733cbacb0014c19c2a7d717fed53b4b9994c7c9bc4e6844106b4f` |

### Two-Step Loading (Stage 4 v2 Dr.GRPO Example)

```bash
mkdir -p weights/stage1_alite weights/stage4_dr_grpo_v2
sha256sum stage1_alite_muse30b_bf16.tar.gz stage4_dr_grpo_v2_muse30b_bf16.tar.gz
tar -xzf stage1_alite_muse30b_bf16.tar.gz -C weights/stage1_alite
tar -xzf stage4_dr_grpo_v2_muse30b_bf16.tar.gz -C weights/stage4_dr_grpo_v2

# Step 1: Losslessly merge Stage 1 into meta-models/Muse-Glimmer-1.5-30B
python scripts/cloud/export_stage1_merged_base.py \
  --config configs/post_train_h800_bf16.yaml \
  --base-model meta-models/Muse-Glimmer-1.5-30B \
  --stage1-adapter weights/stage1_alite/final_adapter \
  --split-json results/split.json \
  --output-dir /models/Muse-stage1-merged --owner antigravity

# Step 2: Merge final adapter for vLLM BF16 serving (or swap to weights/stage2_rft/final_adapter)
python scripts/cloud/export_vllm_merged.py \
  --config configs/post_train_h800_bf16.yaml \
  --base-model /models/Muse-stage1-merged \
  --adapter weights/stage4_dr_grpo_v2/final_dr_grpo_adapter \
  --output-dir /tmp/vllm_serve_merged --overwrite --owner antigravity
```

```python
# Direct transformers + peft loading (no local split file required)
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained("meta-models/Muse-Glimmer-1.5-30B", torch_dtype=torch.bfloat16, device_map="auto")
stage1_merged = PeftModel.from_pretrained(base, "weights/stage1_alite/final_adapter").merge_and_unload()
model = PeftModel.from_pretrained(stage1_merged, "weights/stage4_dr_grpo_v2/final_dr_grpo_adapter")
```

---

## Quick Start

### 1. Local CPU Verification (No GPU Required)

```bash
export PYTHONPATH=src

# 59 regression tests (clean clone without data/raw: 51 passed, 8 skipped; full data CPU: 55 passed, 4 skipped)
pytest -q
python scripts/run_offline_smoke.py --data-dir data/fixtures --output-dir artifacts/offline_smoke --verify-full

# Download MIPR annotations and re-verify Frozen Test headline metrics in 5 seconds on CPU
python scripts/prepare/download_mipr.py --download-query-images --audit-query-images
python scripts/eval/aggregate_reports.py --data-dir data/raw --split-json results/split.json --partition test --normal-jsonl results/predictions/test_dr_grpo_v2_normal.jsonl --out-json artifacts/reverify_dr_grpo_v2.json
```

### 2. Full H800-80G Native BF16 Pipeline

Configs live in [configs/post_train_h800_bf16.yaml](configs/post_train_h800_bf16.yaml), [configs/post_train_h800_dr_grpo_v2.yaml](configs/post_train_h800_dr_grpo_v2.yaml), and [configs/post_train.yaml](configs/post_train.yaml) (48 GB QLoRA compatible). See [docs/TECHNICAL_REPORT_EN.md](docs/TECHNICAL_REPORT_EN.md) for the full reproduction guide, ablations, and case studies.

---

## License

Code, documentation, and released LoRA weights are distributed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**. Upstream dataset (`leequeue/MIPR`) and base model (`meta-models/Muse-Glimmer-1.5-30B`) remain subject to their respective upstream licenses.
