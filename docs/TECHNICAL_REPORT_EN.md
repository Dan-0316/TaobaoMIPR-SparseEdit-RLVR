# TaobaoMIPR-SparseEdit-RLVR Technical Handbook: Safe E-Commerce Multimodal Reranking via 30B VLM Sparse Editing & 50:50 Quota-Balanced Dr.GRPO

[中文](TECHNICAL_REPORT.md) | **English** | [Project Page (Auto-Language)](https://dan-0316.github.io/TaobaoMIPR-SparseEdit-RLVR/?lang=en)

This technical handbook documents the design, training pipeline, and empirical verification of **TaobaoMIPR-SparseEdit-RLVR**. Built on the Chinese multimodal shopping benchmark [MIPR](https://arxiv.org/abs/2611.22509) (`leequeue/MIPR`), we frame multimodal product reranking as a pure open-source VLM post-training task: zero commercial APIs during training or inference, and no external GBDT router. We intentionally adopt a **third-party general-purpose open-source VLM (`Muse-Glimmer-1.5-30B`) independent of the Alibaba/Taobao/Qwen ecosystem** to perform sparse reranking and native risk control.

On the 528-query leak-free frozen test set—constrained strictly to **Embedding Top-20** candidates (query image + item title/category only)—our model reaches **`nDCG@10 = 64.67`** (`+3.14` over same-window Top-20 official baseline, `p < 0.0001`; `+2.85` over full-window Top-50 official baseline, `p = 0.0016`; `+1.47` over zero-shot, `p = 0.0056`), reduces original Top-1 `L1` degradation to **`4.89%`** (vs `14.29% / 15.41%` for official Top-20 / Top-50), and cuts single-concurrency P95 latency from `1600 ms` to **`984 ms`**.

![Frozen Test Main Results](figures/en/fig1_main_test_results.png)

---

## 1. Motivation: Why Full-List Rewriting Breaks Rank 1

Existing open-source rerankers typically follow two paths: pointwise cross-encoders scoring Top-50/Top-100 independently, or generative listwise models emitting long chains of thought or full permutations. Auditing the complete 3,522-query MIPR corpus (3,013 unique query images, 30,731 items, 447,809 human judgments) surfaces two structural facts:

1. **Severe Top-1 degradation**: Across the 1,656 queries where initial Embedding Rank 1 is already `L1`, the official dedicated reranking baseline (Top-50) replaces **301** of them with non-`L1` items—an **`18.18%`** full-corpus Top-1 degradation rate (`15.41%` on the 528-query frozen test set).
2. **Sparse Top-20 edits capture most of the headroom**: Restricting edits strictly to real Embedding Top-20 with `promote <= 5, demote <= 3` already yields an oracle ceiling of **`72.41` nDCG@10** (88.2% of full Top-20 permutation space) and **`71.69` SCR@10** (99.5%).

The core job of a production reranker is therefore to **decide first whether Rank 1 should move at all, then edit only a few high-leverage slots**.

---

## 2. Four Core Designs

Standard hygiene—connected-component anti-leakage splits (`2,945` groups → `2,466` Train / `528` Dev / `528` Test), hiding 16-digit item IDs behind randomized short indices `1..20`, and never treating `UNK` as negative—is enforced throughout the data pipeline. Below are the four non-standard choices that drive the results.

### 2.1 Tri-State Hard-Bound Sparse Editing (`K / L / E`)

We compress the action space into a **1-token mode tag + sparse index lists**, validated by a deterministic executor:

| Mode Tag | Meaning | Deterministic Executor Guarantee |
|---|---|---|
| `<mode>K</mode>` | Keep | Zero list edits; returns original Top-20 untouched |
| `<mode>L</mode>` | Lock Top-1 | **Physically blocks any touch to Rank 1**; edits Ranks 2–20 only (`promote <= 5, demote <= 3`) |
| `<mode>E</mode>` | Edit | Must replace Rank 1 (`promote <= 5, demote <= 3`) |

Typical output is 15–25 tokens (`0-token` action-only):

```xml
<mode>L</mode><promote>7,12,4</promote><demote>3,18</demote>
```

- Mode `L` structurally enforces **0% Top-1 degradation** whenever Rank 1 looks right.
- All three mode tags are equal length (`1 token`), enabling unbiased logprob gating at Pass 1.
- Raw format illegality drops to **`0.00%`** across the entire frozen test set after post-training.

### 2.2 Out-of-Pool Contrastive Warmup (`A-lite`) with Distribution Isolation

Outside Embedding Top-20 sit **7,072 `L1`** and **7,576 hard negative `N1`** annotations. Injecting them into Top-20 lists would shift the list distribution away from serving; dropping them wastes fine-grained multimodal supervision. We decouple training into two stages:

- **Stage 1 (`A-lite`)**: Sample 1–2 compact **2–4 item same-leaf contrastive packs** per training query strictly from out-of-pool items (3,570 packs covering 11,021 out-of-pool slots focused on `L1 vs N1` and `L1 vs N2`), then losslessly merge Stage 1 BF16 LoRA + Projector weights into the base model.
- **Stage 2 (Top-20 Action SFT/RFT)**: Train strictly on real Embedding Top-20 lists while retaining all 2,466 training queries (including all 1,147 orig-Top-1=`L1` safety anchors).

### 2.3 Post-Filter 50:50 Quota-Balanced Dr.GRPO

Reward is computed strictly within the real Top-20 candidate pool with three clean tiers:

$$R(a) = \begin{cases} -1.0, & \text{invalid syntax or mode-binding violation} \\ -p_{\text{safe}}, & \text{safety violation (orig Top-1=L1 degraded / new N1 in Top-3 / new N2 at Top-1)} \\ \frac{2}{3}\Delta\widetilde{\mathrm{nDCG@10}} + \frac{1}{3}\Delta\widetilde{\mathrm{SCR@10}} - 0.02 \cdot C_{\text{edit}}, & \text{safe pass (}\texttt{K}\text{ naturally scores } 0\text{)} \end{cases}$$

We run single-step on-policy **Dr.GRPO** (removing length division and group std division so 7-token `K` and 25-token `E` do not suffer length asymmetry) with `G=4` zero-variance filtering and non-negative Schulman k3 KL.

In the first RL pass (`v1`), zero-variance filtering caused subtle **safety-anchor starvation**: even with 25% anchors in the sampling queue, already-accurate RFT anchors frequently produced all-`L` zero-variance groups and were dropped, leaving **>85% of effective update slots on aggressive `E` queries**. Dev degradation rebounded from `7.82%` to `12.76%`.

Our fix (`balanced_grad_anchors: true` in `scripts/cloud/train_dr_grpo.py`, `configs/post_train_h800_dr_grpo_v2.yaml`) combines:
1. **Post-filter 50:50 query quota balancing**: Every `grad_accum=4` step waits until it collects **exact 2 non-zero-variance safety anchors + 2 non-zero-variance hard queries** (dropped zero-variance groups never consume a slot).
2. **Tighter risk guardrails**: `safety_penalty = -0.55`, `kl_coef = 0.08`, `lr = 8e-6`, `48` updates.

Mean KL dropped 2.7× (`0.0074 → 0.0028`), Dev degradation halved to **`5.76%`**, and Frozen Test degradation fell to **`4.89%`**.

### 2.4 Router-Free Two-Tier Early-Stopping Inference

During Pass 1 greedy decoding, we read the probability margin at the 1-token `<mode>` position. Requests with `margin >= 0.20` (~85%, calibrated strictly on Dev and frozen in `results/gating/`) pass immediately in 1 sample; boundary requests reuse the prefix KV cache for `K=3` Top-1 ID majority voting, downgrading disagreements to `L` or `K`. Average compute across all 528 test queries is **`1.15–1.18` samples/query** with zero external router models.

---

## 3. Training Setup & Compute Budget

Pre-training head-to-head screening on 64 Dev queries in native BF16 on H800 showed `Muse-Glimmer-1.5-30B` leading `Qwen/Qwen3.8-27B` by `+2.16` zero-shot nDCG@10 (`65.60 vs 63.44`), `0.00%` format error (vs `3.13%`), and `2.4×` faster BF16 training steps—while remaining completely independent of the Alibaba/Taobao/Qwen ecosystem.

All training and vLLM evaluation ran on a single **NVIDIA H800-80G** in native BF16 LoRA (frozen Vision Encoder, trainable BF16 Projector + LLM `all-linear` LoRA `r=16, α=32`, ~174M trainable params):

| Stage | Data | Goal | Peak VRAM | Wall Time |
|---|---|---|---:|---:|
| **Stage 1 · A-lite** | 3,570 out-of-pool packs (1 ep) | Fine-grained multimodal discrimination, then lossless merge | ~65 GB | ~2.0 h |
| **Stage 2 · Action SFT** | 2,466 real Top-20 queries (2 ep) | Learn `K / L / E` sparse editing contract | ~72 GB | ~1.8 h |
| **Stage 2.5 · RFT** | 2,168 verified positive rollouts (1 ep) | Reinforce high-gain trajectories (accuracy Pareto point) | ~72 GB | ~1.0 h |
| **Stage 4 · 50:50 Dr.GRPO** | 48 balanced updates (`G=4, ga=4`) | Cut Top-1 degradation below 5% while keeping top nDCG | ~69 GB | ~0.9 h |

Total end-to-end training takes **~5.7 hours** on one H800-80G (`configs/post_train.yaml` provides 48 GB QLoRA compatibility).

---

## 4. Experimental Results

### 4.1 528-Query Frozen Test Main Table (`concurrency = 1`)

| Model (Frozen Test, `n=528`, `c=1`) | nDCG@10 `↑` | L1@1 `↑` | Net L1@1 `↑` | SCR@10 `↑` | Top1_N2 `↓` | Top-1 Deg `↓` | Illegal `↓` | P50 / P95 `↓` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Embedding Top-20 | 51.81 | 50.38% | +0 | 63.36 | 20.64% | 0.00% | — | — |
| Official Baseline (Same-Window Top-20) | 61.54 | 63.45% | +69 | 70.30 | 16.48% | 14.29% | — | — |
| Official Baseline (Full-Window Top-50) | 61.82 | 61.55% | +59 | 72.92 | 17.23% | 15.41% | — | — |
| Muse-30B Zero-Shot (3rd-Party General) | 63.20 | 64.77% | +76 | 68.89 | 16.10% | 0.75% | 0.00% | 875 / 1600 ms |
| **Stage 2.5 RFT (Ours, Top-20)** | 64.65 | **68.56%** | **+96** | 69.22 | 11.55% | 6.02% | **0.00%** | **634** / 993 ms |
| **Stage 4 Dr.GRPO (Ours, Top-20)** | **64.67** | 67.99% | +93 | **69.31** | **10.80%** | **4.89%** | **0.00%** | 635 / **984 ms** |

> Notes:
> 1. **Statistical significance** (5,000-resample cluster-paired bootstrap across 441 anti-leakage groups; full JSON in `results/metrics/paired_bootstrap_ci.json`): `Dr.GRPO` beats Official Top-20 by **`+3.14`** (`[+1.65, +4.61]`, `p < 0.0001`), Official Top-50 by **`+2.85`** (`[+1.19, +4.52]`, `p = 0.0016`), and Zero-Shot by **`+1.47`** (`[+0.44, +2.54]`, `p = 0.0056`); `Dr.GRPO vs RFT` ties on `nDCG@10` (`+0.03`, `p = 0.9364`) while pushing degradation from `6.02%` to `4.89%`.
> 2. **Pool & baseline notes**: `Net L1@1` is net Top-1 `L1` gain over Embedding Top-20. Because the official baseline is a pointwise cross-encoder (with candidate images), restricting it to initial Embedding Top-20 is mathematically identical to running it on Top-20. In Top-50 `SCR@10` (`72.92`), `25.2%` of Top-10 entries come from ranks 21–50 (`6.57%` unjudged vs `0.28%` for ours); on the same Top-20 pool, the `SCR@10` gap narrows to `0.99`, while multi-category `L1@1_mc` reaches `71.54%` (vs `65.13%` Top-20 / `62.82%` Top-50). Zero-Shot's `0.75%` degradation reflects a `74.6%` lock rate, resulting in only `24.77%` `L1@1` on Top-1 N2 rescue queries below.

#### Core Hard-Scenario Breakdown (Frozen Test)

| Hard Scenario | Metric | Official (Top-20) | Official (Top-50) | Muse-30B Zero-Shot | Stage 2.5 RFT | **Stage 4 Dr.GRPO** |
|---|---|---:|---:|---:|---:|---:|
| **Deictic / Visual-Heavy** (56.6%) | nDCG@10 `↑` / L1@1 `↑` / Deg `↓` | 58.65 / 60.20% / 17.52% | 58.26 / 57.86% / 18.25% | 60.25 / 62.88% / 0.00% | 61.79 / **67.22%** / 5.84% | **62.18** / 66.56% / **3.65%** |
| **Orig Top-1 N2 Rescue** (20.6%) | nDCG@10 `↑` / L1@1 `↑` / N2 Left `↓` | 47.08 / 41.28% / 44.04% | 48.17 / 39.45% / 43.12% | 46.05 / 24.77% / 66.06% | **50.70** / **52.29%** / **30.28%** | 50.53 / 49.54% / 33.94% |

### 4.2 Quality–Safety Pareto Frontier

![Quality vs Safety Pareto Frontier](figures/en/fig2_pareto_frontier.png)

Dev progression transfers cleanly to Frozen Test: `RFT` maximizes Top-1 hit (`68.56%`, `Net L1@1 = +96`), while `50:50 Dr.GRPO` holds `nDCG@10` at **`64.67`** and pushes degradation inside the 5% threshold (`4.89%`, mode mix `K 11.0% / L 53.0% / E 36.0%`).

### 4.3 Key Ablation: Post-Filter 50:50 Quota Balance + Risk Guardrails

![Post-Filter 50:50 Quota-Balanced Dr.GRPO Ablation](figures/en/fig3_rl_balance_ablation.png)

| Online RL Setup (both initialized from Stage 2.5 RFT) | Post-Filter Anchor Share | Mean / Max KL `↓` | Dev nDCG@10 `↑` | Dev Deg `↓` | Safety Cohort (`n=243`) `↑` |
|---|---|---:|---:|---:|---:|
| Dr.GRPO (Unbalanced, `anchor=25%`, `p=-0.35`, `KL=0.04`) | `<15%` | `0.0074 / 0.0220` | 61.59 | 12.76% | 74.56 (55 err. `E` / 31 deg) |
| **Dr.GRPO (50:50 Quota Balance + `p=-0.55` + `KL=0.08`)** | **Exact `50.0%`** | **`0.0028 / 0.0085`** | **62.22** | **5.76%** | **76.38 (19 err. `E` / 14 deg)** |

### 4.4 Unseen Generalization, Visual Grounding & Permutation Stability

![Unseen Generalization and Visual Grounding Audit](figures/en/fig4_generalization_and_grounding.png)

- **Anti-memorization (`All-L1-Unseen`, `n=159`)**: `RFT` and `Dr.GRPO` achieve **`72.06`** and **`71.60`** (`L1@1 74.84% / 72.33%`, `Top1_N2 11.32% / 13.84%`, beating Zero-Shot's `70.44% / 15.72%`), clearly higher than `All-L1-Seen` (`63.17 / 63.70`, where `Dr.GRPO` degradation is just `1.32%`).
- **Visual Credit Audit**: Blur → Blank → Mismatch perturbations yield monotonic Visual Reliance Gaps (`+1.99 → +2.34 → +5.01`), with deictic queries (`n=299`) dropping far more sharply than explicit-title queries (`n=229`)—up to **`+5.70 / +5.68`** under mismatch with `>75%` action flip rate.
- **5-Seed Short-Index Permutation**: Randomizing displayed indices `1..20` across seeds `101–105` yields `64.47 ± 0.13` (Top-10 Jaccard `90.06%`) for `RFT` and `64.15 ± 0.23` (Top-1 agreement `83.28%`) for `Dr.GRPO`.

### 4.5 Gating Curve & 80-Query Blind Multimodal Evaluation

![Gating Curve and 80-Query Blind Multimodal Eval](figures/en/fig5_gating_and_blind_eval.png)

On 80 stratified Frozen Test queries (model names hidden, A/B order randomized, judged with query image + Top-5 titles by `Gemini Neon XHigh`, comparing `Dr.GRPO` Top-20 vs Official Baseline Top-50):
- Overall win rate **`66.25%`** (`53W / 22L / 5T`); Top-1 disagreement (`n=56`) **`73.21%`**; high-confidence (`n=45`) **`75.56%`**; Orig Top-1 `N2` trap **`87.5%`** (`14:2`); multi-category **`75.0%`** (`12:4`).
- 25-query A/B-swapped re-check agreement: **`96.0%`** (Cohen's $\kappa = 0.9273$); agreement with official MIPR human labels: **`80.56%`**. (Offline human rating UI generator is provided in `scripts/eval/build_blind_review_ui.py`.)

---

## 5. Limitations & Next Step: Conditional Short-Think on Boundary Queries

Splitting the 528 test queries into `266` orig-Top-1=`L1` safe queries, **`225` rescuable queries** (orig Top-1 non-`L1`, at least one `L1` in Top-20), and `37` no-`L1`-in-Top-20 queries exposes the exact ceiling of `0-token` direct action output (reproducible directly from `results/predictions/`):

| Model (Frozen Test, `n=528`) | Attempted `E` (`n=225`) | Rescued to `L1` `↑` | Missed via `K/L` `↓` | Wrong `E` Swap `↓` | Orig Top-1 `L1` Deg (`n=266`) `↓` |
|---|---:|---:|---:|---:|---:|
| Muse-30B Zero-Shot | 110 (48.9%) | 78 (34.7%) | 115 (51.1%) | 32 (14.2%) | **2 / 266 (0.75%)** |
| Stage 2.5 RFT | 158 (70.2%) | **112 (49.8%)** | **67 (29.8%)** | 46 (20.4%) | 16 / 266 (6.02%) |
| **Stage 4 Dr.GRPO** | 140 (62.2%) | 106 (47.1%) | 85 (37.8%) | **34 (15.1%)** | 13 / 266 (4.89%) |

Because the model must commit to `<mode>` on token 1 with zero scratchpad, `Dr.GRPO` still conservatively picks `K/L` on `85` rescuable queries (`37.8%`) and swaps incorrectly on `34`. Rather than enabling long CoT globally, the natural upgrade is **conditional short-think**: keep `0-token` decoding for the ~80%–85% high-confidence Pass 1 requests, and invoke the pre-reserved causal `<=64-token` `<think>...</think><mode>...</mode>` slot strictly when `margin < 0.20` (~15%–20% boundary traffic).

---

## 6. Repository Map & CPU Reproduction

```text
TaobaoMIPR-SparseEdit-RLVR/
├── configs/      # H800 BF16, Dr.GRPO v2, and 48GB QLoRA YAML configs
├── results/      # Leak-free split.json, frozen gating manifests, paired CIs, 3 test JSONLs
├── src/          # Tri-state executor, anti-leakage splits, 3-tier reward, two-tier gating
├── scripts/      # Data prep, SFT/RFT/Dr.GRPO training, vLLM eval, blind review UI
└── tests/        # 59 regression tests (clean clone: 51 passed / 8 skipped)
```

```bash
export PYTHONPATH=src
pytest -q
python scripts/run_offline_smoke.py --data-dir data/fixtures --output-dir artifacts/offline_smoke --verify-full
python scripts/eval/aggregate_reports.py --data-dir data/raw --split-json results/split.json --partition test --normal-jsonl results/predictions/test_dr_grpo_v2_normal.jsonl --out-json artifacts/reverify_dr_grpo_v2.json
```

### References
- **MIPR**: *A Benchmark for Reasoning-Intensive Multimodal Intent-to-Product Retrieval with Multi-Category Solutions* ([arXiv:2611.22509](https://arxiv.org/abs/2611.22509) · [leequeue/MIPR](https://huggingface.co/datasets/leequeue/MIPR))
- **Dr.GRPO**: *Understanding R1-Zero-Like Training: A Critical Perspective*
- **Stack**: `meta-models/Muse-Glimmer-1.5-30B`, `transformers`, `peft`, `vllm`
