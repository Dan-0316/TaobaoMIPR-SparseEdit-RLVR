# TaobaoMIPR-SparseEdit-RLVR

> **基于第三方通用开源 VLM（`Muse-Glimmer-1.5-30B`）三态稀疏编辑（`K/L/E`）+ 50:50 查询配额平衡 Dr.GRPO（RLVR）与无外挂 Test-Time 自一致门控的淘宝多模态商品重排** — 仅受限重排 **Top-20** 候选即在冻结测试集达 **`nDCG@10 = 64.67`**（超越 **Top-50** 官方专精重排基线 **`+2.85`**，`p = 0.0016`；超越同底座 Zero-Shot **`+1.47`**，`p = 0.0056`）、头部反降率压低至 **`4.89%`**（较官方重排基线 **`3.15×`** 更安全）、单并发 P95 延迟降低 **`-38.5%`**（`1600 → 984 ms`）。

面向淘宝真实中文多模态导购基准 [MIPR](https://arxiv.org/abs/2611.22509) 的纯开源 VLM 后训练项目：训练与推理链路完全不调用外部商业 API，也不外挂 GBDT 路由器。我们特意选用**独立于阿里/淘宝/Qwen 生态的第三方通用开源视觉语言模型**（非检索重排特训模型，无同源电商体系的数据或领域模式偏置），在**仅可见 Embedding Top-20 候选**（对照官方专精重排基线可访问 **Top-50** 且逐条编码候选商品图）的严格约束下，单次前向完成 **Top-20 三态稀疏改榜** 与 **内生二级早停风控**。

- **完整技术手册（推荐阅读）**：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- **离线 PDF 报告**：[docs/TaobaoMIPR_纯开源多模态后训练实验报告.pdf](docs/TaobaoMIPR_纯开源多模态后训练实验报告.pdf)
- **预训练 LoRA 权重（`v1.0.0`）**：[GitHub Releases · v1.0.0](https://github.com/Dan-0316/TaobaoMIPR-SparseEdit-RLVR/releases/tag/v1.0.0)
- **CPU 秒级可复算结果包**：[results/](results/)（含防泄漏 `split.json`、冻结门控配置、配对 Bootstrap CI 与 3 份 Frozen Test 逐题预测）

![Frozen Test 主结果对比](docs/figures/fig1_main_test_results.png)

---

## 核心亮点（和常规重排有什么不同？）

1. **三态硬绑定稀疏改榜（`K / L / E`）**：把全列表重写替换为 1-token 模式标签 + 最多升 5 降 3 的稀疏编辑。`L` 模式通过确定性执行器物理锁死第 1 名，直接针对官方专精重排基线的头部反降痛点（全量 3,522 题 `18.18%`，528 题测试集 `15.41%`），训练后格式非法率为 `0.00%`。
2. **池外对比热身（A-lite）**：利用 Top-20 之外的 44.7 万标注构造 3,570 个 2–4 件同叶子类目微对比包做 Stage 1 热身并无损合并，既盘活池外强负例，又不污染 Stage 2 的真实 Top-20 分布。
3. **过滤后 50:50 查询配额平衡 Dr.GRPO**：解决了在线 RL 中零方差组过滤导致安全锚点被大量跳过、有效更新向激进改榜偏移的问题；在每步更新中强制凑齐 `2 安全锚点 + 2 难题`（查询槽位严格 50:50），配合强控损参数（安全惩罚 `-0.55`、`KL = 0.08`、`lr = 8e-6`），把 Dev 反降率从 `12.76%` 压低到 `5.76%`。
4. **无外挂路由器的二级早停推理**：直接读取 1-token `<mode>` 概率差（margin），高置信单次放行，边界题复用前缀 KV Cache 做 `K=3` Top-1 共识投票（平均仅 `1.15–1.18×` 采样），彻底省掉外挂小模型路由链路。

---

## 主要结果（528 题 Frozen Test，单并发 `c=1`）

| 模型（Frozen Test, `n=528`, `c=1`） | nDCG@10 `↑` | L1@1 `↑` | SCR@10 `↑` | Top1_N2 `↓` | 头部反降率 `↓` | P50 / P95 `↓` | All-L1-Unseen `↑` |
|---|---:|---:|---:|---:|---:|---|---:|
| Embedding Top-20 | 51.81 | 50.38% | 63.36 | 20.64% | 0.00% | — | 61.09 |
| 官方重排基线（同窗口 Top-20） | 61.54 | 63.45% | 70.30 | 16.48% | 14.29% | — | 70.63 |
| 官方重排基线（全窗口 Top-50） | 61.82 | 61.55% | 72.92 | 17.23% | 15.41% | — | 71.41 |
| Muse-30B Zero-Shot（第三方通用，Top-20） | 63.20 | 64.77% | 68.89 | 16.10% | 0.75% | 875 / 1600 ms | 72.10 |
| **Stage 2.5 RFT（Ours, Top-20）** | 64.65 | **68.56%** | 69.22 | 11.55% | 6.02% | **634** / 993 ms | **72.06** |
| **Stage 4 Dr.GRPO（Ours, Top-20）** | **64.67** | 67.99% | **69.31** | **10.80%** | **4.89%** | 635 / **984 ms** | 71.60 |

- **同池与跨窗口双对照 + 统计显著性**：官方重排基线是 Pointwise Cross-Encoder（逐条独立打分，含候选商品图），将其严格限制在初始 Embedding Top-20 内重排与直接跑 Top-20 重排数学等价。在**严格同窗口 Top-20** 下，`Dr.GRPO` 超越官方重排基线 **`+3.14` nDCG@10**（防泄漏连通分组 5,000 次配对 Bootstrap 95% CI **`[+1.65, +4.61]`, `p < 0.0001`**；`RFT` 为 `+3.11`, `p < 0.0001`），反降率低 **`2.92×`**（`4.89% vs 14.29%`），`SCR@10` 差距收窄至仅 `0.99`；即便面对可访问 **2.5× 全窗口 Top-50** 的官方重排基线，依然领先 **`+2.85`（95% CI `[+1.19, +4.52]`, `p = 0.0016`）**；相对完全相同底座的 `Zero-Shot` 净增 **`+1.47`（95% CI `[+0.44, +2.54]`, `p = 0.0056`）**；`Dr.GRPO vs RFT` 在 `nDCG@10` 上打平（`+0.03`, `p = 0.9364`），核心收益在于压低头部反降（`6.02% → 4.89%`）与 `Top1_N2`（`11.55% → 10.80%`）。全部配对 CI 见 [results/metrics/paired_bootstrap_ci.json](results/metrics/paired_bootstrap_ci.json)。
- **相对 Zero-Shot 的质量–安全权衡**：同底座 Zero-Shot 策略偏保守（反降仅 `0.75%`，但遗留 `16.10%` 错配 `Top1_N2`）；后训练以可控的反降上升（`0.75% → 4.89%`，仍比官方重排基线安全 `2.92–3.15×`）换取了显著的排序提升（`+1.47` nDCG、`+3.22%` L1@1、`-5.30%` Top1_N2）与 `-38.5%` 单并发 P95 延迟缩减。
- **泛化与视觉验证**：训练未见新品组 `All-L1-Unseen (n=159)` 达 `71.60–72.06`；查询图错配扰动 `VRG = +5.01 / +5.28`（指代题 `+5.68 / +5.70`）；5 种子短序号置换均值 `64.47 ± 0.13` / `64.15 ± 0.23`。
- **80 题双盲多模态评测**（`Dr.GRPO` Top-20 vs `官方重排基线` Top-50，离线抽检独立裁判为 `Gemini Neon XHigh`）：全量胜率 **`66.25%`**（53 胜 / 22 负 / 5 平），Top-1 分歧子集胜率 **`73.21%`**，原榜首 N2 陷阱组胜率 **`87.5%`**；25 题 A/B 反序复核一致率 **`96.0%`**（$\kappa = 0.9273$），与淘宝人工 MIPR 标注吻合 **`80.56%`**。
- **0-token 保守性边界与下一步**：在 Frozen Test 225 道“原榜首非 `L1` 但 Top-20 内含 `L1`”的可救题中，`Dr.GRPO` 在把原榜首反降压至 `13/266`（`4.89%`）的同时，因全程 `0-token` 纯动作直出缺乏推理缓冲，仍有 `85` 道（`37.8%`）保守选了 `K/L` 漏救、`34` 道换错；下一步无需全局开长思考，只需在 `Pass 1` 置信边界题（`margin < 0.20`，约 `15%–20%`）按需触发已预留的 `≤64 token` 因果 `<think>...</think><mode>...</mode>`（完整定量拆解见 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) 第五节）。
- **训练算力**：单卡 **NVIDIA H800-80G** 原生 BF16 LoRA，全流程四阶段（A-lite → SFT → RFT → Balanced Dr.GRPO）合计约 **5.7 小时**，峰值显存 `65–72 GB`。

![质量与安全帕累托前沿](docs/figures/fig2_pareto_frontier.png)

---

## 预训练权重下载（GitHub Releases `v1.0.0`）

完整可复现的 BF16 LoRA（含 `Projector` 全量 BF16 权重）归档包已发布在 **[GitHub Releases `v1.0.0`](https://github.com/Dan-0316/TaobaoMIPR-SparseEdit-RLVR/releases/tag/v1.0.0)**。由于本项目采用“两阶段解耦 LoRA”架构（先做 Stage 1 池外对比热身并无损合并，再在合并基座上叠加 Stage 2 / Stage 4 动作适配器），复用任意终版模型前请务必先下载 **Stage 1 前置权重**：

| 归档文件名 | 角色定位 | 大小 | 解压后权重子目录 | SHA-256 |
|---|---|---:|---|---|
| `stage1_alite_muse30b_bf16.tar.gz` | **Stage 1 A-lite 必装前置**（池外微包热身） | 478.70 MB | `final_adapter/` | `fe1037bb665512eacf34e194bfe7a160823dcc9789fd4b1b8f926699c3013700` |
| `stage2_rft_muse30b_bf16.tar.gz` | **Stage 2.5 RFT 进攻上限点**（`L1@1 68.56%`, `nDCG@10 64.65`） | 478.53 MB | `final_adapter/` | `b31a93e365eb680f8bba10820569aed5ed13f831345d29afa97b91d2a79f00bb` |
| `stage4_dr_grpo_v2_muse30b_bf16.tar.gz` | **Stage 4 v2 Dr.GRPO 安全冠军**（`nDCG@10 64.67`, `反降率 4.89%`） | 478.52 MB | `final_dr_grpo_adapter/` | `d102fa87d25733cbacb0014c19c2a7d717fed53b4b9994c7c9bc4e6844106b4f` |

### 两步加载说明（以 Stage 4 v2 Dr.GRPO 为例）

1. **下载、校验并解压权重**：
   ```bash
   mkdir -p weights/stage1_alite weights/stage4_dr_grpo_v2
   sha256sum stage1_alite_muse30b_bf16.tar.gz stage4_dr_grpo_v2_muse30b_bf16.tar.gz
   tar -xzf stage1_alite_muse30b_bf16.tar.gz -C weights/stage1_alite
   tar -xzf stage4_dr_grpo_v2_muse30b_bf16.tar.gz -C weights/stage4_dr_grpo_v2
   ```
2. **第 1 步：先将 Stage 1 无损合并进开源底座 `meta-models/Muse-Glimmer-1.5-30B`**（使用仓库脚本自动做合并前后 logits 等价校验）：
   ```bash
   python scripts/cloud/export_stage1_merged_base.py \
     --config configs/post_train_h800_bf16.yaml \
     --base-model meta-models/Muse-Glimmer-1.5-30B \
     --stage1-adapter weights/stage1_alite/final_adapter \
     --split-json artifacts/post_train_data/split.json \
     --output-dir /models/Muse-stage1-merged --owner antigravity
   ```
3. **第 2 步：在合并后的 `Muse-stage1-merged` 上叠加终版动作适配器**（合并导出用于 vLLM 推理，或直接通过 `peft` 加载）：
   ```bash
   # 方式 A：使用仓库脚本无损合并为 vLLM BF16 推理目录（保留 Projector 权重；若换 Stage 2.5 RFT 则指向 weights/stage2_rft/final_adapter）
   python scripts/cloud/export_vllm_merged.py \
     --config configs/post_train_h800_bf16.yaml \
     --base-model /models/Muse-stage1-merged \
     --adapter weights/stage4_dr_grpo_v2/final_dr_grpo_adapter \
     --output-dir /tmp/vllm_serve_merged --overwrite --owner antigravity
   ```
   ```python
   # 方式 B：直接使用 transformers + peft 两步挂载（无需依赖本地数据切分）
   import torch
   from peft import PeftModel
   from transformers import AutoModelForImageTextToText

   base = AutoModelForImageTextToText.from_pretrained("meta-models/Muse-Glimmer-1.5-30B", torch_dtype=torch.bfloat16, device_map="auto")
   stage1_merged = PeftModel.from_pretrained(base, "weights/stage1_alite/final_adapter").merge_and_unload()
   model = PeftModel.from_pretrained(stage1_merged, "weights/stage4_dr_grpo_v2/final_dr_grpo_adapter")
   ```

---

## 快速开始

### 1. 本机 CPU 验证（无需 GPU）

```bash
export PYTHONPATH=src

# 运行全量回归测试（共 59 项：未下载 data/raw 时自动跳过全量数据用例，51 passed / 8 skipped；下载后 CPU 55 passed / 4 skipped）
pytest -q
python scripts/run_offline_smoke.py --data-dir data/fixtures --output-dir artifacts/offline_smoke --verify-full

# 下载 MIPR 标注后，可直接用本仓库 results/ 在 CPU 上 5 秒复算全部 Frozen Test 指标
python scripts/prepare/download_mipr.py --download-query-images --audit-query-images
python scripts/eval/aggregate_reports.py --data-dir data/raw --split-json results/split.json --partition test --normal-jsonl results/predictions/test_dr_grpo_v2_normal.jsonl --out-json artifacts/reverify_dr_grpo_v2.json
python scripts/prepare/build_post_train_data.py --data-dir data/raw --output-dir artifacts/post_train_data
```

### 2. 单卡 H800-80G 原生 BF16 训练与评测

完整训练配置见 [configs/post_train_h800_bf16.yaml](configs/post_train_h800_bf16.yaml) 与 [configs/post_train_h800_dr_grpo_v2.yaml](configs/post_train_h800_dr_grpo_v2.yaml)（48GB 显卡 QLoRA 兼容配置见 [configs/post_train.yaml](configs/post_train.yaml)）。

```bash
# Stage 1: A-lite 池外微包热身 + 无损合并基座
python scripts/cloud/train_sft.py --config configs/post_train_h800_bf16.yaml --stage stage1_alite \
  --train-jsonl artifacts/post_train_data/stage1_alite_train.jsonl \
  --val-jsonl artifacts/post_train_data/stage1_alite_dev.jsonl \
  --split-json artifacts/post_train_data/split.json --output-dir artifacts/post_train_runs/stage1_alite --owner antigravity
python scripts/cloud/export_stage1_merged_base.py --config configs/post_train_h800_bf16.yaml \
  --stage1-adapter artifacts/post_train_runs/stage1_alite/final_adapter --output-dir /models/Muse-stage1-merged --owner antigravity

# Stage 2 -> 2.5: 动作 SFT 与 RFT 增量续训
python scripts/cloud/train_sft.py --config configs/post_train_h800_bf16.yaml --stage stage2_sft \
  --base-model /models/Muse-stage1-merged \
  --train-jsonl artifacts/post_train_data/stage2_sft_train.jsonl \
  --val-jsonl artifacts/post_train_data/stage2_sft_dev.jsonl \
  --split-json artifacts/post_train_data/split.json --output-dir artifacts/post_train_runs/stage2_sft --owner antigravity

# Stage 4: 过滤后 50:50 梯度硬平衡 Dr.GRPO
python scripts/cloud/train_dr_grpo.py --config configs/post_train_h800_dr_grpo_v2.yaml \
  --base-model /models/Muse-stage1-merged \
  --init-adapter artifacts/post_train_runs/stage2_rft/final_adapter \
  --split-json artifacts/post_train_data/split.json --output-dir artifacts/post_train_runs/stage4_dr_grpo_v2 --owner antigravity

# 本地 vLLM 评测（单并发统一测速传 --concurrency 1）
python scripts/cloud/export_vllm_merged.py --config configs/post_train_h800_bf16.yaml \
  --base-model /models/Muse-stage1-merged \
  --adapter artifacts/post_train_runs/stage4_dr_grpo_v2/final_dr_grpo_adapter \
  --output-dir /tmp/vllm_serve_merged --overwrite --owner antigravity
python scripts/cloud/run_eval_vllm.py --config configs/post_train_h800_bf16.yaml \
  --split-json artifacts/post_train_data/split.json --partition test \
  --model /tmp/vllm_serve_merged --image-condition normal --concurrency 1 \
  --out-jsonl artifacts/post_train_runs/frozen_test/test_normal.jsonl --owner antigravity
```

详细设计推演、消融曲线与样例分析请阅读完整技术手册：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)。

---

## License

本项目代码与技术文档采用 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** 发布。上游基准数据（`leequeue/MIPR`）与开源底座模型（`meta-models/Muse-Glimmer-1.5-30B`）各自遵循其原始许可协议。
