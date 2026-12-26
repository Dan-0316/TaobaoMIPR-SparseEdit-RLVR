# TaobaoMIPR-SparseEdit-RLVR

> **基于开源 30B VLM（`Muse-Glimmer-1.5-30B`）三态稀疏编辑（`K/L/E`）+ 50:50 梯度平衡 Dr.GRPO（RLVR）与无外挂 Test-Time 自一致门控的淘宝多模态商品重排** — 仅重排 Top-20 候选即在冻结测试集达 **`nDCG@10 = 64.67`**（超官方 8B Top-100 **`+2.85`**）、头部反降率压低至 **`4.89%`**（**`3.15×`** 更安全）、单并发 P95 延迟降低 **`-38.5%`**（`1600 → 984 ms`）。

面向淘宝真实中文多模态导购基准 [MIPR](https://arxiv.org/abs/2611.22509) 的纯开源 VLM 后训练项目：不调用外部商业 API，也不外挂 GBDT 路由器，使用单个 30B 开源多模态模型完成 **Top-20 三态稀疏改榜** 与 **内生二级早停风控**。

- **完整技术手册（推荐阅读）**：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- **离线 PDF 报告**：[docs/TaobaoMIPR_纯开源多模态后训练实验报告.pdf](docs/TaobaoMIPR_纯开源多模态后训练实验报告.pdf)

![Frozen Test 主结果对比](docs/figures/fig1_main_test_results.png)

---

## 核心亮点（和常规重排有什么不同？）

1. **三态硬绑定稀疏改榜（`K / L / E`）**：把全列表重写替换为 1-token 模式标签 + 最多升 5 降 3 的稀疏编辑。`L` 模式通过确定性执行器物理锁死第 1 名，直接针对官方 8B 精排 `18.18%` 的头部反降痛点，训练后格式非法率为 `0.00%`。
2. **池外对比热身（A-lite）**：利用 Top-20 之外的 44.7 万标注构造 3,570 个 2–4 件同叶子类目微对比包做 Stage 1 热身并无损合并，既盘活池外强负例，又不污染 Stage 2 的真实 Top-20 分布。
3. **过滤后 50:50 梯度硬平衡 Dr.GRPO**：解决了在线 RL 中零方差组过滤导致安全锚点被大量跳过、有效梯度向激进改榜偏移的问题；在每步更新中强制保留 `2 安全锚点 + 2 难题`，把 Dev 反降率从 `12.76%` 压低到 `5.76%`。
4. **无外挂路由器的二级早停推理**：直接读取 1-token `<mode>` 概率差（margin），高置信单次放行，边界题复用前缀 KV Cache 做 `K=3` Top-1 共识投票（平均仅 `1.15–1.18×` 采样），彻底省掉外挂小模型路由链路。

---

## 主要结果（528 题 Frozen Test，单并发 `c=1`）

| 模型（Frozen Test, `n=528`, `c=1`） | nDCG@10 `↑` | L1@1 `↑` | SCR@10 `↑` | Top1_N2 `↓` | 头部反降率 `↓` | P50 / P95 `↓` | All-L1-Unseen `↑` |
|---|---:|---:|---:|---:|---:|---|---:|
| Embedding Top-20 | 51.81 | 50.38% | 63.36 | 20.64% | 0.00% | — | 61.09 |
| 官方 8B Reranker（Top-100） | 61.82 | 61.55% | 72.92 | 17.23% | 15.41% | — | 71.41 |
| Muse-30B Zero-Shot | 63.20 | 64.77% | 68.89 | 16.10% | 0.75% | 875 / 1600 ms | 72.10 |
| **Stage 2.5 RFT（Ours, Top-20）** | 64.65 | **68.56%** | 69.22 | 11.55% | 6.02% | **634** / 993 ms | **72.06** |
| **Stage 4 Dr.GRPO（Ours, Top-20）** | **64.67** | 67.99% | **69.31** | **10.80%** | **4.89%** | 635 / **984 ms** | 71.60 |

- **泛化与视觉验证**：训练未见新品组 `All-L1-Unseen (n=159)` 达 `71.60–72.06`；查询图错配扰动 `VRG = +5.01 / +5.28`（指代题 `+5.68 / +5.70`）；5 种子短序号置换均值 `64.47 ± 0.13` / `64.15 ± 0.23`。
- **80 题双盲多模态评测**（`Dr.GRPO` Top-20 vs `官方 8B` Top-100，`Gemini Neon XHigh`）：全量胜率 **`66.25%`**（53 胜 / 22 负 / 5 平），Top-1 分歧子集胜率 **`73.21%`**，原榜首 N2 陷阱组胜率 **`87.5%`**；25 题 A/B 反序复核一致率 **`96.0%`**（$\kappa = 0.9273$），与淘宝人工 MIPR 标注吻合 **`80.56%`**。
- **训练算力**：单卡 **NVIDIA H800-80G** 原生 BF16 LoRA，全流程四阶段（A-lite → SFT → RFT → Balanced Dr.GRPO）合计约 **5.7 小时**，峰值显存 `65–72 GB`。

![质量与安全帕累托前沿](docs/figures/fig2_pareto_frontier.png)

---

## 快速开始

### 1. 本机 CPU 验证（无需 GPU）

```bash
export PYTHONPATH=src

# 运行全量单元测试与端到端冒烟
pytest -q
python scripts/run_offline_smoke.py --data-dir data/fixtures --output-dir artifacts/offline_smoke --verify-full

# 下载 MIPR 数据并构建防泄漏切分与训练数据
python scripts/prepare/download_mipr.py --download-query-images --audit-query-images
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
