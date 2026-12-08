# PRV / PRV-PO: Policy-Reachability Values for Critic-Free Credit Assignment in 7B Search Agents

> **The Group Is the Critic:** 面向 **7B 尺度多跳 Search Agent RL 训练**的无裁判、无外部模型、零奖励篡改的过程信用分配研究方案与顶会实验计划。

---

## 核心动机与一句话定位

在 7B 模型的多跳搜索强化学习（如 Search-R1 / RLOO / GRPO）中，存在三条相互咬合的底层瓶颈：

1. **失败轨迹假阴性反学习**：7B 在 2–4 跳难题上失败轨迹占 70%–90%；只看终局奖励会把“第 1 跳精准找到金桥接实体、但后步失误”的好查询一并惩罚，导致标准 RL 总增益中**查询生成贡献不足 15%**（CO-GRAFT, 2026）。
2. **前向答案似然的桥接实体盲视**：`IGPO` / `ECA` 依赖短视势能 $\Phi_0(s) = \log\pi(y^*\mid s)$（立刻停搜作答的概率），但在第 1 跳仅查到桥接实体 $E_1$、尚未查到终极答案 $y^*$ 时，7B 缺乏参数记忆跨跳直推 $y^*$，导致好查询得零分或负分。
3. **跨轨迹状态匹配的“碰撞稀疏 vs. 重裁判”两难**：`GiGPO` 精确匹配在自由文本搜索中几乎不碰撞；`KnowGPO` / `EG-GRPO` 引入知识状态分组但强依赖离线原子条件拆解 + 在线外部 LLM 裁判。

### 核心方案：PRV（Policy-Reachability Value）

> **将采样组本身转化为无参数连续状态 Critic（零裁判、软匹配版的 KnowGPO）。**

* **规范化信息状态** $I_{i,k} = (x, \mathrm{canon}(D_{i,1:k}))$：剥离 `<think>` 与查询文本，仅保留按 `doc_id` 规范去重排序的已检索文档集合。
* **策略可达性比核**（复用本地确定性检索器与冻结策略快照，零额外检索调用）：
  $$w_n^{(k)}(s) = \min\!\left(1,\ \exp\!\big[\ell(\sigma_{n,k}\mid s) - \ell(\sigma_{n,k}\mid I_{n,k})\big]\right) \in [0, 1]$$
* **分层共轭状态价值与单旋钮 $\lambda$-混合轮次优势**（全胜/全败组精确跳过，零偏差）：
  $$\hat{V}_{\text{all}}(I_{i,k}) = \frac{\sum_{n} w_n^{(k)}(I_{i,k}) R_n + \hat{V}_{\text{all}}(I_{i,k-1})}{\sum_{n} w_n^{(k)}(I_{i,k}) + 1}, \qquad \hat{V}_{-i}(I_{i,k}) = \frac{\sum_{n\neq i} w_n^{(k)}(I_{i,k}) R_n + \hat{V}_{-i}(I_{i,k-1})}{\sum_{n\neq i} w_n^{(k)}(I_{i,k}) + 1}$$
  $$A_{i,k} = \begin{cases} (1-\lambda)\,\hat{V}_{\text{all}}(I_{i,k}) + \lambda\,R_i - \hat{V}_{-i}(I_{i,k-1}), & k < K_i \\ R_i - \hat{V}_{-i}(I_{i,K_i-1}), & k = K_i \end{cases}$$
* **严格数学性质**：$\hat{V}\in[0,1]$ 无条件有界且防 Query-Spraying；根节点精确退化为 RLOO、硬碰撞精确退化为贝叶斯收缩 GiGPO；$\lambda=1$ 时全视野严格无偏；$\lambda\in[0,0.5]$ 精准救援失败轨迹中的第 1 跳金桥接查询。

---

## 仓库文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| **[docs/method_proposal.md](./docs/method_proposal.md)** | **核心方法共识提案**：前沿背景、双模型对抗排雷历程、PRV/PRV-PO 完整数学公式与伪代码、近邻零撞车对比、备选方案 *"Credulity Is Learned"* 与已核验文献索引。 |
| **[docs/experiment_plan.md](./docs/experiment_plan.md)** | **完整顶会实验计划书**：精准对标 **ECA** (`2611.23824`) 与 **GiGPO** (`2505.10978`)，覆盖统一超参、`NQ + HotpotQA` 训练协议、9 大基准评测（含 `MultiHop-RAG` & `BrowseComp-Plus`）、6 大实验模块（5 图 4 表）与 M0–M4 算力排期。 |
| **[docs/cross_eval_verdict.md](./docs/cross_eval_verdict.md)** | **双模型独立客观交叉评审结论**：Gemini 4 Neon × Claude Opus 5.5 盲审新颖性（7.0–7.5/10）与 7B 可行性（7.0–7.5/10）、补齐 `BiPACE` 等 9 篇最新 2026 近邻、SGLang/FSDP 前缀复用方案及 `PRV-Fast` 并列主候选建议。 |

### 前沿文献调研底稿（`docs/surveys/`，累计 190+ 篇已核验论文）

* [docs/surveys/rl_training_survey.md](./docs/surveys/rl_training_survey.md) — 2025–2026 Search Agent RL 与后训练算法全景（65 篇核验）
* [docs/surveys/behavior_data_survey.md](./docs/surveys/behavior_data_survey.md) — 搜索行为病理、数据合成与环境动态瓶颈（54 篇核验）
* [docs/surveys/top_venue_ideas_and_gaps.md](./docs/surveys/top_venue_ideas_and_gaps.md) — 顶会 Oral/Main 代表作立意解构与 8-Gate 反拼凑标准（34 篇核验）
* [docs/surveys/bigtech_latest_preprints.md](./docs/surveys/bigtech_latest_preprints.md) — 2025.10–2026.12 国内外大厂最新未中稿预印本与技术报告（37 篇 + 4 篇博客）

---

## 快速执行路线（详见 `docs/experiment_plan.md`）

1. **M0（基建改造，1–2 天）**：基于 `Search-R1`（`veRL`）改造本地检索服务返回 `doc_id`、Rollout 记录 `step_records` 与 `turn_ids`，接通 SGLang `logprob_start_len` 或 FSDP `past_key_values` 前缀复用。
2. **M1（前置诊断选型，8–16 GPU-h）**：跑通 `Exp 1`（Figure 1 & 2），在 `Exact-singleton` 层正面验证相对 `ECA` / `Exact Doc-Set` / `Jaccard` / `BiPACE` 的相关性跃升，并定夺默认使用 `PRV-Fast` 或 `PRV-Full`。
3. **M2–M4（7B 主实验 + 消融 + 跨家族收口）**：`Qwen2.5-7B-Instruct` 跑齐主表、消融与 `CO-GRAFT`/`GCA` 机理审计，外加 `Qwen2.5-3B` 尺度律及 `Qwen3-8B` / `Llama-3.1-8B-Instruct` 跨家族验证。
