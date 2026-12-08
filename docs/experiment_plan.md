# PRV / PRV-PO 完整顶会实验计划书（精准对标 ECA & GiGPO）

> **目标会议：** ICLR / ICML / NeurIPS 主会（保 Poster，冲 Spotlight）  
> **核心对标靶标：** **ECA**（Nov 2026, [arXiv:2611.23824](https://arxiv.org/abs/2611.23824)）与 **GiGPO**（NeurIPS 2025, [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)），辅以 **Search-R1**（COLM 2025）、**IGPO**（ICLR 2026）、**BiPACE**（Jun 2026, `2606.25556`）、**CO-GRAFT**（Nov 2026, `2611.31185`）与 **BrowseComp-Plus**（ACL 2026, `2508.06600`）。  
> **算力定位：** 7B–8B 参数尺度、本地零 API 费用检索索引、单台 8×H100（2–4 周）或 8×A100 分阶段可落地。

---

## 一、ECA 与 GiGPO 实验协议拆解及我们的精准对标策略

在设计实验前，先对齐两篇最核心竞品的真实实验设定，确保**所有主表和诊断图都能与它们正面、公平、无争议地同台对比**：

| 对比维度 | **GiGPO** (NeurIPS'25, `2505.10978`) | **ECA** (Nov'26, `2611.23824`) | **我们的 PRV 实验协议（兼容 + 升级）** |
| :--- | :--- | :--- | :--- |
| **核心基座** | `Qwen2.5-1.5B / 3B / 7B-Instruct` | `Qwen2.5-3B / 7B-Instruct` | 主基座对齐 **`Qwen2.5-7B-Instruct`**（+ `3B` 尺度对比 + `Qwen3-8B` & `Llama-3.1-8B-Instruct` 跨家族） |
| **核心训练集** | ALFWorld / WebShop + Search QA | Search-R1 标准协议（`NQ + HotpotQA`） | **严格采用 `NQ + HotpotQA`**（不混 MuSiQue 训练集），保证 `MuSiQue`/`2Wiki`/`MultiHop-RAG`/`BrowseComp-Plus` **100% 纯 OOD** |
| **评测基准** | ALFWorld / WebShop / Search QA | **7 大 Search QA** + 零样本 **`MultiHop-RAG`** | **完整覆盖 ECA 全部 8 项**（7 大 Search QA + 零样本 `MultiHop-RAG`）+ 新增 **`BrowseComp-Plus`（BM25 & Qwen3-Emb 双检索器）** |
| **主指标** | Success Rate / EM | **Strict Macro EM**（7B 较 GRPO +4.80 pts，胜 RLOO & GiGPO） | 统一采用 **Strict Macro EM** + **Multi-Hop Avg EM** + **MuSiQue 2/3/4 跳分层 EM** + **2Wiki Bridge/Comp 分层 EM** |
| **关键超参** | $G=5$（Search）/$8$（Agent），$K_{\max}=4$，$lr=1\times 10^{-6}$，LCS 阈值 `sim_thresh=0.9` | 冻结策略快照 + **纯证据去重文档提示**（与 PRV 同输入形态！） | 统一 $G=8$，$K_{\max}=5$，$lr=1\times 10^{-6}$，纯二元 EM 奖励；底层配 **RLOO / Dr. GRPO**；PRV 仅 1 个自然旋钮 $\lambda=0.25$（固定 $\alpha_0=1.0$） |
| **最具杀伤力的差异切入点** | 自己承认 `sim_thresh=1.0` 时微组大小坍塌至 $\approx 1.0$，被迫用表面 LCS 阈值硬凑组 | 虽用纯证据提示，但核心仍是前向短视 $\log\pi(y^*\mid I)$，存在 **7B 多跳桥接盲视** 且强依赖短真值 $y^*$ | **同时打穿两边死穴：** ① 复刻并升级 GiGPO 的**微组有效大小 $N_{\text{eff}}$ 动态图**；② 在 `Hop-1 金桥接` 上正面证伪 ECA 的短视盲视；③ 在 `Exact-singleton` 层正面击败 `Exact Doc-Set`/`LCS`/`Jaccard`/`BiPACE` |

---

## 二、基础设施、数据切分与统一训练超参锁定

### 1. 代码底座与检索服务（\$0 联网 API 费用）
- **RL 框架：** 基于 `Search-R1`（`veRL` 底层）二次开发；
- **前缀复用打分引擎（避开 vLLM V1 `prompt_logprobs`+APC 冲突）：**
  - 首选 **SGLang 后端（RadixAttention + `logprob_start_len=len(prefix)`）**；
  - 备选直接在 `compute_log_prob` 阶段的 **FSDP Actor Worker** 中用 BF16 FlashAttention `past_key_values` 批量评分；
  - 工程上固定规范化前缀 $u$，续写新文档按 `doc_id` 排序仅追加 $D_{n,k+1:t-1}\setminus u$，确保 100% 前缀缓存命中。
- **本地检索服务：** FastAPI + Faiss（Wikipedia 2018 切块语料 + `E5-base-v2`，top-$k=3$）；接口必须同时返回 `(doc_id, text)`；
- **Rollout 数据埋点：** 每条轨迹在多轮循环中同步记录 `step_records`（每轮 `query` + `[(doc_id, text), ...]` + `answer`）与 `turn_ids`（模型生成 token 标轮次 `0..K-1`，`<information>` 与 padding 标 `-1`）。

### 2. 训练数据与评测切分（100% 公平、零泄露）
- **主训练集（方案 A，严格对齐 Search-R1 / ECA）：**
  - 使用 **`NQ + HotpotQA`** 训练集（建议从官方训练集按固定种子抽取 **50,000 题均衡子集：`NQ 15k + HotpotQA 35k`**，既保单跳不退化又大幅提高多跳桥接密度；或跑官方完整 shuffle 流的等步数切片）；
  - **严格锁定：** 所有 Baseline 与 PRV 使用**完全同一份训练数据、相同 batch 顺序与相同随机种子**。
- **评测集（9 大基准，明确区分 ID / OOD）：**
  - **In-Domain（2 项）：** NQ、HotpotQA；
  - **OOD 多跳核心战场（4 项）：** **MuSiQue**（仅取 `answerable`，分报 2/3/4 跳）、**2WikiMultiHopQA**（分报 Bridge / Comparison）、**Bamboogle**、**MultiHop-RAG**（新闻域零样本迁移，直接对齐 ECA！）；
  - **OOD 单跳保底（2 项）：** TriviaQA、PopQA；
  - **OOD 跨检索器硬负例网页库（1 项）：** **BrowseComp-Plus**（ACL'26，10 万高难负例网页，分别测试 **BM25** 与 **Qwen3-Embedding-8B** 两种训练未见检索器）。

### 3. 统一训练超参表（所有方法共享，杜绝偏心调参）
| 超参项 | 锁定值 | 说明 |
| :--- | :--- | :--- |
| **底层策略优化器** | **RLOO / Dr. GRPO**（无长度除数、无 $1/\sigma_G$） | 遵循 `Search-R1++` 发现，避免原生 GRPO 在 7B 多轮下 LLD 坍塌；额外跑 1 组原生 `Search-R1 (GRPO/PPO)` 作对照 |
| **Rollout 组大小 $G$** | `8` | 保证充足混合组与跨轨迹配对（消融可选测 $G\in\{4, 8, 16\}$） |
| **最大搜索轮数 $K_{\max}$** | `5`（4 次搜索 + 1 次终答） | 覆盖 2–4 跳多跳推理并控制上下文长度 |
| **Learning Rate** | `1e-6`（Constant + 5% Linear Warmup） | 与 GiGPO / Search-R1 对齐 |
| **Prompt Batch Size** | `256`（每步 $256 \times 8 = 2048$ 条轨迹） | 单卡显存受限时用梯度累积保持等效 `256` |
| **总训练步数** | `300 – 400 steps`（~75k–100k prompts，约 1.5–2 epochs） | 每 50 步在验证集打点，同步记录真实 GPU-Hours |
| **奖励函数** | 纯二元 Exact Match $R \in \{0, 1\}$（+ 格式合法检查） | 严禁 F1 奖励（防答案逃避坍塌），PRV 零奖励项添加 |
| **KL 惩罚系数** | `0.001`（对生成 token，mask 掉 `<information>`） | 标准稳定配置 |
| **纯证据提示模板 $\tilde\pi$** | 沿用 Rollout XML 标签（`<information>/<search>/<answer>`），仅剥离 `<think>` | 兼顾 `Instruct` 与 `Base` 模型稳定性，与 ECA 公平对齐 |
| **PRV 唯一参数** | $\lambda = 0.25$（固定先验 $\alpha_0 = 1.0$） | 默认先由 Exp 1 决定采用 **`PRV-Fast`（首查询+终答案）** 还是 `PRV-Full` |

---

## 三、完整 6 大实验模块（精确对应论文 5 张图 + 4 张表）

### Exp 1：前置机理诊断与核标定（→ 论文 **Figure 1 & Figure 2**）
- **目的：** 在投入全量 RL 训练前，用 **8–16 GPU-h（8×H100 约 1–2 小时）** 一次性验证动机、排查防火墙并选定默认续写长度。
- **实验步骤：**
  1. 取公开检查点 `Search-R1-7B`（`Qwen2.5-7B`）与 `Qwen3-8B`，在 **MuSiQue（2–4 跳）+ 2Wiki（Bridge & Comparison）** 开发集随机抽 **300 题 × $G=8$ 轨迹**；
  2. 抽取约 **1,500 个中间状态**，从智能体**完整真实历史 $h_{i,k}$（含 `<think>`）**出发，运行 **16 次本地检索蒙特卡洛（MC）续写**，得到无偏真值 $V^\pi_{\text{MC}}(h_{i,k})$；
  3. 利用支撑文档标注将状态严格分为：`Hop-1 金桥接`（含桥接实体、不含 $y^*$）、`Terminal Gold`、`Distractor`；并将 `Hop-1 金桥接` 进一步细分为 **“Exact 有硬碰撞”** 与 **“Exact 为单例、但存在软匹配成功兄弟”** 两层。
- **对比打分器（9 种）：** `IGPO`、`ECA-Step`、`ECA-Horizon`、`GiGPO (Exact Text)`、`Similarity-GiGPO (LCS=0.9)`、`Exact Doc-Set GiGPO`、`Jaccard Doc-Set`、`BiPACE (Hidden Cosine)`、**`PRV-Full`**、**`PRV-Fast`（首查询+终答案）**。
- **核心产出图表与通过标准：**
  - **Figure 1（动机证伪 + 防火墙对比）：** ① 各状态分层上与 $V^\pi_{\text{MC}}(h)$ 的 **Spearman 相关性 & AUROC**（重点展示 ECA/IGPO 在 `Hop-1 金桥接` 上的短视断崖，以及 PRV 在 `Exact-singleton` 层显著击败 `Exact Doc-Set`、`LCS`、`Jaccard` 与 `BiPACE`）；② **混合组内**失败轨迹第 1 跳假阴性反学习率对比；③ 按 2/3/4 跳报告**有效覆盖率（Coverage Rate）**。
  - **Figure 2（核标定直方图）：** 分别画出“同金桥接 + 不同干扰文档” vs. “错桥接”两类状态对的 $\Delta\ell$ 和 $w_n$ 分布，对比 `PRV-Full` 与 `PRV-Fast`——若 `PRV-Fast` 相关性持平或更高、漂移更小，直接锁定 `PRV-Fast` 为主表默认方法！

---

### Exp 2：7 大 Search QA 基准主表（→ 论文 **Table 1**，严格对齐 ECA & Search-R1）
- **主基座：** `Qwen2.5-7B-Instruct`（全套 Baseline 跑齐）；
- **完整 Baseline 矩阵（11 组，分 4 档，条理清晰）：**
  1. **结果奖励基线（3 组）：** `Search-R1 (PPO)`、`Search-R1 (GRPO)`、`RLOO`（精确等价于 PRV 在 $w\equiv 0, \lambda=1$ 极限）；
  2. **前向似然 / 子结果信用（3 组）：** `IGPO`（ICLR'26）、**`ECA-Horizon`**（Nov'26，直接对标靶标！）、`GCA`（Oct'26）；
  3. **跨轨迹状态分组 / 树采样 + 新颖性防火墙（5 组）：**
     - `GiGPO (Exact Text)` & `Similarity-GiGPO (LCS=0.9)`（NeurIPS'25，直接对标靶标！）；
     - **`Exact Doc-Set GiGPO`**（防火墙 1：硬文档集合碰撞）；
     - **`Jaccard Doc-Set`**（防火墙 2：词面文档重合度）；
     - **`BiPACE` 隐藏态余弦核**（防火墙 3：表征等价 vs. 行为等价，从 `old_logprob` 前向零成本提取）；
     - `Tree-GRPO`（ICLR'26，等检索/token 预算参考）；
  4. **重裁判参考上限（单列标明外部裁判成本）：** `KnowGPO`（EMNLP'26，单列标注其离线条件拆解 + 在线外部 LLM 裁判成本）。
- **报告列（Table 1 结构）：**
  - ID：`NQ`、`HotpotQA`；
  - OOD 单跳：`TriviaQA`、`PopQA`；
  - OOD 多跳：`2Wiki (Bridge / Comp)`、`MuSiQue (2-hop / 3-hop / 4-hop)`、`Bamboogle`；
  - 汇总列：**7-Dataset Strict Macro EM**（对齐 ECA）、**Multi-Hop Avg EM**、**Avg Search Calls**。

---

### Exp 3：OOD 零样本迁移与跨检索器硬负例评测（→ 论文 **Table 2**）
- **目的：** 同时对齐 **ECA 的零样本迁移评测** 与 **顶会 Gate 7 反单索引过拟合检验**（直接拿 Exp 2 训练好的 `Qwen2.5-7B-Instruct` 检查点零样本评测，零额外训练成本）：
  1. **`MultiHop-RAG`（零样本跨语料新闻多跳 QA，直接对齐 ECA！）**：检验从维基百科迁移到新闻多跳推理的泛化增益；
  2. **`BrowseComp-Plus`（ACL'26，10 万高难负例网页库）**：分别接入 **BM25**（词面检索）与 **Qwen3-Embedding-8B**（强稠密检索）两种训练期完全未见的检索器，检验 PRV 是否学会了检索器无关的桥接策略；
  3. **检索噪声压力测试：** 在本地 Wiki 上将测试期 top-$k$ 从 $k=3$ 提升到 $k=5, 10$（引入大量干扰文档），观察 EM 衰减曲线。

---

### Exp 4：核心消融实验矩阵（→ 论文 **Table 3**，在 `Qwen2.5-7B-Instruct` 上完成）
直击审稿人最可能追问的 **6 组核心消融**（呼应 GiGPO 的组件/阈值消融与 ECA 的提示/截断消融）：

| 消融编号 | 消融维度 | 对比变体 | 预期验证结论 |
| :---: | :--- | :--- | :--- |
| **Ab-1** | **状态等价核函数（核心防火墙）** | `Exact Doc-Set` / `LCS=0.9` / `Jaccard` / `BiPACE 隐藏态` / `v3 Softmax 归因` / **PRV 可达性比 $w_n$** | 证明“行为等价（续写似然）”在部分重叠 + 干扰文档状态下显著优于表面重合与隐藏态几何 |
| **Ab-2** | **状态规范化剥离** | 原始文本（含 `<think>`+query）/ 去 `<think>` 未排序 / **规范 `doc_id` 排序集合** | 验证剥离 `<think>` 阻断主场漂移与 `doc_id` 排序提升对比题碰撞率的双收益 |
| **Ab-3** | **偏差-方差旋钮 $\lambda$** | $\lambda \in \{0.0,\ 0.25,\ 0.50,\ 0.75,\ 1.0\}$ + 退火 $0.25\to 1.0$ | 展示 $\lambda=1$（严格无偏基线降方差）已胜 RLOO，而 $\lambda\in[0,0.5]$ 通过 Turn-1 救援带来核心跃升 |
| **Ab-4** | **非对称目标/基线 & 先验 $\alpha_0$** | 双 LOO（目标也去自己）vs. **包容目标 $\hat{V}_{\text{all}}$ + 严格 LOO 基线 $\hat{V}_{-i}$**；$\alpha_0\in\{0.5, 1.0, 2.0\}$ | 复现双 LOO 在 $S=1$ 组上的探索坍塌，同时证明方法对 $\alpha_0$ 不敏感（零调参负担） |
| **Ab-5** | **续写长度变体** | 仅首查询 $q_{n,k+1}$ / **轻量版 $\ell_{\text{fast}}$（首查询+终答案）** / 完整续写 $\sigma_{n,k}$ | 分拆 Bridge 与 Comparison 题型精度及耗时，验证 $\ell_{\text{fast}}$ 的精度-速度双赢 |
| **Ab-6** | **深度对齐范围** | 严格同深度 $m=k$ vs. 邻近窗口 $m\in\{k-1,k,k+1\}$ | 证明严格深度对齐既最省算力又杜绝越界/重启偏差 |

---

### Exp 5：训练动力学与等算力效率曲线（→ 论文 **Figure 3**，复刻并升级 GiGPO 经典分析）
- **Figure 3A（升级版 GiGPO 有效组大小 $N_{\text{eff}}$ 动力学曲线）：**
  - 横轴为训练步数（0 → 400 steps），纵轴对比 Hop-1 与 Hop-2 的**有效状态组大小 $N_{\text{eff}}$** 与**组内桥接纯度（同组共享金桥接文档的比例）**：
    - `GiGPO (Exact Text)`：$N_{\text{eff}} \approx 1.0$（在自由文本搜索中完全坍塌）；
    - `Similarity-GiGPO (LCS=0.9)`：$N_{\text{eff}}$ 虽上升但桥接纯度低（把差一个实体名的文档错误聚在一起）；
    - `Exact Doc-Set`：Hop-1 尚可，Hop-2 迅速掉向 1.0；
    - **`PRV`**：在 Hop-1 和 Hop-2 持续保持健康的 $N_{\text{eff}}$ 与极高的桥接纯度！
- **Figure 3B（Equal Wall-Clock 效率曲线）：**
  - 横轴为**真实墙钟 GPU-Hours**，纵轴为 Multi-Hop Macro EM，同图绘制 `RLOO`、`ECA-Horizon`、`GiGPO`、`Tree-GRPO`、`PRV-Fast`、`PRV-Full`；
  - 直观回应算力质疑：即便计入 +10%–20%（Fast）或 +25%–45%（Full）的前向开销，PRV 在**相同 GPU-Hours** 下依然大幅领先所有无裁判基线。

---

### Exp 6：机理归因、尺度律与跨家族通用性（→ 论文 **Figure 4 & Table 4**，冲刺 Spotlight）
1. **Figure 4A（`CO-GRAFT` Shapley 角色归因，核心机理闭环）：**
   - 对训练完成的 `Search-R1 (RLOO)`、`ECA-Horizon`、`GiGPO` 与 `PRV` 检查点运行 `CO-GRAFT` 4 角色嫁接（中间推理 / 搜与停决策 / **查询生成** / 答案抽取）；
   - 检验核心预测：**PRV 将查询生成对 RL 总收益的贡献占比从 `<15%` 显著拉升至 `>30%`**，直接证明涨点源于真正的检索查询能力进化。
2. **Figure 4B（`GCA` 接地率与浪费尾部审计）：**
   - 报告 Bamboogle / MuSiQue 上的**真实证据支撑答案占比**（验证 PRV 在纯 EM 下消除“接地-准确率倒挂”）与**零新证据搜索轮次占比**（对标 `arXiv:2608.01913`）。
3. **Table 4（模型尺度律 & 跨家族泛化）：**
   - **尺度律（对齐 ECA & GiGPO）：** `Qwen2.5-3B-Instruct` vs. `Qwen2.5-7B-Instruct` vs. `Qwen2.5-14B-Instruct`（对比 `RLOO` / `ECA-Horizon` / `PRV`，实证小模型参数记忆越弱、PRV 相对增益越显著）；
   - **跨代际 & 跨家族验证：** `Qwen3-8B` + `Llama-3.1-8B-Instruct`（精简跑 5 组核心对照：`RLOO`、`ECA-Horizon`、`Exact Doc-Set`、`BiPACE`、`PRV`）。

---

## 四、分期落地执行里程碑与预算控制（8×H100 基准，8×A100 时间 ×2）

> 遵循“小步快跑、阶段验收”原则，不盲目一次性起满所有实验：

| 里程碑 | 执行内容 | 预计耗时（8×H100） | 产出与验收关卡 |
| :--- | :--- | :---: | :--- |
| **M0：工程基建就绪** | 改通 `Search-R1` 检索服务返 `doc_id`、Rollout 记 `step_records`/`turn_ids`、接通 SGLang `logprob_start_len` 或 FSDP `past_key_values`；离线 1 batch 单元测试 PRV 数值与耗时 | 1–2 天开发 + 2 GPU-h | 确认单步墙钟开销在预期区间（Fast +10–20% / Full +25–45%），无显存 OOM |
| **M1：Exp 1 诊断选型** | 跑 Figure 1（MC-$V^\pi$ 分层 + 防火墙）& Figure 2（核直方图） | **1–2 小时**（8–16 GPU-h） | 确认击败 `ECA`/`Exact`/`Jaccard`/`BiPACE`；锁定默认用 `PRV-Fast` 或 `PRV-Full` |
| **M2：主表核心矩阵** | `Qwen2.5-7B-Instruct` 跑核心 7 组（`RLOO`、`GRPO`、`IGPO`、`ECA-Horizon`、`GiGPO(LCS=0.9)`、`Exact Doc-Set`、`BiPACE`、`PRV`）并零样本测 `MultiHop-RAG` & `BrowseComp-Plus` | **6–8 天**（~1.2–1.6k GPU-h） | 一次性拿下 **Table 1、Table 2、Figure 3A/3B** |
| **M3：消融与机理审计** | 跑 Ab-1～Ab-6 核心消融 + `CO-GRAFT`/`GCA` 审计 + `Qwen2.5-3B-Instruct` 尺度对照 | **4–6 天**（~0.8–1.2k GPU-h） | 拿下 **Table 3、Figure 4A/4B** 与 3B 尺度结果 |
| **M4：跨家族与补齐** | `Qwen3-8B` + `Llama-3.1-8B-Instruct` 精简 5 组对照 + 可选 `Tree-GRPO`/`14B` 补齐 | **4–6 天**（~0.8–1.2k GPU-h） | 拿下 **Table 4**，全篇实验收官 |

*紧预算精简版（若总算力约 1,500–2,000 GPU-h）：* M2 聚焦最硬核 6 组（`RLOO`、`ECA-Horizon`、`GiGPO(LCS)`、`Exact Doc-Set`、`BiPACE`、`PRV-Fast`），M4 先只做 `Qwen3-8B` 跨代验证，依然完全满足顶会主会审稿门槛。
