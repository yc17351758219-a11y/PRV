# 7B 尺度 Search Agent 训练前沿研究共识提案：第一性原理诊断与反拼凑核心方案

> **共识达成方：** Gemini 4 Neon (`neon-scientist`) × Claude Opus 5.5 (`opus-scientist`)  
> **时间基准：** 2026 年 12 月（覆盖至 2026 年 12 月 1 日最新顶会与大厂预印本）  
> **研究定位：** 面向 ICLR / ICML / NeurIPS Oral/Spotlight 审稿标准，聚焦 **7B–8B 参数尺度**（如 `Qwen2.5-7B`、`Qwen3-8B`、`Llama-3.1-8B`）及学术界/中小集群真实算力（4–8× A100/H100，本地检索索引，$0 搜索 API 账单），严守 **8-Gate 反拼凑准则**（零模块堆砌、零外部裁判/PRM/教师模型偷渡、零奖励汤）。

---

## 一、前沿调研全景与大厂最新动态核心结论（截至 2026 年 12 月）

综合对 2025–2026 年 190+ 篇已验证顶会论文、大厂技术报告及 2026 年底最新预印本的系统梳理（参见 [rl_training_survey.md](./surveys/rl_training_survey.md)、[behavior_data_survey.md](./surveys/behavior_data_survey.md)、[top_venue_ideas_and_gaps.md](./surveys/top_venue_ideas_and_gaps.md)、[bigtech_latest_preprints.md](./surveys/bigtech_latest_preprints.md) 以及第三轮实时新颖性审计），7B Search Agent 训练领域在 2026 年下半年经历了四次结构性转折：

### 1.1 2025–2026 核心演进与 7B 专属实证诊断
1. **标准结果奖励 RL（Outcome-Only RLVR）存在严重的"查询生成幻觉"与接地退化：**
   - **CO-GRAFT**（Nov 2026, [arXiv:2611.31185](https://arxiv.org/abs/2611.31185)）通过合作博弈 Shapley 角色嫁接审计 `Search-R1` 检查点，发现标准 RL 的总收益中**仅有不到 15% 来自搜索查询生成（query generation）能力的提升**，绝大多数收益集中在格式合规、答案抽取与停搜时机。
   - **GCA**（Oct 2026, [arXiv:2610.23148](https://arxiv.org/abs/2610.23148)）揭示了"接地-准确率倒挂"：`Search-R1` 提升 Bamboogle 表面 EM 的同时，真正受检索证据支撑的答案比例从 **84.0% 暴跌至 42.9%**。
   - **Diagnosing Search Behavior**（Aug 2026, [arXiv:2608.01913](https://arxiv.org/abs/2608.01913)）审计长程轨迹发现，**77%–94% 的搜索轮次零新证据产出**，**52%–64% 的错误源自检索缺口（Retrieval Gap）**，最终准确率与累计检索召回率高度线性相关（$r \approx 0.99$）而与上下文长度几乎无关（$r \approx 0.16$）。
   - **RAGEN-2**（ICML 2026 Oral, [arXiv:2604.06268](https://arxiv.org/abs/2604.06268)）揭露了熵监控不可见的"模板坍塌"（$I(X; Z) \to 0$），而 **Search-R1++**（Feb 2026, [arXiv:2602.19526](https://arxiv.org/abs/2602.19526)）与 **LLD**（Dec 2025, [arXiv:2512.04220](https://arxiv.org/abs/2512.04220)）证实 7B 模型在多轮 GRPO 中极易发生懒惰似然位移坍塌（REINFORCE/RLOO 稳定性显著优于 GRPO）。
2. **2026 下半年大厂核心范式转移：**
   - **小模型离线模拟纯 RL 突破（Apr–Dec 2026）：** AllenAI **`DR Tulu 2`**（Dec 1, 2026, [arXiv:2612.02821](https://arxiv.org/abs/2612.02821)）通过任务-校验器-本地 BM25 环境协同设计（`DR-Anything`），将搜索延迟压缩 **233×**（186s $\to$ 0.8s）、单次训练搜索费用压低至 **$17.52**，用**零 SFT、零教师蒸馏的纯 RL** 在 `Qwen3.5-4B` 上取得 10 项基准均分 **49.3**，大幅击败阿里 `Tongyi-DeepResearch-30B-A3B`（39.6）。同期蚂蚁 **`DR-Venus-4B-RL`**（Apr 2026, [arXiv:2604.19859](https://arxiv.org/abs/2604.19859)）将 `IGPO` 扩展至 4B/200 轮，Simplex **`LiteResearcher-4B`**（COLM 2026, [arXiv:2604.17931](https://arxiv.org/abs/2604.17931)）与 **`SearchGym`**（Jan 2026, [arXiv:2601.14615](https://arxiv.org/abs/2601.14615)）均证实本地可验证索引已成为 7B 级训练的标准低成本基建。
   - **超稀疏 MoE + 异步解耦基建成为大厂标配：** 阿里 `Tongyi DeepResearch`（30.5B/3.3B active, [arXiv:2510.24701](https://arxiv.org/abs/2510.24701)）、MiniMax `Forge`（[arXiv:2605.26494](https://arxiv.org/abs/2605.26494)）、MSRA `Agent Lightning v1.0`（[arXiv:2608.17528](https://arxiv.org/abs/2608.17528)）、智谱 `GLM-5`（[arXiv:2602.15763](https://arxiv.org/abs/2602.15763)）、`DeepSeek-V3.2`（[arXiv:2512.02556](https://arxiv.org/abs/2512.02556)）全面转向异步解耦框架与数百轮交互。
   - **大厂在"多跳过程信用分配"上尚无共识：** 字节 `SEED`（Jul 2026, [arXiv:2607.14777](https://arxiv.org/abs/2607.14777)）靠单模型双角色自蒸馏，蚂蚁 `DR-Venus` 靠短视 `IGPO`，而 **浙大+腾讯 `KnowGPO`**（EMNLP 2026 Main, [arXiv:2610.22331](https://arxiv.org/abs/2610.22331)）证明按二值知识状态跨轨迹分组可将步骤对齐率从 **51.8% 提升至 97.8%**、使 8B 模型追平乃至超越 32B 系统；同期的 **`EG-GRPO`**（Oct 2026, [arXiv:2610.25269](https://arxiv.org/abs/2610.25269)）亦采用基于标注证据声明的精确状态分组——但二者均付出了沉重代价（离线原子条件/证据声明拆解 + 在线外部 LLM 裁判 + 篡改奖励函数）。

### 1.2 截至 2026 年 12 月已高度拥挤 / 已被截胡的高危避坑清单

以下 8 类方向已被顶会或大厂密集占领，**绝不能**再作为 7B Search Agent 论文的核心创新卖点：

| 高危避坑方向 | 状态 | 代表已发表/预印本工作（截至 2026.12） | 明确结论 |
| :--- | :---: | :--- | :--- |
| **1. 基础多轮结果奖励搜索 RL 配方** | 饱和 | `Search-R1`, `R1-Searcher`, `ReSearch`, `DeepResearcher`, `Search-R1++` | 禁止做"调模板/换优化器 +1.5% EM"式工作 |
| **2. 知识边界校准 / 少搜 / 拒答奖励** | 拥挤 | `R1-Searcher++`, `IKEA`, `OTC-PO`, `Search Wisely`, `AdaSearch`, `AKBE` (`2605.26952`, 双路有/无工具探索), `AWA-RL` (EMNLP'26), `HALT` (EMNLP'26) | 包括 VoI 无搜索基线也已被 `AKBE` 高度覆盖 |
| **3. 低成本本地模拟搜索环境作为核心卖点** | **已被截胡** | **`DR Tulu 2`** (`2612.02821`, Dec 1 2026), `SearchGym`, `LiteResearcher`, `ZeroSearch`, `TRUSTEE` (NeurIPS'26) | 本地 BM25/`DR-Anything` 只能作**廉价训练基建**，不可作核心贡献 |
| **4. 通用过程奖励 / 树搜索 / 前向答案信息增益** | 拥挤 | `Tree-GRPO` (ICLR'26), `IGPO` (ICLR'26) + `DR-Venus`, `ECA` (`2611.23824`, Nov'26), `GCA` (`2610.23148`), `iStar`, `StepSearch`, `InfoFlow`, `ReSeek` | 只有精准解决其**多跳桥接盲视与轨迹内盲视**才具突破性 |
| **5. 基于表面图/外部裁判的状态分组** | **新近占领** | `GiGPO` (NeurIPS'25), `SALT` (EACL'26, `2510.20022`), `GraphGPO` (ICML'26, `2605.26684`), `HGPO` (`2602.22817`), `GEPO(Graph)` (`2510.26270`), **`KnowGPO`** (EMNLP'26, `2610.22331`), **`EG-GRPO`** (`2610.25269`) | 精确知识状态分组（配外部裁判）已被占领；空白在于**无裁判、软匹配、策略似然诱导的等价核** |
| **6. 长程上下文折叠 / 覆写记忆 / 回滚原语** | 顶会锚定 | `MemAgent` (ICLR'26 Oral), `FoldAgent` (ICML'26), `IterResearch`, `ReSum`, `AgentFold`, `ReFold` (`2610.07863`) | 极难与 `FoldAgent`/`ReFold` 拉开范式级差距 |
| **7. 混淆知识图谱数据合成 / 百轮异步大集群** | 大厂护城河 | `WebSailor / V2`, `WebShaper`, `Tongyi DeepResearch`, `ASearcher`, `SearchArt`, `Agent Lightning v1.0`, `Forge` | 7B 学术预算切忌与大厂拼合成数据与异步基建 |
| **8. 无条件多检索器域随机化 / 自演化 Rubric** | 已被占领 | `RAMP` (EMNLP'26 已将无条件多检索器训练作为被击败的 baseline), `DR Tulu` (RLER), `SEED`, `Self-Evolving Rubrics` | 不可把简单检索器随机采样包装为算法创新 |

> **关键引文勘误记录：** 调研文件 `02` 中误将 **ECA**（*Evidence-Based Credit Assignment for Search-Augmented Language Models*）标为 `2611.12196`（该号实为一篇欺骗检测论文）；双模型交叉核验已确认其准确编号为 **[arXiv:2611.23824](https://arxiv.org/abs/2611.23824)**（Nov 2026）。本报告所有引文均已经过二次核验。

---

## 二、双模型（Gemini 4 Neon × Claude Opus 5.5）对抗辩论与收敛过程

本方案经历了 3 轮严格的独立构思、对抗击杀与实时新颖性审计，共淘汰 **12 个 Stage-1 候选动机** 及 **1 个极具诱惑力的 Round-1 主推算法（CEB）**，并对最终胜出方案完成了 **v1 $\to$ v2 $\to$ v3 $\to$ 最终版 PRV** 的四代数学排雷。

### 2.1 Stage-1 候选与 Round-1 方案淘汰清单（Kill-List）

| 淘汰候选 | 来源 | 淘汰裁决与第一性原理死因 |
| :--- | :--- | :--- |
| **Terminal LOO 必要性**（$\Delta_{\text{LOO}}(k\to y^*)$） | 01-M1 | ① 单跳提取捷径：只要 $o_2$ 含唯一城市名，删去桥接文档 $o_1$ 后 7B 仍高概率输出 $y^*$；② 重复检索导致两文档贡献均归零；③ 与 `ECA` 高度邻近。 |
| **观测边界惊奇度 Trust Region** | 01-M2 | 落入"GRPO 增量微调疲劳区"（已有 `LLDS`/`SimpleTIR`/`OTB`/`SORL`/`CIS`/`EPPO`/`GEPO` 等 30+ 变体），且依赖 `Qwen2.5-7B` 特定坍塌行为。 |
| **共享前缀负梯度干扰抑制** | 01-M3 | **数学推导有误：** 在零均值基线 $\sum_i A_i=0$ 下，共享前缀的净梯度天然正比于 $\text{count}\cdot(\text{子集成功率} - \text{组均值})$，本身即正确蒙特卡洛优势；残余偏差只是长度归一化伪影（`Dr. GRPO` 已解）。 |
| **决策论 VoI 零搜索基线** | 01-M5 | 被 `AKBE`（`2605.26952`，双路有/无工具探索估计知识边界）、`AWA-RL`、`HALT` 密集覆盖。 |
| **死胡同回滚 / 隔离状态转移** | 02-H1 | 与 `FoldAgent` (ICML'26)、`IterResearch`、`ReFold` (`2610.07863`) 高度重叠。 |
| **跨检索器域随机化** | 02-H2 / 03-F3 | `RAMP` (EMNLP'26) 已直接评测"无条件多检索器训练"并证明其落后探测法 3.8 EM；且 `DR Tulu 2` 宣称本地 BM25 到实时 Web 零迁移落差，叙事极易受阻。 |
| **最大化观测-动作互信息 $I(O_t; A_{t+1}\mid X)$** | 03-F1 | **作为优化目标会被 Goodhart 劫持：** 直接奖励对观测的敏感度会鼓励模型对噪声/干扰片段过度反应；仅适合作为**诊断指标**而非奖励目标。 |
| **前沿对齐合成数据 / 约束保留目标** | 02-H3 / H5 | 前者与 `Query Recycling` / `DR Tulu 2` / `SearchGym` 撞车；后者依赖额外约束抽取器，落入拼凑陷阱且邻近 `QREF`。 |
| **CEB（因果证据反向传播，Neon Round-1 主推）** | `05` 候选 1 | **被 Opus 的"轨迹内盲视"命题一击致命（Neon 正式认输淘汰）：** 若终端锚点取 $v_{\text{ans}}=R$，则所有**失败轨迹**（占 7B 困难多跳样本的 70%–95%）的每一轮信用全为 0，完全无法解决"找对桥接实体但后步抽取失败"的假阴性反学习；若改取 $v_{\text{ans}}=\sigma(\Delta_{\text{total}}(y^*))$，则重新引入短视答案似然且变成可被刷分的奖励项。此外无明确统计估计量（不保证策略梯度上升方向），且 $\kappa=1\text{ nat}$ 对不同长度目标存在量纲不一致。 |

### 2.2 核心方案 PRV（"The Group Is the Critic"）的四代对抗排雷演进

在淘汰 CEB 后，双方聚焦于 Opus 提出的**"利用同组其他轨迹作为非参数 Critic"**思路，并通过 3 轮硬核数学审稿连续捕获并修复了 **7 个致命/隐蔽缺陷**：

1. **v1 $\to$ v2（Neon 在 Round 2 捕获 5 个核心漏洞）：**
   - **漏洞 1（单胜者/唯一状态探索归零）：** v1 在计算下一状态价值目标时也使用了留一法 $\hat{V}_{-i}(s_{i,k})$。在 7B 困难多跳场景（$p\approx 0.10, G=8$），**38% 的全部提示（超 65% 的非零方差有效批次）仅有 1 条成功轨迹（$S=1$）**——此时对唯一胜者而言 $\hat{V}_{-j^*} \equiv 0$，导致其所有搜索轮次 TD 优势归零；任何唯一发现的新桥接状态也因 $\hat{V}_{-i}(s_1)=b^{\text{RLOO}}$ 导致 $\delta_1=0$。**修复：** 下一状态目标纳入自身在策略样本（$\hat{V}_{\text{all}}$），基线严格保持留一法（$\hat{V}_{-i}$）。
   - **漏洞 2（$\lambda=1$ 与 $\lambda \ge 0.9$ 代数自相矛盾）：** 对 2 轮失败轨迹，GAE 给出 $A_{i,1}=(1-\lambda)\hat{V}(s_1)-\hat{V}(s_0)$。在 $\lambda=1$ 时 $A_{i,1}=-b^{\text{RLOO}}$（Turn-1 根本看不到 $\hat{V}(s_1)$，与普通 RLOO 完全相同）；即使在 $\lambda=0.9$，若 $\hat{V}(s_1)=0.8,\hat{V}(s_0)=0.2$，$A_{i,1}=-0.12<0$ 仍惩罚好桥接！**修复：** 理论叙述绝对诚实——$\lambda=1$ 是严格无偏的**安全锚**，而 Turn-1 失败轨迹救援真实发生在 $\lambda \in [0, 0.5]$，其偏差受控于核估计误差与状态抽象误差之和，须由前置 MC-$V^\pi$ 诊断直接度量。
   - **漏洞 3（分母漏算失败样本导致算力误估）：** 价值分母必须包含所有 $(G-S)$ 条失败轨迹（否则 $\hat{V}\ge b$ 恒成立），且原全深度配对复杂度达 $O(G^2K^2)$。**修复：** 改为**深度对齐池（$m=k$）** + **唯一状态去重（$|\mathcal{U}_k| \le G$）** + **仅在混合组（$0<S<G$）计算**（全败/全胜组零信号直接跳过），并将真实单步基线换算回含 decode 与反向传播的总开销（~200–250k forward-equiv tokens/prompt），使实际墙钟开销收敛至可控的 **+25%–45%**。
   - **漏洞 4（$m=0$ 根重启漏洞与预算越界）：** 允许跨深度 $m=0$ 匹配并取 $\max_m$ 会让垃圾状态假装"从头重搜"并无视剩余步数预算。**修复：** 严格深度对齐 $m=k$，彻底消除 $\max_m$ 与越界问题。
   - **漏洞 5（原始文本主场漂移引发长后缀指数坍塌）：** 原始上下文含查询词与思维链，导致等价状态对 30–60 token 续写的对数似然比因风格差异出现 $-0.2\text{ nat/tok}$ 漂移而指数坍缩至 $10^{-4}$。**修复：** 定义**规范化文档集合信息状态** $I_{i,k}=(x, \mathrm{canon}(D_{i,1:k}))$（去重并按 `doc_id` 规范排序，剥离思维链与查询文本），使证据等价状态字节级完全一致、主场漂移严格为 0。
2. **v2 $\to$ v3（Neon 在 Round 3 捕获 2 个公式缺陷）：**
   - v2 原式 $\hat{V}=\sum_n r_{i,n}R_n + (1-\sum_n r_{i,n})_+\hat{V}_{\text{parent}}$ 混淆了列归一化（$\sum_l r_{l,n}=1$）与行归一化，当 $\sum_n r_{i,n} > 1$ 时 $\hat{V}$ 会突破 1.0（最高达 $G$），重新打开 Query Spraying 刷分漏洞；同时按未去重副本做分母会稀释 $c$ 路精确碰撞的有效样本数 $N_{\text{eff}}$。**修复：** 引入唯一状态池 $\mathcal{U}_k$ 与**分层共轭经验贝叶斯归一化** $\hat{V}=(\sum w_n R_n + \hat{V}_{\text{parent}})/(\sum w_n + 1)$，无条件锁定 $\hat{V}\in[0,1]$。
3. **v3 $\to$ 最终版 PRV（Opus 在 Round 3 捕获归因竞争缺陷并完成定型）：**
   - v3 的 Softmax 核衡量的是**归因（attribution）**而非**可达性（reachability）**：若唯一状态 $u$ 含 4 条等价轨迹、单副本 $v$ 仅多 1 篇无关干扰文档，Softmax 会把每条样本按 0.5/0.5 劈分，把 $u$ 的有效样本数从 4 压到 2.5，造成随相似状态增多而恶化的过度收缩。
   - **最终锁定核：** 将核定型为基于规范化状态的**策略可达性比（Policy-Reachability Ratio）** $w_n(s)=\min\big(1, \tilde\pi(\sigma_{n,k}\mid s)/\tilde\pi(\sigma_{n,k}\mid I_{n,k})\big)$：对自身与等价状态严格等于 1，池无关、对称且计数精确（上例中 $N_{\text{eff}}(u)=N_{\text{eff}}(v)=5$），同时完整保留有界性、防刷分、RLOO/GiGPO 精确极限与 $\lambda=1$ 严格无偏性！

---

## 三、最终达成一致的核心方案（Champion Idea）

> **拟定题目：** *The Group Is the Critic: Policy-Reachability Values for Critic-Free Credit Assignment in 7B Search Agents*  
> **方法名称：** **PRV**（Policy-Reachability Value）/ **PRV-PO**（Policy-Reachability Value Policy Optimization）

### 3.1 核心 Motivation：7B 多跳搜索信用分配的三大结构性病灶

现有 2025–2026 年所有面向搜索智能体的无 Critic 信用分配方案，均受困于以下三条彼此咬合的第一性原理瓶颈，且在 **7B 参数尺度** 下被急剧放大：

1. **(P1) 短视势能病灶（Myopic Potential $\Phi_0$ vs. Option Value of Future Search）：**
   `IGPO`（ICLR 2026，亦为蚂蚁 `DR-Venus-4B-RL` 的核心算法）与 `ECA`（Nov 2026, [arXiv:2611.23824](https://arxiv.org/abs/2611.23824)）定义轮次奖励为 $\Delta \Phi_0(s_k) = \log\pi(y^*\mid s_k)-\log\pi(y^*\mid s_{k-1})$。由于逐轮相加伸缩相消，它们本质上是以**短视势能** $\Phi_0(s)=\log\pi(y^*\mid s)$ 做势能塑形——该势能衡量的是**"若此刻零剩余搜索预算立即作答"的成功对数概率**。然而搜索 MDP 的真实状态价值是**延续搜索价值** $V^\pi(s)=P_\pi(\text{success}\mid s)$。两者之差 $V^\pi(s) - \Phi_0(s)$ 即**未来搜索的期权价值（Option Value of Future Search）**。在 7B 模型上，由于参数记忆难以直接从第 1 跳桥接实体 $E_1$ 跨跳推断第 3 跳终极答案 $y^*$，在最关键的**桥接状态**上 $\Phi_0(s_1)\approx\Phi_0(s_0)$（甚至因上下文变长而下降），导致 `IGPO`/`ECA` 给最优秀的第 1 跳查询打出零分或负分（**桥接实体盲视**）。
2. **(P2) 表面/重裁判状态匹配困境（Surface Matching vs. Heavy-Verifier Tax）：**
   `GiGPO`（NeurIPS 2025）、`SALT`（EACL 2026）、`GraphGPO`（ICML 2026）、`HGPO`、`GEPO(Graph)` 及 `Similarity-GiGPO` 依靠原始文本精确匹配或向量相似度构建跨轨迹状态等价类。这在自由文本多跳搜索中从根本上失效：两段检索结果仅差一个桥接实体名（$E_1$ vs. $E_2$）时，嵌入余弦相似度可能极高（待前置诊断实测）却在功能上截然相反；两段措辞迥异但均包含 $E_1$ 的文档则功能完全等价。最新的 `KnowGPO`（EMNLP 2026 Main, [arXiv:2610.22331](https://arxiv.org/abs/2610.22331)）与 `EG-GRPO`（Oct 2026, [arXiv:2610.25269](https://arxiv.org/abs/2610.25269)）敏锐转向了"信息/知识状态"分组，但付出了沉重的拼凑代价：依赖**离线原子条件/证据声明拆解流水线 + 在线外部 LLM 裁判 + 更改奖励函数**。
3. **(P3) 轨迹内盲视（Within-Trajectory Blindness — 论证性命题 / Informal Proposition）：**
   > **论证性命题（Within-Trajectory Blindness，形式化证明留待论文理论节）：** 在"单条轨迹内部唯一可用的无裁判统计量仅为终端结果 $R_i$ 与短视答案似然 $\pi(y^*\mid s)$"的假设下，考虑一条最终失败的轨迹 $\tau_i$（$R_i=0$）。仅凭 $R_i$ 无法区分"第 1 跳精准找到金桥接实体 $E_1$，但在第 2 跳查询或最终抽取时失误"与"第 1 跳即搜偏"；而短视似然 $\pi(y^*\mid s)$ 在 7B 桥接状态上趋于平坦。因此，**在此假设下，任何单轨迹内信用分配机制（包括 IGPO、ECA、GCA、Terminal LOO 及 CEB）要么继承桥接实体盲视，要么在失败轨迹内部无法给出任何轮次区分。**
   
   在 7B 模型处理 3–4 跳难题（如 MuSiQue、BrowseComp-Plus）时，单条成功率通常仅为 $p\in[0.05, 0.30]$，失败轨迹占据绝大多数。正是由于失败轨迹中的正确第 1 跳查询持续遭受负梯度反学习（False-Negative Search Unlearning），才导致了 `CO-GRAFT` 揭示的**查询生成贡献不足 15%** 的核心困局。在不使用额外训练 Critic 或外部裁判的前提下，**证明某一失败轨迹的中间状态实际上价值很高的唯一信息源，只能来自同组其他成功轨迹的后续演化！**

### 3.2 一句话核心洞见

> **我们将两个搜索信息状态定义为功能等价（行为等价），即当前策略在两者下能以相近概率复现相同的后续轨迹；利用本地检索器的确定性，在规范化文档集合状态上用策略自身冻结快照对同组兄弟轨迹的续写计算可达性似然比，即可在不引入任何外部模型、额外检索调用或奖励篡改的前提下，将采样组本身转化为一个无参数、感知桥接价值的连续状态 Critic（PRV）。**

### 3.3 极简统一方法（精确数学公式与伪代码）

设输入问题为 $x$，当前旧策略 $\pi_{\text{old}}$ 在确定性本地检索器上采样一组 $G$ 条轨迹 $\{\tau_1, \dots, \tau_G\}$，其中第 $i$ 条轨迹含 $K_i$ 轮（$K_i-1$ 轮搜索 + 第 $K_i$ 轮最终作答），终端二元奖励为 $R_i \in \{0, 1\}$。**若组内全胜（$S=G$）或全败（$S=0$），PRV 公式严格给出 $\hat{V}_{\text{all}}\equiv\hat{V}_{-i}\equiv R_i \implies A_{i,k}\equiv 0$，因此跳过一致组是精确等价操作（零近似、零偏差、零额外算力）；仅对混合组（$0 < S < G$）执行以下 4 步：**

#### 步骤 1：规范化信息状态（Canonical Information State）
对于第 $i$ 条轨迹在深度 $k \in \{0, 1, \dots, K_i-1\}$ 处（执行第 $k$ 次搜索后、生成第 $k+1$ 轮动作前）的状态，剥离所有思维链 `<think>` 与历史查询词，仅保留问题 $x$ 及**去重且按 `doc_id` 规范排序的已检索文档集合**：
$$I_{i,k} = \Big(x,\ \mathrm{canon}(D_{i,1:k})\Big), \qquad D_{i,1:k} = \bigcup_{t=1}^{k} o_{i,t}, \qquad I_{i,0} = (x, \emptyset)$$
在每个深度 $k \ge 1$，将活跃轨迹（$K_i > k$）的规范状态去重得到唯一状态池 $\mathcal{U}_k = \mathrm{unique}(\{I_{i,k}\}_{K_i > k})$（$|\mathcal{U}_k| \le G$）。
- *关键作用：* ① 彻底阻断思维链词汇泄露与思考文本刷分；② 两个检索到相同证据集合的轨迹（哪怕检索顺序不同，如对比题先搜 A 后搜 B vs. 先搜 B 后搜 A）获得**字节级完全一致的状态**，消除主场风格漂移；③ 仅需对唯一状态打分，进一步压缩算力。

#### 步骤 2：纯证据续写对数似然（Deterministic-Retriever Continuation Scoring）
对深度 $k$ 的每条活跃轨迹 $n$（$K_n > k$），定义其后续轨迹片段为 $\sigma_{n,k} = (q_{n,k+1}, o_{n,k+1}, \dots, \hat{y}_n)$。利用已有的冻结快照 $\tilde\pi$（即 `old_logprob` 阶段的同一模型，纯证据提示模板），计算从任意候选状态 $s \in \mathcal{U}_k$ 出发复现 $\sigma_{n,k}$ 的对数似然：
$$\ell(\sigma_{n,k} \mid s) = \sum_{t=k+1}^{K_n-1} \log \tilde\pi\Big(q_{n,t} \;\Big|\; \mathrm{canon}(s \cup D_{n, k+1:t-1})\Big) + \log \tilde\pi\Big(\hat{y}_n \;\Big|\; \mathrm{canon}(s \cup D_{n, k+1:K_n-1})\Big)$$
因为本地检索器是确定性的（$P(o \mid q) = 1$），$\sigma_{n,k}$ 中的观测文档 $o_{n,>k}$ 仅作为上下文复用（与 $s$ 按 `doc_id` 规范去重合并，工程上在复用 $s$ 的 KV-Cache 时亦可仅追加新文档 $D_{n,k+1:t-1}\setminus s$ 避免重复文档干扰），**零额外检索调用**，且只对极短的查询词与答案 token 求和。
- *轻量截断对照变体（将在前置诊断中与完整版直接对决）：* **首查询 + 终答案评分** $\ell_{\text{fast}}(\sigma_{n,k}\mid s) = \log\tilde\pi(q_{n,k+1}\mid s) + \log\tilde\pi(\hat{y}_n \mid \mathrm{canon}(s \cup D_{n,>k}))$，同时保留顺序桥接（靠 $q_{n,k+1}$）与合取对比（靠终答案条件于合并证据），并可将拼接上下文压缩 $2\text{–}3\times$。

#### 步骤 3：策略可达性核与分层共轭经验贝叶斯状态价值（PRV Estimator）
定义样本 $\sigma_{n,k}$ 从状态 $s$ 的**策略可达性权重（Policy-Reachability Ratio Kernel）**：
$$w_n^{(k)}(s) = \min\!\left(1,\ \exp\!\big[\ell(\sigma_{n,k} \mid s) - \ell(\sigma_{n,k} \mid I_{n,k})\big]\right) \in [0, 1]$$
对自身状态或任何规范证据完全一致的状态，$w_n^{(k)}(I_{n,k}) \equiv 1$；对部分重叠状态，差异仅由真实文档差异驱动；且权重**不依赖池中其他无关状态的数量**（消除 Softmax 归因竞争过收缩）。

将上一深度（父状态）的价值估值作为强度为 $\alpha_0 = 1$ 个伪观测的共轭 Beta-Bernoulli 先验（默认固定 $\alpha_0 = 1$，消融 $\{0.5, 1, 2\}$），递归定义**含自身在策略目标** $\hat{V}_{\text{all}}$ 与**严格留一法基线** $\hat{V}_{-i}$：
$$\hat{V}_{\text{all}}(I_{i,k}) = \frac{\sum_{n: K_n > k} w_n^{(k)}(I_{i,k})\,R_n + \alpha_0\,\hat{V}_{\text{all}}(I_{i,k-1})}{\sum_{n: K_n > k} w_n^{(k)}(I_{i,k}) + \alpha_0}, \qquad \hat{V}_{-i}(I_{i,k}) = \frac{\sum_{n \neq i,\ K_n > k} w_n^{(k)}(I_{i,k})\,R_n + \alpha_0\,\hat{V}_{-i}(I_{i,k-1})}{\sum_{n \neq i,\ K_n > k} w_n^{(k)}(I_{i,k}) + \alpha_0}$$
根节点初值分别为组均值与标准 RLOO 均值：
$$\hat{V}_{\text{all}}(I_{i,0}) = \bar{R} = \frac{1}{G}\sum_{n=1}^{G} R_n, \qquad \hat{V}_{-i}(I_{i,0}) = b_i^{\text{RLOO}} = \frac{1}{G-1}\sum_{n \neq i} R_n$$

#### 步骤 4：单旋钮 $\lambda$-混合轮次优势（One-Step $\lambda$-Blend Advantage）
引入唯一可调偏差-方差旋钮 $\lambda \in [0, 1]$，计算第 $i$ 条轨迹第 $k$ 轮动作（由 $I_{i,k-1}$ 转移至 $I_{i,k}$）的轮次优势，并广播给该轮所有模型生成 token（保持 Search-R1 检索 token 掩码）：
$$A_{i,k} = \begin{cases} (1 - \lambda)\,\hat{V}_{\text{all}}(I_{i,k}) + \lambda\,R_i - \hat{V}_{-i}(I_{i,k-1}), & k \in \{1, \dots, K_i - 1\}\ \text{（搜索轮）} \\ R_i - \hat{V}_{-i}(I_{i,K_i-1}), & k = K_i\ \text{（终答轮）} \end{cases}$$
该优势可直接无缝接入 **RLOO / REINFORCE++ / Dr. GRPO / DAPO** 目标函数（推荐搭配无长度偏置、无 $1/\sigma_G$ 放大的 RLOO / Dr. GRPO 更新以最大化 7B 稳定性，参见 `Search-R1++` [arXiv:2602.19526](https://arxiv.org/abs/2602.19526) 与 `Group-Std Identity` [arXiv:2607.00152](https://arxiv.org/abs/2607.00152)）。

#### 完整核心伪代码（PyTorch / verl-agent 风格，约 35 行无外挂实现）
```python
import math

def compute_prv_advantages(x, group_trajs, rewards, pi_old, lam=0.25, alpha0=1.0):
    """
    x:           prompt / question string
    group_trajs: G trajectories for prompt x; each traj i has K_i turns:
                 [(q_{i,1}, o_{i,1}), ..., (q_{i,K_i-1}, o_{i,K_i-1}), (ans_i, None)]
    rewards:     binary outcomes R_1..R_G in {0, 1}
    pi_old:      frozen policy snapshot (same model as old_logprob pass, evidence-only prompt)
    """
    G = len(group_trajs)
    S = sum(rewards)
    # Exact skip: when S == 0 or S == G, the PRV equations yield A_{i,k} == 0 identically (0 bias)
    if S == 0 or S == G:
        return [[0.0] * len(traj) for traj in group_trajs]

    R_bar = S / G
    V_all = [[R_bar] for _ in range(G)]
    V_loo = [[(S - rewards[i]) / (G - 1)] for i in range(G)]
    K_max_group = max(len(t) for t in group_trajs)

    # Depth-aligned cross-rollout reachability scoring (k = 1 .. K_max_group - 1)
    for k in range(1, K_max_group):
        active = [i for i in range(G) if len(group_trajs[i]) > k]
        # Canonicalize evidence sets: deduplicated doc_ids sorted ascending
        canon_states = {i: canonical_doc_set(group_trajs[i][:k]) for i in active}
        unique_states = list(dict.fromkeys(canon_states.values()))  # |U_k| <= G

        # Teacher-force each active continuation sigma_{n,k} from each unique state u in U_k
        # Continuation docs are merged canonically by doc_id with u (skipping duplicates);
        # scores ONLY query & answer tokens
        logp = {}  # (u, n) -> ell(sigma_{n,k} | u)
        for u in unique_states:
            kv_u = prefill_evidence_kv(pi_old, x, u)
            for n in active:
                sigma_nk = group_trajs[n][k:]  # (q_{n,k+1}, o_{n,k+1}, ..., ans_n)
                logp[(u, n)] = score_continuation_canonical_merge(pi_old, x, u, kv_u, sigma_nk)

        # Compute Policy-Reachability Ratio weights & conjugate hierarchical values
        for i in active:
            u_i = canon_states[i]
            w = {n: min(1.0, math.exp(logp[(u_i, n)] - logp[(canon_states[n], n)]))
                 for n in active}
            # Inclusive target V_all(I_{i,k})
            num_all = sum(w[n] * rewards[n] for n in active) + alpha0 * V_all[i][k - 1]
            den_all = sum(w[n] for n in active) + alpha0
            V_all[i].append(num_all / den_all)
            # Strict-LOO baseline V_{-i}(I_{i,k})
            num_loo = sum(w[n] * rewards[n] for n in active if n != i) + alpha0 * V_loo[i][k - 1]
            den_loo = sum(w[n] for n in active if n != i) + alpha0
            V_loo[i].append(num_loo / den_loo)

    # One-step lambda-blend turn advantages
    advs = []
    for i, traj in enumerate(group_trajs):
        K_i = len(traj)
        a_i = []
        for k in range(1, K_i):  # Search turns 1 .. K_i - 1
            target = (1.0 - lam) * V_all[i][k] + lam * rewards[i]
            a_i.append(target - V_loo[i][k - 1])
        a_i.append(rewards[i] - V_loo[i][K_i - 1])  # Final answer turn K_i
        advs.append(a_i)
    return advs
```

### 3.4 严格理论性质（克制且精确——绝不夸大声明）

我们严格限定 PRV 的理论保证仅为以下 5 条**可精确证明的数学事实**（刻意剔除不严谨的"守恒定理"、裁剪核 MIS 无偏性或"IGPO 精确特例"等过度声称）：

1. **无条件有界性与防 Query-Spraying 免疫性：** 对所有深度 $k$ 与状态 $s$，因 $w_n^{(k)}(s)\in[0,1]$、$R_n\in\{0,1\}$ 且先验 $\hat{V}_{\text{parent}}\in[0,1]$，$\hat{V}_{\text{all}}(s)$ 与 $\hat{V}_{-i}(s)$ 均为严格凸组合，**恒满足 $\hat{V}\in[0,1]$**。即使模型通过堆砌无关实体词（Query Spraying）强行拉高对所有样本的 $w_n\to 1$，由于同时拉高了成功与失败样本的权重，加权均值 $\hat{V}(s)\to\frac{\sum R_n+\hat{V}_{\text{parent}}}{G+1}\approx \bar{R}$，**无法刷出任何虚假正优势**——唯有选择性提高*成功*续写可达性的状态才能获得高估价值。
2. **两个精确算法极限：**
   - **根节点极限 $\equiv$ RLOO：** 在 $k=0$ 处所有轨迹共享 $I_{i,0}=(x,\emptyset)$，$\hat{V}_{-i}(I_{i,0})=b_i^{\text{RLOO}}$ 精确退化为 RLOO 基线。
   - **硬碰撞极限 $\equiv$ 贝叶斯收缩 GiGPO：** 若 $c$ 条轨迹在深度 $k$ 精确碰撞于同一规范文档集合 $u$ 且与其他状态无重叠，则对所有碰撞样本 $w_n(u)\equiv 1$，有效样本数精确为 $N_{\text{eff}}^{\text{all}}=c$、$N_{\text{eff}}^{-i}=c-1$，给出带先验收缩的 GiGPO 微组均值 $\frac{\sum_{n\in u} R_n + \alpha_0\hat{V}_{\text{parent}}}{c+\alpha_0}$（大 $c$ 下收敛至精确 GiGPO 均值）。*(注：与 `IGPO`/`ECA` 仅为概念对照——将续写截断至零步终答对应短视势能 $\Phi_0$，并非精确数学特例。)*
3. **$\lambda=1$ 下的全视野严格无偏安全锚：** 当 $\lambda=1$ 时，第 $k$ 轮优势简化为 $A_{i,k}=R_i-\hat{V}_{-i}(I_{i,k-1})$。对任意步数 $K_i$，因 $\hat{V}_{-i}(I_{i,k-1})$ 仅依赖轨迹 $i$ 的历史状态 $I_{i,0\dots k-1}$ 及其他独立轨迹 $\{n\neq i\}$，与动作 $a_{i,k}$ 及后续演化完全条件独立，故满足 $\mathbb{E}[\nabla_\theta\log\pi_\theta(a_{i,k}\mid h_{i,k-1})\cdot\hat{V}_{-i}(I_{i,k-1})]\equiv 0$。**无论证据核或纯证据提示模板 $\tilde\pi$ 与实际采样策略 $\pi$ 之间存在多大近似误差，$\lambda=1$ 下这些误差都只影响方差而不引入任何策略梯度偏差（且零奖励篡改）。**
4. **$\lambda \in [0, 0.5]$ 的清晰偏差-方差权衡（双偏差源诚实分解）：** 正如 Round 2 代数推导所揭示的，$\lambda=1$ 虽提供 Turn-2+ 的无偏方差缩减，但 Turn-1 优势仍等于 $R_i-b_i^{\text{RLOO}}$，无法救援失败轨迹中的第 1 跳金桥接查询。真正的 Turn-1 救援发生在 $\lambda \in [0, 0.5]$（典型默认 $\lambda=0.25$），其引入的偏差严格正比于 $(1-\lambda)$ 乘以两项误差之和：① **核估计误差**（含纯证据评分模板 $\tilde\pi$ 与实际带 `<think>` 采样策略 $\pi$ 之间的提示差异，以及有限样本核近似误差）；② **状态抽象误差** $|V^\pi(I_{i,k}) - V^\pi(h_{i,k})|$（因 $I_{i,k}$ 剥离了思维链，估计的是信息状态价值而非完整历史期望回报 $\mathbb{E}[R\mid h_{i,k}]$）。这两项误差的综合影响将由第 3.6 节基于完整历史 $h_{i,k}$ 采样的 MC-$V^\pi$ 诊断实验直接测量。
5. **关键场景数值校验（$G=8, S=1, \alpha_0=1, \lambda=0$，根节点 $\bar{R}=1/8=0.125$，$b_i^{\text{RLOO}}=1/7\approx 0.143$，$b_{j^*}^{\text{RLOO}}=0$）：**
   - *场景 A（失败轨迹 $i$ 与唯一胜者 $j^*$ 在第 1 跳命中同一桥接文档集合）：* $\hat{V}_{\text{all}}(I_{i,1})=(0+1+0.125)/3=\mathbf{0.375}$，$\hat{V}_{-i}(I_{i,1})=(1+0.143)/2=\mathbf{0.571}$ $\implies$ **Turn-1 桥接查询获正向救援 $A_{i,1}=0.375-0.143=\mathbf{+0.232 > 0}$，Turn-2 失误作答获严厉问责 $A_{i,2}=0-0.571=\mathbf{-0.571 < 0}$！**
   - *场景 B（唯一胜者 $j^*$ 处于独占新状态，无兄弟匹配）：* $\hat{V}_{\text{all}}(I_{j^*,1})=(1\cdot 1+0.125)/(1+1)=\mathbf{0.5625}$ $\implies$ **Turn-1 获正向激励 $A_{j^*,1}=0.5625-0=\mathbf{+0.5625 > 0}$**（彻底消除 LOO-in-target 导致的探索归零）。
   - *场景 C（多副本等价池：$u$ 含 4 条相同轨迹，$v$ 仅多 1 篇无关干扰文档）：* 两者互达权重均 $\approx 1$，故 $N_{\text{eff}}(u)\approx N_{\text{eff}}(v)\approx 5$，**对称且无过度收缩**（解决 Softmax 归因竞争缺陷）。

### 3.5 8-Gate 反拼凑检验与 2026 年底近邻论文零撞车审计

#### 表 1：8-Gate Top-Venue Taste 反拼凑逐条检验

| Gate | 核心检验标准 | PRV 核验结果与依据 |
| :--- | :--- | :--- |
| **1. 一句话因果脊梁** | `[可测病灶] → [根因] → [单一极简干预]` | **PASS：** 7B 多跳桥接存在短视势能与轨迹内盲视 $\to$ 失败轨迹第 1 跳遭反学习 $\to$ 同组规范信息状态策略可达性核作为非参数 Critic。 |
| **2. 诊断先行（Figure 1/2）** | 先量化揭示病灶，再引出方法 | **PASS：** 1 天 MC-$V^\pi$ 诊断实验先量化 $V^\pi - \Phi_0$ 在桥接状态上的巨大鸿沟与失败轨迹假阴性反学习率，带双刚性 Kill Rule。 |
| **3. 零辅助神经模型纪律** | 不引入 PRM / LLM 裁判 / 72B 教师 / 独立规划器 | **PASS（0 模型）：** 仅复用 `old_logprob` 阶段的冻结策略快照，零外部裁判、零条件标注、零额外检索调用。 |
| **4. 不可约性（反奖励汤）** | 无 $\alpha R_1 + \beta R_2 + \gamma R_3$ 多项拼凑 | **PASS：** 奖励函数保持 100% 纯二元 EM，零奖励项添加；全方法仅 1 个理论偏差-方差旋钮 $\lambda$（共轭先验固定 $\alpha_0=1$）。 |
| **5. 概念与数学深度** | 是否揭示普适原理 | **PASS：** 提出"轨迹内盲视"论证性命题（待论文形式化），以策略行为等价定义状态相似核，统一 RLOO 与贝叶斯 GiGPO 极限，且 $\lambda=1$ 严格无偏。 |
| **6. 7B 尺度诚实性** | 病灶是否在 7B 显著更尖锐 | **PASS：** 提出待消融实验 8 实证检验的核心尺度假说——7B 参数记忆更弱导致 $V^\pi - \Phi_0$ 桥接鸿沟大于 32B+，且 $p\in[0.05,0.30]$ 使失败轨迹占主导，假阴性反学习对 7B 伤害更深。 |
| **7. 零作弊泛化评测** | 超越单一本地 Wiki 精确匹配 | **PASS：** 覆盖 7 项多跳/单跳 QA + `BrowseComp-Plus` 硬负例网页库（BM25 & Qwen3-Emb 双检索器）+ `CO-GRAFT` 查询生成 Shapley 归因 + `GCA` 接地率。 |
| **8. 正交普适性** | 跨优化器与跨基座家族即插即用 | **PASS：** 独立于底层策略损失（RLOO / REINFORCE / Dr. GRPO / DAPO）与模型家族（Qwen2.5 / Qwen3 / Llama-3.1）。 |

#### 表 2：2025–2026 年底最接近邻论文零撞车深度对比（全部引文已核验）

| 近邻论文（已核验 ID / 会议） | 核心机制 | 外部裁判 / 标注？ | 改奖励函数？ | 与 PRV 的本质分野（零撞车边界） |
| :--- | :--- | :---: | :---: | :--- |
| **KnowGPO** (EMNLP 2026 Main, [arXiv:2610.22331](https://arxiv.org/abs/2610.22331)) | 2 阶段 LLM 拆解原子知识条件 + 在线 LLM 裁判打标二值知识状态 + 条件增益步奖励 | **是（强依赖）** | **是** | **最接近参照系！** 它证明信息状态分组极有效（对齐率 51.8%$\to$97.8%），但依赖外部裁判与精确硬匹配；PRV 是**"零裁判、软匹配版的 KnowGPO"**。 |
| **EG-GRPO** (Oct 2026, [arXiv:2610.25269](https://arxiv.org/abs/2610.25269)) | 依赖合成证据声明标注 + LLM 裁判追踪已获声明集合 + 精确状态分组与声明增益奖励 | **是（强依赖）** | **是** | 同属重标注/重裁判硬匹配家族；PRV 零证据声明标注、零外部裁判、零奖励篡改。 |
| **IGPO** (ICLR 2026, [arXiv:2510.14967](https://arxiv.org/abs/2510.14967)) / `DR-Venus` ([arXiv:2604.19859](https://arxiv.org/abs/2604.19859)) | 前向答案对数概率增量 $\Delta\log\pi(y^*\mid o_{\le k})$ | 否 | **是** | 单轨迹短视势能 $\Phi_0$，在 7B 多跳桥接实体处严重盲视；PRV 跨轨迹估计延续价值 $V^\pi(s)$。 |
| **ECA** (Nov 2026, [arXiv:2611.23824](https://arxiv.org/abs/2611.23824)) *(已修正 ID)* | 纯证据提示下的前向答案概率增量（Step/Horizon） | 否 | **是** | 与 PRV 共享"剥离思维链的纯证据评估"思想，但仍停留在单轨迹短视 $\Phi_0$，无法识别桥接实体。 |
| **GCA** (Oct 2026, [arXiv:2610.23148](https://arxiv.org/abs/2610.23148)) | 检索命中 $y^*$ 字符串子结果 + 极性信用残差 | 否 | 否（重加权） | 字符串命中对不含 $y^*$ 的第 1 跳桥接文档恒判零分，且易受短数字误命中干扰。 |
| **GiGPO** (NeurIPS'25, [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)) / **Similarity-GiGPO** | 精确锚点状态分组 / 表面文本 LCS 或嵌入阈值（>0.9）分组 | 否 | 否 | 原始状态在搜索中几乎不碰撞；表面嵌入无法区分仅差一词的桥接实体 $E_1$ vs $E_2$。 |
| **GraphGPO** (ICML'26, [arXiv:2605.26684](https://arxiv.org/abs/2605.26684)) / **SALT** (EACL'26, [arXiv:2510.20022](https://arxiv.org/abs/2510.20022)) / **HGPO** ([arXiv:2602.22817](https://arxiv.org/abs/2602.22817)) / **GEPO(Graph)** ([arXiv:2510.26270](https://arxiv.org/abs/2510.26270)) *(区别于熵版 `GEPO` `2607.16850`)* | 将轨迹聚合成表面状态转移图（计算目标距离、分支差异、历史层级或图中心性） | 否 | 部分 | 全部依赖**表面状态节点碰撞**构建转移图（面向 ALFWorld/WebShop 离散有限状态）；均未使用策略续写似然核定义连续状态等价性。 |
| **CrossPO** (OpenReview ICLR 投稿，链接待补) | 对相似用户澄清请求（动作级）跨轨迹聚类，比较含/不含该请求的回报差 | 否（聚类） | 否（加权） | 面向对话澄清的**动作级聚类**，而非基于确定性检索续写似然的**状态价值函数** $V^\pi(s)$。 |
| **Tree-GRPO** (ICLR 2026, [arXiv:2509.21240](https://arxiv.org/abs/2509.21240)) | 树状前缀共享采样 + 树内/树间相对优势 | 否 | 否 | 需要改造采样拓扑（树扩张与分支预算调度）；PRV 完全运行在标准扁平采样组上，零拓扑改动。 |

### 3.6 低成本 1 天前置诊断实验（先证伪 Motivation，再投入全量 RL）

在投入任何全量 RL 训练之前，用 **约 8–16 GPU-小时（8×H100 约 1–2 小时）** 完成一项决定性的证伪实验：

1. **实验设置：**
   - 模型：公开的 `Search-R1-7B`（基于 `Qwen2.5-7B`）与 `Qwen3-8B`；检索器：本地 E5 与 BM25；
   - 数据：从 **MuSiQue**（2–4 跳纯桥接为主）与 **2WikiMultiHopQA**（显式区分 *Bridge* 与 *Comparison* 合取题型）开发集抽取 **300 道多跳题**，每题采样 $G=8$ 条轨迹。
   - **真值 $V^\pi(h)$ 标定：** 从中抽取约 **1,500 个中间状态**，从智能体的**完整真实历史 $h_{i,k}$（保留完整 `<think>` 与历史查询词）**出发，按真实采样策略 $\pi$ 运行 **16 次本地检索蒙特卡洛（MC）续写**（共约 24k 次本地续写，无 API 费用），获得无偏地面真值 $V^\pi_{\text{MC}}(h_{i,k})$——因此与 $V^\pi_{\text{MC}}(h_{i,k})$ 的相关性将**同时捕获核估计误差与状态抽象误差两类误差源**。利用数据集自带的支撑文档标注将状态严格分层为：**Hop-1 Bridge（含金桥接实体但不含 $y^*$）**、**Terminal Gold（已含终极证据）**、**Distractor（干扰/偏航）**，同时记录 **Bridge vs. Comparison** 题型分层。
2. **评测对比对象与核心指标：**
   - 对比 10 种状态估值/信用打分器：(1) `IGPO` $\Phi_0$；(2) `ECA` 纯证据 $\Phi_0$；(3) Terminal LOO；(4) `CEB`；(5) `Similarity-GiGPO`（嵌入余弦核）；(6) **Exact Doc-Set GiGPO（硬碰撞防火墙）**；(7) **Jaccard Doc-Set 核（词面重合防火墙）**；(8) v3 Softmax 归因核；(9) **PRV 完整续写版**；(10) **PRV 轻量截断版（首查询 + 终答案）**。
   - 指标：① 各分层与 $V^\pi_{\text{MC}}(h)$ 的 **Spearman 秩相关系数** 与 **AUROC**（区分好桥接 vs. 干扰态）；② **失败轨迹桥接假阴性反学习率**（失败轨迹中命中金桥接的第 1 跳查询获得负优势的比例）；③ **有效覆盖率（Coverage Rate，关键风险指标）**：在所有命中金桥接状态的失败轨迹中，同深度存在至少 1 条满足 $w_n^{(k)}(s) > 0.5$ 的成功兄弟轨迹的比例（按 2/3/4 跳分别报告）。PRV 的救援收益存在由覆盖率决定的天然上限——若极难题上的覆盖率低于 ~20%，则无论核质量多高，单靠 PRV 的增益都将受限于组采样覆盖度（需在论文中坦诚呈现并量化）。
3. **两条刚性止损 / 转向准则（Hard Kill Rules）：**
   - **Kill Rule 1（解决核心病灶）：** 若 PRV 在 Hop-1 Bridge 状态上对 $V^\pi_{\text{MC}}$ 的 Spearman 相关性未能超越 `IGPO`/`ECA` **$\ge +0.20$**，或未能将失败轨迹中的桥接假阴性反学习率较标准 GRPO/RLOO 降低 **$\ge 2\times$** $\implies$ **立即终止。**
   - **Kill Rule 2（新颖性防火墙——证明策略似然核的不可替代性）：** 鉴于 `KnowGPO`/`EG-GRPO` 已占领精确信息状态分组，若 **Exact Doc-Set GiGPO** 或 **Jaccard Doc-Set 核** 在 Hop-1 Bridge 状态上的 $V^\pi_{\text{MC}}$ Spearman 相关性达到 PRV 的 **$\ge 90\%$**，说明策略似然可达性核本身相比简单文档集合重合未提供足够增益，论文的核心方法论立意坍塌 $\implies$ **立即停止方法路线或转向备选方案。**
   - *(同时，若 PRV 轻量版在 Bridge 与 Comparison 两类题型上均能达到完整版 $\ge 95\%$ 相关性，全量 RL 将直接采用更快的轻量版。)*

### 3.7 7B 完整训练、评测、消融与算力方案

#### 1. 模型基座与训练环境（零 API 费用）
- **主实验基座：** `Qwen2.5-7B-Base` / `Qwen2.5-7B-Instruct`（与 Search-R1、IGPO、ECA、GCA、CO-GRAFT 严格对齐）；
- **2026 前沿基座与跨家族验证：** `Qwen3-8B`（及可选 `Qwen3.5-4B` 对标 `DR Tulu 2` / `DR-Venus`）与 `Llama-3.1-8B-Instruct`（验证 Gate 8 架构无关性）。
- **本地训练数据与环境：**
  - *标准对照轨（Search-R1 协议）：* NQ + HotpotQA + MuSiQue（混合 1–4 跳），本地 Wikipedia 2018 语料 + E5-base-v2 / BM25（$k=3$，$G=8$，$K_{\max}=5$）；
  - *现代硬负例轨（`DR-Anything` 协议）：* 复用开源 `DR-Anything` 风格本地 BM25 语料（含高难 Topical Hard Negatives，$K_{\max}=6$），**零在线搜索 API 账单**。
  - *(正交工程注记：全败组问题可正交搭配 `Query Recycling` [arXiv:2606.10709](https://arxiv.org/abs/2606.10709) 提升批次利用率，但需在所有基线上同步开关，绝不计入 PRV 自身贡献。)*

#### 2. 完整 Baseline 对比矩阵
- **结果奖励基线：** `Search-R1`（PPO / GRPO / REINFORCE++）、`RLOO`（精确等价于 PRV 在 $w \equiv 0$ 且 $\lambda = 1$ 时的退化极限：此时所有深度均坍塌回 $b^{\text{RLOO}}$；而在真实核 $w$ 与 $\lambda=1$ 下，PRV 在第 2 轮及之后已通过状态级留一基线与 RLOO 形成差异）；
- **跨轨迹状态分组基线：** `GiGPO`、`Exact Doc-Set GiGPO`（**新颖性防火墙**）、`Similarity-GiGPO`、`GraphGPO`（ICML 2026, `2605.26684`）、`SALT`（EACL 2026, `2510.20022`）；
- **密集/子结果/树搜索基线：** `IGPO`（ICLR 2026 / `DR-Venus` 配方）、`ECA-Step` & `ECA-Horizon`（`2611.23824`）、`GCA`（`2610.23148`）、`Tree-GRPO`（匹配总检索调用与总 token 预算）；
- **重裁判上限参照（Upper-Bound Reference）：** `KnowGPO`（EMNLP 2026, `2610.22331`，单列标注其额外离线 LLM 拆解与在线裁判成本，展示 PRV 以零裁判逼近甚至匹配其收益的帕累托优势）。

#### 3. 评测基准与机理级验证指标
- **多跳核心基准（主战场）：** HotpotQA、2WikiMultiHopQA（分报 *Bridge* 与 *Comparison*）、MuSiQue（分报 2/3/4 跳）、Bamboogle；
- **单跳保底与跨检索器硬负例泛化：** NQ、TriviaQA、PopQA、**BrowseComp-Plus**（ACL 2026, [arXiv:2508.06600](https://arxiv.org/abs/2508.06600)，固定 10 万高难负例网页库，同时评测 **BM25** 与 **Qwen3-Embedding-8B** 双检索器，杜绝单一索引过拟合）；
- **顶会机理级指标（直接呼应 2026 诊断文献）：**
  1. **CO-GRAFT Shapley 查询生成贡献占比**（`arXiv:2611.31185`）——核心可证伪预测：**PRV 将查询生成对 RL 总增益的贡献占比从标准 RL 的 `<15%` 显著拉升至 `>30%`**；
  2. **GCA 证据支撑答案率**（`arXiv:2610.23148`）——验证 PRV 是否在不依赖字符串匹配的前提下消除"接地倒挂"；
  3. **搜索效率与浪费尾部比例**——准确率-平均搜索次数 Pareto 曲线及零新证据轮次占比（对标 `arXiv:2608.01913`）。

#### 4. 完整必做消融矩阵（8 项）
1. **核函数消融（核心防火墙）：** `Exact Doc-Set GiGPO` vs. `Jaccard Doc-Set 核` vs. `v3 Softmax 归因核` vs. **PRV 可达性比核 $w_n$**；
2. **状态规范化消融：** Raw-Text（含思维链/查询）vs. 剥离思维链（未排序）vs. **规范化 `doc_id` 排序文档集合**；
3. **$\lambda$ 偏差-方差扫描：** $\lambda \in \{0.0,\ 0.25,\ 0.50,\ 0.75,\ 1.0\}$（明确展示 $\lambda=1$ 稳健方差缩减与 $\lambda\in[0,0.5]$ 桥接救援增益）；
4. **续写评分长度消融：** 完整后续轨迹 $\sigma_{n,k}$ vs. **轻量版（首查询 + 终答案）**（按 Bridge / Comparison 拆解准确率与墙钟时间）；
5. **共轭先验强度敏感度：** $\alpha_0 \in \{0.5,\ 1.0,\ 2.0\}$；
6. **目标-基线非对称消融：** 双 LOO（暴露 $S=1$ 探索坍塌）vs. **包容目标 $\hat{V}_{\text{all}}$ + 严格 LOO 基线 $\hat{V}_{-i}$**；
7. **深度对齐范围消融：** 严格深度对齐 $m=k$ vs. 邻近窗口 $m\in\{k-1,k,k+1\}$（受剩余预算约束）；
8. **基座尺度对照：** 7B (`Qwen2.5-7B` / `Qwen3-8B`) vs. 3B vs. 14B/32B（验证桥接期权价值鸿沟与 PRV 增益随规模缩小而放大的 7B 尺度诚实性）。

#### 5. 诚实算力预算与墙钟开销估算
- **单题打分规模：** 仅在混合组（7B 训练中约占 40%–60% 提示）执行；典型 $G=8, K\approx 3$ 下，经唯一状态去重后 $|\mathcal{U}_k|\approx 4\text{–}6$，每道混合题共约 $\sum_{k=1}^{K-1} |\mathcal{U}_k|\cdot G \approx 90\text{–}160$ 对（上界 $G^2(K-1)=128\text{–}192$ 对）。复用唯一状态 KV-Cache 前缀后，每道混合题新增约 80k–130k prefill tokens（轻量版可压至 ~40k–60k）。
- **相对完整 GRPO 单步的真实占比：** 在真实 7B RL 训练步（`verl` / vLLM + FSDP）中，每题基线预算包含自回归 rollout decode（~4k decode tokens，受访存带宽制约其单位时间成本约为 prefill 的 10–20×）+ old/ref log-prob 前向（~48k）+ 训练前向反向（~72k），折合约 **200k–250k forward-equivalent tokens/prompt**。乘以 ~50% 混合组比例，**PRV 预计引入 +25%–45% 的端到端墙钟时间开销**（轻量截断版预计 **+10%–20%**），显著低于 `Tree-GRPO` 或 `VinePPO` 的额外采样成本。*(最终论文必须实测并如实报告墙钟时间与等时预算对比曲线！)*
- **硬件与现实算力总预算（按单步多轮实测节奏估算）：** 多轮搜索 RL（每步约 256 题 $\times G=8$ 轨迹，每步耗时数分钟）跑完 ~300–500 步，单次基线 7B 训练在 **8× H100 (80GB)** 上约需 **15–30 小时（~120–250 GPU-hours）**；叠加 PRV 的 **+25%–45%** 混合组开销后，单次完整 PRV 训练约 **150–360 GPU-hours**（轻量截断版约 **135–300 GPU-hours**），搜索 API 费用 **$0**。
- **全套实验优先级与总开销规划（约 3,000–6,000 GPU-hours，即单台 8×H100 节点约 2–4 周）：**
  - *第一优先级（主基座 `Qwen2.5-7B`）：* 完整跑齐全部 Baseline、`Exact Doc-Set GiGPO` / `Jaccard` 防火墙对比及 8 项核心消融；
  - *第二优先级（跨代际与跨家族验证 `Qwen3-8B` / `Llama-3.1-8B-Instruct`）：* 精简运行 4 组关键对照（`RLOO`、`Exact Doc-Set GiGPO`、`IGPO`/`ECA`、`PRV`），确保论文既具完整说服力又严格匹配学术实验室算力预算。

### 3.8 顶会审稿人最可能的 4 个尖锐质疑与应对预案

1. **质疑 1（核心理论质疑）：*"你们承认 Turn-1 桥接救援需要 $\lambda\in[0,0.5]$，但此时策略梯度是有偏的！如何保证不是核误设、纯证据提示偏差或状态抽象误差引发的退化或隐蔽 Reward Hacking？"***
   - **应对：** ① **不篡改奖励是根本防线：** PRV 始终使用原始二元结果 $R_i$，且 $\hat{V}$ 是归一化凸均值，Query Spraying 已被证明坍塌回 $\bar{R}$；② **前置诊断直接联合量表全部偏差源：** 在 1,500 个完整历史状态 $h_{i,k}$（含 `<think>`）的真实 MC-$V^\pi_{\text{MC}}(h)$ 基准上直接报告 PRV 的 Spearman 相关性与校准误差，一并捕获核误设、纯证据提示 $\tilde\pi\neq\pi$ 以及剥离思维链带来的状态抽象误差；③ **$\lambda=1$ 锚点消融：** 同时报告 $\lambda=1$（严格无偏，提示误差只影响方差且仍提供 Turn-2+ 状态级方差缩减）与 $\lambda\in\{0.25, 0.5\}$ 的曲线及后期退火 $\lambda: 0.25 \to 1.0$ 消融，证明收益来自真实桥接纠偏而非偏差投机。
2. **质疑 2（新颖性边界质疑）：*"`KnowGPO` (EMNLP'26) 和 `EG-GRPO` 已经做了信息状态分组，`GiGPO` 已经做了锚点分组，PRV 只是给 GiGPO 换了个文档集合键加软权重？"***
   - **应对：** ① 与 `KnowGPO`/`EG-GRPO` 的本质差异在于**彻底移除外部 LLM 裁判、离线原子条件拆解与密集奖励篡改**（从"高成本外部监督"跃迁为"策略内生行为等价"）；② **硬核防火墙消融正面迎战：** 将 **Exact Doc-Set GiGPO** 与 **Jaccard Doc-Set 核** 列为头号消融及前置 Kill Rule 2（若硬集合或 Jaccard 能达到 PRV 桥接相关性的 90%，我们根本不会发表此方法！），用实验铁证策略似然可达性在"部分重叠、含干扰文档、一词定胜负的桥接状态"上的不可替代性。
3. **质疑 3（环境假设质疑）：*"PRV 依赖本地检索器确定性 $P(o\mid q)=1$ 复用兄弟观测。若换到实时开放 Web 搜索（结果具随机性/时变性），假设不就失效了吗？"***
   - **应对：** ① **训练与部署解耦：** `DR Tulu 2`（Dec 2026, `2612.02821`）与 `SearchGym`（`2601.14615`）已确立了"本地确定性模拟索引训练 $\to$ 实时开放 Web 部署"的工业界与学术界共识范式；PRV 仅在**训练期**评估 $\hat{V}$，推理部署零开销且对任意实时搜索引擎完全透明。② 即使在存在轻微排序抖动的实时环境中，对相同查询缓存当步检索快照即可在单步内严格满足确定性，同时我们在 `BrowseComp-Plus` 及跨检索器测试中验证其强迁移性。
4. **质疑 4（全败组与算力质疑）：*"7B 在极难 4 跳题上仍有 40%–60% 全败组（$S=0$），PRV 跳过全败组无法提供信号；且混合组增加了 25%–45% 墙钟时间，在相同算力时间（equal wall-clock）下是否真能击败 RLOO/GRPO？"***
   - **应对：** ① **等墙钟时间（Equal Wall-Clock）对比为主图必选项：** 除等步数对比外，直接绘制 EM vs. GPU-Hours 曲线，同时评测 **+10%–20%** 开销的轻量截断版（首查询 + 终答案）；② 坦诚界定 PRV 的职责边界——PRV 解决的是**非零方差混合组中的多跳信用错配与假阴性反学习**，全败组稀疏性应与课程学习/`Query Recycling`（`2606.10709`）正交结合，绝不为了"全覆盖"而退回有缺陷的短视答案似然奖励。

---

## 四、唯一保留的独立备选方向（Backup Idea）

若主推方案 PRV 在第 1 天前置诊断中触及 **Kill Rule 1 或 Kill Rule 2**，双方一致推荐启用以下融合后的独立备选方向（由 Opus Candidate B 与 Neon PCC-RL 深度融合去噪而成）：

### **"Credulity Is Learned"：干净沙盒 RL 主动扑灭 7B 核验行为的机理诊断与每文档可靠性随机化训练**

1. **尖锐且反直觉的第一性原理诊断（Figure 1 钩子）：**
   包括 `Search-R1`、`SearchGym` 及最新 **`DR Tulu 2`**（Dec 1, 2026）在内的全部离线模拟搜索 RL，均在**单源充分性公理**（检索到的高相关文档恒为真）下训练。在此环境中，交叉核验（verification）的期望收益为 0 减去额外轮次成本，因此 **RL 优化本身会主动扑灭模型原有的谨慎核验习惯——使 RL 训练后的 7B 搜索智能体比其自身基座模型更加轻信（More Gullible）！** 这直接从训练动力学层面解释了 **`The Synthetic Web`**（NeurIPS 2026, [arXiv:2603.00801](https://arxiv.org/abs/2603.00801)）中单篇高排位误导文章引发的灾难性崩溃，同时直击 `DR Tulu 2` 的"干净沙盒幻觉"。
2. **1 天快速证伪前置诊断：**
   对比 `Qwen2.5-7B-Instruct` 基座与公开 `Search-R1-7B` / `R1-Searcher` / `DR-Tulu` 检查点（并追踪 RL 训练全过程检查点），在本地索引中注入单篇**零 LLM 构造的同类型实体置换文档**（同时保证真实答案可通过独立核验查询在 1 轮内找回），测量：① 准确率断崖跌幅；② 主动交叉核验查询率随 RL 训练步数的单调衰减曲线。**Kill Rule：** 若 RL 后模型并未比基座更轻信、核验率未随 RL 显著衰减，1 天内立刻放弃。
3. **极简单一机制与决策论相变预测（零外部模型、零奖励汤）：**
   - **按 `doc_id` 确定性种子的可靠性随机化（Per-Source Reliability Randomization）：** 仅在具备 $\ge 2$ 篇独立支撑文档的本地训练题上，以概率 $\rho$ 将某支撑文档中的答案实体 $y^*$ 置换为从本地 BM25 硬负例中自动挖掘的同类型混淆实体 $y'$（**零 LLM 生成假新闻**）。
   - **三大防作弊设计（吸收双方互审修复）：** ① 置换绑定 `doc_id` 确定性种子（无相似度阈值超参），重复发同一查询返回完全相同的误导文档，迫使模型发出**独立三角核验查询**；② **随机化误导文档排位**，杜绝"永远跳过 Rank-1"的退化捷径；③ **分环境视角独立基线 + 纯二元 EM 奖励**（区别于 `AWA-RL` EMNLP'26 的消极拒答，也彻底抛弃 `MetaResearcher` `2606.19893` 的三智能体集群 + 四项奖励汤）。
   - **理论深度抓手：** 交叉核验的净优势满足 $\Delta U_{\text{verify}} \approx \rho \cdot \text{Gain} - \text{Cost}$，预示存在清晰可控的**可靠性相变阈值 $\rho^*$**（低于 $\rho^*$ 核验行为彻底灭绝，高于 $\rho^*$ 涌现主动三角交叉验证），可通过扫描 $\rho$ 实证绘出相变曲线，并在 `The Synthetic Web`、`ConflictRAG`（[arXiv:2605.17301](https://arxiv.org/abs/2605.17301)）与 `BrowseComp-Plus` 上检验对抗鲁棒性与干净硬负例双迁移。
4. **定位为备选的诚实原因：** 相较 PRV 具备完整的非参数统计估计与策略梯度理论深度，该备选的方法层面偏环境侧随机化（且环境噪声思路与 `MetaResearcher` 存在局部近邻），更偏重一篇极佳的 **Analysis / Diagnosis + Minimal Fix** 论文；故作为 PRV 遇阻时的强力 B 计划保留。

---

## 五、核心参考文献索引（canonical IDs 核验清单）

1. **Search-R1:** Jin et al. *"Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning."* **COLM 2025**. [arXiv:2503.09516](https://arxiv.org/abs/2503.09516)
2. **Search-R1++:** Xu et al. *"How to Train Your Deep Research Agent? Prompt, Reward, and Policy Optimization in Search-R1."* Feb 2026. [arXiv:2602.19526](https://arxiv.org/abs/2602.19526)
3. **DR Tulu 2:** AllenAI (Ai2). *"DR Tulu 2: Scaling Simulated Environments for Deep Research Agents."* Dec 2026. [arXiv:2612.02821](https://arxiv.org/abs/2612.02821)
4. **DR-Venus:** Ant Group Venus Team. *"DR-Venus: Towards Frontier Edge-Scale Deep Research Agents with Only 10K Open Data."* Apr 2026. [arXiv:2604.19859](https://arxiv.org/abs/2604.19859)
5. **IGPO:** Wang et al. *"Information Gain-based Policy Optimization: A Simple and Effective Approach for Multi-Turn Search Agents."* **ICLR 2026**. [arXiv:2510.14967](https://arxiv.org/abs/2510.14967)
6. **ECA *(已核验勘误)*:** Wang et al. *"Evidence-Based Credit Assignment for Search-Augmented Language Models."* Nov 2026. [arXiv:2611.23824](https://arxiv.org/abs/2611.23824)
7. **KnowGPO:** Zhejiang University & Tencent. *"KnowGPO: Knowledge-Grouped Policy Optimization."* **EMNLP 2026 (Main)**. [arXiv:2610.22331](https://arxiv.org/abs/2610.22331) | [ACL Anthology 2026.emnlp-main.2357](https://aclanthology.org/2026.emnlp-main.2357/)
8. **EG-GRPO:** *"EG-GRPO: Evidence-Guided Step-level Credit Assignment for Deep Search Agents."* Oct 2026. [arXiv:2610.25269](https://arxiv.org/abs/2610.25269)
9. **GCA:** Liu et al. *"Grounded Credit Assignment in Reinforcement Learning for Multi-Turn Search Agents."* Oct 2026. [arXiv:2610.23148](https://arxiv.org/abs/2610.23148)
10. **CO-GRAFT:** Chandradevan et al. *"Attributing Reinforcement Learning Gains in Search Agents via Role-Level Policy Grafting."* Nov 2026. [arXiv:2611.31185](https://arxiv.org/abs/2611.31185)
11. **GiGPO:** Feng et al. *"Group-in-Group Policy Optimization for LLM Agent Training."* **NeurIPS 2025**. [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)
12. **GraphGPO:** *"Beyond Trajectory-Level Attribution: Graph-Based Credit Assignment for Agentic Reinforcement Learning."* **ICML 2026** (NTU / Tongyi Lab / SEU). [arXiv:2605.26684](https://arxiv.org/abs/2605.26684)
13. **SALT:** *"SALT: Step-level Advantage Assignment for Long-horizon Agents via Trajectory Graph."* **EACL 2026 (Findings)**. [arXiv:2510.20022](https://arxiv.org/abs/2510.20022) | [ACL Anthology 2026.findings-eacl.247](https://aclanthology.org/2026.findings-eacl.247/)
14. **HGPO:** *"Hierarchy-of-Groups Policy Optimization for Long-Horizon Agentic Tasks."* Feb 2026. [arXiv:2602.22817](https://arxiv.org/abs/2602.22817)
15. **GEPO (Graph):** *"Graph-Enhanced Policy Optimization in LLM Agent Training."* Oct 2025. [arXiv:2510.26270](https://arxiv.org/abs/2510.26270) *(区别于熵控制版 GEPO: [arXiv:2607.16850](https://arxiv.org/abs/2607.16850))*
16. **CrossPO:** *"CrossPO: Cross-Trajectory Policy Optimization for User-Centric Agents."* OpenReview ICLR 投稿（链接待补）.
17. **Tree-GRPO:** Ji et al. *"Tree Search for LLM Agent Reinforcement Learning."* **ICLR 2026**. [arXiv:2509.21240](https://arxiv.org/abs/2509.21240)
18. **SimpleTIR:** Xue et al. *"SimpleTIR: End-to-End Reinforcement Learning for Multi-Turn Tool-Integrated Reasoning."* **ICLR 2026**. [arXiv:2509.02479](https://arxiv.org/abs/2509.02479)
19. **RAGEN-2:** Wang et al. *"Understanding Reasoning Collapse in LLM Agent Reinforcement Learning."* **ICML 2026 (Oral)**. [arXiv:2604.06268](https://arxiv.org/abs/2604.06268)
20. **MemAgent:** Yu et al. *"MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent."* **ICLR 2026 (Oral)**. [arXiv:2507.02259](https://arxiv.org/abs/2507.02259)
21. **FoldAgent:** Sun et al. *"Scaling Long-Horizon Agent via Context Folding."* **ICML 2026**. [arXiv:2510.11967](https://arxiv.org/abs/2510.11967)
22. **SEED:** Wu, Yang et al. (ByteDance SEED / Tsinghua). *"SEED: Self-Evolving On-Policy Distillation for Agentic Reinforcement Learning."* Jul 2026. [arXiv:2607.14777](https://arxiv.org/abs/2607.14777)
23. **Diagnosing Search Behavior:** Liu et al. *"Diagnosing Search Behavior and Failure Modes in Long-Horizon Search Agents."* Aug 2026. [arXiv:2608.01913](https://arxiv.org/abs/2608.01913)
24. **BrowseComp-Plus:** *"BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent."* **ACL 2026**. [arXiv:2508.06600](https://arxiv.org/abs/2508.06600)
25. **The Synthetic Web & ConflictRAG:** Shah & Ozgur, **NeurIPS 2026** ([arXiv:2603.00801](https://arxiv.org/abs/2603.00801)); Wang et al., *"ConflictRAG: Detecting and Resolving Knowledge Conflicts in Retrieval Augmented Generation"*, May 2026 ([arXiv:2605.17301](https://arxiv.org/abs/2605.17301)).
26. **MetaResearcher:** Yu et al. *"MetaResearcher: Scaling Deep Research via Self-Reflective Reinforcement Learning in Adversarial Virtual Environments."* Jun 2026. [arXiv:2606.19893](https://arxiv.org/abs/2606.19893)
27. **Query Recycling:** *"Effective Reinforcement Learning for Agentic Search by Recycling Zero-Variance Queries During Training."* Jun 2026. [arXiv:2606.10709](https://arxiv.org/abs/2606.10709)
28. **RAMP:** *"RAMP: Adapting One Agent to Multiple Retrievers via Behavioral Probing."* **EMNLP 2026**. [ACL Anthology 2026.emnlp-main.1977](https://aclanthology.org/2026.emnlp-main.1977/)
29. **AWA-RL & HALT:** Zhang et al., **EMNLP 2026 Main** ([arXiv:2607.10738](https://arxiv.org/abs/2607.10738)); Roh et al., **EMNLP 2026 Findings** ([arXiv:2608.02009](https://arxiv.org/abs/2608.02009)).
30. **AKBE:** Chen et al. *"Efficient Agentic Reinforcement Learning with On-Policy Intrinsic Knowledge Boundary Enhancement."* **EMNLP 2026**. [arXiv:2605.26952](https://arxiv.org/abs/2605.26952)
31. **SearchGym & LiteResearcher:** `SearchGym` ([arXiv:2601.14615](https://arxiv.org/abs/2601.14615), Jan 2026); `LiteResearcher` (**COLM 2026**, [arXiv:2604.17931](https://arxiv.org/abs/2604.17931), Apr 2026).
32. **LLD & Group-Std Identity & Dr. GRPO:** Deng et al. ([arXiv:2512.04220](https://arxiv.org/abs/2512.04220)); Group-Std Identity ([arXiv:2607.00152](https://arxiv.org/abs/2607.00152)); Liu et al. ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)).
33. **Tongyi DeepResearch, Agent Lightning v1.0, Forge, GLM-5, DeepSeek-V3.2:** [arXiv:2510.24701](https://arxiv.org/abs/2510.24701), [arXiv:2608.17528](https://arxiv.org/abs/2608.17528), [arXiv:2605.26494](https://arxiv.org/abs/2605.26494), [arXiv:2602.15763](https://arxiv.org/abs/2602.15763), [arXiv:2512.02556](https://arxiv.org/abs/2512.02556).
