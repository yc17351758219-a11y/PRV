# Top-Venue Taste, Idea Deconstruction & Territory Map for 7B Search Agent Training (2025–2026)

> **Role:** Top-Venue Taste & Idea-Deconstruction Scout (`survey-venue-taste`)  
> **Target:** Training 7B-scale Search Agents with NeurIPS / ICLR / ICML / ACL / EMNLP-grade conceptual clarity (zero module-stacking / "拼凑模块")  
> **Temporal Cutoff:** December 2026 (all papers, venues, arXiv IDs, and links verified)

---

## Executive Synthesis: What Separates Top-Venue Search Agent Papers from Patchwork

Across the 2025–2026 conference cycle (**COLM 2025, EMNLP 2025, NeurIPS 2025, ICLR 2026, ICML 2026, ACL 2026, EMNLP 2026, NeurIPS 2026**), the Search Agent & Agentic RL literature matured rapidly from early outcome-RL proofs of concept (**Search-R1**) to sharp diagnostic, algorithmic, and structural interventions (**SimpleTIR, GiGPO, Tree-GRPO, IGPO, MemAgent [ICLR 2026 Oral], RAGEN-2 [ICML 2026 Oral]**).

Studying the highest-taste accepted papers reveals a striking empirical regularity:
1. **7 of the 8 exemplary papers add ZERO auxiliary neural models** (no trained PRM, no external judge LLM, no separate planner/critic/rewriter). The sole exception (**s3**, EMNLP 2025) achieves a $70\times$ data reduction by *removing* joint generator training rather than adding modules.
2. **Oral / Spotlight papers lead with a counterintuitive empirical or theoretical diagnosis**, not an architecture diagram. They isolate a single measurable failure mode—e.g., *template collapse invisible to token entropy* (**RAGEN-2**), *void-turn gradient explosions* (**SimpleTIR**), *entanglement waste between searching and generating* (**s3**)—and derive a minimal 1-mechanism fix directly from that diagnosis.
3. **By December 2026, seven major directions are already crowded or scooped** (basic outcome-RL search, knowledge-boundary/abstention rewards, standard step-level credit assignment/PRMs, simulated search APIs, context summarization/folding, obfuscated multi-hop data pipelines, and basic hindsight relabeling). Yet late-2026 diagnostic works—especially **CO-GRAFT** (`arXiv:2611.31185`, Nov 2026) and **The Synthetic Web** (NeurIPS 2026, `arXiv:2603.00801`)—have exposed **4 genuinely open, high-leverage frontiers** that bite *hardest* at 7B scale and can be attacked cleanly on a 7B compute budget.

---

## 1. Deconstruction of 8 Exemplary Top-Venue Papers (2025–2026)

### Summary Comparison Matrix

| # | Paper | Venue & Tier | Problem Archetype | Diagnostic Proof | Core Minimalist Mechanism | Auxiliary Models Added? | Key Unsolved Blind Spot at 7B Scale |
|---|---|---|---|---|---|---|---|
| 1 | **Search-R1** ([arXiv:2503.09516](https://arxiv.org/abs/2503.09516)) | COLM 2025 | Paradigm formulation | Masking ablation on Qwen2.5-7B-base (`0.431` vs `0.343` EM); top-$k$ recall-noise cliff | Search engine as RL env + **1-line retrieved-token loss mask** | **0** | **<15% of RL gain comes from query generation** (CO-GRAFT, Nov 2026); coupled to fixed retriever & $k=3$ |
| 2 | **s3** ([arXiv:2505.14146](https://arxiv.org/abs/2505.14146)) | EMNLP 2025 Main | Architectural decoupling & sample efficiency | 2.4k samples beat 170k-sample joint RL ($>70\times$ less data) across 11 QA datasets | **Freeze generator**; train 7B searcher solely on **Gain Beyond RAG (GBR)** | **0** (reuses frozen generator) | Hard ceiling from frozen generator; noisy GBR when generator misreads snippets; expensive inner-loop generator calls |
| 3 | **GiGPO** ([arXiv:2505.10978](https://arxiv.org/abs/2505.10978)) | NeurIPS 2025 | Critic-free step credit assignment | Uniform trajectory advantages miscredit good/bad intermediate steps (+9–12% over GRPO on 1.5B–7B) | **Retroactive anchor-state grouping** for 2-level (macro + micro) relative advantage | **0** (no critic, no extra rollouts) | **State-collision sparsity** in open-ended search: free-form queries + web snippets rarely hit identical exact states after Turn 1 |
| 4 | **SimpleTIR** ([arXiv:2509.02479](https://arxiv.org/abs/2509.02479)) | ICLR 2026 | Multi-turn RL optimization collapse | Traces gradient-norm spikes directly to low-prob tokens in **void turns**; Qwen2.5-7B-base AIME24 `22.1 → 50.5` | **Drop void-turn trajectories** from policy gradient updates (keep for advantage stats) | **0** (no SFT warm-start) | Search agents suffer **semantic "soft void turns"** (valid syntax, vacuous/duplicate query) that evade syntactic filters |
| 5 | **Tree-GRPO** ([arXiv:2509.21240](https://arxiv.org/abs/2509.21240)) | ICLR 2026 | Structural rollout geometry | Theoretical proof: intra-tree GRPO $\equiv$ step-level DPO; largest gains (**+16% to +69%**) on $\le 7\text{B}$ models | **Prefix-sharing ReAct rollout trees** with intra-tree + inter-tree advantages | **0** (no PRM) | Intra-tree alone collapses without inter-tree anchoring; whole-tree failure still gives zero signal; length/shortcut bias |
| 6 | **IGPO** ([arXiv:2510.14967](https://arxiv.org/abs/2510.14967)) | ICLR 2026 | Intrinsic turn-level search reward | Diagnoses **group advantage collapse** (all-$G$-fail $\to 0$ gradient) on 7B multi-turn search rollouts | Turn reward = policy's own **marginal log-prob gain** $\Delta \log \pi_\theta(y_{gt} \mid o_{\le t})$ | **0** (no PRM, no MC rollouts) | **7B epistemic miscalibration & bridge-entity blindness**: Turn-1 bridge entity rarely spikes $\pi_\theta(y_{gt})$, while distractors can; requires short exact $y_{gt}$ |
| 7 | **MemAgent** ([arXiv:2507.02259](https://arxiv.org/abs/2507.02259)) *(cf. FoldAgent, ICML 2026)* | **ICLR 2026 Oral** | Context explosion / long-horizon memory | 8K-trained policy extrapolates $>400\times$ to **3.5M tokens** (>95% on 512K RULER) with $O(N)$ compute | Fixed-window **sequential read-and-overwrite memory loop** trained via Multi-Conv DAPO | **0** (no attn hacks) | **Irreversible lossy overwrite**: 7B drops ~11% vs <5.5% for 14B at extreme scale; passive sequential scan, not active query planning |
| 8 | **RAGEN-2** ([arXiv:2604.06268](https://arxiv.org/abs/2604.06268)) | **ICML 2026 Oral** | Information-theoretic collapse diagnosis | Exposes **template collapse**: healthy entropy $H(Z\mid X)$ hides crashing mutual info $I(X; Z)$ | Retrieval-based MI diagnostic + **SNR-Aware Filtering** (prioritize high $\text{Var}(R\mid X)$) | **0** | Dropping low-variance prompts causes **curriculum starvation** on hard 0%-pass 7B search tasks; misses **evidence-to-action MI** $I(O_t; A_{t+1}\mid X)$ |

---

### Paper 1: Search-R1
- **Full Citation:** Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan O. Arik, Dong Wang, Hamed Zamani, Jiawei Han. *"Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning."* **COLM 2025**. [arXiv:2503.09516](https://arxiv.org/abs/2503.09516).
- **One-Sentence Core Insight:** Treat a search engine strictly as an external RL environment interleaved inside chain-of-thought generation, and apply a single **retrieved-token loss mask** so policy gradients and KL regularization update *only* on LLM-generated tokens under simple exact-match outcome rewards.
- **Motivation Anatomy:** Prior RAG-RL methods relied on heavy trajectory supervision, multi-stage pipelines, or brittle prompting. The authors prove with a clean controlled ablation on **Qwen2.5-7B-base** that naïve multi-turn RL over interleaved search text destabilizes optimization because policy gradients and KL penalties inadvertently optimize *uncontrollable external retrieval tokens*: removing the retrieved-token mask drops Qwen2.5-7B-base average EM from **~0.431 to ~0.343**. A second diagnostic ablation over retrieved passage count ($k \in \{1, 3, 5\}$) uncovers a sharp recall-vs-noise trade-off where $k=5$ degrades RL training stability relative to $k=3$.
- **Minimalist Mechanism:** Zero architectural changes, zero process reward models, zero SFT warm-start. Just `<search>...</search>` / `<information>...</information>` special tags, binary/EM terminal reward, and an indicator mask $I(y_t) \in \{0,1\}$ zeroing out retrieved tokens in standard PPO/GRPO policy and KL losses.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **The Query-Generation Illusion:** Recent Shapley-value role grafting (**CO-GRAFT**, Chandradevan et al., Nov 2026, [arXiv:2611.31185](https://arxiv.org/abs/2611.31185)) directly audited Search-R1 checkpoints (Qwen2.5 / Llama-3.2, PPO / GRPO) and discovered that **search query generation accounts for $<15\%$ of total RL gains**—most gains at 7B scale come from output formatting, answer extraction, and search-vs-answer timing, not genuinely improved multi-hop querying!
  2. **Sparse Uniform Credit Assignment:** Every turn in a 4-turn trajectory gets the exact same terminal advantage, causing advantage collapse when 7B models fail hard multi-hop questions.
  3. **Fixed-Retriever Coupling:** Trained tightly on a single local Wikipedia retriever ($k=3$); changing retrieval depth, noise profile, or switching to live web snippets shifts the observation distribution immediately.

---

### Paper 2: s3 (Search-Select-Serve)
- **Full Citation:** Pengcheng Jiang, Xueqiang Xu, Jiacheng Lin, Jinfeng Xiao, Zifeng Wang, Jimeng Sun, Jiawei Han. *"s3: You Don't Need That Much Data to Train a Search Agent via RL."* **EMNLP 2025 (Main Conference)**. [arXiv:2505.14146](https://arxiv.org/abs/2505.14146) | [ACL Anthology 2025.emnlp-main.1095](https://aclanthology.org/2025.emnlp-main.1095/).
- **One-Sentence Core Insight:** End-to-end search-and-generation RL wastes $>70\times$ training data by entangling retrieval policy learning with answer generation; **decoupling a lightweight 7B searcher from a frozen generator** and optimizing purely for **Gain Beyond RAG (GBR)** achieves stronger generalization with just **2.4k samples**.
- **Motivation Anatomy:** The authors challenge two competing defaults simultaneously: (a) traditional IR training optimizes proxy metrics (NDCG/Recall) that fail to reflect whether an LLM can actually answer using those passages, while (b) Search-R1-style joint RL requires ~70k–170k+ samples and forces retraining the entire generator, breaking compatibility with stronger or proprietary frozen models. By isolating the *marginal utility* of agentic search over naive single-turn RAG, they empirically show across **6 general QA + 5 medical QA benchmarks** that 2.4k RL examples suffice to surpass baselines trained on $>70\times$ more data.
- **Minimalist Mechanism:** Keep generator $\text{Gen}(\cdot)$ completely frozen; train only the lightweight searcher policy $\pi_{s^3}$ (e.g., 7B) using verifiable RL with a single counterfactual baseline-subtracted reward:
  $$\text{GBR} = \mathcal{M}\!\big(\text{Gen}(q, D_{s^3})\big) - \mathcal{M}\!\big(\text{Gen}(q, D_{\text{naive}})\big)$$
  Because the baseline $\mathcal{M}(\text{Gen}(q, D_{\text{naive}}))$ is subtracted out, easy questions solvable by 1-shot RAG automatically yield zero gain, focusing gradient capacity strictly on queries where iterative search actually adds value.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **Frozen-Generator Bottleneck & Noisy Credit:** When the frozen generator itself is small (e.g., 7B) or fails to synthesize contradictory snippets despite good retrieval, GBR assigns a false negative/zero reward to a good search trajectory.
  2. **Cannot Improve Evidence Reasoning:** By freezing the generator, s3 leaves 7B-scale *evidence synthesis*, *conflict arbitration*, and *in-context reasoning over noisy search snippets* completely unoptimized.
  3. **Training-Loop Inference Overhead:** Computing GBR online requires invoking the downstream generator inside every RL rollout evaluation.

---

### Paper 3: GiGPO (Group-in-Group Policy Optimization)
- **Full Citation:** Lang Feng, Zhenghai Xue, Tingcong Liu, Bo An. *"Group-in-Group Policy Optimization for LLM Agent Training."* **NeurIPS 2025**. [arXiv:2505.10978](https://arxiv.org/abs/2505.10978).
- **One-Sentence Core Insight:** Instead of training a value critic or running expensive tree-branching rollouts, **retroactively cluster actions across a GRPO rollout group that share identical "anchor states"** to obtain critic-free, two-level (episode macro + step micro) credit assignment at zero extra rollout cost.
- **Motivation Anatomy:** Standard GRPO assigns one scalar episode advantage identically to all turns in a multi-turn trajectory—rewarding sloppy detours inside winning episodes and punishing smart early moves inside failed episodes. Prior fixes required either a heavy neural critic (PPO—memory-hungry and high-variance on long LLM trajectories) or external process reward models. GiGPO proves empirically on Qwen2.5-Instruct (1.5B, 3B, 7B) across ALFWorld and WebShop that adding retroactive micro-group normalization yields **>12% gains on ALFWorld and >9% on WebShop** over GRPO with negligible compute overhead.
- **Minimalist Mechanism:** Purely a **10-line advantage-estimation change** inside critic-free group RL:
  1. Compute standard episode-level macro relative advantage $A^E(\tau_i)$ across all $G$ trajectories for a prompt.
  2. Scan the $G$ already-sampled trajectories to group all steps $(s, a)$ that encountered the exact same environment state $s$ (anchor state), and compute a local step-level micro relative advantage $A^S(a_t \mid s)$ from their downstream trajectory returns.
  3. Combine macro and micro advantages linearly. Zero extra models, zero extra environment calls.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **Anchor-State Collision Sparsity in Open-Ended Search:** GiGPO shines in discrete finite-state environments (ALFWorld rooms, WebShop pages), where multiple trajectories naturally collide on identical states. In **free-form Search Agents**, two slightly different Turn-1 queries return slightly different top-$k$ text snippets—making exact state collisions vanish to singletons after Turn 1!
  2. **History Blindness:** Grouping purely by instantaneous state $s_t$ ignores *how* the search agent arrived there (e.g., landing on the same empty-result page on Turn 1 vs. after a redundant loop on Turn 4).
  3. **Inherited Terminal Sparsity:** When all $G$ rollouts of a hard multi-hop question fail for a 7B agent, every anchor group still inherits uniformly zero terminal return.

---

### Paper 4: SimpleTIR
- **Full Citation:** Zhenghai Xue, Longtao Zheng, Qian Liu, Yingru Li, Xiaosen Zheng, Zejun Ma, Bo An. *"SimpleTIR: End-to-End Reinforcement Learning for Multi-Turn Tool-Integrated Reasoning."* **ICLR 2026**. [arXiv:2509.02479](https://arxiv.org/abs/2509.02479).
- **One-Sentence Core Insight:** Multi-turn tool-integrated RL collapses from base models not because of algorithmic defects in GRPO/PPO, but because external tool outputs induce distributional drift into **"void turns"** packed with low-probability tokens that trigger catastrophic gradient-norm explosions—fixed completely by **filtering void-turn trajectories out of the policy update**.
- **Motivation Anatomy:** Before SimpleTIR, training multi-turn tool-use RL directly from base models (e.g., Qwen2.5-7B-base) without heavy SFT warm-starts routinely collapsed mid-training. Rather than stacking regularization tricks or synthetic SFT pipelines, the authors ran a surgical **gradient-pathology forensic audit**: they plotted per-step gradient norms alongside token log-probabilities across turns and discovered that external tool feedback pushes the policy off-distribution, triggering "void turns" (turns producing neither an executable tool call nor a final answer, e.g., loops or truncated fragments) whose tiny token probabilities explode the policy-gradient ratio and destroy the weights.
- **Minimalist Mechanism:** A single plug-and-play data filter at update time:
  - Flag any multi-turn trajectory containing a void turn.
  - **Block gradients** on flagged trajectories (exclude them from policy loss updates) while preserving unbiased advantage estimation statistics.
  - Result on **Qwen2.5-7B-base** with zero SFT warm-start: flat, stable gradient norms and **AIME24 jumping from 22.1 (text-only) to 50.5**, with emergent self-correction and cross-validation.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **Syntactic vs. Semantic Void Turns in Search Agents:** In Python code execution (SimpleTIR's domain), a void turn is syntactically crisp (no executable code block and no `\boxed{}` answer). In **Search Agents**, a 7B model's worst collapse modes are **syntactically valid "soft void turns"**—e.g., emitting a perfectly formatted `<search>...</search>` query that duplicates an earlier query, retrieves zero novel information, or ignores retrieved snippets entirely. Syntactic void-turn filtering lets all of these poison the gradient.
  2. **Purely Defensive (No Positive Exploration Guidance):** Filtering stops collapse, but does not tell a 7B search agent *how* to reformulate a failed query or arbitrate conflicting snippets.

---

### Paper 5: Tree-GRPO
- **Full Citation:** Yuxiang Ji, Ziyu Ma, Yong Wang, Guanhua Chen, Xiangxiang Chu, Liaoni Wu. *"Tree Search for LLM Agent Reinforcement Learning."* **ICLR 2026**. [arXiv:2509.21240](https://arxiv.org/abs/2509.21240).
- **One-Sentence Core Insight:** Replacing independent chain rollouts with **prefix-sharing ReAct rollout trees** simultaneously multiplies rollout efficiency under fixed token/tool budgets and induces implicit step-level process supervision from pure outcome rewards—which the authors prove is **mathematically equivalent to step-level Direct Preference Optimization (DPO)**.
- **Motivation Anatomy:** Independent chain rollouts in Search-R1/GRPO waste massive compute regenerating identical early reasoning prefixes while yielding only coarse trajectory-level supervision. Tree-GRPO attacks *both* bottlenecks with a single geometric change to rollout sampling, backed by (a) a formal theorem showing intra-tree group relative optimization over sibling nodes sharing a prefix is equivalent to step-level DPO, and (b) an ablation demonstrating that **intra-tree advantages alone collapse**—requiring joint intra-tree + inter-tree anchoring. Crucially, across 11 QA datasets and 1.5B–14B models (Qwen2.5 / Llama-3), the **largest relative gains (+16% to +69%) occur on compact/7B models**, proving smaller models disproportionately suffer from chain-level credit sparsity.
- **Minimalist Mechanism:**
  - Each tree node = one complete ReAct step (Thought $\to$ Action $\to$ Observation).
  - Expand a small forest of trees per prompt with shared prefixes, compute leaf outcome rewards, back-aggregate sibling values to form **intra-tree advantages** (local step preferences), and combine with **inter-tree advantages** (global anchoring). Zero external PRMs.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **All-Fail Tree Sparsity:** If a 7B model lacks the retrieval/query skill to solve a hard multi-hop question down *any* branch of the tree, every leaf gets $0$ and intra-tree DPO pairs vanish.
  2. **Rollout System Complexity & Length/Shortcut Bias:** Tree expansion complicates async live-web search synchronization and can encourage premature short-branch shortcuts when noisy snippets mislead early siblings.
  3. **No Explicit Verification Against Misleading Siblings:** Branching relies solely on terminal exact-match accuracy, leaving intermediate hallucinated rationales unpenalized if they stumble into the right answer.

---

### Paper 6: IGPO (Information Gain-based Policy Optimization)
- **Full Citation:** Guoqing Wang, Sunhao Dai, Guangze Ye, Zeyu Gan, Wei Yao, Yong Deng, Xiaofeng Wu, Zhenzhe Ying. *"Information Gain-based Policy Optimization: A Simple and Effective Approach for Multi-Turn Search Agents."* **ICLR 2026**. [arXiv:2510.14967](https://arxiv.org/abs/2510.14967).
- **One-Sentence Core Insight:** View every search turn as an epistemic belief update: defining turn-level intrinsic reward as the **policy's own marginal log-probability increase on the ground-truth answer** turns sparse outcome supervision into dense, PRM-free process rewards that cure advantage collapse on 7B search agents.
- **Motivation Anatomy:** The authors directly diagnose **advantage collapse** in 7B multi-turn search RL: on difficult multi-hop questions, all $G$ sampled trajectories frequently end in the wrong final answer, collapsing group reward variance to zero and halting learning—even when one rollout found 2 out of 3 needed facts! External PRMs require expensive annotations or Monte Carlo rollouts. IGPO observes that the policy LLM *itself* already encodes a calibrated-enough posterior over the known training answer $y_{gt}$.
- **Minimalist Mechanism:** Zero external reward models, zero extra rollouts. After each search turn $t$, compute one teacher-forced forward pass to evaluate $\log \pi_\theta(y_{gt} \mid o_{\le t})$, yielding the turn-level intrinsic information-gain reward:
  $$r_t^{\text{int}} = \log \pi_\theta(y_{gt} \mid o_{\le t}) - \log \pi_\theta(y_{gt} \mid o_{<t})$$
  Combine $r_t^{\text{int}}$ with terminal outcome reward $r^{\text{out}}$ in discounted turn-level returns. Even when all $G$ trajectories fail the final EM check, trajectories that moved the model's belief *closer* to $y_{gt}$ receive positive relative advantage.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **Bridge-Entity Blindness (Critical Multi-Hop Flaw at 7B!):** In a true 3-hop question (*"Where was the director of the film that won [award X] born?"*), Turn 1 retrieves the film title and director name ($E_1$), *without* mentioning the birthplace $y_{gt}$. Because a 7B model often lacks parametric knowledge linking $E_1 \to y_{gt}$, $\log \pi_\theta(y_{gt} \mid o_{\le 1})$ barely moves (or even drops as context lengthens!), giving **zero or negative reward to the exact right Turn-1 bridge discovery**.
  2. **7B Epistemic Miscalibration & Spurious Keyword Hacking:** Conversely, a noisy distractor snippet containing lexical overlap with $y_{gt}$ can artificially spike $\pi_\theta(y_{gt})$ without valid evidence, rewarding misleading searches.
  3. **Closed-Form Short-Answer Requirement:** Requires exact short ground-truth strings $y_{gt}$ at training time; breaks down on open-ended synthesis, long-form reports, or unanswerable/abstention tasks.

---

### Paper 7: MemAgent *(ICLR 2026 Oral)* — with Direct Contrast to FoldAgent *(ICML 2026)*
- **Full Citation:** Hongli Yu, Tinghong Chen, Jiangtao Feng, Jiangjie Chen, Weinan Dai, Qiying Yu, Ya-Qin Zhang, Wei-Ying Ma, Jingjing Liu, Mingxuan Wang, Hao Zhou. *"MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent."* **ICLR 2026 (Oral)**. [arXiv:2507.02259](https://arxiv.org/abs/2507.02259).  
  *(Paired comparison: Weiwei Sun, Miao Lu, Zhan Ling, Kang Liu, Xuesong Yao, Yiming Yang, Jiecao Chen. "Scaling Long-Horizon Agent via Context Folding" [FoldAgent]. **ICML 2026**, PMLR Vol. 306. [arXiv:2510.11967](https://arxiv.org/abs/2510.11967).)*
- **One-Sentence Core Insight:** Rather than engineering exotic sparse-attention architectures or heuristic RAG pipelines, **reformulate long-context processing as a fixed-window sequential read-and-overwrite memory policy** trained end-to-end with **Multi-Conv DAPO**, achieving $O(N)$ complexity and $>400\times$ length extrapolation (8K $\to$ 3.5M tokens).
- **Motivation Anatomy:** Quadratic attention scaling and "lost-in-the-middle" degradation remain unbroken by positional extrapolation tricks alone, while static summarization heuristics are brittle because the summarizer is never optimized for downstream task correctness. MemAgent makes a bold, falsifiable bet: *can pure end-to-end outcome RL teach an unmodified Transformer to overwrite a 1,024-token scratchpad across hundreds of 5,000-token chunks?* Training only on 8K context / 32K documents, it achieves **>95% accuracy on 512K RULER** and scales to **3.5M-token QA** without modifying a single attention layer. *(Similarly, **FoldAgent** [ICML 2026] lets deep-research/SWE agents invoke just two native action primitives—`branch` and `fold`—trained via FoldGRPO to compress active context by **$10\times$**, reaching 62.0% Pass@1 on BrowseComp-Plus within a 32K budget.)*
- **Minimalist Mechanism:**
  - **MemAgent:** Unmodified LLM backbone + fixed-size text memory buffer (`1,024` tokens) overwritten chunk-by-chunk + **Multi-Conv DAPO** (broadcasts the terminal QA outcome reward back across every independent chunk-reading conversation).
  - **FoldAgent:** Two action tags (`branch` / `fold`) + FoldGRPO process rewards for clean subtask decomposition.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **Scale-Sensitive Irreversible Information Loss:** MemAgent explicitly exposes a 7B capacity cliff: at 3.5M-token stress tests, the 14B model loses **<5.5%**, whereas **`RL-MemAgent-7B` degrades ~11%**. Once a 7B model prematurely overwrites a seemingly minor bridge detail (or drops it in a FoldAgent fold summary), that evidence is **permanently unrecoverable**—and FoldAgent additionally prohibits nested/recursive branching.
  2. **Passive Scanning vs. Active Search Decision-Making:** MemAgent reads pre-supplied chunks sequentially; it does not solve *active query formulation*, *when to stop searching*, or *re-fetching discarded evidence* when a later hop reveals an earlier detail mattered.

---

### Paper 8: RAGEN-2 *(ICML 2026 Oral)*
- **Full Citation:** Zihan Wang, Chi Gui, Xing Jin, Qineng Wang, Licheng Liu, Kangrui Wang, Shiqi Chen, Linjie Li, Zhengyuan Yang, Pingyue Zhang, Yiping Lu, Jiajun Wu, Li Fei-Fei, Lijuan Wang, Yejin Choi, Manling Li. *"Understanding Reasoning Collapse in LLM Agent Reinforcement Learning"* (project title: *RAGEN-2: Reasoning Collapse in Agentic RL*). **ICML 2026 (Oral)**. [arXiv:2604.06268](https://arxiv.org/abs/2604.06268). *(Follow-up to RAGEN, [arXiv:2504.20073](https://arxiv.org/abs/2504.20073).)*
- **One-Sentence Core Insight:** Standard token-entropy monitoring is blind to **template collapse**—where an agent produces superficially diverse, high-entropy text that is completely **input-agnostic**—caused by a low-SNR gradient tug-of-war where regularizers erase cross-input mutual information $I(X; Z)$, cured cleanly by **SNR-Aware Filtering**.
- **Motivation Anatomy:** This is the gold standard of **diagnostic-first top-venue taste**. Multi-turn agent RL frequently plateaus or silently degenerates *even while reward curves and token entropy $H(Z \mid X)$ look completely healthy*. The authors apply a classic information-theoretic decomposition of reasoning variation $Z$ given input $X$:
  $$H(Z) = \underbrace{H(Z \mid X)}_{\text{within-input diversity (entropy)}} + \underbrace{I(X; Z)}_{\text{cross-input distinguishability (MI)}}$$
  They operationalize $I(X; Z)$ online via an elegant **retrieval-based MI proxy** (can a reasoning trace $Z$ retrieve its true source prompt $X$ from a minibatch?) and prove empirically that $I(X; Z)$ predicts downstream performance far more reliably than entropy—catching hidden template collapse early. They then isolate the causal mechanism: when within-input reward variance $\operatorname{Var}(R \mid X)$ is low, task gradients vanish while input-agnostic regularizers (KL / entropy bonuses) keep pushing all prompts toward identical boilerplate templates.
- **Minimalist Mechanism:** **SNR-Aware Filtering**—use per-prompt reward variance $\operatorname{Var}(R \mid X)$ as a zero-overhead signal-to-noise ratio proxy to prioritize high-SNR prompts each RL iteration, preventing input-agnostic regularizers from dominating updates. Restores $I(X; Z)$ and improves performance across multi-turn planning, math, code, and web navigation with zero extra models.
- **What It Still Leaves Unsolved (Especially at 7B Scale):**
  1. **Curriculum Starvation on Hard 7B Search Tasks:** For a 7B search agent on hard multi-hop questions, $\operatorname{Var}(R \mid X) = 0$ happens primarily because **all rollouts fail (0% pass rate)**. Filtering out low-variance prompts stabilizes training by *discarding* the very frontier questions the 7B model needs to learn—risking stagnation on medium-easy tasks.
  2. **Prompt-MI vs. Retrieval-Observation-MI Blind Spot:** RAGEN-2 measures $I(X; Z)$—whether reasoning depends on the *initial prompt* $X$. In multi-turn Search Agents, a 7B model can preserve high $I(X; Z)$ (tailoring its first query to the prompt entities) while suffering **observation collapse** $I(O_t; A_{t+1} \mid X) \to 0$: ignoring what the search engine returned at turn $t$, repeating near-identical queries, or answering from stale parametric priors regardless of retrieved snippets!

---

## 2. Anti-Patchwork Rubric ("Top-Venue Taste Checklist")

Use this rubric to ruthlessly score and filter candidate ideas before committing to experiments. Any NeurIPS / ICLR / ICML / ACL / EMNLP-grade Search Agent idea must pass **at least 7 of 8 gates** (and **MUST** pass Gates 1, 2, 3, and 4).

### The 8-Gate Top-Venue Taste Checklist

| Gate | Criterion | **Top-Venue Oral/Spotlight Signature (PASS)** | **Rejected "A+B+C Patchwork" Signature (FAIL)** |
|---|---|---|---|
| **1. One-Sentence Causal Spine** | Can the entire paper be stated as `[Specific Measurable Failure] → [Root Mathematical/Behavioral Cause] → [1 Minimal Intervention]`? | *"Multi-turn tool RL explodes because external feedback triggers low-prob void turns; masking void-turn trajectories removes collapse."* (**SimpleTIR**) | *"We combine a query rewriter, a process reward model, a curriculum scheduler, and a reflection module to improve 7B search agents."* |
| **2. Diagnostic-First Proof ("Figure 1/2 Test")** | Does the paper *discover and quantify* an unknown or under-diagnosed pathology BEFORE introducing its method? | RAGEN-2's $H(Z\mid X)$ vs $I(X;Z)$ divergence plot; CO-GRAFT's <15% query-generation Shapley audit; Search-R1's mask-ablation drop. | Starts directly with "Existing search agents perform poorly on multi-hop QA, so we propose Framework-X consisting of 4 modules." |
| **3. Zero-Auxiliary-Model Discipline** | How many extra neural models (PRMs, external judges, 72B teachers, separate planners/summarizers) does the method require? | **Zero** (Search-R1, GiGPO, SimpleTIR, Tree-GRPO, IGPO, MemAgent, RAGEN-2), or *removes* training from an existing component (**s3**). | Smuggles frontier intelligence via GPT-4o/72B step-reward judges, external PRMs, or teacher-distilled trajectories while claiming "7B RL breakthrough." |
| **4. Irreducibility (Ablation-Collapse Test)** | Is every component mathematically coupled to one single principle, with no tunable "reward soup" weights ($\alpha R_1 + \beta R_2 + \gamma R_3$)? | Removing the single core mechanism collapses the gain; hyperparameter count added $\le 1\text{–}2$. | Contains 3–4 independent add-ons where each adds "+0.8% EM" and could be published as separate minor tricks. |
| **5. Conceptual / Mathematical Depth** | Does the fix illuminate a general principle (information theory, game theory, preference equivalence, invariance, scaling law)? | Tree-GRPO $\equiv$ step-level DPO; RAGEN-2's $H(Z) = H(Z\mid X) + I(X;Z)$ + SNR tug-of-war; s3's counterfactual GBR baseline. | Purely ad-hoc prompt templates or rule-based reward shaping with no theoretical or structural explanation for *why* it works. |
| **6. 7B Scale-Honesty** | Does the targeted failure mode *specifically* bite harder or behave qualitatively differently at 7B than at 70B/frontier scale? | Tree-GRPO's +16%–69% jump concentrated on $\le 7\text{B}$; MemAgent's 7B vs 14B overwrite cliff; IGPO's 7B all-fail advantage collapse. | Simply runs a frontier-lab recipe (e.g., 100-turn async RL or massive synthetic web crawling) on a 7B model with worse numbers. |
| **7. Zero-Hack Evaluation & Realism** | Does evaluation test true generalization beyond the training retriever & closed-form QA exact match? | Cross-domain transfer (s3: general $\to$ medical QA), retriever shift, adversarial/conflicting evidence (Synthetic Web), efficiency-accuracy Pareto frontier. | Trains and tests only on local Wikipedia E5-$k=3$ for NQ/HotpotQA/2Wiki/MuSiQue with no OOD retriever, noise, or live-web stress test. |
| **8. Orthogonal Generality** | Does the core principle plug cleanly into multiple base RL algorithms (GRPO / PPO / RLOO / DAPO) and model families (Qwen / Llama)? | SimpleTIR, GiGPO, RAGEN-2, Search-R1 all demonstrate clean generality across optimizers and backbones. | Hard-coded to one brittle prompt format, one specific Qwen2.5-Instruct chat template, or one benchmark's answer style. |

### The 5 Classic Reviewer Reject Triggers ("Patchwork Red Flags") to Ban Outright
1. **"Reward Soup" Red Flag:** Stacking 4+ ad-hoc reward terms ($R_{\text{EM}} + \lambda_1 R_{\text{format}} + \lambda_2 R_{\text{len}} + \lambda_3 R_{\text{query-div}} + \lambda_4 R_{\text{abstain}}$) without a unifying theoretical derivation. Reviewers immediately ask: *"How sensitive are results to $\lambda_{1..4}$, and which term actually matters?"*
2. **"Heavy-Teacher Smuggling" Red Flag:** Claiming a "7B search agent RL method" that secretly relies on a 72B/frontier LLM during training to synthesize trajectories, grade intermediate thoughts, or critique failed rollouts. Reviewers flag this as disguised distillation rather than genuine 7B RL.
3. **"Prompt-Workflow Disguised as RL" Red Flag:** Introducing 3 custom agent roles (Planner, Searcher, Verifier/Critic) with elaborate prompt scaffolding, then running vanilla GRPO on top. Reviewers ask: *"How much comes from the multi-agent scaffold vs. RL?"*
4. **"Incremental GRPO Tweak" Red Flag:** Changing one clipping constant, advantage normalization denominator, or heuristic length penalty inside GRPO and testing only on standard Search-R1 benchmarks (NQ, TriviaQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle) for a +1.5% average EM bump.
5. **"Single-Retriever Overfitting" Red Flag:** Optimizing tightly against static local Wikipedia E5-base-v2 ($k=3$) where gains disappear the moment $k$ changes, BM25 replaces dense search, or a single misleading/off-topic snippet appears at Rank 1.

---

## 3. Crowded vs. Unoccupied Territory Map (as of December 2026)

### Part A: Heavily Crowded / Scooped Territories (DO NOT Reinvent!)

Our debaters should **explicitly avoid** proposing core ideas in these 7 saturated clusters—each already has multiple 2025–2026 top-venue papers:

1. **Standard Multi-Turn Outcome-RL Search Pipelines** *(Fully Saturated)*
   - *Already published:* **Search-R1** (COLM 2025, [arXiv:2503.09516](https://arxiv.org/abs/2503.09516)), **Search-o1** (EMNLP 2025 Oral, [arXiv:2501.05366](https://arxiv.org/abs/2501.05366)), **DeepResearcher** (EMNLP 2025, [arXiv:2504.03160](https://arxiv.org/abs/2504.03160)), **R1-Searcher** ([arXiv:2503.05592](https://arxiv.org/abs/2503.05592)), **ReSearch** ([arXiv:2503.19470](https://arxiv.org/abs/2503.19470)), **ToolRL** (NeurIPS 2025, [arXiv:2504.13958](https://arxiv.org/abs/2504.13958)), **ReTool** (ICLR 2026, [arXiv:2504.11536](https://arxiv.org/abs/2504.11536)), plus systematic recipe ablations (*"How to Train Your Deep Research Agent?"*, [arXiv:2602.19526](https://arxiv.org/abs/2602.19526)).
   - *Trap:* Proposing "better RL recipe / reward shaping / prompt template for Search-R1."

2. **Knowledge-Boundary Awareness, Adaptive Stopping & Abstention Rewards** *(Heavily Crowded in 2025–2026!)*
   - *Already published:* **R1-Searcher++ / Smart-Searcher** (EMNLP 2025 Findings, [arXiv:2505.17005](https://arxiv.org/abs/2505.17005)), **IKEA** ([arXiv:2505.07596](https://arxiv.org/abs/2505.07596)), **AWA-RL** (*"To Answer or to Abstain: Mitigating Search-Agent Hallucinations via Abstention-Aware RL"*, **EMNLP 2026 Main**, [arXiv:2607.10738](https://arxiv.org/abs/2607.10738) | [ACL Anthology](https://aclanthology.org/2026.emnlp-main.161/)), and **HALT** (*"Verification-Aware Stopping for Retrieval-Augmented Search Agents"*, **EMNLP 2026 Findings**, [arXiv:2608.02009](https://arxiv.org/abs/2608.02009)).
   - *Trap:* Proposing "penalize unnecessary searches when the model already knows the answer" or "add an abstention reward when retrieval fails"—already squarely published at EMNLP 2025 and EMNLP 2026!

3. **Generic Step-Level Credit Assignment, Process Rewards & Tree Rollouts** *(Crowded)*
   - *Already published:* **GiGPO** (NeurIPS 2025, [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)), **Tree-GRPO** (ICLR 2026, [arXiv:2509.21240](https://arxiv.org/abs/2509.21240)), **IGPO** (ICLR 2026, [arXiv:2510.14967](https://arxiv.org/abs/2510.14967)), **iStar** (ICLR 2026, implicit step PRM via multi-turn DPO), **InfoFlow** (ACL 2026, [arXiv:2510.26575](https://arxiv.org/abs/2510.26575)), **ReSeek** (ICML 2026, [arXiv:2510.00568](https://arxiv.org/abs/2510.00568)), **StepSearch** ([arXiv:2505.15107](https://arxiv.org/abs/2505.15107)).
   - *Trap:* Proposing yet another generic PRM, judge-action reward, or tree-search GRPO variant without diagnosing a *new*, specific failure mode of IGPO/Tree-GRPO.

4. **LLM-Simulated Search / Tool Environments to Cut API Costs** *(Crowded & Hard to Differentiate)*
   - *Already published:* **ZeroSearch** ([arXiv:2505.04588](https://arxiv.org/abs/2505.04588); note: ICLR 2026 Desk Rejected on OpenReview, widely known on arXiv) and **TRUSTEE** (*"Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model"*, **NeurIPS 2026 Main**, [arXiv:2604.17739](https://arxiv.org/abs/2604.17739)).
   - *Trap:* Proposing "use a small LLM to simulate search responses during RL training with a noise curriculum."

5. **Long-Horizon Context Summarization, Memory Overwrite & Context Folding** *(Anchored by Orals/ICML)*
   - *Already published:* **MemAgent** (**ICLR 2026 Oral**, [arXiv:2507.02259](https://arxiv.org/abs/2507.02259)), **FoldAgent / Context-Folding** (**ICML 2026**, [arXiv:2510.11967](https://arxiv.org/abs/2510.11967)), **ReSum** ([arXiv:2509.13313](https://arxiv.org/abs/2509.13313)).
   - *Trap:* Proposing "compress search history into a summary token buffer via RL." (Only viable if targeting *lossless/recoverable* compression or a fundamentally new failure mode of overwrite at 7B.)

6. **Obfuscated Multi-Hop Synthetic Data Pipelines & 100-Turn Async RL Infrastructure** *(Resource-Moat / Frontier-Lab Dominated)*
   - *Already published:* **WebDancer** (NeurIPS 2025, [arXiv:2505.22648](https://arxiv.org/abs/2505.22648)), **SimpleDeepSearcher** (EMNLP 2025 Findings), **WebSailor / WebSailor-V2** (ICLR 2026, [arXiv:2507.02592](https://arxiv.org/abs/2507.02592)), **ASearcher** (ICLR 2026, [arXiv:2508.07976](https://arxiv.org/abs/2508.07976)), **AgentGym-RL** (ICLR 2026 Oral), **AceSearcher** (NeurIPS 2025 Spotlight), **SearchArt** ([arXiv:2607.24850](https://arxiv.org/abs/2607.24850)).
   - *Trap:* Trying to out-scale Alibaba Tongyi / ByteDance / PKU on synthetic web-crawling task pipelines or 128-turn async RL infra on a 7B academic budget.

7. **Basic Hindsight Relabeling / Off-Policy Critique of Failed Trajectories** *(Crowded in 2026)*
   - *Already published:* **AgentHER** ([arXiv:2603.21357](https://arxiv.org/abs/2603.21357)), **HSL** (*Spinning Straw into Gold*, ICLR), **HOPE** (ICML), **HindSearch** (hindsight critique self-distillation for search RL).
   - *Trap:* Using an LLM judge to rewrite failed search trajectories into alternative goals or post-hoc critiques.

---

### Part B: 4 Genuinely Open, High-Leverage Frontiers for a 7B Research Budget (Late 2026)

Every frontier below is directly anchored in a **verified 2026 diagnostic gap**, requires **zero proprietary teachers or 100-turn async clusters**, and invites a **single, mathematically clean anti-patchwork mechanism**:

#### Frontier 1: Closing the *Query-Generation Credit Gap* & *Evidence-Conditioned Mutual Information* ($I(O_t; A_{t+1} \mid X)$)
- **Verified Empirical Gap:** In November 2026, **CO-GRAFT** ([arXiv:2611.31185](https://arxiv.org/abs/2611.31185)) used cooperative game-theoretic role grafting to show that standard RL (Search-R1 PPO/GRPO on Qwen2.5 & Llama-3.2) derives **$<15\%$ of its total performance gain from search query generation**—7B models mainly improve output extraction and search-vs-stop timing while leaving actual query formulation and reformulation largely unimproved. Simultaneously, **RAGEN-2** (ICML 2026 Oral, [arXiv:2604.06268](https://arxiv.org/abs/2604.06268)) diagnosed *prompt-to-reasoning* collapse $I(X; Z)$, but never addressed **observation-to-action collapse** $I(O_t; A_{t+1} \mid X)$: in multi-turn search, a 7B agent can appear diverse across prompts while largely *ignoring what the retriever actually returned* (repeating lexically fixated queries or hallucinating over snippets).
- **Why It's High-Taste & 7B-Native:**
  - *Diagnostic Hook:* Directly measure $I(O_t; A_{t+1} \mid X)$ (or counterfactual action divergence under retrieved snippet $O_t$ vs. empty/shuffled snippet $O'_t$) across training steps on Qwen2.5-7B Search-R1—exposing **snippet-blindness** and **semantic soft void turns** (the search analog of SimpleTIR's code void turns).
  - *Clean Single-Principle Direction:* Optimize or credit turns strictly by their **counterfactual evidence sensitivity / retrieval-induced policy shift** (or decouple gradient attribution so query-formulation turns get direct counterfactual credit without external PRMs), turning that $<15\%$ query-generation share into a primary engine of 7B multi-hop reasoning.

#### Frontier 2: Epistemic Robustness & Active Source-Arbitration RL Under Adversarial / Conflicting Retrieval
- **Verified Empirical Gap:** **The Synthetic Web** (**NeurIPS 2026**, [arXiv:2603.00801](https://arxiv.org/abs/2603.00801)) just delivered a devastating causal finding: injecting a *single* plausible misleading article at top search rank causes **catastrophic accuracy collapse** even when truthful evidence is freely accessible—agents fail to escalate searches, fail to cross-verify conflicting claims, and remain wildly overconfident. Yet existing 2025–2026 RL work either trains on clean Wikipedia (Search-R1, IGPO, Tree-GRPO) or only teaches *passive abstention* when retrieval fails (**AWA-RL**, EMNLP 2026, [arXiv:2607.10738](https://arxiv.org/abs/2607.10738))—NOT **active corroboration, query triangulation, and conflict resolution**. Existing conflict defenses (e.g., MADAM-RAG) are heavyweight inference-time multi-agent debate heuristics rather than single-model 7B RL training principles.
- **Why It's High-Taste & 7B-Native:**
  - *Diagnostic Hook:* 7B search agents exhibit severe **rank-1 sycophancy**—one counterfactual rank-swap or single synthetic contradiction injected into top-3 Wikipedia snippets collapses 7B Search-R1/IGPO accuracy far more steeply than 32B+ models.
  - *Clean Single-Principle Direction:* Online **counterfactual retrieval perturbation during RL** (no extra API cost—perturb or inject conflicting/rank-shifted passages right inside the local retrieval index) paired with a single **corroboration-invariance / epistemic calibration objective** that forces the 7B agent to *actively cross-query and triangulate* whenever retrieved evidence conflicts, rather than parroting Rank-1 or meekly abstaining.

#### Frontier 3: Retriever-Invariant Policy Optimization (Solving the Local-Index $\to$ Open-Web Shift)
- **Verified Empirical Gap:** Nearly the entire 7B RL search literature (Search-R1, s3, IGPO, Tree-GRPO, StepSearch) trains against **one static retrieval channel** (typically local Wikipedia + E5-base-v2, fixed $k=3$). As Search-R1's own ablation hinted ($k=3 \to k=5$ hurts RL) and as real-world deployment proves, a 7B policy co-adapts tightly to its training retriever's exact lexical style, snippet granularity, and recall profile—suffering sharp OOD degradation when switched to BM25, noisy live web search, different $k$, or truncated/boilerplate-heavy web snippets. Unlike CoGR (Sept 2026, which co-trains a generative retriever) or ZeroSearch/TRUSTEE (which simulate retrieval with an LLM), **learning a single 7B search policy that is invariant to the retrieval channel** (treating the retriever as an uncertain domain in sim-to-real RL) remains surprisingly wide open.
- **Why It's High-Taste & 7B-Native:**
  - *Diagnostic Hook:* Build a clean **Retriever-Shift Transfer Matrix** (train 7B Search-R1 on E5-$k=3$, test zero-shot on BM25, noisy/high-$k=10$, short-snippet, and live web search) to quantify the exact OOD collapse gap.
  - *Clean Single-Principle Direction:* Formulate multi-retriever RL as **retrieval-channel invariance / minimax domain randomization** over cheap local heterogeneous views (BM25 + dense + varying $k$ + snippet noise/truncation on the *same* local corpus, $0$ API cost), possibly coupled with a group-relative invariance regularizer across paired retriever rollouts so the 7B learns *corpus- and retriever-agnostic search strategies* (e.g., query decomposition, entity pivoting) rather than retriever-specific lexical exploits.

#### Frontier 4: Solving *Bridge-Entity Blindness* & *0%-Pass Curriculum Starvation* in 7B Multi-Hop Credit Assignment
- **Verified Empirical Gap:** Juxtaposing three ICLR/ICML 2026 breakthroughs exposes an unpatched triangle of failure specifically for 7B multi-hop search:
  1. **IGPO** (ICLR 2026, [arXiv:2510.14967](https://arxiv.org/abs/2510.14967)) rewards $\Delta \log \pi_\theta(y_{gt} \mid o_{\le t})$, which suffers from **bridge-entity blindness** at 7B: finding the crucial Turn-1 intermediate entity $E_1$ rarely raises a 7B model's direct probability on the final Turn-3 answer $y_{gt}$!
  2. **RAGEN-2** (ICML 2026 Oral, [arXiv:2604.06268](https://arxiv.org/abs/2604.06268)) stabilizes RL by **dropping low-variance prompts** (SNR-Aware Filtering)—which for 7B agents discards hard multi-hop questions where all $G$ rollouts fail (0% pass rate), causing **curriculum starvation**!
  3. **GiGPO** (NeurIPS 2025, [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)) fails to form anchor-state groups in free-form search because textual search states don't collide.
- **Why It's High-Taste & 7B-Native:**
  - *Diagnostic Hook:* Measure on MuSiQue / 2Wiki / HotpotQA (3–4 hop) how often Turn-1 gold bridge retrieval yields $\Delta \log \pi_\theta(y_{gt} \mid o_{\le 1}) \le 0$ on Qwen2.5-7B (proving IGPO's bridge-entity blindness) alongside the fraction of hard prompts dropped by variance filtering (proving 7B curriculum starvation).
  - *Clean Single-Principle Direction:* Replace myopic forward-only answer-probability gain with a **backward-propagated / trajectory-conditioned information-gain or self-bootstrapped bridge credit** mechanism (using *only* the policy's own likelihoods—zero external PRM or teacher!) that credits Turn $t$ by how much it reduces conditional uncertainty over the *subsequent successful query or bridge sub-goal* rather than forcing Turn 1 to predict the final answer directly, rescuing hard 0%-pass multi-hop tasks for 7B agents.

---

## 4. Direct Actionable Takeaways for the Debate & Idea-Design Phase

1. **Do NOT pitch an "A+B+C" architecture.** Pick **one** of the 4 unoccupied frontiers above (or a similarly razor-sharp first-principles flaw surfaced by `@survey-rl-train` and `@survey-behavior-data`), prove the pathology first via a decisive 1-figure diagnostic experiment on Qwen2.5-7B (and Llama-3.1-8B), and derive **one unified mechanism** with **zero auxiliary neural models**.
2. **Treat `CO-GRAFT` (`arXiv:2611.31185`), `The Synthetic Web` (`arXiv:2603.00801`), `RAGEN-2` (`arXiv:2604.06268`), `IGPO` (`arXiv:2510.14967`), and `SimpleTIR` (`arXiv:2509.02479`) as our conceptual north stars and sharpest baselines.** Any strong 2026/2027 top-venue submission on 7B Search Agents will be judged directly against these exact ideas and standards of cleanliness.
3. **Avoid the two biggest scoop traps:** (i) adaptive search vs. parametric knowledge / abstention rewards (already heavily covered by R1-Searcher++, IKEA, AWA-RL [EMNLP 2026], HALT [EMNLP 2026 Findings]), and (ii) generic PRM/tree-search GRPO or LLM-simulated search (already covered by Tree-GRPO, IGPO, GiGPO, InfoFlow, ReSeek, ZeroSearch, TRUSTEE).

---

## Verified Reference Index

1. Jin, B. et al. *"Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning."* **COLM 2025**. https://arxiv.org/abs/2503.09516
2. Jiang, P. et al. *"s3: You Don't Need That Much Data to Train a Search Agent via RL."* **EMNLP 2025 (Main)**. https://arxiv.org/abs/2505.14146 | https://aclanthology.org/2025.emnlp-main.1095/
3. Feng, L., Xue, Z., Liu, T., An, B. *"Group-in-Group Policy Optimization for LLM Agent Training."* **NeurIPS 2025**. https://arxiv.org/abs/2505.10978
4. Xue, Z. et al. *"SimpleTIR: End-to-End Reinforcement Learning for Multi-Turn Tool-Integrated Reasoning."* **ICLR 2026**. https://arxiv.org/abs/2509.02479
5. Ji, Y. et al. *"Tree Search for LLM Agent Reinforcement Learning."* **ICLR 2026**. https://arxiv.org/abs/2509.21240
6. Wang, G. et al. *"Information Gain-based Policy Optimization: A Simple and Effective Approach for Multi-Turn Search Agents."* **ICLR 2026**. https://arxiv.org/abs/2510.14967
7. Yu, H. et al. *"MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent."* **ICLR 2026 (Oral)**. https://arxiv.org/abs/2507.02259
8. Wang, Z. et al. *"Understanding Reasoning Collapse in LLM Agent Reinforcement Learning"* (RAGEN-2). **ICML 2026 (Oral)**. https://arxiv.org/abs/2604.06268
9. Sun, W. et al. *"Scaling Long-Horizon Agent via Context Folding"* (FoldAgent). **ICML 2026** (PMLR Vol. 306). https://arxiv.org/abs/2510.11967
10. Zhang, F. et al. *"To Answer or to Abstain: Mitigating Search-Agent Hallucinations via Abstention-Aware Reinforcement Learning"* (AWA-RL). **EMNLP 2026 (Main)**. https://arxiv.org/abs/2607.10738 | https://aclanthology.org/2026.emnlp-main.161/
11. Roh, D. et al. *"HALT: Verification-Aware Stopping for Retrieval-Augmented Search Agents."* **EMNLP 2026 (Findings)**. https://arxiv.org/abs/2608.02009
12. Shah, S., Ozgur, L. *"The Synthetic Web: Adversarially-Curated Mini-Internets for Diagnosing Epistemic Weaknesses of Language Agents."* **NeurIPS 2026**. https://arxiv.org/abs/2603.00801
13. Tang, C. et al. *"Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model"* (TRUSTEE). **NeurIPS 2026**. https://arxiv.org/abs/2604.17739
14. Chandradevan, R., Ghosh, S., Selvendran, V. *"CO-GRAFT: Attributing Reinforcement Learning Gains in Search Agents via Role-Level Policy Grafting."* Preprint (Nov 2026). https://arxiv.org/abs/2611.31185
15. Gao, J. et al. *"Beyond Ten Turns: Unlocking Long-Horizon Agentic Search with Large-Scale Asynchronous RL"* (ASearcher). **ICLR 2026**. https://arxiv.org/abs/2508.07976
16. Luo, K. et al. *"InfoFlow: Reinforcing Search Agent Via Reward Density Optimization."* **ACL 2026**. https://arxiv.org/abs/2510.26575
17. *"ReSeek: A Self-Correcting Framework for Search Agents with Instructive Rewards."* **ICML 2026**. https://arxiv.org/abs/2510.00568
18. *"DeepResearcher: Scaling Deep Research via Reinforcement Learning in Real-world Environments."* **EMNLP 2025**. https://arxiv.org/abs/2504.03160
19. *"Search-o1: Agentic Search-Enhanced Large Reasoning Models."* **EMNLP 2025 (Main / Oral)**. https://arxiv.org/abs/2501.05366
20. *"R1-Searcher: Incentivizing the Search Capability in LLMs via Reinforcement Learning."* Preprint (Mar 2025). https://arxiv.org/abs/2503.05592
21. *"R1-Searcher++ / Smart-Searcher: Incentivizing the Dynamic Knowledge Acquisition of LLMs via Reinforcement Learning."* **EMNLP 2025 (Findings)**. https://arxiv.org/abs/2505.17005
22. *"ReSearch: Learning to Reason with Search for LLMs via Reinforcement Learning."* Preprint (Mar 2025). https://arxiv.org/abs/2503.19470
23. *"Reinforced Internal-External Knowledge Synergistic Reasoning for Efficient Adaptive Search Agent"* (IKEA). Preprint (May 2025). https://arxiv.org/abs/2505.07596
24. *"StepSearch: Igniting LLMs Search Ability via Step-Wise Proximal Policy Optimization."* Preprint (May 2025). https://arxiv.org/abs/2505.15107
25. Sun, H. et al. *"ZeroSearch: Incentivize the Search Capability of LLMs without Searching."* Preprint (May 2025; ICLR 2026 Desk Rejected). https://arxiv.org/abs/2505.04588
26. *"WebDancer: Towards Autonomous Information Seeking Agency."* **NeurIPS 2025**. https://arxiv.org/abs/2505.22648
27. *"WebSailor: Navigating Super-human Reasoning for Web Agent."* Preprint (Jul 2025; WebSailor-V2 accepted at **ICLR 2026**). https://arxiv.org/abs/2507.02592
28. *"ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization."* Preprint (Sept 2025). https://arxiv.org/abs/2509.13313
29. Qian, C. et al. *"ToolRL: Reward is All Tool Learning Needs."* **NeurIPS 2025**. https://arxiv.org/abs/2504.13958
30. Feng, J. et al. *"ReTool: Reinforcement Learning for Strategic Tool Use in LLMs."* **ICLR 2026**. https://arxiv.org/abs/2504.11536
31. *"RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning."* Preprint (Apr 2025). https://arxiv.org/abs/2504.20073
32. Ding, L. et al. *"AgentHER: Hindsight Experience Replay for LLM Agent Trajectory Relabeling."* Preprint (Mar 2026). https://arxiv.org/abs/2603.21357
33. *"SearchArt: Training Long-Horizon Search Agent with Scalable Synthetic and Verified Task."* Preprint (Jul 2026). https://arxiv.org/abs/2607.24850
34. *"How to Train Your Deep Research Agent? Prompt, Reward, and Policy Optimization in Search-R1."* Preprint (Feb 2026). https://arxiv.org/abs/2602.19526
