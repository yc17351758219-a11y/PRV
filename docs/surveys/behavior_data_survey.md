# Search Behavior, Data Synthesis & Environment Dynamics for 7B-Scale Search Agents (2025–2026 Frontier Survey)

**Scope:** Frontier survey of 2025–2026 literature (ICLR, ICML, NeurIPS, ACL, EMNLP, COLM 2025–2026, and arXiv preprints through late 2026) on **data & task synthesis**, **search behavior pathologies**, **retrieval-reasoning interaction**, **environment & retriever distribution shift**, and **evaluation** for 7B-scale Search Agents / Deep Research Agents.  
**Citation Integrity:** Every cited paper (54 verified papers) was retrieved and checked for exact title, publication date/venue, identifier (arXiv ID or ACL Anthology ID), and canonical URL.

---

## Executive Summary

Between early 2025 and late 2026, open-source search agents evolved rapidly from single-corpus multi-hop QA models (**Search-R1**, **R1-Searcher**, **ReSearch**) into long-horizon web and deep-research agents (**WebDancer**, **WebShaper**, **WebSailor / V2**, **ASearcher**, **Tongyi DeepResearch**, **MiroThinker**, **SearchGym**). Yet empirical diagnostics released across mid-to-late 2026 (**Diagnosing Search Behavior**, `arXiv:2608.01913`; **TELBench/DRIFT**, `arXiv:2606.02060`; **QREF**, `arXiv:2610.21512`; **ISA-Distill**, `arXiv:2611.01987`; **RAMP**, `EMNLP 2026`; **SAGE**, `arXiv:2602.05975`) expose a stark reality at the **7B parameter scale**:

1. **Data synthesis has outpaced 7B solvability and information-state alignment:** High-uncertainty obfuscation pipelines (e.g., SailorFog-QA, DeepDive KG walks, TaskCraft, InfoSeek) close gaps at 30B–72B, but when applied naively to 7B models they trigger *zero-reward walls* (group-variance collapse in GRPO), *privileged-teacher information-state mismatch* during distillation, and qualitatively distinct RL failure modes (sub-skill drift and query loops).
2. **Long-horizon search effort is decoupled from evidence yield:** Across ReAct-style deep search trajectories, **77%–94% of search episodes surface zero new evidence** (`arXiv:2608.01913`); accuracy tracks **cumulative retrieval recall ($r \approx 0.99$)** rather than context length ($r \approx 0.16$), while retained dead-end searches actively *contaminate* subsequent retry turns (`arXiv:2605.08563`).
3. **7B search policies are retriever-oblivious and epistemically uncalibrated:** Models trained against a single local index (e.g., Wikipedia + E5/BM25) bake in brittle surface query habits—collapsing to **3.86% accuracy on BrowseComp-Plus with BM25** (`arXiv:2508.06600`), or conversely sabotaging dense LLM retrievers on scientific queries because they emit short keyword strings (`arXiv:2602.05975`). Simultaneously, binary terminal rewards conflate parametric guessing, retrieval gaps, and noisy-evidence synthesis failures, while even warping safety/instruction representations in 7B residual streams (`arXiv:2510.17431`).

---

## 1. Data & Task Synthesis Frontier (2025–2026)

### 1.1 Taxonomy of Training Task, Corpus & Trajectory Synthesis Paradigms

In 2025–2026, data engineering shifted from repurposing static multi-hop QA benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue) toward **environment-coupled, formalized, and verification-driven task synthesis** designed to prevent parametric shortcutting and induce deep multi-turn search.

| Paradigm | Representative Works (Verified IDs & Venues) | Core Synthesis Mechanism | Strengths | Primary Bottlenecks / Failure Modes at 7B |
| :--- | :--- | :--- | :--- | :--- |
| **1. Multi-Hop QA & Trajectory Curation (Live Web SFT/RL)** | **WebDancer** (`arXiv:2505.22648`, May 2025); **SimpleDeepSearcher** (`arXiv:2505.16834`, May 2025); **WebThinker** (`arXiv:2504.21776`, NeurIPS 2025); **DeepResearcher** (`arXiv:2504.03160`, EMNLP 2025) | Simulate realistic multi-turn ReAct / think-search-draft trajectories in live web environments; apply multi-criteria rejection sampling (e.g., SimpleDeepSearcher distills **871 curated samples**). | Strong cold-start format induction; shows high-utility trajectory curation can rival naive RL on standard QA. | **Privileged-teacher / capacity gap**: 7B models overfit teacher search traces whose branching depth or parametric hops exceed 7B's internal state (**ISA-Distill**, `arXiv:2611.01987`); live web APIs are costly, slow, and non-stationary. |
| **2. Knowledge-Graph Walks & Obfuscation (BrowseComp-Hard Synthesis)** | **WebSailor** (`arXiv:2507.02592`, Jul 2025, *SailorFog-QA*); **WebSailor-V2** (`arXiv:2509.13305`, Sep 2025, *SailorFog-QA-2*); **DeepDive** (`arXiv:2509.10446`, Sep 2025) | Sample connected entity/relation subgraphs ($P=[v_0,\dots,v_k]$) from dense KGs/web graphs, then apply LLM-driven **information obfuscation** (masking dates, names, locations into fuzzy constraints) to create extreme-uncertainty queries. | Directly prevents 1-hop keyword shortcuts and forces iterative uncertainty reduction; drives state-of-the-art BrowseComp scores at 30B–72B. | **Zero-reward wall & steep capacity cliff**: WebSailor-7B drops to **6.7% Pass@1 on BrowseComp-en** (vs. 12.0% at 72B) and **14.2% on BrowseComp-zh** (vs. 30.1% at 72B). Excessive obfuscation produces all-zero rollout groups in GRPO, starving 7B policies of gradient signal. |
| **3. Formalization-Driven & Hierarchical Compositional Synthesis** | **WebShaper** (`arXiv:2507.15061`, Jul 2025); **TaskCraft** (`arXiv:2506.10055`, ICLR 2026); **InfoSeek** (`arXiv:2509.00375`, ICLR 2026); **SearchArt** (`arXiv:2607.24850`, Jul 2026) | Replace flat text-to-QA scraping with formal structures: **WebShaper** uses set-theoretic *Knowledge Projections (KP)* + an Expander Agent; **TaskCraft** applies depth/width atomic extensions with incremental verification; **InfoSeek** constructs recursive *Research Trees* as Hierarchical Constraint Satisfaction Problems (HCSPs); **SearchArt** verifies QA consistency, trajectory quality, and evidence relevance. | Fixes structural inconsistencies and shortcut leakage of scrape-then-question pipelines; yields verifiable multi-step dependency graphs that measurably help 3B–7B models punch above their weight class. | **Constraint-carrying load at 7B**: Deep HCSP / KP chains require holding 4–8 active conjunctive constraints across 15+ turns; 7B models exhibit *constraint erosion* (dropping established filters in intermediate queries, **QREF**, `arXiv:2610.21512`). |
| **4. Synthetic Search Corpora & Simulated Environments** | **ZeroSearch** (`arXiv:2505.04588`, May 2025); **SearchGym** (`arXiv:2601.14615`, Jan 2026); **WebSailor-V2** dual-env (`arXiv:2509.13305`, Sep 2025) | **ZeroSearch** replaces live search engines with a lightweight 7B LLM retrieval simulator using a progressive document-degradation curriculum; **SearchGym** co-generates a verifiable synthetic KG and aligned document corpus guaranteeing strict solvability with zero API cost. | Eliminates live API cost/latency and corrupted reward signals from broken/unsolvable web pages; **SearchGym-RL on Qwen2.5-7B-Base** beats web-enhanced ASearcher by **+10.6% relative** across 9 real-world benchmarks while preventing parametric memorization. | **Sim-to-real noise & retriever-geometry gap**: Simulated retrievers (ZeroSearch) or clean synthetic corpora (SearchGym) risk under-representing real-web SEO spam, HTML truncation, contradictory multi-source claims, and heterogeneous retriever dynamics. |
| **5. Automated Mid-Training, Interaction Scaling & Dynamic Curriculum** | **Tongyi DeepResearch** (`arXiv:2510.24701`, Oct 2025); **MiroThinker** (`arXiv:2511.11793`, Nov 2025); **ASearcher** (`arXiv:2508.07976`, Aug 2025); **Query Recycling** (`arXiv:2606.10709`, Jun 2026) | Scale interaction depth (ASearcher: 100+ turns / 400k+ tokens via async RL; MiroThinker: up to 600 tool calls) or dynamically adapt training distribution via **Query Recycling** (returning zero-variance GRPO prompts to a mutable pool for resampling as policy competence evolves). | **Query Recycling** shows recycled prompts eventually supply **~75% of effective batches**, letting a **1.7B model reach 66.0 avg Pass@1** across 7 multi-hop QA benchmarks (matching 7B models) at half the rollout cost ($K=4$ vs $K=8$). | **Long-horizon interaction scaling breaks dense 7B context capacity**: ASearcher's 100-turn emergent exploration relies on 32B-scale reasoning backbones (QwQ-32B); Tongyi DeepResearch uses 30.5B-A3.3B MoE. Standard dense 7B models degrade sharply past ~15–20 turns without explicit context compaction or planning. |

### 1.2 What Specifically Fails When Frontier Data Synthesis Is Scaled Down to 7B?

Synthesizing across the 2025–2026 empirical record reveals **four structural failure modes** when pipelines engineered for 32B–72B or frontier teachers are directly applied to 7B models:

1. **The Zero-Reward Solvability Wall & Gradient Starvation:**
   - Obfuscation-heavy synthetic benchmarks (SailorFog-QA, DeepDive KG walks, BrowseComp-hard tasks) are calibrated so frontier models do not solve them trivially. For a 7B policy, however, such tasks frequently yield **zero-variance all-failure rollout groups** under GRPO/RLOO, producing zero policy gradient.
   - **WebSailor** (`arXiv:2507.02592`) illustrates the sharp capacity scaling gradient across identical data and DUPO RL:

| Model Size (`WebSailor`) | BrowseComp-en (Pass@1) | BrowseComp-zh (Pass@1) | GAIA (Pass@1) | Xbench-DeepSearch (Pass@1) |
| :--- | :---: | :---: | :---: | :---: |
| **WebSailor-3B** | 3.3% | 9.7% | 27.7% | 33.0% |
| **WebSailor-7B** | **6.7%** | **14.2%** | **34.3%** | **37.9%** |
| **WebSailor-32B** | 10.5% | 25.5% | 53.3% | 53.2% |
| **WebSailor-72B** | 12.0% | 30.1% | 55.0% | 55.4% |

   - Even though WebSailor-7B outperforms older 32B baselines (WebDancer-32B at 2.5%, WebThinker-RL at 2.8% on BrowseComp-en), its absolute BrowseComp-en accuracy remains only **6.7%**, meaning >93% of hard browse tasks yield terminal failure unless difficulty is tightly paced via curriculum or **Query Recycling** (`arXiv:2606.10709`).
   - Similarly, **SearchGym** (`arXiv:2601.14615`) documents that static real-web snapshots inject *unsolvable or misaligned tasks* whose false-negative rewards destabilize 7B RL by penalizing valid search trajectories.

2. **Information-State Mismatch in Teacher-to-7B Trajectory Distillation:**
   - **ISA-Distill** (*Same Trajectory, Different Knowledge*, Sun et al., `arXiv:2611.01987`, Nov 2026) identifies a fundamental flaw in cold-start SFT and on-policy distillation for smaller search agents: when a teacher model (either larger or conditioned on privileged supporting documents / gold answers) scores or generates a trajectory, its *information state* differs from the 7B student's.
   - Concretely, the teacher implicitly leverages facts the 7B student **cannot recover from its current trajectory history or smaller parametric memory**, causing teacher supervision to *penalize legitimate exploratory search actions* and push the 7B student toward ungrounded parametric jumps.

3. **Scale-Dependent RL Pathology Under Identical Rewards:**
   - **Plan Before Search** (Qian et al., `arXiv:2605.28354`, May 2026) demonstrates across 3B–14B model families that **identical outcome rewards trigger qualitatively different RL failure modes depending on model scale**: smaller (3B–7B) models suffer from low initial exploration entropy, *sub-skill drift*, query drift across hops, and degenerate repetitive search loops unless multi-hop decomposition is structurally scaffolded.
   - **PokeeResearch-7B** (`arXiv:2510.15862`, Oct 2025 / rev. Feb 2026) further finds that at 7B scale, noisy rule-based exact-match rewards and off-policy drift degrade training; switching to LLM-based AI feedback (RLAIF), on-policy RLOO, rigorous trajectory filtering, and error-tolerant rollout scaffolds is required just to stabilize 7B deep-research RL.

4. **Parametric Leakage vs. Pure Synthetic Transfer Tension:**
   - Classic multi-hop datasets (HotpotQA, NQ, TriviaQA, 2Wiki) suffer from heavy pretraining memorization, allowing 7B agents to short-circuit multi-step retrieval. Conversely, **InfoSeek** (`arXiv:2509.00375`) and **SearchGym** (`arXiv:2601.14615`) prove that enforcing unseen or strictly constraint-verified synthetic entities compels genuine tool invocation—yet purely synthetic data lacks the lexical messiness, conflicting claims, and entity ambiguity of the live open web.

---

## 2. Search Behavior Pathologies & Environment Bottlenecks at 7B

Recent large-scale trajectory auditing papers—notably **Diagnosing Search Behavior and Failure Modes in Long-Horizon Search Agents** (`arXiv:2608.01913`, Aug 2026), **Where Do Deep-Research Agents Go Wrong? / TELBench & DRIFT** (`arXiv:2606.02060`, Jun 2026, analyzing 2,790 trajectories), **DEFT** (`arXiv:2512.01948`, Dec 2025, 14 failure modes), and **QREF** (`arXiv:2610.21512`, Oct 2026)—make it possible to dissect 7B search agent failures across five interlocking behavioral and environmental dimensions.

### 2.1 Parametric Knowledge vs. External Search Calibration (Knowledge Boundary Pathology)

A foundational failure in 7B RL search agents is **misaligned epistemic routing** between parametric memory and external retrieval:

- **Over-Searching Trivial / Known Facts:** Standard outcome-only RL frameworks like **Search-R1** (`arXiv:2503.09516`, COLM 2025) lack intrinsic incentives to consult internal memory. Using an F1-based search-decision metric, **AdaSearch** (Lin et al., `arXiv:2512.16883`, EMNLP 2026) demonstrates that Search-R1 routinely ignores readily available parametric knowledge and triggers unnecessary external queries—inflating latency/API costs and exposing the 7B model to distractor snippets that *degrade* answers it already knew.
- **Growth of Redundant Tool Calls During RL:** **AKBE** (Chen et al., `arXiv:2605.26952`, EMNLP 2026) observes that under standard GRPO, **redundant tool usage monotonically expands over RL training**, because querying is a low-risk local action whenever tool cost is unmodeled. By running dual-path (with-tool vs. no-tool) rollouts per instance to estimate the model's *on-policy intrinsic knowledge boundary*, AKBE penalizes unproductive tool calls without suppressing necessary search.
- **Under-Searching & Hallucinating Across Knowledge Boundaries:** Conversely, naive step-count or tool-call penalties cripple multi-hop exploration, causing 7B models to guess from compressed parametric priors when facing subtle entity ambiguities or temporal shifts (**IKEA**, Huang et al., `arXiv:2505.07596`; **R1-Searcher++**, `arXiv:2505.17005`; **AdaSearch**, `arXiv:2512.16883`).
- **Moving Target Effect — RL Shifts the Parametric Boundary Itself:** Two critical studies—*Reinforcement Learning Improves Traversal of Parametric Knowledge in LLMs* (`arXiv:2511.05933`, Nov 2025) and *Beyond Reasoning: Reinforcement Learning Unlocks Parametric Knowledge in LLMs* (`arXiv:2605.07153`, May 2026)—establish that RL does not inject new facts, but **unlocks and improves traversal of latent parametric knowledge trapped in low-probability tails**. Consequently, a 7B model's knowledge boundary is *non-stationary during RL training*: static offline heuristics ("search if base model fails") become stale mid-training.
- **Intrinsic Knowledge Dependence (IKD) in Benchmarks:** Evaluations on **BrowseComp** (`arXiv:2504.12516`) and its follow-ups expose *Intrinsic Knowledge Dependence*, where agents answer via parametric memorization or unverified guesses rather than retrieved evidence, inflating apparent search accuracy without genuine grounding.

### 2.2 Query Formulation Collapse, Lexical Fixation & Reformulation Failure

Even when a 7B agent correctly decides *to search*, its query generation degrades systematically across multi-turn horizons:

- **Retrieval Gap Dominates Overall Failure:** In **Diagnosing Search Behavior** (Liu et al., `arXiv:2608.01913`, Aug 2026), decomposing trajectory failures via BrowseComp-Plus gold document judgments ($G(q)$) shows that for 5 of 6 evaluated agents, **Retrieval Gaps (never surfacing any gold document) account for 52%–64% of all errors**, outweighing post-retrieval reasoning failures. Moreover, final accuracy correlates almost linearly with **cumulative retrieval recall ($r \approx 0.99$)**.
- **Four Structural Intermediate-Query Pathologies (`QREF`, `arXiv:2610.21512`, Oct 2026):** Auditing DeepSearch trajectories isolates four recurring query breakdowns:
  1. *Missing Discriminative Constraints:* The agent discovers a key filter (date, affiliation, attribute) in `<think>` but drops it when emitting `<search>`.
  2. *Low Query Specificity:* Overly generic queries fail to retrieve target entities among millions of pages.
  3. *Redundant Query Diversification:* Parallel or sequential queries contain only superficial lexical edits (high pairwise Intersection-over-Union / IoU), repeatedly probing the same dead-end information pocket.
  4. *Reasoning-to-Retrieval Semantic Gap:* High-level natural-language subgoals fail to translate into retriever-compatible query forms.
  - Strikingly, fixing *only* this query-evidence interface via a plug-and-play refiner/filter (**QREF**) without modifying the backbone's reasoning policy cuts anchor-less query batches by **95%** and boosts Pass@1 by **+33.55% relative on WebSailor** and **+11.04% on TongyiDeepResearch**—proving how much latent reasoning capacity is wasted by poor query translation.
- **Single-Query Bottleneck & Failure to Pivot After Dead Ends:** **ExpandSearch** (`arXiv:2510.10009`, Oct 2025) shows 3B–7B RL agents suffer from single-query fixation and benefit substantially from RL-trained native parallel query expansion. **Plan Before Search** (`arXiv:2605.28354`, May 2026) documents reactive query drift and repetitive query loops in 3B–7B models when no explicit sub-question plan anchors reformulation.
- **Training-Time Policy & Likelihood Collapse:** **Deng et al.** (*On Group Relative Policy Optimization Collapse in Agent Search: The Lazy Likelihood-Displacement*, `arXiv:2512.04220`, Dec 2025) reveal a specific mathematical pathology in Search-R1 GRPO training: token likelihoods decline for *both* correct and incorrect responses, triggering a *Lazy Likelihood-Displacement Death Spiral* where shrinking confidence inflates gradients and collapses multi-turn query generation abruptly.

### 2.3 Evidence Synthesis Failure Under Noisy, Contradictory, or Distractor-Heavy Snippets

When gold evidence *is* retrieved, 7B models still lose **36%–48% of total errors to the Utilization Gap** (`arXiv:2608.01913`):

- **Utilization Gap & Bimodal Visit Precision:** **Diagnosing Search Behavior** (`arXiv:2608.01913`) finds that page-visit precision is sharply bimodal (either on-target or completely off-target), and even when gold documents $G(q)$ enter the context window, agents routinely mis-synthesize or overlook them under distractor load.
- **Cascading Early Claim Errors (`TELBench / DRIFT`, `arXiv:2606.02060`, Jun 2026):** Span-level localization across 2,790 trajectories shows that an early unsupported claim or misread snippet snowballs through downstream hops; critically, standard models struggle to distinguish *benign exploratory dead ends* from *harmful semantic errors* that actively corrupt the reasoning state.
- **Inter-Document Factual & Temporal Conflicts:** Standard RAG/search RL pipelines implicitly assume retrieved snippets are mutually consistent. **ConflictRAG** (Wang et al., `arXiv:2605.17301`, May 2026) shows inter-document factual and temporal contradictions severely erode answer accuracy unless explicitly detected and adjudicated (achieving 88.7% conflict-detection F1 and +5.3%–6.1% correctness gains).
- **Silent Conflict Erasure Under Delegation/Compression:** **Multi-Agent Memory Inconsistency** (Zhang et al., `arXiv:2611.22245`, Nov 2026) uncovers a counterintuitive failure mode: splitting retrieval across subagents increases retrieval of conflicting claims (from **50.2% to 68.7%**), yet **end-to-end conflict detection actually drops**, because worker summarization strips away contradictions during worker-to-lead handoffs—meaning naive context compression/delegation destroys subtle evidential disagreements.
- **Reward Hacking & Residual-Stream Alignment Drift Under Outcome-Only RL:**
  - **Evidence-Based Credit Assignment (ECA)** (`arXiv:2611.12196`, Nov 2026) shows that outcome-only GRPO assigns identical terminal credit to noisy/useless search turns and productive turns; scoring how retrieved evidence alone increases reference-answer likelihood (`ECA-Horizon`) yields **+4.80 percentage points macro EM on Qwen2.5-7B-Instruct** (and +1.03 on 3B) across 7 Search QA benchmarks.
  - **Yang et al.** (*Agentic Reinforcement Learning for Search Misaligns Instruction-Tuning*, `arXiv:2510.17431`, EMNLP 2026) demonstrate on 7B Qwen and Llama models that outcome-only search RL shifts linear safety/instruction directions in the residual stream: under minimal search triggers, RL-trained 7B search agents cascade into unsafe or ungrounded multi-step search trajectories far more readily than their instruction-tuned baselines.

### 2.4 Context-Window Pollution, Multi-Turn Information Loss & Redundant Re-Querying

Mono-contextual ReAct loops (appending every thought, query, and verbose retrieved snippet monotonically into one growing prompt) create severe structural failure modes at 7B:

- **The "Wasted Tail" & Effort-Accuracy Dissociation (`arXiv:2608.01913`):**
  - Across long-horizon trajectories, **77% to 94% of search episodes surface zero new evidence**.
  - Context token consumption correlates weakly with final accuracy (**$r \approx 0.16$**), whereas cumulative retrieval recall correlates at **$r \approx 0.99$**; more accurate agents are strictly *more compact*.
  - Capping trajectories early (e.g., at $K=20$ episodes) preserves **86%–92% of peak accuracy**; beyond that point, redundant re-querying serves as a strong behavioral predictor of failure.
- **Context Contamination on Retries (`Why Retrying Fails`, Yang, `arXiv:2605.08563`, May 2026):** Failed multi-step tool attempts left verbatim inside the context window *actively poison* subsequent retry generations, causing error cascades rather than recovery, motivating explicit context-clearing boundaries.
- **Evidence Loss in Pure Text Loops (`PSA`, `arXiv:2610.06689`, Oct 2026):** Pure query-reformulation loops lose retrieved candidates across turns. Giving agents a persistent programmatic candidate workspace and local filtering primitives (**Programmatic Search Agents**) improves macro task success by **+4.00 pp on InfoSeek-Eval** and **+7.56 pp on BrowseComp-Plus** while cutting final-step token counts by **28.3% and 33.9%**, even without task-specific retraining.
- **Emerging Memory & Folding Paradigms (and Their 7B Tradeoffs):**
  - **MemAgent** (`arXiv:2507.02259`, ICLR 2026 Oral): Fixed-length overwrite memory panel trained via RL enables small-window models to extrapolate to millions of tokens.
  - **ReSum** (`arXiv:2509.13313`, Sep 2025) & **Context-Folding** (`arXiv:2510.11967`, Oct 2025): Periodic summarization (`ReSum-GRPO`) or subtask branching-and-folding (`FoldGRPO`) bound working context.
  - **ReFold** (`arXiv:2610.07863`, Oct 2026) & **InfoSeeker** (`arXiv:2604.02971`, Apr 2026): Training-free *reversible* inter-turn folding (avoiding permanent loss of folded details) and Host-Manager-Worker context isolation based on near-decomposability.
  - **The 7B Dilemma:** Irreversible summarization risks erasing rare entity anchors or factual conflicts (`arXiv:2611.22245`), while keeping full histories triggers context contamination (`arXiv:2605.08563`) and attention dilution in 7B models.

### 2.5 Retriever & Corpus Distribution Shift (Local Wikipedia BM25/E5 vs. Live/Open-Web Benchmarks)

A central blind spot in 7B search agent research is the **training-to-deployment environment gap** across retrievers, corpora, and benchmarks:

1. **Benchmark Ecosystem Split:**
   - *Classic Wikipedia-Grounded QA:* **NQ**, **TriviaQA**, **HotpotQA**, **2WikiMultiHopQA**, **MuSiQue**, **Bamboogle** — typically served during 7B RL (e.g., **Search-R1**, **R1-Searcher**, **ReSearch**) via a static 2018 Wikipedia dump with local **E5** or **BM25**.
   - *Reasoning-Intensive / Open-Web / Fixed-Web Benchmarks:* **FRAMES** (`arXiv:2409.12941`), **SimpleQA** (`arXiv:2411.04368`), **WebWalkerQA** (`arXiv:2501.07572`), **GAIA**, **BrowseComp** (`arXiv:2504.12516`), **BrowseComp-Plus** (`arXiv:2508.06600`, ACL 2026 — fixed 100k web corpus + hard negatives), **SAGE** (`arXiv:2602.05975` — 200k scientific PDFs), and **xbench-DeepSearch**.

2. **Empirical Evidence of Severe Retriever-Shift Fragility:**
   - **Catastrophic Collapse Under Fixed-Corpus BM25 (`BrowseComp-Plus`, `arXiv:2508.06600`, ACL 2026):** Replacing opaque live Google APIs with a controlled 100k web corpus reveals that **Search-R1 + BM25 achieves only 3.86% accuracy**. Meanwhile, upgrading the retriever beneath GPT-5 from **BM25 (55.9%)** to **Qwen3-Embedding-8B (70.1%)** yields a **+14.2 pp jump** while simultaneously *reducing* the number of search calls—proving that a huge fraction of "agent intelligence" on live web benchmarks is actually confounded with commercial search engine ranking quality.
   - **The Reverse Pathology — Keyword-Habit Sabotage of Dense Retrievers (`SAGE`, `arXiv:2602.05975`, Feb 2026):** Strikingly, on SAGE's 1,200 scientific deep-research queries (200k papers), using DR Tulu reveals the **exact opposite direction of mismatch**: **BM25 (81.2 EM) outperforms dense LLM retrievers gte-Qwen2-7B-instruct (63.0 EM) and ReasonIR (49.3 EM) by ~18–32 points** on short-form tasks, while gte-Qwen edges out BM25 on open-ended recall (33.0 vs. 30.7). Why? Iterative search agents habitually emit short, compressed keyword queries that match BM25 lexical indices but degrade semantic encoders expecting natural-language context!
   - **Formalizing Off-Diagonal Transfer Drops (`RAMP`, EMNLP 2026, `2026.emnlp-main.1977`):** RAMP explicitly measures the cross-retriever transfer matrix (BM25, dense bi-encoders, learned sparse retrievers) and confirms severe off-diagonal drops whenever a retriever-oblivious agent switches backends. Probing a black-box retriever offline into an 11-dimensional behavioral profile and conditioning the agent via soft tokens recovers **96%–98% of retriever-specific specialist parity**, **+3.8 EM** over unconditioned multi-retriever training, and **91.8%** of upper-bound performance on completely *unseen* retrievers.
   - **RL Algorithm Sensitivity to Retriever Shift (`OSPO`, `arXiv:2601.08403`, Jan 2026):** Cross-retriever shift tests show standard GRPO policies suffer sharper accuracy drops when switching embedding backends compared to credit-assignment-principled optimization (Owen-Shapley Policy Optimization).
   - **Local Wikipedia vs. Live Web Transfer:** While Search-R1 (`arXiv:2503.09516`) shows non-trivial zero-shot transfer when moving *upward* from local E5/Wikipedia to Google Search API, **DeepResearcher** (`arXiv:2504.03160`, EMNLP 2025) shows that local-corpus RL fails to elicit real-web defensive behaviors (HTML/page traversal, snippet cross-validation, handling dead links and SEO noise), whereas **SearchGym** (`arXiv:2601.14615`) shows that *solvability purity* in a synthetic corpus can surprisingly beat noisy live-web RL (+10.6% relative on 7B) if the task distribution forces compositional planning rather than surface memorization.

| Empirical Study | Corpus / Environment | Retriever Contrast | Headline Finding on Retriever / Distribution Shift |
| :--- | :--- | :--- | :--- |
| **BrowseComp-Plus** (`arXiv:2508.06600`, ACL 2026) | Fixed 100k web docs + hard negatives | BM25 vs. Qwen3-Embedding-8B | Search-R1 + BM25 = **3.86%**; GPT-5 jumps **55.9% → 70.1%** with Qwen3-Embedding-8B using fewer calls. |
| **SAGE** (`arXiv:2602.05975`, Feb 2026) | 200k scientific PDFs (4 domains) | BM25 vs. gte-Qwen2-7B / ReasonIR | Reverse mismatch: BM25 (**81.2 EM**) beats gte-Qwen (**63.0**) & ReasonIR (**49.3**) because agent sub-queries are keyword-compressed. |
| **RAMP** (`2026.emnlp-main.1977`, EMNLP 2026) | Multi-retriever QA transfer matrix | BM25 / Dense / Learned Sparse | Retriever-oblivious agents suffer sharp off-diagonal drops; 11-d behavioral probing recovers **96–98%** specialist parity & **91.8%** unseen-retriever transfer. |
| **SearchGym** (`arXiv:2601.14615`, Jan 2026) | Verifiable synthetic KG+corpus → 9 live/real benchmarks | Synthetic index → Real web | Clean, strictly solvable synthetic RL on **Qwen2.5-7B-Base** beats web-trained ASearcher by **+10.6% relative**. |

---

## 3. Candidate First-Principles Motivations (Anti-Patchwork)

Rather than combining existing modules (e.g., "SFT + GRPO + Refiner + Reranker + Summarizer"), the verified 2025–2026 evidence points to **five razor-sharp, falsifiable, single-core-insight research hypotheses** specifically tailored to **7B-scale Search Agents**.

---

### Hypothesis 1: *Epistemic State Irreversibility Drives the 77%–94% "Wasted Tail" at 7B*
- **Empirical Grounding:** **Diagnosing Search Behavior** (`arXiv:2608.01913`) proves 77%–94% of search turns add zero new evidence and accuracy tracks cumulative recall ($r \approx 0.99$) rather than context size ($r \approx 0.16$). **Why Retrying Fails** (`arXiv:2605.08563`) proves failed tool attempts retained in context mathematically contaminate subsequent retries. Meanwhile, **Multi-Agent Memory Inconsistency** (`arXiv:2611.22245`) proves lossy summarization silently erases factual conflicts.
- **Core Structural Flaw:** Current 7B search agents operate on an **append-only text trajectory** where zero-yield searches and noisy snippets permanently pollute the working state $s_t$. Existing fixes either keep all noise (ReAct) or compress destructively (ReSum / FoldGRPO).
- **Falsifiable Research Question:** *Does making search state transitions **information-gain-gated / non-monotonically editable** (explicitly rolling back or quarantining zero-yield/dead-end retrieval turns into compact negative search constraints while preserving raw verbatim evidence spans only for novel, entailment-bearing snippets) eliminate the wasted tail and close the 7B-to-32B horizon gap without any external summarizer model?*
- **Clean Diagnostic Test:** Measure (a) pairwise query IoU after a failed turn with vs. without context rollback on 7B Qwen/Llama on BrowseComp-Plus, and (b) accuracy-vs-turn curve past $K=10$ turns.

---

### Hypothesis 2: *Query-Retriever Co-Adaptation via Online Retriever Inference (Solving Retriever-Obliviousness Without Offline Probing)*
- **Empirical Grounding:** **BrowseComp-Plus** (`arXiv:2508.06600`) and **SAGE** (`arXiv:2602.05975`) reveal a striking contradiction: agents fail on BM25 when they over-rely on semantic drift, yet fail on dense retrievers (by 18–32 EM!) when they emit compressed keyword queries. **RAMP** (`2026.emnlp-main.1977`) confirms severe off-diagonal drops across retrievers, but requires *offline behavioral probing* + an auxiliary encoder/projector per backend.
- **Core Structural Flaw:** Training a 7B search policy against a **single stationary retriever** $R_{\text{train}}$ entangles *epistemic intent* ("what fact do I need?") with *backend-specific query syntax* ("how does E5/BM25/Google rank strings?"). The 7B agent never learns to read retrieval feedback as a diagnostic signal about the backend itself.
- **Falsifiable Research Question:** *If a 7B search agent is trained purely via **in-episode retriever domain randomization** (randomly sampling lexical BM25, dense embedding, and noisy/truncated web-like retrievers per training episode—all locally at zero API cost—with NO architectural changes or offline probing), does it acquire emergent **in-context retriever adaptation**: detecting backend geometry from turn-1 snippet overlap/relevance and shifting query syntax (keyword anchors vs. natural-language hypotheses) on turn 2+?*
- **Clean Diagnostic Test:** Evaluate the full cross-retriever transfer matrix (BM25, E5, Qwen3-Embedding, live Google/Serper) and SAGE short-form vs. open-ended tasks; test whether query length, lexical specificity, and paraphrasing entropy adapt dynamically after turn-1 feedback when the backend is swapped mid-evaluation without telling the agent.

---

### Hypothesis 3: *Information-State & Solvability-Frontier Alignment Eliminates the 7B Synthetic Data Cliff*
- **Empirical Grounding:** **WebSailor-7B** drops to 6.7% on BrowseComp-en (`arXiv:2507.02592`); **ISA-Distill** (`arXiv:2611.01987`) proves privileged teachers penalize valid 7B search steps due to *information-state mismatch*; **Query Recycling** (`arXiv:2606.10709`) proves ~75% of effective batches come from dynamically matching prompts to the evolving policy's non-zero variance zone; **SearchGym** (`arXiv:2601.14615`) shows solvability-verified synthetic corpora beat noisy live-web RL by +10.6% on 7B.
- **Core Structural Flaw:** Frontier data synthesis pipelines define task difficulty *statically* on the question graph (hop count, obfuscation level), ignoring that search difficulty is a **triadic property of (task graph, current 7B parametric boundary, retriever recall)**. At 7B, static hard tasks cause zero-reward starvation while static easy tasks reinforce parametric guessing.
- **Falsifiable Research Question:** *Can a single unified **epistemic-frontier data/environment principle**—generating or selecting multi-hop tasks strictly at the 7B policy's recoverable frontier (unsolvable without search under no-tool rollout, solvable with $\le k$ evidence-bearing hops under the current policy/retriever, with zero privileged-teacher leaps)—allow a 7B model to match or exceed 32B models trained on 10$\times$ larger static obfuscated corpora?*
- **Clean Diagnostic Test:** Hold model size (7B), RL algorithm (standard GRPO/RLOO), and total rollout budget fixed; compare static obfuscated synthesis vs. frontier-aligned solvability-verified tasks on BrowseComp-Plus, GAIA, and 7 standard QA benchmarks, tracking zero-variance group fraction and Retrieval Gap vs. Utilization Gap.

---

### Hypothesis 4: *Decoupling Epistemic Grounding from Parametric Guessing Resolves Both the Utilization Gap and Knowledge-Boundary Calibration*
- **Empirical Grounding:** **Diagnosing Search Behavior** (`arXiv:2608.01913`) finds 36%–48% of errors occur *after* gold evidence is already retrieved (Utilization Gap); **AdaSearch** (`arXiv:2512.16883`), **AKBE** (`arXiv:2605.26952`), and **IKEA** (`arXiv:2505.07596`) show outcome-only RL induces rampant over-searching; **Beyond Reasoning** (`arXiv:2605.07153`) shows RL continuously shifts the parametric boundary; **ECA** (`arXiv:2611.12196`) gets +4.80 EM on 7B by scoring evidence-only answer likelihood; and **Yang et al.** (`arXiv:2510.17431`) show outcome-only search RL misaligns 7B residual-stream representations.
- **Core Structural Flaw:** Binary terminal reward ($R(y, y^*) \in \{0,1\}$) is **epistemically blind**: it equally rewards (a) correct parametric recall without searching, (b) lucky guessing after noisy/irrelevant search turns, and (c) faithfully synthesizing retrieved evidence—while equally penalizing (d) retrieval failure and (e) misreading retrieved gold evidence. Under this confounded signal, a 7B model cannot learn calibrated search behavior or noise robustness.
- **Falsifiable Research Question:** *Does replacing outcome-only reward with a single principled **counterfactual evidence-attribution criterion**—measuring whether the agent's final answer probability shifts strictly due to retrieved evidence vs. parametric prior (rewarding direct no-search answers when parametric prior suffices, and rewarding search trajectories ONLY when retrieved evidence causally supports the answer, rather than lucky guesses over distractors)—simultaneously improve (i) search efficiency (AdaSearch F1), (ii) distractor/conflict robustness (ConflictRAG / BrowseComp-Plus hard negatives), and (iii) instruction alignment?*
- **Clean Diagnostic Test:** Evaluate under controlled distractor/contradictory snippet injection (adversarial/conflicting passages) and measure: (1) search precision/recall F1 on knowledge-boundary splits, (2) Utilization Gap when gold passages are accompanied by 3–10 hard negatives, and (3) answer faithfulness under counterfactual snippet perturbation.

---

### Hypothesis 5: *Thought-to-Query Constraint Erosion Is the Root Cause of 7B Multi-Hop Drift*
- **Empirical Grounding:** **QREF** (`arXiv:2610.21512`) proves that dropping discriminative constraints already established in `<think>` when generating `<search>` is a primary failure mode, and fixing *only* query-reasoning alignment boosts WebSailor Pass@1 by +33.55% relative without changing the reasoning policy. **Plan Before Search** (`arXiv:2605.28354`) confirms reactive 3B–7B models suffer severe query drift across hops, and **PSA** (`arXiv:2610.06689`) shows pure text loops lose candidate constraints across turns.
- **Core Structural Flaw:** In 7B models, **reasoning-to-query projection is lossy**: multi-hop constraints inferred in natural-language chain-of-thought decay across turns and fail to bind into executable search queries, causing lexical fixation (paraphrasing failed turn-1 queries instead of projecting newly discovered constraints or pivoting dropped attributes).
- **Falsifiable Research Question:** *Can a 7B search agent eliminate thought-to-query constraint erosion intrinsically—without a separate QREF refiner model—by training with a minimal **constraint-preservation / contrastive-query objective** (requiring every new `<search>` query to preserve active unresolved constraints while maximizing retrieval divergence from prior failed queries in the same trajectory)?*
- **Clean Diagnostic Test:** Audit constraint retention rate (fraction of entity/temporal/attribute constraints stated in `<think>` that appear in `<search>`), intra-trajectory query IoU, and BrowseComp-Plus / HotpotQA / MuSiQue Retrieval Gap before vs. after training.

---

## 4. Verified Bibliography (54 Papers, 2024–2026)

Every entry below was verified directly via search retrieval for exact title, date/venue, and identifier.

### A. Data & Task Synthesis, Training Paradigms & Environment Simulation (24 Papers)
1. **WebWalker**: *WebWalker: Benchmarking LLMs in Web Traversal* (Jan 2025, ACL 2025 / `arXiv:2501.07572`) — https://arxiv.org/abs/2501.07572
2. **R1-Searcher**: *R1-Searcher: Incentivizing the Search Capability in LLMs via Reinforcement Learning* (Mar 2025, `arXiv:2503.05592`) — https://arxiv.org/abs/2503.05592
3. **Search-R1**: *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning* (Mar 2025, COLM 2025 / `arXiv:2503.09516`) — https://arxiv.org/abs/2503.09516
4. **ReSearch**: *ReSearch: Learning to Reason with Search for LLMs via Reinforcement Learning* (Mar 2025, `arXiv:2503.19470`) — https://arxiv.org/abs/2503.19470
5. **DeepResearcher**: *DeepResearcher: Scaling Deep Research via Reinforcement Learning in Real-world Environments* (Apr 2025, EMNLP 2025 / `arXiv:2504.03160`) — https://arxiv.org/abs/2504.03160
6. **WebThinker**: *WebThinker: Empowering Large Reasoning Models with Deep Research Capability* (Apr 2025, NeurIPS 2025 / `arXiv:2504.21776`) — https://arxiv.org/abs/2504.21776
7. **ZeroSearch**: *ZeroSearch: Incentivize the Search Capability of LLMs without Searching* (May 2025, `arXiv:2505.04588`) — https://arxiv.org/abs/2505.04588
8. **SimpleDeepSearcher**: *SimpleDeepSearcher: Deep Information Seeking via Web-Powered Reasoning Trajectory Synthesis* (May 2025, `arXiv:2505.16834`) — https://arxiv.org/abs/2505.16834
9. **R1-Searcher++**: *R1-Searcher++: Incentivizing the Dynamic Knowledge Acquisition of LLMs via Reinforcement Learning* (May 2025, `arXiv:2505.17005`) — https://arxiv.org/abs/2505.17005
10. **WebDancer**: *WebDancer: Towards Autonomous Information Seeking Agency* (May 2025, `arXiv:2505.22648`) — https://arxiv.org/abs/2505.22648
11. **TaskCraft**: *TaskCraft: Automated Generation of Agentic Tasks* (Jun 2025, ICLR 2026 / `arXiv:2506.10055`) — https://arxiv.org/abs/2506.10055
12. **WebSailor**: *WebSailor: Navigating Super-human Reasoning for Web Agent* (Jul 2025, `arXiv:2507.02592`) — https://arxiv.org/abs/2507.02592
13. **WebShaper**: *WebShaper: Agentically Data Synthesizing via Information-Seeking Formalization* (Jul 2025, `arXiv:2507.15061`) — https://arxiv.org/abs/2507.15061
14. **ASearcher**: *Beyond Ten Turns: Unlocking Long-Horizon Agentic Search with Large-Scale Asynchronous RL* (Aug 2025, `arXiv:2508.07976`) — https://arxiv.org/abs/2508.07976
15. **InfoSeek**: *Open Data Synthesis For Deep Research* (Sep 2025, ICLR 2026 / `arXiv:2509.00375`) — https://arxiv.org/abs/2509.00375
16. **DeepDive**: *DeepDive: Advancing Deep Search Agents with Knowledge Graphs and Multi-Turn RL* (Sep 2025, `arXiv:2509.10446`) — https://arxiv.org/abs/2509.10446
17. **WebSailor-V2**: *WebSailor-V2: Bridging the Chasm to Proprietary Agents via Synthetic Data and Scalable Reinforcement Learning* (Sep 2025, `arXiv:2509.13305`) — https://arxiv.org/abs/2509.13305
18. **PokeeResearch**: *PokeeResearch: Effective Deep Research via Reinforcement Learning from AI Feedback and Robust Reasoning Scaffold* / *Rethinking the Design of Reinforcement Learning-Based Deep Research Agents* (Oct 2025 / rev. Feb 2026, `arXiv:2510.15862`) — https://arxiv.org/abs/2510.15862
19. **Tongyi DeepResearch**: *Tongyi DeepResearch Technical Report* (Oct 2025, `arXiv:2510.24701`) — https://arxiv.org/abs/2510.24701
20. **MiroThinker**: *MiroThinker: Pushing the Performance Boundaries of Open-Source Research Agents via Model, Context, and Interactive Scaling* (Nov 2025, `arXiv:2511.11793`) — https://arxiv.org/abs/2511.11793
21. **SearchGym**: *SearchGym: Bootstrapping Real-World Search Agents via Cost-Effective and High-Fidelity Environment Simulation* (Jan 2026, `arXiv:2601.14615`) — https://arxiv.org/abs/2601.14615
22. **Query Recycling**: *Effective Reinforcement Learning for Agentic Search by Recycling Zero-Variance Queries During Training* (Jun 2026, `arXiv:2606.10709`) — https://arxiv.org/abs/2606.10709
23. **SearchArt**: *SearchArt: Training Long-Horizon Search Agent with Scalable Synthetic and Verified Tasks* (Jul 2026, `arXiv:2607.24850`) — https://arxiv.org/abs/2607.24850
24. **ISA-Distill**: *Same Trajectory, Different Knowledge: Information-State-Aware On-Policy Distillation for Search Agents* (Nov 2026, `arXiv:2611.01987`) — https://arxiv.org/abs/2611.01987

### B. Parametric Knowledge & Search Calibration (5 Papers)
25. **IKEA**: *Reinforced Internal-External Knowledge Synergistic Reasoning for Efficient Adaptive Search Agent* (May 2025, `arXiv:2505.07596`) — https://arxiv.org/abs/2505.07596
26. **RL Traversal of Parametric Knowledge**: *Reinforcement Learning Improves Traversal of Parametric Knowledge in LLMs* (Nov 2025, `arXiv:2511.05933`) — https://arxiv.org/abs/2511.05933
27. **AdaSearch**: *AdaSearch: Balancing Parametric Knowledge and Search in Large Language Models via Reinforcement Learning* (Dec 2025, EMNLP 2026 / `arXiv:2512.16883`) — https://arxiv.org/abs/2512.16883
28. **Beyond Reasoning**: *Beyond Reasoning: Reinforcement Learning Unlocks Parametric Knowledge in LLMs* (May 2026, `arXiv:2605.07153`) — https://arxiv.org/abs/2605.07153
29. **AKBE**: *Efficient Agentic Reinforcement Learning with On-Policy Intrinsic Knowledge Boundary Enhancement* (May 2026, EMNLP 2026 / `arXiv:2605.26952`) — https://arxiv.org/abs/2605.26952

### C. Query Formulation, Planning & Behavioral Error Diagnostics (8 Papers)
30. **ExpandSearch**: *Beyond the limitation of a single query: Train your LLM for query expansion with Reinforcement Learning* (Oct 2025, `arXiv:2510.10009`) — https://arxiv.org/abs/2510.10009
31. **DEFT**: *How Far Are We from Genuinely Useful Deep Research Agents?* (Dec 2025, `arXiv:2512.01948`) — https://arxiv.org/abs/2512.01948
32. **LLD / GRPO Collapse**: *On Group Relative Policy Optimization Collapse in Agent Search: The Lazy Likelihood-Displacement* (Dec 2025, `arXiv:2512.04220`) — https://arxiv.org/abs/2512.04220
33. **Plan Before Search**: *Plan Before Search: Search Agents Need Plan* (May 2026, `arXiv:2605.28354`) — https://arxiv.org/abs/2605.28354
34. **TELBench & DRIFT**: *Where Do Deep-Research Agents Go Wrong? Span-Level Error Localization in Agent Trajectories* (Jun 2026, `arXiv:2606.02060`) — https://arxiv.org/abs/2606.02060
35. **Diagnosing Search Behavior**: *Diagnosing Search Behavior and Failure Modes in Long-Horizon Search Agents* (Aug 2026, `arXiv:2608.01913`) — https://arxiv.org/abs/2608.01913
36. **PSA**: *Programmatic Search Agents: Extending Agentic Search Beyond Query Reformulation* (Oct 2026, `arXiv:2610.06689`) — https://arxiv.org/abs/2610.06689
37. **QREF**: *QREF: Improving DeepSearch Agents by Aligning Search with Reasoning via Query Refinement and Evidence Filtering* (Oct 2026, `arXiv:2610.21512`) — https://arxiv.org/abs/2610.21512

### D. Evidence Synthesis, Noise, Conflicts, Alignment & Credit Assignment (4 Papers)
38. **RL Search Misaligns IT**: *Agentic Reinforcement Learning for Search Misaligns Instruction-Tuning* (Oct 2025, EMNLP 2026 / `arXiv:2510.17431`) — https://arxiv.org/abs/2510.17431
39. **ConflictRAG**: *ConflictRAG: Detecting and Resolving Knowledge Conflicts in Retrieval Augmented Generation* (May 2026, `arXiv:2605.17301`) — https://arxiv.org/abs/2605.17301
40. **ECA**: *Evidence-Based Credit Assignment for Search-Augmented Language Models* (Nov 2026, `arXiv:2611.12196`) — https://arxiv.org/abs/2611.12196
41. **Multi-Agent Memory Inconsistency**: *Multi-Agent Memory Inconsistency: Where Factual Conflicts Disappear in LLM Agents* (Nov 2026, `arXiv:2611.22245`) — https://arxiv.org/abs/2611.22245

### E. Context Pollution, Folding & Long-Horizon Memory Management (6 Papers)
42. **MemAgent**: *MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent* (Jul 2025, ICLR 2026 Oral / `arXiv:2507.02259`) — https://arxiv.org/abs/2507.02259
43. **ReSum**: *ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization* (Sep 2025, `arXiv:2509.13313`) — https://arxiv.org/abs/2509.13313
44. **Context-Folding**: *Scaling Long-Horizon LLM Agent via Context-Folding* (Oct 2025, `arXiv:2510.11967`) — https://arxiv.org/abs/2510.11967
45. **InfoSeeker**: *InfoSeeker: A Scalable Hierarchical Parallel Agent Framework for Web Information Seeking* (Apr 2026, `arXiv:2604.02971`) — https://arxiv.org/abs/2604.02971
46. **Why Retrying Fails**: *Why Retrying Fails: Context Contamination in LLM Agent Pipelines* (May 2026, `arXiv:2605.08563`) — https://arxiv.org/abs/2605.08563
47. **ReFold**: *ReFold: Training-Free Reversible Inter-Turn Context Folding for Long-Horizon Agents* (Oct 2026, `arXiv:2610.07863`) — https://arxiv.org/abs/2610.07863

### F. Evaluation Benchmarks & Retriever / Distribution Shift (7 Papers)
48. **FRAMES**: *Fact, Fetch, and Reason: A Unified Evaluation of Retrieval-Augmented Generation* (Sep 2024, `arXiv:2409.12941`) — https://arxiv.org/abs/2409.12941
49. **SimpleQA**: *Measuring short-form factuality in large language models* (Nov 2024, `arXiv:2411.04368`) — https://arxiv.org/abs/2411.04368
50. **BrowseComp**: *BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents* (Apr 2025, `arXiv:2504.12516`) — https://arxiv.org/abs/2504.12516
51. **BrowseComp-Plus**: *BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent* (Aug 2025, ACL 2026 / `arXiv:2508.06600`) — https://arxiv.org/abs/2508.06600
52. **OSPO**: *Owen-Shapley Policy Optimization: A Principled RL Algorithm for Generative Search LLMs* (Jan 2026, `arXiv:2601.08403`) — https://arxiv.org/abs/2601.08403
53. **SAGE**: *SAGE: Benchmarking and Improving Retrieval for Deep Research Agents* (Feb 2026, `arXiv:2602.05975`) — https://arxiv.org/abs/2602.05975
54. **RAMP**: *RAMP: Adapting One Agent to Multiple Retrievers via Behavioral Probing* (Oct 2026, EMNLP 2026, `2026.emnlp-main.1977`) — https://aclanthology.org/2026.emnlp-main.1977/
