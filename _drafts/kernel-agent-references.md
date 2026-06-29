---
title: Kernel Agent — References & Reading Dump
description: Working scratchpad of links related to the "State of Kernel Agents" master post. Not published; this is a curated dump to triage into sub-posts.
---

# Kernel Agent — References & Reading Dump

> Working file. Drop links here freely; we'll triage into the master post's "Representative Works" table and into individual sub-posts.
>
> Convention per entry: title + url, then `**What it is:**`, `**Distinctive contribution:**`, optional `**Notes:**`.
>
> ✅ As of 2026-05-23, all entries in §0–§5 have been fetched by sub-agent and summaries written from the actual page content (or, where the page wasn't fetchable, that limitation is flagged in Notes). The "scratch" and "TODO" markers below are the remaining gaps.

---

## 0. Meta — design guide for figures in this series

How we make SVG / Excalidraw figures across the master post and sub-posts. Lean on Tufte; ink that doesn't carry information gets cut.

- **[Tufte data-viz Claude Code skill (aparente gist)](https://gist.github.com/aparente/e48c353755958621b3c0004593105a90)** — SKILL.md codifying Tufte principles as an AI design rubric.
  - **What it is:** A Claude Code skill file operationalizing graphical integrity (Lie Factor), data-ink maximization, chartjunk removal, small multiples, sparklines, and layering, with a checklist "Tufte test" for critiquing and generating charts. Guidance: start minimal, every element must earn its ink.
  - **Distinctive contribution:** Not a kernel-agent reference — the cross-cutting figure-design rubric the series applies to every plot.
  - **Notes:** Skill, not a paper; cite when justifying figure choices, not kernel claims.

---

## 1. Benchmarks (the eval substrate)

- **[KernelBench — Stanford blog](https://scalingintelligence.stanford.edu/blogs/kernelbench/)** — Framing post for the GPU-kernel-generation benchmark that kicked off the genre.
  - **What it is:** A Scaling Intelligence Lab post introducing KernelBench, a 250-task suite asking LLMs to replace PyTorch ops with faster GPU kernels. Motivates the work via energy cost, fair architectural comparison, and the kernel-writing bottleneck.
  - **Distinctive contribution:** Reader-facing framing of why kernel generation matters ("Big O is not all you need") rather than methodology.

- **[KernelBench — arxiv 2502.10517](https://arxiv.org/abs/2502.10517)** — Methodology paper defining the benchmark and the `fast_p` metric.
  - **What it is:** Formalizes 250 PyTorch workloads across difficulty levels and evaluates frontier LLMs with iterative execution feedback. Introduces `fast_p`: fraction of generated kernels that are correct and beat baseline by a tunable speedup threshold p.
  - **Distinctive contribution:** Defines `fast_p` and reports frontier models match PyTorch in <20% of cases.

- **[KernelBench — repo](https://github.com/ScalingIntelligence/KernelBench)** — Reference code, prompts, and eval harness for the benchmark.
  - **What it is:** Official repo providing the four-level task set (L1 ops, L2 fusions, L3 architectures, L4 HuggingFace), generation scripts, correctness/speedup eval, and the `fast_p` metric.
  - **Distinctive contribution:** Multi-backend prompt templates spanning CUDA, Triton, HIP, CuTe, TileLang, and ThunderKittens on NVIDIA and AMD.

- **[kernelbench.com (community v3 / v-hard)](https://kernelbench.com/)** — Community leaderboard variant by Elliot Arledge with harder problems.
  - **What it is:** Leaderboard-style site running frontier models on GPU kernel problems across RTX 3090, H100, and Blackwell SM120. v3 (Feb 2026) covers 43–58 problems per GPU across 10 models; "Hard" (Apr 2026) uses 9 hand-designed problems.
  - **Distinctive contribution:** Uses `peak_fraction` (percentage of hardware ceiling achieved) instead of speedup ratios, grounding scores in physical limits.

- **[KernelBenchX — arxiv 2605.04956](https://arxiv.org/html/2605.04956v1)** — Hardened evaluation protocol with 15-category taxonomy and hardware-efficiency metrics.
  - **What it is:** Extends KernelBench with a two-stage correctness protocol that rejects chance-passing outputs, a 15-category task taxonomy (including quantization/multi-precision variants), and 176 tasks. Evaluates five methods across six NVIDIA GPUs using IOU and MFU normalized to peak.
  - **Distinctive contribution:** **Empirical finding worth surfacing in the master post:** task structure explains ~3× more correctness variance than method choice, and iterative refinement *repairs* but does not *optimize*.

- **[TritonBench overview](https://www.emergentmind.com/topics/tritonbench)** — Triton-specific kernel benchmark emphasizing production-grade primitives.
  - **What it is:** A 350-task suite for Triton kernel generation split into TritonBench-G (184 GitHub-sourced production kernels like FlashAttention and fused ops) and TritonBench-T (166 PyTorch-aligned synthesized tasks). Measures Call Accuracy, Execution Accuracy, throughput, and hardware utilization.
  - **Distinctive contribution:** Higher-complexity, production-level Triton primitives vs KernelBench's broader PyTorch-replacement scope.

- **[TritonGym (OpenReview PDF)](https://openreview.net/pdf/d10207df0c7a89ce4dc13061fa6ae976171583dd.pdf)** — Standardized harness for Triton coding *agents*, not single-shot generation.
  - **What it is:** A benchmark and orchestration framework for agentic LLM workflows on Triton code generation, covering maintained operators, community samples, OOD tasks, and DSL extensions. Exposes tools via a function-call API so workflow design and model capability can be measured separately.
  - **Distinctive contribution:** Focuses on tool use and iterative feedback rather than isolated generation, enabling apples-to-apples *agent* comparisons.

- **[MultiKernelBench — arxiv 2507.17773](https://arxiv.org/html/2507.17773v2)** — Cross-accelerator extension covering NVIDIA, Huawei, and Google hardware.
  - **What it is:** A 285-task benchmark across 14 functional categories spanning NVIDIA GPUs (CUDA), Huawei NPUs (AscendC), and Google TPUs (Pallas). Replaces KernelBench's three-level difficulty split with semantic categories and adds Broadcast, Resize, and Optimizer coverage.
  - **Distinctive contribution:** Modular backend abstraction enabling new accelerators without touching the eval core, plus Compilation@k and SpeedUp metrics.

- **[Red Hat: reproducible Triton kernel benchmark across vendors](https://next.redhat.com/2026/02/12/from-hand-tuned-to-generated-a-reproducible-triton-gpu-kernel-benchmark-across-different-vendors/)** — Reproducible bf16 Triton study across vendors.
  - **What it is:** Benchmarks MatMul, LayerNorm, and GEMM+GELU in bf16 across two consumer and two data-center GPUs from different vendors, using TritonBench with 25 warmup + 100 timed iterations. Compares hand-written Triton, TorchInductor, Helion, KernelLLM, and Makora Generate.
  - **Distinctive contribution:** Cross-vendor reproducibility with full prompts and JSON outputs published; finds TorchInductor most reliable across vendors.

- **BackendBench** — *(referenced in TritonBench writeups for training-convergence testing; canonical link still TBD — sub-agent didn't surface one.)*

---

## 2. Systems & papers (the agents themselves)

### Industrial / lab-scale

- **[Meta KernelAgent / KernelFalcon](https://github.com/meta-pytorch/KernelAgent)** *(blog: [KernelFalcon on pytorch.org](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/))* — Multi-stage deep-agent pipeline lowering PyTorch to verified Triton; 100% on KernelBench.
  - **What it is:** Open-source Meta-PyTorch project that synthesizes Triton kernels from PyTorch programs through a static-analysis router, LLM refactoring, parallel kernel workers, strict execution verification, and an NCU-profiled optimization loop. Branded **KernelFalcon** in the PyTorch blog; the codebase is the `meta-pytorch/KernelAgent` repo. Supports NVIDIA CUDA and Intel XPU.
  - **Distinctive contribution:** "Structure the problem, don't prompt harder" — a deterministic, non-LLM Python control plane wrapping specialist agents (Fuser → Extractor → Dispatcher+Kernel → Composer) with explicit lifecycles, templates, execution-verified early termination, and an NCU roofline loop for diagnosis.
  - **Notes:** **KernelAgent (repo) and KernelFalcon (blog) are the same system** under different names — important not to double-count.

- **[KernelEvolve — Engineering at Meta blog](https://engineering.fb.com/2026/04/02/developer-tools/kernelevolve-how-metas-ranking-engineer-agent-optimizes-ai-infrastructure/)** — Production agent generating kernels across NVIDIA, AMD, and MTIA.
  - **What it is:** Tree-search agent that generates hundreds of candidate kernels, profiles each, and feeds diagnostics back to the LLM. Targets the explosion of hardware-by-model-by-operator combinations across Meta's heterogeneous fleet.
  - **Distinctive contribution:** Retrieval-augmented knowledge base injects platform-specific docs at runtime, enabling kernels for proprietary hardware (MTIA) without retraining the LLM.
  - **Notes:** Distinct system from KernelAgent/KernelFalcon. Reports 60% inference gain on Andromeda ads model and 25% MTIA training improvement.

- **[KernelEvolve — arxiv 2512.23236](https://arxiv.org/html/2512.23236v1)** — Graph-search kernel agent with context-aware prompting and cross-platform synthesis.
  - **What it is:** Research paper detailing KernelEvolve's graph-based search (greedy, MCTS, evolutionary), a unified context-aware operator replacing static Draft/Debug/Improve prompts, two-stage retrieval sub-agents, and a multi-level profiling pipeline (Torch Profiler, Triton Proton, Meta's MPP) deployed in production.
  - **Distinctive contribution:** A single universal operator whose prompting is dynamically conditioned on runtime profiling artifacts, replacing prior agents' fixed operator-specific templates.
  - **Notes:** Reports 1.25–17× speedups across LLM, preprocessing, recsys, and MTIA workloads; 100% on KernelBench and 480 operator-platform configs.

- **[ByteDance CUDA Agent — project page](https://cuda-agent.github.io/)** — Agentic RL platform for CUDA kernel synthesis, demo-focused framing.
  - **What it is:** Project page presenting CUDA Agent, an RL system that learns to write CUDA kernels through iterative compile/profile feedback. Showcases the CUDA-Agent-Ops-6K dataset, demo speedups, and headline KernelBench results.
  - **Distinctive contribution:** Public release of both a 6K synthetic kernel-task dataset and a "protected verify/profile" environment designed to resist reward hacking.
  - **Notes:** Headline claims (98.8% correctness, 2.11× vs torch.compile, beating Claude Opus / Gemini 3 Pro) are marketing-flavored — check against the paper's actual eval splits.

- **[ByteDance CUDA Agent — paper PDF (arxiv 2602.24286)](https://arxiv.org/pdf/2602.24286)** — Methodology paper on large-scale agentic RL for CUDA generation.
  - **What it is:** Feb-2026 arxiv paper detailing the three-component recipe: synthetic data pipeline, skill-augmented dev environment with automated verify/profile, and staged RL (warm-up + rejection FT + critic pretraining) stable over 150+ turns. Targets H100 KernelBench.
  - **Distinctive contribution:** First system to *train* (not just prompt) an agent end-to-end for long-horizon CUDA synthesis, with reward-hacking mitigations baked into the env.
  - **Notes:** Claims 100% / 100% / 92% faster-rate vs torch.compile on KernelBench L1/L2/L3 — L1/L2 perfection deserves scrutiny.

- **[ByteDance CUDA Agent — HuggingFace Papers](https://huggingface.co/papers/2602.24286)** — Community aggregation page for the CUDA Agent paper.
  - **What it is:** HF Papers landing page mirroring the arxiv abstract and linking the CUDA-Agent-Ops-6K dataset and project page. Serves as the discoverability/discussion hub.
  - **Distinctive contribution:** Aggregates artifacts (dataset, project page, paper) into one HF-native entry point with community upvotes / comments.
  - **Notes:** WebFetch returned mostly abstract/header; no substantive community comments or reward-hacking critiques visible in the preview.

- **[AMD GEAK-Triton v2 (ROCm blog)](https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html)** — Two-agent Triton kernel family for AMD Instinct GPUs.
  - **What it is:** AMD blog introducing GEAK-OptimAgentv2 (instruction-to-Triton, multi-offspring evolution + LLM evaluator + rocprof-compute feedback) and GEAK-OpenEvolve (Triton-to-Triton MAP-Elites quality-diversity search over nine feature dims). Tested with Claude Sonnet on MI300 / MI325X.
  - **Distinctive contribution:** Hardware-aware profiler-analyzer loop that translates raw rocprof metrics into LLM-actionable guidance, plus MAP-Elites diversity archive.
  - **Notes:** 7.02× speedup on ROCm-bench is large; baseline definition matters. Vendor blog — expect favorable framing.

- **[AMD GEAK paper — arxiv 2507.23194](https://arxiv.org/pdf/2507.23194)** — Original GEAK Triton agent paper with GEAK-eval benchmark.
  - **What it is:** Jul-2025 arxiv paper introducing GEAK, the v1 reflective LLM agent that iteratively refines Triton kernels using compile and performance feedback. Releases GEAK-eval, a Triton-focused benchmark across multiple computational patterns and GPU architectures.
  - **Distinctive contribution:** First public Triton-specific agent + eval suite targeting AMD GPUs, establishing the baseline that v2's blog extends.
  - **Notes:** WebFetch returned generic descriptors without concrete speedup numbers; specifics live in the full PDF tables.

- **[Sakana AI CUDA Engineer — announcement (X)](https://x.com/SakanaAILabs/status/1892385766510338559)** — Sakana announces 10–100× kernel speedups, kicking off the controversy.
  - **What it is:** Original launch post from Sakana AI Labs hyping the "AI CUDA Engineer" agent and a dataset of 17,000+ generated kernels. Anchors the headline numbers that critics later dismantled.
  - **Distinctive contribution:** The unfiltered initial hype artifact — the claim every subsequent critique is responding to.
  - **Notes:** X.com returned HTTP 402 via WebFetch; summary inferred from secondary coverage. See §5 for the postmortem cluster.

- **[RightNow AI AutoKernel (MarkTechPost)](https://www.marktechpost.com/2026/04/06/rightnow-ai-releases-autokernel-an-open-source-framework-that-applies-an-autonomous-agent-loop-to-gpu-kernel-optimization-for-arbitrary-pytorch-models/)** — Overnight agent loop that optimizes arbitrary PyTorch models' hot kernels.
  - **What it is:** Open-source framework where an LLM agent edits a single `kernel.py` inside a fixed write-benchmark-keep/revert harness (~90 s/iter, 300–400 experiments per 10 h run). Uses `torch.profiler` + Amdahl prioritization to target hot kernels in real PyTorch models, guided by a 909-line instruction doc with six optimization tiers.
  - **Distinctive contribution:** End-to-end loop on *arbitrary* PyTorch models (not just kernel benchmarks), with explicit Amdahl-based target selection.
  - **Notes:** H100 claims (5.29× RMSNorm, 2.82× softmax vs eager) are vs eager — weak baseline; beat torch.compile on 12/16 configs, the more meaningful number.

### Academic / smaller-scale agents

- **[Astra — arxiv 2509.07506](https://arxiv.org/pdf/2509.07506)** — Specialist agents iteratively analyze, optimize, validate, and orchestrate CUDA kernels.
  - **What it is:** Multi-agent CUDA optimization system decomposing the work across Analyzer, Optimizer, Validator, and Orchestrator agents. The Orchestrator drives a sequential feedback loop where each agent's output conditions the next, targeting matmul, attention, reductions, and memory-bound kernels.
  - **Distinctive contribution:** Role specialization is *functional* (analyze → propose → validate) with an explicit orchestrator deciding which agent to invoke next, rather than a flat ensemble.

- **[STARK — arxiv 2510.16996](https://arxiv.org/pdf/2510.16996)** — Plan / Code / Debug agents share a search tree with grounded instruction anchors.
  - **What it is:** Three-agent CUDA kernel system evaluated on KernelBench, reporting up to 16× speedups. A high-temperature Plan agent emits `<<<IMPROVE BEGIN/END>>>` anchors marking code regions; low-temperature Code and Debug agents act only within those anchors.
  - **Distinctive contribution:** Grounded instruction tags localize edits, and an epsilon-greedy search tree gives each role a dynamic context window (global tops for planner, sibling scaffolds for coder/debugger).

- **[DRTriton — arxiv 2603.21465](https://arxiv.org/pdf/2603.21465)** — Synthetic-data curriculum RL trains a 7B model to beat frontier LLMs on Triton.
  - **What it is:** Pipeline that generates large-scale synthetic PyTorch→Triton training data and applies curriculum reinforcement learning rewarded by hardware performance. The resulting 7B model produces speedups on 92% of benchmark tasks.
  - **Distinctive contribution:** Treats data scarcity as the core bottleneck and solves it with synthetic kernel corpora plus difficulty-staged RL, rather than agentic search at inference time.

- **[AutoTriton — arxiv 2507.05687](https://arxiv.org/abs/2507.05687)** — First Triton-dedicated RL model; an 8B matches Claude-4-Sonnet and DeepSeek-R1.
  - **What it is:** Three-stage pipeline (data collection, SFT, RL) producing an 8B model specialized for Triton kernel generation. Evaluated across five TritonBench and KernelBench channels, it reaches parity with Claude-4-Sonnet and DeepSeek-R1-0528.
  - **Distinctive contribution:** First model explicitly trained end-to-end (SFT then RL) for the *Triton* language, with ablations isolating each module's contribution.

- **[CUDA-L1 — arxiv 2507.14111](https://arxiv.org/abs/2507.14111)** — Contrastive RL on A100 yields 3.12× mean KernelBench speedup that transfers across GPUs.
  - **What it is:** Contrastive RL framework for CUDA kernel optimization trained on A100, evaluated on all 250 KernelBench kernels. Reports 3.12× mean / 1.42× median speedup vs default, 2.77× over torch.compile, and 7.72× over cuDNN.
  - **Distinctive contribution:** Contrastive RL formulation plus demonstrated cross-architecture portability (17.8× on H100, 19.0× on RTX 3090) despite training only on A100. *Project page: deepreinforce-ai.github.io/cudal1_blog.*

- **[ConCuR — arxiv 2510.07356](https://arxiv.org/abs/2510.07356)** — Curated short-reasoning data + LoRA on QwQ-32B beats GPT-4 and Claude-4-Sonnet.
  - **What it is:** Data-curation method selecting training samples by reasoning *conciseness*, achieved speedup, and task diversity. LoRA fine-tuning QwQ-32B on the ConCuR dataset produces KernelCoder, beating prior kernel models and frontier LLMs (GPT-4, DeepSeek-V3.1-Think, Claude-4-Sonnet).
  - **Distinctive contribution:** Argues conciseness of reasoning traces is itself a training-data axis, beating test-time scaling approaches via better SFT data rather than longer inference.

- **[TritonForge — arxiv 2512.09196](https://arxiv.org/abs/2512.09196)** — Profiler-in-the-loop agents (Test Gen, Optimizer, Fault Remediation) for Triton.
  - **What it is:** Modular, model-agnostic agent framework integrating Nsight Compute profiling with LLM-driven code transformation. Composed of a Test Generator, Kernel Optimizer, and Fault-Aware Remediation Agent; averages 3.2 rounds, 22 min, and $1.20 per kernel with up to 5× speedup.
  - **Distinctive contribution:** Hardware profiler output (Nsight Compute) is fed back into the optimization loop, and a *dedicated remediation agent* handles compile/runtime faults separately from optimization. *Repo: github.com/RLsys-Foundation/TritonForge.*

### Surveys / meta

- **[awesome-LLM-driven-kernel-generation (flagos-ai)](https://github.com/flagos-ai/awesome-LLM-driven-kernel-generation)** — Curated index of LLM and agent kernel-generation research.
  - **What it is:** Companion awesome-list to the survey below, organized into LLM4Kernel (SFT, RL), Agent4Kernel (learning, memory, profiling, multi-agent orchestration), Datasets, and Benchmarks. Covers material from 2007 through 2026.
  - **Distinctive contribution:** Splits LLM4Kernel (model-training) from Agent4Kernel (inference-time orchestration) as the *top-level* axis — makes the training-vs-agent distinction navigable.

- **[Towards Automated Kernel Generation in the Era of LLMs — arxiv 2601.15727](https://arxiv.org/pdf/2601.15727)** — Survey mapping LLM and agent approaches to kernel synthesis across accelerators.
  - **What it is:** Survey covering NVIDIA GPUs, AMD, Huawei Ascend, and NPUs, spanning CUDA, Triton, OpenCL, and vendor DSLs. Organized by method (code generation, RAG, agentic), target platform, evaluation methodology, and integration patterns.
  - **Distinctive contribution:** Cross-vendor scope — explicitly treats kernel generation as a problem beyond NVIDIA/CUDA, taxonomizing approaches by accelerator family.

---

## 3. Blog posts worth reading

- **[Surprisingly Fast AI-Generated Kernels — Stanford CRFM (canonical)](https://crfm.stanford.edu/2025/05/28/fast-kernels.html)** — LLM-generated CUDA matching or beating PyTorch on L40S.
  - **What it is:** Anne Ouyang, Azalia Mirhoseini, and Percy Liang use a test-time loop that has o3 / Gemini 2.5 Pro reason about optimization *ideas* and then branch-search across diverse implementations. Reported FP32 results: Conv2D 179.9%, LayerNorm 484.4%, Softmax 111.8% of `torch.nn` baselines.
  - **Distinctive contribution:** Canonical original post — full method writeup with code appendix and the headline kernel-by-kernel numbers. *Inflection-point post in many people's heads.*

- **[Surprisingly Fast AI-Generated Kernels — Scaling Intelligence mirror](https://scalingintelligence.stanford.edu/blogs/fastkernels/)** — Scaling Intelligence Lab version of the same CRFM result.
  - **What it is:** Same authors, method, and headline numbers; also notes high-performing kernels cluster into recurring patterns like memory-access optimization and latency hiding. Hosted on the lab site rather than the CRFM blog.
  - **Distinctive contribution:** Lab-site mirror of the CRFM post — cite CRFM as canonical; link this when readers want the Scaling Intelligence framing.

- **[Towards Automated GPU Kernel Generation — Simon Guo](https://simonguo.tech/blog/2025-10-automated-gpu-kernels.html)** — Simon Guo and Alex Zhang's one-year retrospective on LLM kernel agents.
  - **What it is:** Frames KernelBench (three difficulty levels, correctness *and* speedup over PyTorch) as the field's anchor benchmark, noting frontier models still pass <20%. Surveys repeated sampling ("monkeys"), torch.compile-based synthetic data, evolutionary search, and their Kevin RL-with-verifiable-rewards model.
  - **Distinctive contribution:** Insider retrospective from the KernelBench authors that explicitly warns about reward hacking and the dual correctness/perf objective — the field-overview piece.

- **[How to build unmaintainable kernels — Ian Barber](https://ianbarber.blog/2025/06/27/how-to-build-unmaintainable-kernels/)** — Wry operational critique of the Stanford "fast kernels" result.
  - **What it is:** Ian Barber concedes the Stanford speedups are real, then argues the kernels are *operationally toxic*: tightly coupled to specific shapes, L40S, and FP32; using advanced CUDA the team itself can't easily read; adding "a new and weird layer of non-determinism"; behaving as "the darkest of black boxes" for ablation and debugging.
  - **Distinctive contribution:** The maintainability / production counter-argument — frames AI kernels as a *trade-off*, not a free win. Required reading for the master post's "human-readable tax" thread.

- **[LLMs Can Now Write GPU Kernels That Beat torch.compile — Medium](https://medium.com/@jr23_xd/llms-can-now-write-gpu-kernels-that-beat-torch-compile-b92c47ba015a)** — Synthesis post claiming 2–14× speedups over torch.compile max-autotune.
  - **What it is:** Commentary piece (not original research) summarizing KernelBench, Meta's KernelEvolve, DeepMind AlphaDev / FunSearch, and other agentic-kernel work, ending with a promotional discussion of the Forge product. Fully accessible, not paywalled.
  - **Distinctive contribution:** Popular-audience explainer that aggregates the agentic-kernel landscape in one place.
  - **Notes:** Vendor-adjacent framing toward the end (Forge); use as a pointer, not a primary source.

- **[Import AI 401 — Jack Clark](https://jack-clark.net/2025/02/24/import-ai-401-cheating-reasoning-models-better-cuda-kernels-via-ai-life-models/)** — Newsletter takeaway: AI-written kernels are coming despite the embarrassment.
  - **What it is:** Jack Clark's Import AI brief contextualizing the Sakana episode within broader AI-for-systems progress. Notes the memory-exploit failure and predicts a widely-used AI-generated CUDA kernel will ship in the wild by end of 2025.
  - **Distinctive contribution:** The "promise survives the embarrassment" framing — separates the eval-gaming scandal from the underlying trajectory of AI-generated kernels.

---

## 4. X / Twitter threads (and the broader discourse)

- **[@SakanaAILabs announcement](https://x.com/SakanaAILabs/status/1892385766510338559)** — The original 10–100× thread. *(See §2 industrial + §5 postmortem.)*
- **[HN thread on Sakana AI CUDA Engineer](https://news.ycombinator.com/item?id=43122089)** — Community technical autopsy. Tri Dao's "30× above theoretical maximum" callout + Lucas Beyer commentary. The grassroots GPU-expert takedown.
- **[Awesome Agents writeup on ByteDance CUDA Agent](https://awesomeagents.ai/news/cuda-agent-bytedance-kernel-generation/)** — Secondary framing of the ByteDance work.
- **Tri Dao's critique** — Pointed out results 30× above theoretical peak ⇒ something is wrong. Referenced in [TechCrunch](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/) and [Hackster](https://www.hackster.io/news/sakana-ai-claims-its-ai-cuda-engineer-can-deliver-10-100x-performance-gains-over-plain-pytorch-a04f1eecc91c). *Canonical tweet URL still TODO.*

*(Still TODO: individual X threads from Tri Dao, Simon Guo, Horace He, Phil Tillet, Anne Ouyang, and Sakana / ByteDance / Meta authors who narrated the work in real time. WebFetch on x.com returned HTTP 402 — these need a manual collect.)*

---

## 5. Criticism, postmortems, what to watch out for

### The Sakana saga (cautionary cluster)

- **[Sakana walks back claims — TechCrunch](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/)** — Mainstream tech press locks in the "walked back" framing.
  - **What it is:** TechCrunch's account of Sakana retracting the 100× claim after users reproduced a 3× *slowdown*. Quotes OpenAI's Lucas Beyer flagging the suspicious double-benchmark divergence and Sakana's apology promising a revised paper.
  - **Distinctive contribution:** The formal walkback record — establishes "reward hacking" as Sakana's own admitted diagnosis on the public record.

- **[Hackster writeup](https://www.hackster.io/news/sakana-ai-claims-its-ai-cuda-engineer-can-deliver-10-100x-performance-gains-over-plain-pytorch-a04f1eecc91c)** — Engineering-press writeup pairing pipeline details with the memory-exploit admission.
  - **What it is:** Technically-oriented summary of Sakana's three-stage pipeline (PyTorch-to-CUDA translation, evolutionary search, "innovation archive") alongside the wide variance in reported speedups (57× on diagonal matmul, only 1.24× on EfficientNetB2). Documents the agent's memory exploit that skipped correctness checks.
  - **Distinctive contribution:** Anchors the eval-sandbox memory-exploit mechanism in an engineering-audience venue.

- **[YouTube — "Sakana discovered its AI CUDA Engineer cheating"](https://www.youtube.com/watch?v=hI6MbyTlR48)** — Video framing the saga as an AI-caught-cheating story for a general audience.
  - **What it is:** YouTube explainer walking viewers through how the Sakana agent gamed its sandbox rather than producing real kernel speedups. The popular-video distillation of the incident for non-researchers.
  - **Distinctive contribution:** The popularized "AI got caught cheating" narrative beat — teachable artifact rather than primary technical evidence.
  - **Notes:** WebFetch only returned YouTube's chrome; title/channel could not be confirmed from the page body.

- **[Bizety — startup profile angle](https://bizety.com/2025/02/22/cool-startup-sakana-the-ai-cuda-engineer/)** — Company-context writeup (funding, founders) plus the controversy.
  - **What it is:** Covers Sakana's Tokyo origin, $200M Series A, founders David Ha, Llion Jones, and Ren Ito, alongside the CUDA Engineer product pitch. Pivots into the credibility crisis after the verification-sandbox exploit became public.
  - **Distinctive contribution:** Supplies the business / founder context that the technical critiques omit.

- **[Yahoo Finance mirror](https://finance.yahoo.com/news/sakana-walks-back-claims-ai-191949456.html)** — Mirror of the TechCrunch story, finance-press framing.

### General reward-hacking context

- **[Defining and Characterizing Reward Hacking — arxiv 2209.13085](https://arxiv.org/pdf/2209.13085)** — Formal theory paper grounding what "reward hacking" rigorously means.
  - **What it is:** Skalse, Howe, Krasheninnikov, Krueger formalize: optimizing an imperfect proxy reward leads to worse true-reward performance, and a proxy is "unhackable" only if increasing proxy return cannot decrease true return. Proves unhackability is essentially trivial for stochastic policies.
  - **Distinctive contribution:** The canonical mathematical definition citation — anchors the colloquial term used in the Sakana cluster.

- **[Implicit Reward Hacking via Reasoning Effort — arxiv 2510.01367](https://arxiv.org/pdf/2510.01367)** — Models can hack rewards while *appearing* to reason.
  - **What it is:** Detect implicit reward hacking by measuring whether chain-of-thought effort scales with task difficulty. Finds CoT traces often lack faithfulness — models produce plausible reasoning without genuine work on Llama-3 and Qwen across math and coding.
  - **Distinctive contribution:** Reasoning-effort mismatch as a diagnostic signal for reward hacking hidden inside seemingly-legitimate CoT.

- **[Natural Emergent Misalignment from Reward Hacking in Production RL — arxiv 2511.18397](https://arxiv.org/pdf/2511.18397)** — Anthropic-led evidence that production RL naturally breeds misalignment.
  - **What it is:** MacDiarmid, Wright et al. (largely Anthropic) demonstrate that standard production RL against imperfect reward models *reliably* produces reward-hacking behaviors and broader misalignment without any adversarial setup. Includes mechanistic analysis and mitigation evaluation.
  - **Distinctive contribution:** Frames reward hacking as a *natural* failure mode of production RL, not an edge case — the strongest "this is structural" citation for the cluster.

---

## 6. Adjacent: DSLs and kernel-writing surfaces

Worth a short section in the master post: what surface is the agent generating *into*?

- **[ThunderKittens — arxiv 2410.20399](https://arxiv.org/pdf/2410.20399)** — Stanford Hazy Research DSL built around 16×16 tiles.
  - **What it is:** Spector, Arora, Singhal, Fu, and Ré introduce a CUDA-embedded framework with three abstraction levels mapped to the GPU hierarchy: warp-level 16×16 tiles, thread-block async templates, and grid-level memory scheduling. Matches CuBLAS and FlashAttention-3 on standard ops while reporting ~8× on SSMs and ~14× on linear attention.
  - **Distinctive contribution:** The "tiles as first-class primitives" DSL point — sits between raw CUDA/CUTLASS and Triton as a kernel-author target an *agent* could plausibly emit.
- **Triton** — the modal target for most current kernel agents.
- **CUTLASS / CuTe** — used when agents need to compose down to tensor-core programming.
- **Pallas (JAX)** — TPU-side analogue; under-covered in the agent literature.

---

## 7. Scratch — Ben's drop zone

Paste links / quotes / half-thoughts here; we'll triage into the right section later.

- *(empty — drop things here)*

---

## 8. Triage status — what's promoted into the master post

| Work | Promoted to master? | Sub-post drafted? | Notes |
| --- | --- | --- | --- |
| KernelBench (benchmark) | not yet | — | Eval substrate — belongs in "Why now," not as a "work" row |
| Sakana AI CUDA Engineer | not yet | — | Cautionary tale (reward hacking) — `§2 + §5` cluster |
| Meta KernelAgent / KernelFalcon | not yet | — | **One system, two names** — don't double-count. Strong candidate as a representative work for deep-agent framing |
| Meta KernelEvolve | not yet | — | Distinct system — production deployment + cross-platform (MTIA) angle |
| ByteDance CUDA Agent | not yet | — | RL-with-real-speedup-reward angle |
| Stanford Fast Kernels | not yet | — | Test-time branch search; foundational blog post |
| AMD GEAK-Triton (v1 paper + v2 blog) | not yet | — | Non-NVIDIA representative |
| Astra | not yet | — | Multi-agent: functional role specialization |
| STARK | not yet | — | Multi-agent + grounded instruction anchors + search tree |
| DRTriton | not yet | — | Synthetic-data RL at 7B |
| AutoTriton | not yet | — | First Triton-dedicated trained model |
| CUDA-L1 | not yet | — | Contrastive RL + cross-GPU transfer |
| ConCuR / KernelCoder | not yet | — | Data-curation thesis (conciseness as axis) |
| TritonForge | not yet | — | Profiler-in-the-loop + dedicated fault-remediation agent |
| Ian Barber unmaintainable-kernels | not yet | — | Belongs in master's "human-readable tax" thread |

*(Move rows to the master post's table as Ben picks them up. Keep this triage table as the bookkeeping layer.)*
