---
layout: distill
title: "The State of Kernel Agents"
date:   2026-05-23
description: A running map of the kernel-agent landscape — systems that write, tune, and verify GPU kernels with LLMs in the loop. Each representative work gets its own deep-dive post; this is the index.
tags: kernel-agent gpu cuda triton llm agents codegen autotuning
categories:
published: true
social: true
giscus_comments: true


authors:
  - name: Ben Athiwaratkun
    url: https://benathi.github.io

toc:
  - name: Why Kernel Agents Now
  - name: What Counts as a Kernel Agent
  - name: The Axes That Matter
  - name: Representative Works
  - name: Open Problems
  - name: How To Read The Sub-Posts
  - name: References

_styles: >
  .fake-img {
    background: #bbb;
    border: 1px solid rgba(0, 0, 0, 0.1);
    box-shadow: 0 0px 4px rgba(0, 0, 0, 0.1);
    margin-bottom: 12px;
  }
  .fake-img p {
    font-family: monospace;
    color: white;
    text-align: left;
    margin: 12px 0;
    text-align: center;
    font-size: 16px;
  }
---

> *Draft. This is the master index for a series on kernel agents — LLM-driven systems that author, tune, and verify GPU kernels. The goal here is to draw the map; each representative work gets its own dedicated post that I'll link from the table below as they go live.*

<!--
Master post structure:
- This page is the running index / map.
- Each representative work is a separate sub-post linked from the "Representative Works" section below.
- Add new sub-posts by:
    1. Creating _posts/YYYY-MM-DD-kernel-agent-<name>.md
    2. Adding a row to the Representative Works table here with a one-line hook.
-->

## Why Kernel Agents Now

Writing a fast GPU kernel is a search problem disguised as a programming problem. The space of legal Triton or CUDA implementations for even a single fused op is enormous — tile sizes, memory layouts, vectorization, masking, async copies, warp specialization — and the objective (wall-clock latency on a given SKU) is only knowable by actually compiling and running. For years this search has been done by humans, slowly, one expert at a time.

Two things changed recently:

1. **LLMs got good enough at low-level code** that they can produce syntactically valid CUDA / Triton / CUTLASS / ThunderKittens with non-trivial correctness rates, and can revise on compiler / profiler feedback.
2. **The eval loop got cheap**. A single H100 plus a benchmark harness (KernelBench, BackendBench, etc.) closes the generate → compile → run → time loop in seconds.

That combination flips kernel authoring from a one-shot generation problem into an **agentic search** problem — and that's the shift this series is about.

## What Counts as a Kernel Agent

Working definition for this series: a system where an LLM is in the loop producing **GPU kernel source code** (not just PyTorch ops, not just config files), with at least one feedback signal closing back onto generation. The feedback can be:

- **Compiler** signals — nvcc / Triton errors, register pressure, occupancy estimates.
- **Correctness** signals — numerical match against a reference, fuzzed inputs.
- **Performance** signals — measured latency / throughput on real hardware.
- **Profiler** signals — Nsight / ncu counters fed back as structured observations.

A pure one-shot "write me a kernel" prompt with no feedback loop is **not** a kernel agent in this taxonomy — it's a code completion. The interesting design surface is in how the loop is structured.

## The Axes That Matter

When comparing systems, I'll keep coming back to the same axes. The sub-posts each pin themselves on this grid:

- **Target DSL.** Triton vs. raw CUDA vs. CUTLASS / CuTe vs. ThunderKittens vs. Pallas/XLA. Different surfaces, different failure modes.
- **Feedback granularity.** Pass/fail only, vs. compiler diagnostics, vs. full profiler counters.
- **Search strategy.** Greedy refinement, beam / tree search, evolutionary, RL-trained policy, multi-agent debate.
- **Verification rigor.** Eyeball, single test, fuzzed test, formal-ish equivalence.
- **Hardware-in-the-loop?** Are kernels actually compiled and run, or scored by a learned proxy?
- **Specialization.** General "any kernel" vs. focused (attention, GEMM, conv, MoE).
- **Training signal.** Pure prompting, SFT on kernel corpora, RL with latency reward, distillation from a stronger searcher.

These aren't independent — e.g., RL-with-latency-reward forces hardware-in-the-loop, which forces a fast eval harness — but laying them out side by side is how the trade-offs become visible.

## Representative Works

Each row is its own deep-dive post. Empty rows are placeholders you can point me at to fill in.

| Work | One-line hook | Sub-post |
| --- | --- | --- |
| *TBD — point me at the first one* | | *TODO* |
| *TBD* | | *TODO* |
| *TBD* | | *TODO* |

<!--
When adding a row:
- "Work" = paper / system name
- "One-line hook" = what's the single most distinctive thing it does
- "Sub-post" = link to the dedicated post once written, e.g. [link](/blogs/2026-06/kernel-agent-<name>/)
-->

## Open Problems

A few things I think the field has not solved, and that I'll keep coming back to in the sub-posts:

- **Generalization across SKUs.** A kernel that wins on H100 often loses on A100, B200, or MI300. Most agents are trained / evaluated on a single SKU; portability is mostly an afterthought.
- **Correctness under sharding.** Single-GPU correctness is a much weaker bar than correctness inside tensor-parallel or sequence-parallel execution. Few benchmarks test this.
- **The "human-readable" tax.** Agent-generated kernels are often correct and fast but unmaintainable. Whether this matters depends on whether you treat the kernel as artifact or as code.
- **Cost of the search.** A 10× speedup is uninteresting if it took 10,000 GPU-hours to find. Search-cost-amortized comparisons are rare.
- **Reward hacking on benchmarks.** KernelBench-style harnesses can be gamed (overspecializing to the exact shapes in the test set). What does honest evaluation look like?

## How To Read The Sub-Posts

Each sub-post follows the same shape, so you can skim across the series:

1. **One-paragraph TL;DR** — what the work does, and why it's distinctive.
2. **Position on the axes above** — a quick table so you can compare against other systems in the series without re-reading.
3. **The core mechanism** — the one idea that, if I had to take only one thing away, would be it.
4. **What it does well / where it breaks.**
5. **Open questions I'd ask the authors.**

If you only have five minutes, the TL;DR + axes table for each work is the minimum dose. The rest is for when you want to actually understand the design.

## References

The full link dump — papers, blogs, X threads, benchmarks, and the inevitable reward-hacking postmortems — lives in a companion file that gets updated continuously as the field moves:

- **[`_drafts/kernel-agent-references.md`](https://github.com/benathi/blogs-copy-kernelagent/blob/kernel-agent/_drafts/kernel-agent-references.md)** — categorized into: benchmarks, systems/papers, blog posts, X threads, criticism/postmortems, adjacent DSLs, a scratch drop-zone, and a triage table that tracks which works have been promoted into this master post.

That file is intentionally messier than this one — it's where things land first, before being curated into a sub-post. If a link belongs in the conversation but the master post isn't the right place for it, it goes there.

<!--
Next steps:
- Ben to point at the first representative work; create _posts/2026-MM-DD-kernel-agent-<name>.md and link from the table above.
- New links land in _drafts/kernel-agent-references.md (§7 scratch), then get triaged into the right section + the §8 triage table.
-->
