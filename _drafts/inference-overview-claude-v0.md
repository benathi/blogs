---
layout: distill
title: "A Map of LLM Inference Optimization"
date:   2026-05-07
description: Every speedup you've read about — FlashAttention, paged attention, speculative decoding, MQA, quantization, MoE, YOCO — attacks one specific term in the cost equation. Here is the equation, and here is the map.
tags: inference overview prefill decode kv-cache quantization speculation batching
categories:
published: true
social: true
giscus_comments: true


authors:
  - name: Ben Athiwaratkun
    url: https://benathi.github.io

toc:
  - name: Why a Map Beats a List
  - name: Two Phases, Two Bottlenecks
  - subsections:
      - name: "Prefill: Compute-Bound"
      - name: "Decode: Memory-Bandwidth-Bound"
      - name: "The Roofline Frame"
  - name: The Cost Components
  - name: The Four Moves
  - subsections:
      - name: "Reduce: Do Less Work"
      - name: "Reuse: Amortize Work"
      - name: "Reorder: Schedule Work Differently"
      - name: "Reshape: Fit the Hardware"
  - name: The Map
  - name: How to Read a New Paper
  - name: What's Next in This Series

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

> **⚠️ TEMPORARY / SCRATCH — not the real post.** This is a placeholder draft generated as a thinking aid. Ben is writing his own skeleton for the inference-optimization series; this file will be replaced or deleted. Do not link to it, cite it, or treat any framing here as authoritative.
>
> ---
>
> *First post in a short series on LLM inference optimization. The goal here is not to enumerate every technique — it is to give a frame in which every technique has an obvious place. The frame has two pieces: (1) inference has two phases with categorically different bottlenecks, and (2) every optimization is doing one of four things to one of those phases. Subsequent posts zoom in on individual cells of the resulting map.*

## Why a Map Beats a List

The literature on inference optimization is sprawling and growing weekly. FlashAttention. Paged attention. Continuous batching. Chunked prefill. Speculative decoding. EAGLE. Medusa. MQA. GQA. MLA. YOCO. SwiftKV. Quantization at every bit-width from 16 down to 1.58. MoE routing. Disaggregated serving. Prompt caching. The list is exhausting and, taken as a list, almost useless — you cannot reason about which technique to deploy without first understanding what each one is actually attacking.

The good news is that the underlying space is small. Every technique attacks one of a handful of cost components, in one of two phases, using one of four moves. Once you internalize that grid, papers stop being independent items to memorize and start being predictable variations on a theme. New ideas slot into the grid; gaps in the grid suggest where to look next.

This post lays out the grid. Future posts in the series go deep on individual cells.

## Two Phases, Two Bottlenecks

Almost every confused argument about inference performance comes from forgetting that prefill and decode are different workloads on the same model.

### Prefill: Compute-Bound

Prefill processes the prompt — all $$N$$ input tokens — through all $$L$$ layers in a single forward pass before generation begins. The arithmetic looks like

$$
\text{FLOPs}_{\text{prefill}} \;\approx\; L \cdot \big(\underbrace{N^2 d}_{\text{attention}} + \underbrace{N d^2}_{\text{matmul}}\big),
$$

with all $$N$$ tokens processed in parallel. From the GPU's point of view, prefill is a sequence of large matrix multiplications: $$N$$ is effectively the batch dimension, and on modern accelerators $$N$$ is large enough that the matmuls are **compute-bound**. The hardware spends its time on FLOPs, not on moving bytes.

The cost grows quadratically in $$N$$ from the attention term and linearly in $$N$$ from the projections. For long contexts the attention term dominates, which is why long-context literature spends most of its energy on that term.

### Decode: Memory-Bandwidth-Bound

Decode generates one new token at a time. To produce that token the model must:

1. Read all of its weights from HBM, since there is no other way to evaluate the forward pass.
2. Read the entire KV cache from HBM, since attention at each layer needs to attend to every previous token.
3. Do a small amount of arithmetic — essentially one matmul per layer of width 1 in the sequence dimension — and write back a few new bytes of cache.

The arithmetic per token is tiny. The bytes moved per token is enormous: it is the entire weight matrix plus the entire KV cache. The ratio of FLOPs to bytes — the *arithmetic intensity* — is roughly $$O(1)$$ on the weight pass. On any modern GPU that ratio sits well below the hardware's compute-to-bandwidth ratio, which means decode is **memory-bandwidth-bound**. The hardware spends its time waiting on HBM, not crunching numbers.

The implication is sharp: **a technique that gives you 2× more FLOPs per second does roughly nothing for decode latency.** What matters for decode is bytes moved per generated token. That is why quantization (fewer bytes per weight), KV cache reduction (fewer bytes of cache to read), and batching (more useful work per byte read) are the techniques that actually move single-token latency or per-token throughput.

### The Roofline Frame

A clean way to keep this straight is the roofline. Plot arithmetic intensity (FLOPs / byte) on the x-axis and achieved throughput (FLOPs / s) on the y-axis. Below a certain intensity you are bandwidth-limited and a diagonal line caps you. Above it you are compute-limited and a horizontal line caps you. Prefill sits comfortably in the compute-limited regime; single-request decode sits deep in the bandwidth-limited regime. Most of what we call "inference optimization" is one of:

- Increasing arithmetic intensity to push decode rightward toward the compute roof (batching, MoE, speculation).
- Lowering the bytes/token at fixed arithmetic intensity to push decode upward (quantization, KV reduction).
- Lowering FLOPs at fixed intensity to push prefill leftward and shorten its wall clock (sparsity, depth skipping, distillation).

If a paper does not slot into one of those, look harder.

## The Cost Components

Drill below the two phases and the bill breaks into a small set of resources. Each technique can be tagged with which it relieves.

| Component | What it costs you | Hurts most in |
|---|---|---|
| **Compute (FLOPs)** | Tensor core time | Prefill |
| **HBM bandwidth** | Bytes/sec moved between HBM and SRAM | Decode |
| **HBM capacity** | Memory footprint of weights, KV cache, activations | Long-context decode, large-batch serving |
| **Interconnect bandwidth** | NVLink / IB traffic for tensor / expert / pipeline parallelism | Multi-GPU decode, MoE all-to-all |
| **Launch overhead** | Fixed per-kernel-launch cost | Small-batch decode |

Capacity matters even when bandwidth is the binding constraint at the moment, because capacity sets the *maximum* batch size and context length you can serve at all. A 70B model in fp16 is 140 GB of weights; an H100 has 80 GB. You cannot decode at all without first solving capacity, even if your steady-state cost is bandwidth.

## The Four Moves

Every technique I am aware of is doing one of four things. The framing is intentionally crude — you can argue at the margin which bucket a given technique belongs to — but it makes the design space legible.

### Reduce: Do Less Work

Drop FLOPs, bytes, or both, hopefully without dropping quality.

- **Quantization** — fewer bits per weight or activation. Cuts both bandwidth (fewer bytes per weight read) and capacity (smaller footprint). Helps decode directly; helps prefill via larger effective batches.
- **Distillation and pruning** — smaller model, fewer FLOPs. Helps everything proportionally.
- **MoE** — only a fraction of parameters are active per token. Drops compute per token without dropping total parameter count, but trades for capacity (all experts must fit) and interconnect (all-to-all routing).
- **Sparse / linear / sliding-window attention** — drop the $$N^2$$ term in prefill or shrink the KV read in decode. Helps long contexts most.
- **KV cache reduction** — MQA, GQA, MLA cut the per-layer cache size; YOCO, SwiftKV, CLA collapse the per-layer-stack cache size. Both attack decode bandwidth and capacity. The two attack different *axes* of the cache, which is the subject of [the next post in this series][prefill-topology-post].

### Reuse: Amortize Work

When the same computation would otherwise happen twice, do it once.

- **Prompt / prefix caching** — when many requests share a long system prompt or document, cache the KV produced by prefill of the shared prefix and reuse it across requests. Pure win when applicable; the engineering question is just how aggressively you can identify and store reusable prefixes.
- **Cross-request batching (continuous batching)** — pack many in-flight decode requests into a single forward pass so the weight read amortizes across all of them. This is the move that turns single-request decode (bandwidth-bound, badly underutilized) into multi-request decode (closer to compute-bound, well-utilized).
- **Cross-layer KV sharing** — CLA, YOCO, LCKV: have multiple layers read the same KV cache instead of materializing one per layer. Reuse along the depth axis.

### Reorder: Schedule Work Differently

Same total work, executed in a different order or in parallel, to remove a serial dependency or fill a gap.

- **Speculative decoding** — propose $$k$$ tokens cheaply with a draft model (or with the target model's own internal state, as in EAGLE/Medusa), verify them in parallel with one forward pass of the target. Turns one slow sequential decode step into one batched verification step. The total verified-token throughput goes up because you exchange serial latency for parallel arithmetic intensity.
- **Chunked prefill** — interleave chunks of a long prefill with ongoing decode steps so that prefill stops blocking decode latency in a shared serving setup.
- **Disaggregated prefill / decode** — run prefill on a separate fleet from decode, so each fleet runs at its own preferred batch shape and the prefill bursts do not stall decode.
- **Pipeline parallelism** — overlap layers across devices so multiple microbatches are in flight.

### Reshape: Fit the Hardware

Same logical computation, reorganized to match what the hardware is good at.

- **FlashAttention** — fuse softmax and matmul into a single kernel that streams through SRAM tile-by-tile, avoiding materializing the $$N \times N$$ attention matrix in HBM. Drops HBM traffic by an order of magnitude for attention; nothing about the math changes.
- **Paged attention** — store the KV cache in fixed-size blocks like an OS paging system instead of contiguous per-request buffers, eliminating fragmentation and letting batch sizes go up. The math is unchanged; the memory layout is the win.
- **Fused QKV / fused MLP / kernel fusion broadly** — fewer kernel launches, fewer HBM round-trips for intermediate activations.
- **Tensor / expert parallelism** — shard a single matmul or expert routing across devices to fit larger models or batch sizes than any single device could hold.

The line between *Reorder* and *Reshape* is blurry: FlashAttention reshapes memory access, but it also reorders the softmax-then-matmul pipeline. Don't litigate the bucket — use it as a recall aid.

## The Map

Putting it together: every technique sits at the intersection of a phase, a cost component, and a move.

| Technique | Phase helped | Component relieved | Move |
|---|---|---|---|
| FlashAttention | Both | HBM bandwidth | Reshape |
| Paged attention | Decode | HBM capacity (fragmentation) | Reshape |
| Continuous batching | Decode | HBM bandwidth (amortized) | Reuse |
| Prompt / prefix caching | Prefill | Compute | Reuse |
| Quantization (W8/W4/W2) | Decode | Bandwidth + capacity | Reduce |
| MQA / GQA / MLA | Decode | KV bandwidth + capacity | Reduce |
| YOCO / SwiftKV / CLA | Both (prefill depth + decode KV) | Compute + KV capacity | Reduce + Reuse |
| MoE | Both | Compute (per-token) | Reduce |
| Sparse / linear attention | Prefill (long context) | Compute (attention) | Reduce |
| Sliding window | Both | Compute + KV | Reduce |
| Speculative decoding | Decode | HBM bandwidth (per accepted token) | Reorder |
| EAGLE / Medusa | Decode | Same as speculation, with cheaper drafter | Reorder |
| Chunked prefill | Both (interleaved) | Tail latency | Reorder |
| Disaggregated serving | Both | Throughput at scale | Reorder |
| Tensor / pipeline parallel | Both | Capacity | Reshape |
| Distillation / pruning | Both | Compute + bandwidth | Reduce |

The combinations that *don't* show up are themselves informative. There is, for example, no widely-deployed technique that uses *Reuse* to reduce prefill compute beyond prefix caching — the depth-axis reuse ideas (YOCO, SwiftKV) are early-stage. There is also relatively little work on *Reorder* in prefill itself, beyond chunking. Both of those gaps are interesting.

## How to Read a New Paper

The grid pays for itself the next time a paper crosses your desk. Five questions, in order:

1. **Which phase does this help?** Prefill, decode, or both. If the abstract doesn't make this clear in the first paragraph, skim the experiments section first.
2. **Which cost component does it relieve?** Compute, HBM bandwidth, HBM capacity, interconnect, launch overhead. Be specific — "faster" is not an answer.
3. **Which of the four moves is it making?** Reduce, reuse, reorder, reshape.
4. **What does it trade for the win?** Quality? Training cost? Engineering complexity? A required architecture change? A required pretrain-from-scratch?
5. **What does it compose with?** Most production systems stack five or six of these techniques. A speedup that doesn't compose with continuous batching, FlashAttention, and paged attention is a speedup you cannot use.

If you can answer those five questions, you understand the paper well enough to decide whether to read it carefully.

## What's Next in This Series

Planned follow-ups, each zooming into a single cell or column of the map:

- **Prefill topology — the layer-depth axis of prefill.** Already drafted as [Reducing Prefill Time via Topological KV Cache Architecture][prefill-topology-post]. The "Reduce + Reuse along depth" cell.
- **Decode-time speculation, end to end.** EAGLE, Medusa, and the family — what is actually being amortized, and why the acceptance rate is the only number that matters.
- **The KV cache reduction zoo.** MQA / GQA / MLA / cross-layer / quantized / evicted. A field guide to the within-layer and across-layer compression axes, and how they compose.
- **Continuous batching and paged attention as a single idea.** Both are about decoupling logical request shape from physical GPU shape. The systems-level frame.
- **Quantization regimes.** Why W8A16 is a different tradeoff than W4A4 is a different tradeoff than activation-only quantization, and where each one actually pays.

The plan is that by the end of the series the map above is filled in with enough texture that "what should I do to make my serving stack faster?" becomes a tractable question, not a vibe.

[prefill-topology-post]: {% post_url 2026-04-13-prefill-topological-kv-cache %}
