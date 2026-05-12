---
layout: distill
title: "Reducing Prefill Time via Topological KV Cache Architecture"
date:   2026-04-13
description: The layer-depth axis of prefill is overprovisioned. YOCO, SwiftKV, CLA, and LCKV all attack it by rewiring which layers produce and consume the KV cache.
tags: inference prefill kv-cache attention yoco swiftkv architecture
categories:
published: true
social: true
giscus_comments: true


authors:
  - name: Ben Athiwaratkun
    url: https://benathi.github.io

toc:
  - name: Two Axes of Prefill Cost
  - name: The Layer-Depth Axis is Overprovisioned
  - name: Topological Rewiring
  - subsections:
      - name: "YOCO: One Global Cache, Produced Once"
      - name: "SwiftKV: Post-Hoc Layer Skipping"
      - name: "CLA and LCKV: Cross-Layer Sharing"
  - name: A Unifying Picture
  - name: Train From Scratch vs. Adapt In Place
  - name: Where It Breaks
  - name: Takeaways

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

> *Draft. The goal: make one idea crisp. Prefill cost has two axes — sequence length and layer depth. The community has spent years attacking the sequence-length axis. A quieter line of work attacks the **layer-depth** axis by changing the topology of how the KV cache is produced and consumed across layers. Once you see it, YOCO, SwiftKV, CLA, and LCKV all look like variations on the same move.*

## Two Axes of Prefill Cost

A decoder-only Transformer running prefill on a prompt of length $$N$$ through $$L$$ layers of hidden size $$d$$ does roughly

$$
\text{FLOPs}_{\text{prefill}} \;\approx\; \underbrace{L}_{\text{layer axis}} \cdot \underbrace{\big(N^2 d + N d^2\big)}_{\text{per-layer cost}}.
$$

The first factor attacks by efficient attention, SSMs, linear attention, sliding windows — all the ideas that try to make each individual layer cheaper in $$N$$. This is the axis the long-context literature has hammered on.

The factor most people never touch is the leading $$L$$. It is sitting there because of a quiet assumption that **every layer must maintain its own independent KV cache**. If you relax that assumption, $$L$$ is no longer a constant multiplier over prefill work — it becomes something you can partially collapse.

This post is about that collapse. It is explicitly *not* about making prompts shorter, batching cleverly, or caching across requests. The prompt length is held fixed. The question is: for a fixed prompt, **how much of the layer stack does the prompt actually need to pass through to produce a working KV cache?**

## The Layer-Depth Axis is Overprovisioned

In a standard Transformer, layer $$\ell$$ computes

$$
K^{(\ell)} = W_K^{(\ell)} \, h^{(\ell-1)}, \qquad V^{(\ell)} = W_V^{(\ell)} \, h^{(\ell-1)},
$$

and attention at layer $$\ell$$ reads $$K^{(\ell)}, V^{(\ell)}$$. Each layer's cache depends on the hidden state *at that layer's input*, which in turn depends on all the layers below. So to populate all $$L$$ caches for a prompt you must run the prompt through all $$L$$ layers. Prefill cost is locked to full depth.

The empirical observation driving topological approaches is that this is wasteful. The KV caches of nearby layers are highly redundant — their keys and values live in rotated copies of similar subspaces, and attention patterns across layers are correlated. You do not need $$L$$ independent caches to get the model's behavior. You need *some* caches at *some* depths, and the other layers can be taught to read from those.

Once you accept that, the design space opens up. Instead of asking "how do I compress each layer's cache?" — which is the MLA / GQA / quantization question — you ask "how do I rewire which layers produce cache and which layers consume it?" That is a topological question about the model graph, not a numerical question about the cache contents.

## Topological Rewiring

Three concrete rewirings give the shape of the design space. All three change *where in the layer stack* a KV cache gets materialized and *which layers read from it*, but they make different tradeoffs about training cost and locality.

### YOCO: One Global Cache, Produced Once

**You Only Cache Once** splits the $$L$$-layer network into two halves:

- **Self-decoder** (layers $$1 \dots L/2$$). Uses an efficient attention whose cache is bounded by a constant, not by $$N$$. The paper uses gated retention; sliding-window attention is a simpler alternative. Either way, these layers have no sequence-length-scaled KV cache in the traditional sense — gated retention carries a fixed-size recurrent state, and sliding window carries at most a window-sized buffer.
- **Cross-decoder** (layers $$L/2+1 \dots L$$). Each of these layers does cross-attention into **a single global KV cache**, produced once from the self-decoder's final hidden state $$h^{(L/2)}$$. There is exactly one pair $$(K^\star, V^\star)$$ for the entire upper half of the network.

The name is the punchline: the full-sequence-length KV cache exists *once*, at the interface between the two decoders, instead of $$L$$ times. Memory drops from $$\mathcal{O}(L \cdot N \cdot d)$$ to roughly $$\mathcal{O}(N \cdot d)$$ — a factor of $$L$$ on the memory axis.

The prefill speedup is a consequence of the same structure. During prefill you only care about producing $$(K^\star, V^\star)$$ for every prompt token — and that only requires running the prompt through the first $$L/2$$ layers. The upper half of the network does not need to run on the prompt at all during prefill; it will start running at decode time on generated tokens. So prefill **early-exits after the self-decoder**, cutting prefill depth in half for free, on top of the per-layer savings from efficient attention. The paper reports 180 s → under 6 s on 512K-token prefill.

A subtlety worth stating clearly: the early exit is *lossless relative to YOCO's own forward pass*. It is not lossless relative to a standard Transformer, because YOCO is a different model — the self-decoder never did full global attention. The approximation is baked in at the architecture level, trained end-to-end, and not something the inference stack is introducing.

### SwiftKV: Post-Hoc Layer Skipping

SwiftKV asks the same question with a completely different constraint: **you are not allowed to train a new model**. You have Llama-3.1-70B on disk and you need to make its prefill cheaper without paying for a pretraining run.

Its core trick is **SingleInputKV**. Pick a split layer $$\ell^\star$$ somewhere in the middle of the network. For every layer $$\ell > \ell^\star$$, replace the usual

$$
K^{(\ell)} = W_K^{(\ell)} \, h^{(\ell - 1)}, \qquad V^{(\ell)} = W_V^{(\ell)} \, h^{(\ell - 1)}
$$

with

$$
K^{(\ell)} = \widetilde{W}_K^{(\ell)} \, h^{(\ell^\star)}, \qquad V^{(\ell)} = \widetilde{W}_V^{(\ell)} \, h^{(\ell^\star)}.
$$

Every upper layer's keys and values are now a function of the **same** earlier hidden state $$h^{(\ell^\star)}$$. You are not literally sharing one cache the way YOCO does — each upper layer still has its own $$K, V$$ — but they all project from the same input, so the prompt only needs to be pushed through the first $$\ell^\star$$ layers to produce every KV it needs. The upper-layer FFNs and self-attentions do not run on the prompt at prefill time at all. Only at decode.

At $$\ell^\star = L/2$$, that is a clean ~50% prefill FLOPs reduction, reported across Llama-3.1-8B and 70B. A second mechanism, **AcrossKV**, merges neighbouring upper layers' caches into a single shared cache to cut KV memory further; combined with quantization the paper reports ~62.5% KV cache reduction.

The distilled retraining needed to recover quality is remarkably cheap — on the order of 680M tokens and a few hours on a single 8×H100 node — because the surgery only touches the upper layers' $$W_K, W_V$$ projections. The FFN weights, embeddings, and lower-layer attention all remain exactly as pretrained.

The contrast with YOCO is the whole point. YOCO's layer skip is lossless within its own architecture but requires a from-scratch pretrain. SwiftKV's layer skip is a genuine *approximation* of the base model — later layers' KV were not originally a function of $$h^{(\ell^\star)}$$ — but knowledge-preserving distillation recovers most of the quality at negligible training cost.

### CLA and LCKV: Cross-Layer Sharing

Between these two extremes sit a family of from-scratch architectures that share KV at finer granularity.

- **CLA (Cross-Layer Attention)** groups layers into small blocks — pairs, triples — and has all members of a block share one KV cache computed by the first member. CLA2 (pair sharing) plus MQA gives a 2× KV memory cut with negligible quality loss. It is a milder version of YOCO's move: instead of one cache shared by $$L/2$$ layers, you get $$L/2$$ caches each shared by 2 layers. The prefill saving is correspondingly smaller but the quality risk is also smaller.
- **LCKV (Layer-Condensed KV Cache)** computes KV only at the *top* layer and has queries from a range of upper layers all read from that single top cache. It arrives at essentially YOCO's topology from a different starting point, and it is a useful sanity check that the idea converges independently.
- **MLA (Multi-Head Latent Attention)**, used in DeepSeek-V2/V3, is orthogonal — it compresses KV *within* each layer by projecting to a low-rank latent. It does not touch the $$L$$ factor at all; it attacks $$d$$. Worth mentioning because it is the most widely deployed KV reduction in practice and gets mentally lumped in with the topological ideas, but it is a different axis.

## A Unifying Picture

The cleanest way to see all of these at once is to ask, for each layer $$\ell$$, two questions:

1. **Does the prompt have to run through layer $$\ell$$ at prefill time?**
2. **Does layer $$\ell$$ store its own KV cache, or read from someone else's?**

A standard Transformer answers (yes, own) for every layer. The topological approaches each weaken one of these answers for some range of layers:

| Scheme | Prompt runs through all layers? | Each layer owns its KV? |
|---|---|---|
| Standard Transformer | yes | yes |
| GQA / MLA | yes | yes (but compressed within layer) |
| CLA (pair) | yes | half the layers borrow |
| YOCO | **no** — only the lower half | upper half all share one global cache |
| LCKV | no | only top layer owns, others borrow |
| SwiftKV (SingleInputKV) | **no** — only up to $$\ell^\star$$ | upper layers project from a shared earlier hidden state |

The column that matters for prefill time is the first one. Any scheme that lets the prompt skip even a fraction of the layer stack gets a proportional prefill speedup *independent* of any cleverness in per-layer attention. Any scheme that lets upper layers read KV from a shared source collapses the KV cache memory along the depth axis.

Both YOCO and SwiftKV achieve roughly a 50% prefill reduction. They get there through topologically isomorphic moves — the prompt stops at a middle layer, and everything above that layer is reconstituted from that middle state. The difference is whether the upper stack was trained to behave this way (YOCO) or whether it was a pretrained stack that got surgically rewired and distilled (SwiftKV).

## Train From Scratch vs. Adapt In Place

This is the practical axis that decides which of these ideas shows up in production.

**YOCO-style** approaches are architectural from the ground up. The lower layers use a completely different attention primitive (gated retention, sliding window), and the upper layers do cross-attention against a shared cache instead of self-attention. Pretrained Transformer weights do not transfer cleanly into either half — the attention structure is different. To actually ship YOCO you pretrain from scratch on trillions of tokens, which is a serious bet for an unproven architecture. This is almost certainly why YOCO has not seen broad adoption despite numbers that look dramatic on paper. The community has a deep pretrained-Transformer prior, and architectures that cannot inherit from that prior carry enormous opportunity cost.

**SwiftKV-style** approaches are adaptations. The attention structure of each layer is unchanged; only the *input* to the upper layers' KV projections is rerouted. Pretrained FFN weights and attention weights are almost entirely preserved. The thing being learned during adaptation is small — new $$W_K, W_V$$ for the upper layers — and knowledge distillation from the original model keeps behavior close. This is why a few hours of distillation on 680M tokens is sufficient.

The general lesson is worth naming: **topological changes that preserve the per-layer primitive are cheap to adopt; topological changes that replace the per-layer primitive are expensive.** Any future work in this direction that wants to be deployed rather than admired should probably respect that constraint.

## Where It Breaks

A few honest caveats before wrapping up.

- **Self-decoder representation quality.** YOCO's lower layers only see local or compressed context. The global cache at the midpoint is built from representations that never did full global attention. Whether this is good enough for hard long-range reasoning is an open question; needle-in-a-haystack is a weak test of this, and that is most of what the paper reports on.
- **Split-point sensitivity.** Both YOCO and SwiftKV use $$\ell^\star = L/2$$ as a default. Neither paper thoroughly ablates the choice. Earlier split → bigger prefill win, shallower representations feeding the shared cache. Later split → smaller prefill win, richer shared cache. The right operating point is almost certainly workload-dependent and nobody has mapped it out carefully.
- **Approximation framing.** SwiftKV is explicitly an approximation of the base model — the fact that it matches quality after distillation is empirical, not guaranteed. YOCO's forward pass is exact within its own architecture but the architecture itself is a structured restriction relative to full attention. Both are lossy relative to "ideal" full-depth, full-attention Transformers; both are recovering most of the quality by different mechanisms.
- **Decode is not free.** Topological tricks help prefill because the prompt can skip layers. At decode time the full network still runs on each generated token. These techniques do not turn a deep model into a shallow one for autoregressive generation; they only change what prefill has to touch.

## Takeaways

- Prefill cost has two axes: sequence length $$N$$ and layer depth $$L$$. Almost all long-context work targets $$N$$. The topological line of work targets $$L$$.
- Every Transformer layer independently materializing its own KV cache is a design choice, not a necessity. Loosen it and prefill stops being locked to full model depth.
- **YOCO**: split the network, use efficient attention below, have every upper layer share one global KV cache produced at the midpoint. Prefill early-exits after the self-decoder. Lossless within its own forward pass, requires pretraining from scratch.
- **SwiftKV**: reroute upper layers' KV projections to read from a single earlier hidden state. Prefill skips the upper stack. An approximation of the base model, but cheap enough to recover via knowledge distillation that it can be applied to existing pretrained LLMs in hours.
- **CLA, LCKV, and MLA** fill in the rest of the design space, from fine-grained pairwise sharing to orthogonal within-layer low-rank compression.
- The single most useful frame for reasoning about any new KV-cache technique: *which layers does the prompt have to visit, and which layers own their own KV?* Everything else is implementation detail.

*Likely follow-ups: (1) an ablation of where the split point should actually live as a function of depth and task; (2) why cross-layer KV sharing works at all — a look at the empirical similarity structure of KV across depth in pretrained models; (3) whether the YOCO-style self-decoder could be adapted from a pretrained Transformer rather than trained fresh, using something like the MHA2MLA recipe.*
