---
layout: distill
title: "Modern LLM Weight Quantization — A Field Guide"
date:   2026-05-10
description: Three formats, three methods, one through-line. FP8, grouped INT4, NVFP4 — and how GPTQ / AWQ / SmoothQuant decide which numbers go where.
tags: inference quantization int4 fp8 nvfp4 gptq awq smoothquant
categories:
published: true
social: true
giscus_comments: true


authors:
  - name: Ben Athiwaratkun
    url: https://benathi.github.io

toc:
  - name: Three Formats by Example
  - subsections:
      - name: "BF16 — the baseline"
      - name: "FP8 (E4M3) — one tensor, one scale"
      - name: "INT4 — grouped, with FP16 scales"
      - name: "NVFP4 (E2M1) — two-level micro-scaling"
      - name: "Reading the four as a progression"
  - name: Why LLMs Are Hard to Quantize
  - name: GPTQ — Second-Order Weight Quantization
  - name: SmoothQuant — Move the Outliers Into the Weights
  - name: AWQ — Activation-Aware Weight Quantization
  - subsections:
      - name: "A worked example"
      - name: "Why per-output-channel groups matter"
      - name: "Two scales, two granularities"
  - name: How They Compose in Practice
  - name: What Came Next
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

> *A tour of modern post-training weight quantization for LLMs. The goal isn't to enumerate every method. It's to give you a clear picture of the three on-disk formats that actually matter, why LLMs are hard to quantize at all, and how the named methods (GPTQ, AWQ, SmoothQuant) decide which numbers go where. By the end you should be able to read `--quantization X` and place it on the map immediately.*

There are roughly three families of quantization formats you'll meet in production today: **FP8**, **grouped INT4**, and **NVFP4**. They look quite different on disk and have different hardware stories, but they're really three points on a single design progression. The cleanest way to understand them is to take the same 16 weights and watch them get squeezed into each format, with all the metadata visible. Once the formats are clear, the methods that decide which numbers go where (GPTQ, AWQ, SmoothQuant) fall into place.

## Three Formats by Example

Imagine I pull a single row out of a `down_proj` matrix in some recent dense transformer — 16 consecutive weights, with values that look like this:

```
[ 1.20, -0.40,  2.31, -1.78,  0.05,  0.82, -2.95,  3.04,
 -0.13,  1.55,  0.71, -0.66,  2.18, -1.22,  0.41, -0.08]
```

Nothing special — normal-distributed weights with magnitudes mostly under 3. Through the rest of this section I'll show you what these 16 numbers turn into in each of four storage formats.

{% include figure.html
   path="assets/img/blogs/quant-formats-layout.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

### BF16 — the baseline

The model came off the GPU during training with these weights stored as bfloat16:

- 1 sign bit · 8 exponent bits · 7 mantissa bits
- 16 bits = 2 bytes per value

For our 16 weights, that's exactly 32 bytes on disk. No metadata, no scales — every number is self-describing. This is the "ground truth" the other formats are trying to approximate. Whenever you see a benchmark say "quantization costs 0.3% perplexity," the baseline is BF16.

### FP8 (E4M3) — one tensor, one scale

FP8 keeps the floating-point structure but cuts each number to a single byte:

- 1 sign · 4 exponent · 3 mantissa = **8 bits**

The "E4M3" naming convention is just Exponent=4, Mantissa=3. The format spans roughly ±448 down to about $$2^{-6}$$ — much narrower dynamic range than BF16. So FP8 alone can't store our weight `3.04` directly with full precision.

The fix is a **per-tensor scale**. The recipe:

1. Pick some FP32 scalar $$s$$ that brings all the tensor's weights into FP8's range.
2. Store each weight as $$\text{round}(w/s)$$ cast to E4M3.
3. At inference, dequantize via $$w_{\text{fp8}} \cdot s$$.

For our 16 weights, suppose $$s = 0.05$$. Then $$w = 2.31$$ becomes $$w/s = 46.2$$. The nearest E4M3 value is $$46.0$$, which dequantizes back to $$46.0 \cdot 0.05 = 2.30$$ — we've lost 0.01 to rounding.

Storage: 16 bytes for the values plus 4 bytes for the scale, so 20 bytes for the row. Effectively about **8.06 bits per weight** — the scale overhead vanishes at tensor granularity.

Why E4M3 and not E5M2? Both fit in a byte; the question is how you split the seven non-sign bits. E5M2 (more exponent) gives you more dynamic range, less precision per value. E4M3 is the opposite. Weights need precision more than range — they live in a tight band. Gradients are the opposite. So E4M3 for weights and activations, E5M2 for gradients. NVIDIA's Transformer Engine adopted this convention and it stuck.

You see FP8 in Llama 3.1-FP8 checkpoints, in DeepSeek-V3 (which trained natively in FP8), and in vLLM via `--quantization fp8`.

### INT4 — grouped, with FP16 scales

INT4 takes a different approach: forget the floating-point structure, use integers in a small range — typically signed `−8 … 7` or unsigned `0 … 15` with a zero point for asymmetric quantization. Each weight becomes a 4-bit integer; you pack two per byte.

Naive INT4 with one scale per tensor would lose unacceptable precision. The trick: **group along the input-channel dimension**. The standard group size is 128. Each group of 128 consecutive weights gets its own FP16 scale (and optionally its own zero point).

Pretend our 16 weights are a fragment of a 128-wide group with $$\max \lvert w \rvert = 3.1$$. Then $$s = 3.1 / 7 \approx 0.443$$. Now $$w = 1.2$$ becomes $$\text{round}(1.2/0.443) = 3$$, which dequantizes to $$3 \cdot 0.443 = 1.33$$. We've shifted by 0.13 — much worse than FP8's 0.01, which is exactly why we need the small group size to keep this error in check.

Storage: 4 bits per value plus 16 bits per group of 128:

$$
4 + \frac{16}{128} = 4.125 \text{ effective bits.}
$$

With an asymmetric zero point you pay another $$16/128$$ — about 4.25 bits.

A subtle but important point: the matmul itself doesn't run at 4 bits. The standard recipe loads INT4 weights and dequantizes them to FP16 *as the matmul reads them*, then runs a normal FP16 GEMM. Fused kernels (Marlin, the GPTQ kernels, AWQ kernels) do this dequant inline so the dequantized FP16 weights never hit HBM.

This is the dominant on-disk format for community quantization right now. Look at any "Qwen2.5-32B-Instruct-AWQ" or "Llama-3-70B-GPTQ-Int4" checkpoint — under the hood, this is the layout.

### NVFP4 (E2M1) — two-level micro-scaling

NVFP4 goes one step further. The per-element format is even smaller — 4 bits, but as floating-point:

- 1 sign · 2 exponent · 1 mantissa = **4 bits**

Only 16 representable values total. They're roughly $$\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$$. A tiny vocabulary.

To make this work over a real weight distribution, NVFP4 uses **two levels of scaling**:

1. **Per-block (16 elements):** one FP8 (E4M3) scale.
2. **Per-tensor:** one FP32 scale that re-scales the FP8 block scales themselves, in case they overflow E4M3's range.

Dequantization for any individual weight is

$$
w_{\text{deq}} = w_{\text{int4}} \cdot s_{\text{block}}^{\text{(E4M3)}} \cdot s_{\text{tensor}}^{\text{(FP32)}}.
$$

Storage: 4 bits per value plus 8 bits per 16-element block plus epsilon for the tensor-level FP32:

$$
4 + \frac{8}{16} = 4.5 \text{ effective bits.}
$$

Slightly more bits per weight than INT4 — but the **important** difference isn't bits, it's hardware. Blackwell Tensor Cores consume NVFP4 *natively*. There's no dequantize-to-FP16-then-GEMM step; the matmul itself runs at 4-bit, with both operands in NVFP4. Throughput goes up by another step.

You see NVFP4 in TensorRT-LLM's NVFP4 checkpoints, in DeepSeek-R1-NVFP4, in FLUX.2 deployments — the family of models people are running on B200 and beyond.

### Reading the four as a progression

Stepping back:

| Format | Per-element | Per-group / block | Per-tensor | Effective bits |
|---|---|---|---|---|
| BF16 | 16 bits | — | — | 16 |
| FP8 (E4M3) | 8 bits | — | 1 × FP32 | 8.06 |
| INT4 grouped | 4 bits | 1 × FP16 / 128 | — | 4.125 |
| NVFP4 | 4 bits | 1 × FP8 / 16 | 1 × FP32 | 4.5 |

The progression has a single thread: **each step strips bits off the per-element representation and buys back the lost dynamic range with metadata at coarser granularity.**

- **FP8**: just lop off bits per element, one global knob to compensate.
- **INT4**: amortize 16-bit metadata across small groups to hold accuracy at 4 bits per element.
- **NVFP4**: stay 4-bit but make the per-element format itself floating-point, and make scaling hierarchical so a single tensor can span many orders of magnitude.

Once you internalize this — that the design question is always "where do you put the scales, and how often" — most of the rest of modern weight quantization falls out of it.

## Why LLMs Are Hard to Quantize

Two facts make LLM quantization fundamentally different from quantizing CNNs or smaller models.

**Retraining is impractical at this scale.** You cannot afford to re-pretrain a 70B model just to recover quantization error. Quantization-aware training (QAT) is feasible at small scale and during fine-tuning, but the actual production move at 7B–70B+ is **post-training quantization** — quantize a model that's already trained, using a tiny calibration set (a few hundred sequences) to find good scales. Everything in this post is PTQ.

**Activation outliers are real and persistent.** A small handful of activation channels — often less than 1% — carry magnitudes 100× larger than the rest. They do this *consistently across nearly every input*. They are not noise. They appear to be load-bearing for the model.

{% include figure.html
   path="assets/img/blogs/quant-activation-outliers.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

This is the entire reason **W8A8** (8-bit weights *and* 8-bit activations) is much harder than weight-only quantization. If you naively pick a single scale to quantize all activation channels to INT8, the outlier channel determines the scale and crushes the dynamic range available for the other 99%, killing accuracy.

Weight-only schemes like W4A16 or W8A16 sidestep the outlier problem entirely by leaving activations in FP16. Weight distributions are well-behaved, so even at 4 bits you can hold accuracy with the right calibration.

The field split into two questions:

1. **For weights** — how do we choose scales optimally so quantization error is minimal *for the actual workload*, not just minimum L2 from the original weights?
2. **For activations** — how do we tame outliers so we can quantize them without losing accuracy?

The next three sections walk through the most important answers.

## GPTQ — Second-Order Weight Quantization

GPTQ comes from a long lineage:

```
Optimal Brain Surgeon (1992) → OBQ → GPTQ (Frantar et al., 2022)
```

Optimal Brain Surgeon was a pruning method. Given a trained network, which weight can you set to zero with minimum impact on the loss? OBS approximated the loss as quadratic and computed the answer using the Hessian. OBQ was the quantization version: instead of pruning, pick the rounding direction for each weight using the same second-order information. GPTQ scaled OBQ to billion-parameter LLMs.

**The core idea.** Quantization is solved layer-by-layer, independently. For each linear layer with weight $$W$$ and calibration activations $$X$$, GPTQ minimizes the layer's reconstruction error:

$$
\| WX - \widehat{W}X \|_F^2.
$$

The Hessian of this objective is $$H = 2 X X^\top$$. Knowing $$H$$ tells you, for any column of $$W$$ you've already quantized, how to *correct the not-yet-quantized columns* to compensate for the error you just introduced.

**The algorithm.** Quantize the columns of $$W$$ one at a time. After quantizing column $$j$$:

1. Compute the error $$e_j = w_j - q(w_j)$$.
2. Use $$H^{-1}$$ to project that error onto the remaining unquantized columns and update them — they now absorb the impact of column $$j$$'s rounding.
3. Move to column $$j+1$$.

By the time you finish, every column has been quantized in light of every prior column's error. This is dramatically better than rounding each weight independently.

**Why it scales to 175B.** Naively this needs $$H^{-1}$$ materialized — too big for huge layers. GPTQ uses Cholesky factorization plus lazy batched updates: process columns in blocks of 128, only do the expensive $$H^{-1}$$-mediated update across blocks, do cheap in-block updates inside. Result: a 175B-parameter model quantizes in a few GPU-hours.

**Output format.** GPTQ produces weights in the **INT4 grouped** layout from the previous section. The on-disk artifact is essentially identical to AWQ's; what differs is *how the rounding decisions were made*.

## SmoothQuant — Move the Outliers Into the Weights

SmoothQuant (Xiao et al., 2022) attacks the W8A8 problem head-on.

**The observation.** Activation outliers are concentrated in specific channels, persistently. Weight distributions, by contrast, are well-behaved across channels. So the bottleneck isn't $$W$$ or $$X$$ individually — it's that quantizing $$X$$ is hard because $$X$$ has wild outliers, while $$W$$ is easy.

**The trick: a mathematical identity.** For any diagonal scaling $$\text{diag}(s)$$,

$$
Y = X W = \big(X \cdot \text{diag}(s)^{-1}\big) \cdot \big(\text{diag}(s) \cdot W\big).
$$

The product is unchanged. But you've redistributed difficulty: divide each input channel $$j$$ by $$s_j$$ (smoothing the activation outliers) and multiply each weight column $$j$$ by $$s_j$$ (transferring the range over to $$W$$).

{% include figure.html
   path="assets/img/blogs/quant-smoothquant.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

**Choosing $$s$$.** Pick

$$
s_j = \frac{\max \lvert X_j \rvert^{\alpha}}{\max \lvert W_j \rvert^{1-\alpha}},
$$

where $$\alpha \in [0, 1]$$ controls how much difficulty migrates from activations to weights. $$\alpha = 0.5$$ is the typical default; $$\alpha = 0$$ leaves activations untouched, $$\alpha = 1$$ dumps all the range into weights.

After the shift, activations are smooth and quantize cleanly to INT8 with a single per-tensor scale; weights have absorbed some outlier-ness but stay well within INT8's range.

**Where the runtime cost goes.** Zero. The $$\text{diag}(s)^{-1}$$ factor on activations folds into the previous LayerNorm or Linear's parameters; the $$\text{diag}(s)$$ factor on weights gets absorbed into $$W$$ permanently. So the smoothing happens *once, offline*. Inference runs vanilla W8A8 GEMMs with no overhead.

**What this unlocks.** The FP8 path from the formats section — both weights and activations in 8 bits, hardware-accelerated FP8 matmuls on H100 and beyond — is gated on solving the activation-outlier problem. SmoothQuant is the dominant solution.

## AWQ — Activation-Aware Weight Quantization

AWQ (Lin et al., 2023) proposes a way to determine which weights to protect during quantization by looking at the activations they'll be multiplied by, rather than at the weight values themselves.

The idea starts from how a weight actually contributes to a layer's output. The contribution of $$W_{ij}$$ to the output is $$W_{ij} \cdot X_j$$, so loss sensitivity at the layer scale is governed by $$\lvert W_{ij} \rvert \cdot \lvert X_j \rvert$$, not by $$\lvert W_{ij} \rvert$$ alone. To achieve low quantization error at the output, weights in a high-activation channel need to be quantized at finer resolution than weights in a quiet channel — the same per-element rounding error gets amplified by whatever activation it's multiplied by.

To protect the weights in these salient channels, AWQ scales them up before quantizing and divides the corresponding activation channel down to compensate:

$$
W_j \leftarrow W_j \cdot s_j, \qquad X_j \leftarrow X_j / s_j.
$$

This is the same $$\text{diag}(s)$$ identity SmoothQuant uses, applied to a different end. SmoothQuant divides outliers out of the activations to enable W8A8; AWQ multiplies salient rows up in the weights to enable W4A16.

To see what the scaling actually does to the quantization grid, take INT3 (8 bins of width 0.25, codes from $$-4$$ to $$+3$$) and suppose the salient channel has four weights clustered tightly near zero — say $$0.02$$, $$0.08$$, $$0.14$$, $$0.20$$. The grid is too coarse to tell them apart: the first two round to code 0, the next two round to code 1. Four distinct weight values collapse into two distinct codes, and two pairs of weights become indistinguishable after dequantization.

{% include figure.html
   path="assets/img/blogs/quant-awq-granularity.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

Scaling the row by $$s_j = 4$$ maps the same four weights to $$0.08$$, $$0.32$$, $$0.56$$, $$0.80$$. They now land in four different bins (codes 0, 1, 2, 3), so the channel keeps full INT3 resolution where it matters. The matching activation column is divided by 4 in compensation, so the $$X \cdot W$$ output is unchanged. The cost shows up on the other (non-salient) rows of the same group — they share the group's integer scale, so their effective resolution gets a little coarser — but their activations are small, so the additional output error is negligible.

### A worked example

To make the mechanism concrete, here's the same matmul under RTN and under AWQ with explicit numbers. I'll use INT3 with the full two's-complement range $$[-4, +3]$$ (divisor $$2^{N-1} = 4$$) on a small weight matrix $$W$$ of shape $$[C_\text{in} = 4,\, C_\text{out} = 2]$$:

$$
W = \begin{bmatrix} 1.0 & 0.8 \\ 0.2 & 0.1 \\ -0.8 & -0.4 \\ 0.5 & 0.3 \end{bmatrix}, \qquad X = (1,\ 10,\ 1,\ 1).
$$

Input channel 1 is salient — its activation magnitude is 10× the others. This is the channel that can contribute the most to quantization error.

Quantization groups run along the input-channel dimension within each output channel. With group size $$= C_\text{in} = 4$$, that gives two groups total — one per output column — each carrying its own integer scale $$s_\text{int}$$. For each group, $$s_\text{int} = \max\lvert W\rvert / 4$$. Codes are $$\text{code} = \text{clip}(\text{round}(W / s_\text{int}),\ -4,\ +3)$$ and dequantization is $$\widehat{W} = \text{code} \cdot s_\text{int}$$. The quantity to track, per element, is the activation-weighted error $$\lvert X[j] \cdot \varepsilon[j] \rvert$$ where $$\varepsilon = W - \widehat{W}$$ — that's what shows up in the layer output.

{% include figure.html
   path="assets/img/blogs/quant-awq-rtn-percolumn.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

Start with round-to-nearest (RTN), no AWQ. Column 0 scale: $$s_{\text{int},0} = 1.0/4 = 0.25$$. Column 1 scale: $$s_{\text{int},1} = 0.8/4 = 0.20$$.

Column 0:

| $$j$$ | $$W$$ | code | $$\widehat{W}$$ | $$\varepsilon$$ | $$\lvert X[j]\cdot\varepsilon[j]\rvert$$ |
|---|---|---|---|---|---|
| 0 | 1.0 | 3 (clip from 4) | 0.75 | +0.25 | 0.25 |
| 1 | **0.2** | 1 | 0.25 | −0.05 | **0.50** |
| 2 | −0.8 | −3 | −0.75 | −0.05 | 0.05 |
| 3 | 0.5 | 2 | 0.50 | 0 | 0 |

Column 0 sum: **0.80**.

Column 1:

| $$j$$ | $$W$$ | code | $$\widehat{W}$$ | $$\varepsilon$$ | $$\lvert X[j]\cdot\varepsilon[j]\rvert$$ |
|---|---|---|---|---|---|
| 0 | 0.8 | 3 (clip) | 0.60 | +0.20 | 0.20 |
| 1 | **0.1** | 1 | 0.20 | −0.10 | **1.00** |
| 2 | −0.4 | −2 | −0.40 | 0 | 0 |
| 3 | 0.3 | 2 | 0.40 | −0.10 | 0.10 |

Column 1 sum: **1.30**. RTN total: **2.10**. Salient-row contribution: $$0.50 + 1.00 = 1.50$$.

The salient row dominates because its small per-element rounding error gets multiplied by a 10× activation. A 0.10 weight error in row 1 contributes 1.00 to the output error by itself.

Now apply AWQ. Boost the salient row by 4× and divide $$X[1]$$ by 4 to compensate:

$$
s = (1,\ 4,\ 1,\ 1), \qquad W' = \text{diag}(s)\cdot W, \qquad X' = X / s.
$$

After scaling, $$W'[1,:] = (0.8,\ 0.4)$$ and $$X'[1] = 10/4 = 2.5$$. $$s_\text{int}$$ does not change for either group: $$0.8 < 1.0$$ in column 0 and $$0.4 < 0.8$$ in column 1, so the column maxes — and therefore the group scales — stay where they were.

Column 0 (AWQ):

| $$j$$ | $$W'$$ | code | $$\widehat{W'}$$ | $$\varepsilon'$$ | $$\lvert X'[j]\cdot\varepsilon'[j]\rvert$$ |
|---|---|---|---|---|---|
| 0 | 1.0 | 3 (clip) | 0.75 | +0.25 | 0.25 |
| 1 | **0.8** | 3 | 0.75 | +0.05 | **0.125** |
| 2 | −0.8 | −3 | −0.75 | −0.05 | 0.05 |
| 3 | 0.5 | 2 | 0.50 | 0 | 0 |

Sum: **0.425**. The salient row's code went from `1` to `3` — same $$s_\text{int} = 0.25$$, but the row now occupies a higher-resolution part of the integer range.

Column 1 (AWQ):

| $$j$$ | $$W'$$ | code | $$\widehat{W'}$$ | $$\varepsilon'$$ | $$\lvert X'[j]\cdot\varepsilon'[j]\rvert$$ |
|---|---|---|---|---|---|
| 0 | 0.8 | 3 (clip) | 0.60 | +0.20 | 0.20 |
| 1 | **0.4** | 2 | 0.40 | 0 | **0** |
| 2 | −0.4 | −2 | −0.40 | 0 | 0 |
| 3 | 0.3 | 2 | 0.40 | −0.10 | 0.10 |

Sum: **0.30**. The salient row's code is 2 with *zero* quantization error — it landed exactly on a representable point.

AWQ total: **0.725**. Salient-row contribution: $$0.125 + 0 = 0.125$$.

| | Total $$\sum \lvert X\varepsilon \rvert$$ | Salient-row contribution |
|---|---|---|
| RTN baseline | 2.10 | 1.50 |
| AWQ | 0.725 | 0.125 |
| Improvement | ~3× | 12× |

The salient row's quantization-relevant magnitude has moved into a higher-resolution part of the integer code range. Non-salient rows in the same group take a small accuracy hit in exchange, but their activations are small enough that it doesn't matter at the output.

### Why per-output-channel groups matter

There's a structural property baked into the example that's easy to skip past: quantization groups run along the input-channel dimension within each output channel — a group is a vertical slice of one output column. That happens to be the hardware-favored layout (matmul kernels parallelize across output channels, one column's weights are contiguous in row-major storage), so it's not a coincidence. But the structural fact also matters mathematically.

If groups instead ran within a row (one fixed input channel, all output columns), then $$s_j$$ would scale the entire group uniformly. The group's $$s_\text{int}$$ would scale up by the same factor, and the integer codes would be algebraically identical to the no-AWQ case:

$$
\text{round}\!\left(\frac{s_j \cdot W[j, k]}{s_j \cdot s_\text{int}}\right) = \text{round}\!\left(\frac{W[j, k]}{s_\text{int}}\right).
$$

The $$s_j$$ factors cancel and AWQ has no effect.

The per-output-channel grouping convention is what lets the per-channel pre-scale $$s_j$$ redistribute magnitude *within* each group rather than be absorbed by the group scale.

### Two scales, two granularities

There are two scales here, both running along the input-channel axis, doing different jobs:

- $$s_j$$ is the AWQ pre-scale. One per input channel (one per row of $$W$$). Multiplies salient rows up; the corresponding activation column is divided down to compensate. Determined by activation statistics.
- $$s_\text{int}$$ is the integer quantization step. One per (output channel × group of 128 input channels). Determined by weight magnitudes within the group.

Both live along the input-channel axis, but $$s_j$$ sits at finer granularity than $$s_\text{int}$$. That granularity gap is the structural reason AWQ has any effect: the salient row's pre-scaled values shift it toward the high-magnitude end of the integer code range without forcing the group scale to grow proportionally, so salient elements end up using higher-resolution codes while non-salient rows in the same group accept coarser resolution.

In practice, $$s$$ is chosen by a small grid search per channel on a calibration set, minimizing layer-output MSE. AWQ's authors found a parametrized form $$s_j = (\max \lvert X_j \rvert)^{\alpha}$$ works as well as searching freely, with a single $$\alpha$$ per layer.

AWQ produces the same INT4 grouped on-disk format as GPTQ. The output is hardware-friendly — no mixed precision, no channel reordering, easy fused dequant kernels. It's the current default for deployed W4A16 inference: llama.cpp, vLLM's AWQ path, and TensorRT-LLM all support it.

## How They Compose in Practice

A reading of the modern stack:

- **GPTQ and AWQ are both weight-only and roughly interchangeable.** They produce the same on-disk format. Quality differences are usually within noise on standard benchmarks. Choice usually comes down to which kernel runs faster on your target hardware, or which checkpoint someone already published.
- **SmoothQuant is orthogonal.** It preconditions activations and pairs with either weight method when you also want low-bit activations.
- **For W4A16 INT4 deployment** — AWQ or GPTQ, no SmoothQuant needed (activations stay FP16).
- **For W8A8 FP8 deployment** — SmoothQuant + per-tensor scales for both, no GPTQ/AWQ needed (weights and activations both quantize cleanly once activations are smoothed).
- **For NVFP4 deployment** — the format is hardware-natively defined, so the calibration recipe is more about choosing block scales than picking a method. SmoothQuant-like preconditioning still helps for the activation half.

The canonical question for a new model is: which deployment regime is the target? That picks the format, which picks the calibration recipe.

## What Came Next

A non-exhaustive map of where active research went, organized by what each line is attacking.

**Rotation-based outlier elimination — QuaRot, SpinQuant.** Rather than transferring outlier-ness from activations to weights (SmoothQuant), rotate the weight and activation matrices by orthogonal transformations chosen so outliers disappear in the rotated coordinate frame. Both rotated tensors have well-behaved distributions; both can be quantized aggressively. This is what currently makes **W4A4** quantization work at modern model scales.

**Sub-4-bit weights — QuIP, QuIP#.** Lattice codebooks plus incoherence preprocessing to push weight precision below 4 bits without falling off a quality cliff. Practical at 2–3 bits per weight today.

**Quantization-aware fine-tuning — QLoRA.** NF4 (a 4-bit format with a non-uniform code optimized for normally-distributed weights) plus double quantization (quantize the scales themselves). Enables fine-tuning a 70B model on a single GPU without quality loss.

**Native low-bit training — BitNet, BitNet b1.58.** The endpoint of "quantize as much as possible" — train models from scratch with ternary $$\{-1, 0, +1\}$$ weights ($$\log_2 3 \approx 1.58$$ bits per weight). Quality holds at 3B parameters; the open question is whether it scales further.

The lineage is consistent. Every advance is recovering accuracy at lower bit widths by getting smarter about *which weights matter* (AWQ, GPTQ), *how to reshape distributions* (SmoothQuant, QuaRot), or *what code to use* (NF4, lattice codebooks).

## Takeaways

- The three formats — **FP8**, **grouped INT4**, **NVFP4** — sit on a single progression: each strips bits per element and buys back range with metadata at coarser granularity.
- LLM quantization is hard for two specific reasons: PTQ-only at scale, and persistent activation outliers.
- **GPTQ** uses second-order info to round each weight in light of the others' errors. **AWQ** identifies salient weights via activation magnitudes and protects them. **SmoothQuant** migrates the activation-outlier problem into the weights, where it's tractable.
- All three methods produce or unlock one of the three formats. Picking a deployment target picks the recipe.
- Where the field is going: **rotations** (QuaRot/SpinQuant) for W4A4, **lattice codebooks** for sub-4-bit, **native low-bit training** (BitNet) for the endpoint.
