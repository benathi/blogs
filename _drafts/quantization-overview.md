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
  - name: Quantization as Binning
  - subsections:
      - name: "Why scale granularity matters"
      - name: "INT4 staircase"
      - name: "NVFP4 staircase"
      - name: "MXFP4 staircase"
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
  - name: Practical Quantization with ModelOpt
  - subsections:
      - name: "Why hardware-native formats simplify the algorithm step"
      - name: "NVFP4 in practice"
      - name: "How AWQ fits in if you want it"
      - name: "A concrete one-layer example (TODO)"
      - name: "The same pattern on Hopper with FP8"
  - name: What to do today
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

A 70-billion-parameter LLM stored in BF16 occupies about 140 GB of memory — more than fits on a single H100 (80 GB), and well past anything a consumer GPU could hold. The same model in NVFP4 is around 35 GB, which fits on a single consumer-grade GPU with room left for the KV cache and activations. Quantization is the set of techniques that lets us go from the first number to the second while keeping most of the model's quality.

Modern LLM quantization has a fairly sprawling vocabulary — formats like FP8, grouped INT4, NVFP4, and MXFP4, and algorithms like GPTQ, AWQ, SmoothQuant, and QuaRot. A natural way to organize all of this is by *era*, based on what matmul precision the hardware natively supports. In the first era (pre-Volta), the hardware floor is FP32 and quantization is mostly a research topic. In the second era (Volta through Ada Lovelace, roughly 2017–2024), FP16 tensor cores become the hardware floor, and reaching INT8 or INT4 at deployment requires algorithmic work on top — SmoothQuant for the activation side, AWQ or GPTQ for the weight side. In the third era (Hopper and Blackwell, from 2023 onward), the hardware can execute the matmul natively at the deployment precision — FP8 on Hopper, NVFP4 and MXFP4 on Blackwell. The algorithm step largely collapses: round-to-nearest works for weights, calibration is light, and the engineering effort shifts from the quantization algorithm to the kernel and the deployment recipe.

In this blog post, we will walk through the formats and algorithms from these three eras. We will look at quantization from two complementary angles: as a *binning* problem (how each format partitions the value space) and as a *deployment* problem (which algorithm we actually run to get the bins to land well). By the end, the reader should be able to look at a flag like `--quantization X`, place it in the right era, and reason about what tradeoffs it implies.

The three families of formats we will focus on are **FP8**, **grouped INT4**, and **NVFP4**. Once the formats are clear, the named algorithms (GPTQ, AWQ, SmoothQuant) that decide which values to store will follow naturally.

## Quantization as Binning

Before we look at specific format layouts, it is helpful to think about quantization in general as the act of partitioning a continuous range of values into a discrete set of bins. Every input value $$x$$ is mapped to the bin it falls into, and on dequantization the bin is read back as a single representative value (typically the center of the bin). The quality of a quantization scheme is captured by how the bins are placed: how many bins, how wide they are, where they are concentrated, and whether the spacing is uniform.

To see why bin placement matters in practice, let's start with a small numerical example before getting into the bin structure of each format.

### Why scale granularity matters

Consider an 8-element tensor with values

$$
W = (0.05,\ 0.08,\ 0.30,\ 0.50,\ 1.00,\ 1.50,\ 8.00,\ 10.00),
$$

and a group size of 2, so the tensor partitions into four blocks of two elements each. We will compare two INT4 quantization schemes on these eight values:

- **Per-tensor scale (one scale for all 8 values):** a single scale fit to the global max ($$\max\lvert W\rvert = 10$$), which gives $$s = 10/7 \approx 1.43$$.
- **Per-block scale (one scale per pair):** four scales, each fit to the local max of its pair. These work out to $$s_1 = 0.08/7 \approx 0.011$$ for the first block, $$s_2 = 0.5/7 \approx 0.071$$ for the second, $$s_3 = 1.5/7 \approx 0.214$$ for the third, and $$s_4 = 10/7 \approx 1.43$$ for the fourth.

Quantizing and dequantizing each value under both schemes gives:

| pos | original | per-tensor dequant | per-block dequant |
|---|---|---|---|
| 0 | 0.05 | 0.000 | 0.046 |
| 1 | 0.08 | 0.000 | 0.080 |
| 2 | 0.30 | 0.000 | 0.286 |
| 3 | 0.50 | 0.000 | 0.500 |
| 4 | 1.00 | 1.429 | 1.071 |
| 5 | 1.50 | 1.429 | 1.500 |
| 6 | 8.00 | 8.571 | 8.571 |
| 7 | 10.00 | 10.000 | 10.000 |

Notice what happens under the per-tensor scheme: the four smallest values (positions 0–3) all round to bin 0 and dequantize to exactly zero. The per-tensor scale of $$1.43$$ is far too coarse to resolve any of them, so they are effectively erased by quantization. Under the per-block scheme, each pair has its own scale fit to its own local range, so even the smallest values are preserved with reasonable accuracy.

{% include figure.html
   path="assets/img/blogs/quant-8-values.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

The top panel of the figure plots the values on a symlog y-axis (so both small and large magnitudes are visible), and the bottom panel plots the per-element reconstruction error. The per-tensor errors on positions 0–3 are equal to the original values themselves (since the dequantized values are all zero), while the per-block errors on the same positions are nearly negligible. Summing across all eight positions, the per-tensor scheme accumulates about $$2.00$$ of reconstruction error and the per-block scheme accumulates about $$0.66$$ — roughly a 3× improvement, driven mostly by the four small values that per-tensor could not represent. (Position 6 has the same error under both schemes, since the largest block's scale happens to equal the per-tensor scale.)

This is the central reason that both INT4 grouped (group size 128) and NVFP4 / MXFP4 (block size 16 or 32) use per-block scales rather than a single per-tensor scale. The general pattern is that smaller group sizes give more granular local scaling and therefore better adaptation to magnitude variation within the tensor — at the cost of additional metadata (one more scale value per group).

The NVFP4 format goes one step further by using **two-level scaling**: it carries both a per-block FP8 scale and a per-tensor FP32 scale. The per-tensor scale exists for an extreme version of the same problem — if the per-block scales themselves vary by more than the FP8 range can express ($$\pm 448$$ for E4M3), the per-block scales would overflow. The per-tensor FP32 scale multiplies all of the per-block scales together, which lets the tensor span essentially any dynamic range while keeping each per-block scale representable in FP8. In practice, this two-level scheme combines the local resolution benefits of per-block scaling with the unlimited dynamic range of per-tensor scaling.

Having seen how scale granularity affects reconstruction quality, we can now look at what the bins themselves look like for each of the three formats. A natural way to visualize a format's bins is to plot the function $$\hat{x} = \text{dequant}(\text{quant}(x))$$ against the true input value $$x$$. The resulting plot is a staircase, where every horizontal step corresponds to one bin and the height of the step is the dequantized value for that bin. Wherever the staircase deviates from the identity line $$y = x$$, we are losing precision to the quantization step. The plots below are produced by a small Python script ([download it here]({{ "/assets/code/quantize_staircase.py" | relative_url }})) that implements each format and computes $$\text{dequant}(\text{quant}(x))$$ across a dense input range.

### INT4 staircase

For INT4 quantization with a per-group scale $$s = \max\lvert W \rvert / 7$$, the bins are uniformly spaced with width $$s$$. There are 15 distinct bins in total — one for each code value in $$\{-7, -6, \ldots, +7\}$$ (the code $$-8$$ is dropped in the symmetric convention). Any input value larger than $$\max\lvert W \rvert$$ in magnitude is clipped to the extreme bin.

{% include figure.html
   path="assets/img/blogs/quant-staircase-int4.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

In the plot, the staircase has a constant step width because the bin spacing is uniform. The flat plateaus at the top and bottom of the range are the clipping regions, where any input value beyond $$\pm \max\lvert W \rvert$$ gets mapped to the corresponding extreme bin.

### NVFP4 staircase

NVFP4 uses an E2M1 per-element format, which has 15 distinct representable values. These values are *not* uniformly spaced: the representable set is $$\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$$. After scaling by a per-block scale $$s = \max\lvert W \rvert / 6$$, the bins inherit this non-uniform spacing — narrower near zero and wider at the extremes.

{% include figure.html
   path="assets/img/blogs/quant-staircase-nvfp4.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

The narrower bins near zero mean that small values are quantized with higher resolution, which is typically desirable since weight distributions in LLMs are concentrated around zero. The wider bins at the extremes give up some absolute precision for high-magnitude values, but the *relative* error stays modest because the values themselves are large.

### MXFP4 staircase

MXFP4 uses the same E2M1 per-element format as NVFP4, so the per-element representable values are identical. The difference is in the per-block scale: NVFP4 uses an FP8 (E4M3) scale that can take any value, while MXFP4 uses an E8M0 scale that must be a power of 2. The block size is also larger (32 for MXFP4 vs 16 for NVFP4).

{% include figure.html
   path="assets/img/blogs/quant-staircase-mxfp4.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

Within a single block, the MXFP4 staircase is identical in shape to the NVFP4 staircase. The difference between the two formats lies in the per-block scale, not in the per-element step pattern. Since MXFP4's E8M0 scale is constrained to powers of 2, the actual scale used may be slightly different from $$\max\lvert W \rvert / 6$$ (which is what NVFP4 would use exactly). The worst case happens when $$\max\lvert W\rvert / 6$$ falls geometrically halfway between two powers of 2, for instance around $$\sqrt{2} \approx 1.41$$: MXFP4 must round it to either $$1$$ or $$2$$, which makes the bin width up to $$\sqrt{2}$$ times larger or smaller than what NVFP4 would use exactly. In typical weight distributions this introduces only a small additional error, but it is worth knowing the per-element rounding behavior is otherwise the same as NVFP4.

## Three Formats by Example

To make things concrete, let's consider a single row of 16 weights from a `down_proj` matrix in a recent dense transformer:

```
[ 1.20, -0.40,  2.31, -1.78,  0.05,  0.82, -2.95,  3.04,
 -0.13,  1.55,  0.71, -0.66,  2.18, -1.22,  0.41, -0.08]
```

The values are nothing unusual — they are roughly normally distributed with magnitudes mostly under 3. Throughout this section, we will see what these 16 numbers turn into when stored in each of the four formats: BF16, FP8, INT4 grouped, and NVFP4.

{% include figure.html
   path="assets/img/blogs/quant-formats-layout.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

### BF16 — the baseline

After training on the GPU, the model weights are typically stored in bfloat16 format:

- 1 sign bit · 8 exponent bits · 7 mantissa bits
- 16 bits = 2 bytes per value

For our 16 weights, that comes to exactly 32 bytes on disk. There is no associated metadata or scale factor; each value is self-describing. We will use BF16 as the "ground truth"[^bf16-baseline] against which the other formats are compared. When a quantization benchmark reports something like "0.3% perplexity loss," the baseline is BF16.

[^bf16-baseline]: BF16 is not really ground truth in any absolute sense — it is the precision the model was trained in, which itself carries some numerical drift relative to FP32 due to BF16's limited 7-bit mantissa. For post-training quantization analysis, however, BF16 (or whichever precision the model was actually trained in) is the relevant baseline, since the goal is to preserve the model's *trained* behavior rather than to recover a hypothetical infinite-precision ideal.

### FP8 (E4M3) — one tensor, one scale

FP8 keeps the floating-point structure but reduces each number to a single byte:

- 1 sign · 4 exponent · 3 mantissa = **8 bits**

The "E4M3" name refers to the bit allocation: Exponent=4, Mantissa=3. The format spans roughly ±448 down to about $$2^{-6}$$, which is a much narrower dynamic range than BF16. As a result, FP8 alone cannot store our weight $$3.04$$ directly with full precision.

To overcome this, FP8 quantization typically uses a **per-tensor scale**. The procedure is:

1. Pick an FP32 scalar $$s$$ that brings all weights in the tensor into the FP8 representable range.
2. Store each weight as $$\text{round}(w/s)$$ cast to E4M3.
3. At inference, dequantize via $$w_{\text{fp8}} \cdot s$$.

For our 16 weights, suppose we pick $$s = 0.05$$. Then $$w = 2.31$$ becomes $$w/s = 46.2$$. The nearest E4M3 value is $$46.0$$, which dequantizes back to $$46.0 \cdot 0.05 = 2.30$$ — a rounding error of $$0.01$$.

The total storage is 16 bytes for the FP8 values plus 4 bytes for the scale, for a total of 20 bytes for the row. This works out to about **8.06 effective bits per weight**, since the per-tensor scale overhead is negligible at this granularity.

FP8 actually comes in two variants — E4M3 and E5M2 — and we use E4M3 for weights and activations.[^e4m3]

In practice, FP8 is used in Llama 3.1-FP8 checkpoints, in DeepSeek-V3 (which was trained natively in FP8), and in vLLM via the flag `--quantization fp8`.

[^e4m3]: Both variants fit in a byte; the question is how to split the seven non-sign bits. E5M2 has more exponent bits and gives more dynamic range with less precision per value, while E4M3 has the opposite tradeoff. For weights and activations, the value range is tight and we want precision. For gradients, dynamic range matters more because they often have outliers. NVIDIA's Transformer Engine adopted the convention of E4M3 for weights and activations and E5M2 for gradients, and this convention has become standard.

### INT4 — grouped, with FP16 scales

INT4 takes a different approach by replacing the floating-point representation with small signed integers — typically in the range `−8 … 7`, or unsigned `0 … 15` with an additional zero point for asymmetric quantization. Each weight becomes a 4-bit integer, and two integers are packed per byte.

A naive INT4 representation with a single scale per tensor would lose too much precision. The standard solution is to **group along the input-channel dimension**: each group of 128 consecutive weights along that axis gets its own FP16 scale (and optionally its own zero point). The group size of 128 has become a community default.

To see how this works concretely, suppose our 16 weights are a fragment of a 128-wide group whose $$\max \lvert w \rvert = 3.1$$. Then the group scale is $$s = 3.1 / 7 \approx 0.443$$. The weight $$w = 1.2$$ becomes $$\text{round}(1.2/0.443) = 3$$ after quantization, which dequantizes to $$3 \cdot 0.443 = 1.33$$. The reconstruction error is $$0.13$$, which is much larger than FP8's $$0.01$$ from the previous example. This is exactly why we need the small group size — to keep this error from growing too large.

The total storage is 4 bits per value plus 16 bits per group of 128:

$$
4 + \frac{16}{128} = 4.125 \text{ effective bits per weight.}
$$

With an asymmetric zero point, we add another $$16/128$$ for a total of about 4.25 bits.

One subtle but important point is that the matmul itself does not run at 4 bits. The standard recipe loads INT4 weights from HBM and dequantizes them to FP16 *as the matmul reads them*, then runs a normal FP16 GEMM. Fused kernels (such as Marlin, GPTQ kernels, and AWQ kernels) perform this dequantization inline in registers, so the dequantized FP16 weights never touch HBM.

The grouped INT4 format is the dominant on-disk format for community quantization today. Most checkpoints with names like `Qwen2.5-32B-Instruct-AWQ` or `Llama-3-70B-GPTQ-Int4` use this layout.

### NVFP4 (E2M1) — two-level micro-scaling

NVFP4 takes the direction one step further. Each element is still 4 bits, but represented as a small floating-point value rather than an integer:

- 1 sign · 2 exponent · 1 mantissa = **4 bits**

There are only 16 representable values total, approximately $$\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$$ — a very small vocabulary of representable values.

To handle a typical weight distribution with only 16 representable values, NVFP4 uses **two levels of scaling**:

1. **Per-block (16 elements):** one FP8 (E4M3) scale.
2. **Per-tensor:** one FP32 scale that re-scales the FP8 block scales themselves, in case any block scale overflows the E4M3 range.

Dequantization for any individual weight is given by

$$
w_{\text{deq}} = w_{\text{int4}} \cdot s_{\text{block}}^{\text{(E4M3)}} \cdot s_{\text{tensor}}^{\text{(FP32)}}.
$$

The total storage is 4 bits per value plus 8 bits per 16-element block (for the block scale), plus a negligible per-tensor FP32:

$$
4 + \frac{8}{16} = 4.5 \text{ effective bits per weight.}
$$

This is slightly more bits per weight than INT4 grouped, but the more important difference is hardware support. Blackwell Tensor Cores consume NVFP4 *natively*, so there is no dequantize-to-FP16 step at all — the matmul itself runs at 4 bits with both operands in NVFP4. This gives an additional throughput improvement on top of the bandwidth savings.

NVFP4 is used in TensorRT-LLM's NVFP4 checkpoints, in DeepSeek-R1-NVFP4, in FLUX.2 deployments, and in other models targeted at B200 and beyond.

### Reading the four as a progression

Stepping back, we can summarize the four formats in a single table:

| Format | Per-element | Per-group / block | Per-tensor | Effective bits |
|---|---|---|---|---|
| BF16 | 16 bits | — | — | 16 |
| FP8 (E4M3) | 8 bits | — | 1 × FP32 | 8.06 |
| INT4 grouped | 4 bits | 1 × FP16 / 128 | — | 4.125 |
| NVFP4 | 4 bits | 1 × FP8 / 16 | 1 × FP32 | 4.5 |

Across the four formats, we see a common pattern: **each step reduces the per-element bit-width and compensates for the lost dynamic range with additional metadata at coarser granularity.**

- **FP8** reduces each element to 8 bits and uses a single per-tensor scale to compensate.
- **INT4** further reduces each element to 4 bits and amortizes a 16-bit FP16 scale across every group of 128 elements.
- **NVFP4** stays at 4 bits per element, but uses a floating-point per-element format with a hierarchical scaling scheme that lets a single tensor span many orders of magnitude in value.

Once we see this pattern, the design question for any new low-bit format reduces to *where to place the scales and how often*. Most of the rest of modern weight quantization follows from this framing.

## Why LLMs Are Hard to Quantize

The reason LLM quantization is fundamentally different from quantizing CNNs or smaller models comes down to two facts about LLMs in practice.

The first is that retraining is impractical at the scale of modern LLMs. We cannot afford to re-pretrain a 70B-parameter model just to recover the accuracy lost from quantization. While quantization-aware training (QAT) is feasible at smaller scales and during fine-tuning, the standard production approach at 7B–70B+ is **post-training quantization** (PTQ): we take an already-trained model and use a small calibration set of a few hundred sequences to find good quantization scales. Everything we discuss in this post is in the PTQ regime.

The second fact is that LLMs have persistent activation outliers. In a typical decoder-only transformer, a small set of input channels in the attention output projection and the FFN down-projection — often only a handful per layer, well under 1% of the hidden dimension — carry activation magnitudes that are roughly 50× to 100× larger than the rest. These outlier channels are not noise: they appear consistently across nearly every token, persist through most of the layer stack, and appear to be load-bearing for the model's performance.

{% include figure.html
   path="assets/img/blogs/quant-activation-outliers.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

The presence of these outliers is the main reason that **W8A8** (8-bit weights *and* 8-bit activations) is much harder than weight-only quantization. If we naively pick a single scale to quantize all activation channels to INT8, the outlier channel determines the scale and crushes the dynamic range available for the remaining 99% of channels, which degrades accuracy significantly.

In contrast, weight-only schemes like W4A16 or W8A16 sidestep the outlier problem entirely by leaving the activations in FP16. The weight distributions in LLMs are typically well-behaved, so even at 4 bits we can hold accuracy with the right calibration.

These two facts split the quantization literature into two threads:

1. **For weights:** how do we choose the quantization scales optimally, so that the quantization error is small *with respect to the actual workload*, not just the L2 distance from the original weights?
2. **For activations:** how do we handle the outliers so we can quantize activations down to low precision without losing accuracy?

In the next three sections, we will walk through the most influential answers from each thread.

## GPTQ — Second-Order Weight Quantization

GPTQ comes from a long lineage of methods that use second-order information for weight selection:

```
Optimal Brain Surgeon (1992) → OBQ → GPTQ (Frantar et al., 2022)
```

Optimal Brain Surgeon was originally a pruning method for trained neural networks. It approximated the loss surface as quadratic and used the Hessian to identify which weight could be set to zero with minimum impact on the loss. OBQ realized that the same Hessian-based decision used to pick which weight to prune could also pick which way to round each weight under quantization. GPTQ then scaled OBQ to billion-parameter LLMs.

The core idea of GPTQ is to solve quantization layer-by-layer, independently. For each linear layer with weight $$W$$ and calibration activations $$X$$, GPTQ minimizes the layer's output reconstruction error:

$$
\| WX - \widehat{W}X \|_F^2.
$$

The Hessian of this objective is $$H = 2 X X^\top$$. Knowing $$H$$ tells us, for any column of $$W$$ that we have already quantized, how to *correct the not-yet-quantized columns* to compensate for the error introduced by the quantization.

Concretely, the algorithm quantizes the columns of $$W$$ one at a time. After quantizing column $$j$$:

1. Compute the error $$e_j = w_j - q(w_j)$$.
2. Use $$H^{-1}$$ to project this error onto the remaining unquantized columns and update them, so they absorb the impact of column $$j$$'s rounding.
3. Move on to column $$j+1$$.

By the time we finish all columns, every column has been quantized in light of every prior column's error. This is significantly better than rounding each weight independently.

A practical concern is that a naive implementation needs $$H^{-1}$$ materialized in memory, which is too large for very wide layers. GPTQ uses a Cholesky factorization together with lazy batched updates to make this tractable — columns are processed in blocks of 128, and only the expensive $$H^{-1}$$-mediated updates are performed across blocks, while cheap in-block updates are performed inside each block. As a result, a 175B-parameter model can be quantized in a few GPU-hours.

The output of GPTQ is a quantized model in the same **INT4 grouped** layout we discussed in the previous section. The on-disk format is essentially identical to AWQ's; the two methods differ in how the rounding decisions are made, not in the format itself.

## SmoothQuant — Move the Outliers Into the Weights

SmoothQuant (Xiao et al., 2022) targets the W8A8 problem directly. The key way to think about it is as a *budget allocation* problem. INT8 gives us 256 codes, a fixed budget, to represent every channel of the activations in a tensor. When one outlier channel carries magnitudes that are 100× the others, the per-tensor scale must be large enough to fit that outlier, which leaves only a handful of codes worth of resolution for the other 99% of channels. The outlier has consumed most of the activation's budget.

The insight behind SmoothQuant is that we do not have to pay for the outlier from the activation budget at all. The weights have their own INT8 budget, and the weight distribution is well-behaved (no outliers), so the weight budget has plenty of slack. SmoothQuant pays for the activation outlier out of the weight budget instead, where there is more room to absorb it.

The mechanism is a mathematical identity. For any diagonal scaling matrix $$\text{diag}(s)$$,

$$
Y = X W = \big(X \cdot \text{diag}(s)^{-1}\big) \cdot \big(\text{diag}(s) \cdot W\big).
$$

The product $$XW$$ is unchanged, but the outlier-ness has moved between activations and weights: each input channel $$j$$ is divided by $$s_j$$, which smooths the activation outlier, and each weight column $$j$$ is multiplied by $$s_j$$, which absorbs the dynamic range into $$W$$.

{% include figure.html
   path="assets/img/blogs/quant-smoothquant.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

To see this concretely with numbers, let's consider a small 4-channel example. The input activation is $$X = (1, 16, 1, 1)$$, where channel 1 has a 16× outlier, and the weights are uniform $$W = (0.5, 0.5, 0.5, 0.5)$$. We will quantize to INT4 for visual clarity (15 codes); the same effect applies at INT8 but is less visible. The true matmul output is $$Y = X \cdot W = 9.5$$.

Without smoothing, the INT4 quantization scale on $$X$$ is set by the outlier: $$\max\lvert X\rvert / 7 = 16/7 \approx 2.29$$. The outlier itself is preserved exactly (code 7, dequant 16), but all three small values round to code 0 and dequantize to zero. The outlier has eaten the entire INT4 budget. The quantized output of the matmul is $$Y_\text{q} \approx 8.0$$, off by $$1.5$$ from the true value.

With SmoothQuant at $$\alpha = 0.5$$ and uniform weights, the scaling factors work out to $$s = (1, 4, 1, 1)$$. After applying them, we have $$X' = X / s = (1, 4, 1, 1)$$ — the outlier has shrunk from 16× to 4× — and $$W' = W \cdot s = (0.5, 2.0, 0.5, 0.5)$$, so the weights now carry a 4× "outlier" in channel 1 in exchange. Both $$X'$$ and $$W'$$ quantize cleanly to INT4: the small values of $$X'$$ round to code 2 (dequant $$\approx 1.14$$) instead of being erased, and the weights' modest dynamic range still fits well within INT4. The quantized matmul output is now $$Y_\text{q} \approx 9.96$$, off by only $$0.46$$ from the true value — roughly a $$3\times$$ reduction in matmul error from a single channel-wise scaling step.

The choice of $$s_j$$ used by SmoothQuant is

$$
s_j = \frac{\max \lvert X_j \rvert^{\alpha}}{\max \lvert W_j \rvert^{1-\alpha}},
$$

where $$\alpha \in [0, 1]$$ is a hyperparameter that controls how much of the quantization difficulty migrates from activations to weights. The default is $$\alpha = 0.5$$. The extremes are $$\alpha = 0$$ (activations untouched) and $$\alpha = 1$$ (all the range absorbed into the weights).

After this shift, the activations are smooth enough to quantize cleanly to INT8 with a single per-tensor scale, and the weights have absorbed some outlier-ness from the activations but remain well within INT8's range.

The runtime cost of SmoothQuant is essentially zero. The $$\text{diag}(s)^{-1}$$ factor on the activations folds into the previous LayerNorm or Linear layer's parameters, and the $$\text{diag}(s)$$ factor on the weights is absorbed into $$W$$ permanently before quantization. The smoothing therefore happens *once, offline*, and the inference engine runs a vanilla W8A8 GEMM with no SmoothQuant-specific logic at runtime.

What SmoothQuant enables in practice is the FP8 path from the formats section. Running both weights and activations in 8 bits — and benefiting from hardware-accelerated FP8 matmuls on H100 and beyond — depends on first solving the activation-outlier problem, and SmoothQuant is the dominant solution used in production today.

## AWQ — Activation-Aware Weight Quantization

AWQ (Lin et al., 2023) is built on two distinct insights stacked together. The first — the conceptual one — is that *the salient weights in a layer are not the ones with the largest magnitude, but the ones aligned with the input channels that carry the largest activation magnitudes*. The contribution of a weight $$W_{ij}$$ to the layer's output is $$W_{ij} \cdot X_j$$, so the loss sensitivity at the layer scale is governed by $$\lvert W_{ij} \rvert \cdot \lvert X_j \rvert$$, not by $$\lvert W_{ij} \rvert$$ alone. A small weight that gets multiplied by a large activation is more important to quantize precisely than a large weight that gets multiplied by a small activation. The surprising part is that saliency does not live in the weight tensor itself; it lives in the *activations* the weight tensor is multiplied with. AWQ uses activation statistics from a calibration set to identify which input channels are the salient ones, since the same per-element rounding error gets amplified by whatever activation it is multiplied by.

The second insight is the *mechanism* — once we know which input channels are salient, how do we actually preserve precision in their weights under low-bit quantization? The answer is per-channel pre-scaling: we scale up the weights in salient channels by a factor $$s_j > 1$$ before quantizing them, and divide the corresponding activation channel down by $$s_j$$ to compensate:

$$
W_j \leftarrow W_j \cdot s_j, \qquad X_j \leftarrow X_j / s_j.
$$

This is the same $$\text{diag}(s)$$ identity that SmoothQuant uses, applied to a different end. SmoothQuant divides outliers out of the activations to enable W8A8, while AWQ multiplies salient rows up in the weights to enable W4A16.

To see what this scaling does to the quantization grid, let's consider an example with INT3 quantization (8 bins of width 0.25, with codes ranging from $$-4$$ to $$+3$$), and suppose the salient channel has four weights clustered tightly near zero — for instance, $$0.02$$, $$0.08$$, $$0.14$$, and $$0.20$$. The grid is too coarse to distinguish them: the first two values round to code 0, and the next two round to code 1. The four distinct weight values collapse into two distinct codes, and the two pairs become indistinguishable after dequantization.

{% include figure.html
   path="assets/img/blogs/quant-awq-granularity.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

If we scale the row by $$s_j = 4$$, the same four weights become $$0.08$$, $$0.32$$, $$0.56$$, and $$0.80$$, which land in four different bins (codes 0, 1, 2, 3). The channel keeps the full INT3 resolution where it matters. The matching activation column is divided by 4 in compensation, so the product $$X \cdot W$$ is unchanged. The cost appears in the other (non-salient) rows of the same group: since they share the group's integer scale, their effective resolution becomes slightly coarser. However, since their activations are small, the additional output error is negligible.

### A worked example

To make the mechanism concrete, let's walk through the same matmul under both RTN and AWQ with explicit numbers. We will use INT3 with the full two's-complement range $$[-4, +3]$$ (divisor $$2^{N-1} = 4$$), on a small weight matrix $$W$$ of shape $$[C_\text{in} = 4,\, C_\text{out} = 2]$$:

$$
W = \begin{bmatrix} 1.0 & 0.8 \\ 0.2 & 0.1 \\ -0.8 & -0.4 \\ 0.5 & 0.3 \end{bmatrix}, \qquad X = (1,\ 10,\ 1,\ 1).
$$

Notice that input channel 1 is salient, with an activation magnitude 10× the others. This is the channel that can contribute the most to the layer's quantization error.

Recall that quantization groups run along the input-channel dimension within each output channel. With our group size of $$C_\text{in} = 4$$, we have two groups total — one per output column — each carrying its own integer scale $$s_\text{int}$$. For each group, the scale is $$s_\text{int} = \max\lvert W\rvert / 4$$. The quantization step is $$\text{code} = \text{clip}(\text{round}(W / s_\text{int}),\ -4,\ +3)$$, and dequantization is $$\widehat{W} = \text{code} \cdot s_\text{int}$$. The quantity we will track per element is the activation-weighted error $$\lvert X[j] \cdot \varepsilon[j] \rvert$$, where $$\varepsilon = W - \widehat{W}$$ — this is the error that shows up in the layer output.

{% include figure.html
   path="assets/img/blogs/quant-awq-rtn-percolumn.svg"
   class="img-fluid rounded z-depth-1"
   zoomable=true
%}

Let's first apply standard round-to-nearest (RTN) without AWQ. The column scales are $$s_{\text{int},0} = 1.0/4 = 0.25$$ for column 0 and $$s_{\text{int},1} = 0.8/4 = 0.20$$ for column 1.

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

Notice that the salient row dominates the total error. Even though the per-element rounding error in row 1 is small, it gets multiplied by a 10× activation; a $$0.10$$ weight error in row 1 contributes $$1.00$$ to the output error all by itself.

Now let's apply AWQ. We boost the salient row by 4× and divide $$X[1]$$ by 4 to compensate:

$$
s = (1,\ 4,\ 1,\ 1), \qquad W' = \text{diag}(s)\cdot W, \qquad X' = X / s.
$$

After scaling, we have $$W'[1,:] = (0.8,\ 0.4)$$ and $$X'[1] = 10/4 = 2.5$$. Notice that the integer scale $$s_\text{int}$$ does not change for either group: in column 0 we have $$0.8 < 1.0$$, and in column 1 we have $$0.4 < 0.8$$, so the column maxes — and therefore the group scales — stay the same as before.

Column 0 (AWQ):

| $$j$$ | $$W'$$ | code | $$\widehat{W'}$$ | $$\varepsilon'$$ | $$\lvert X'[j]\cdot\varepsilon'[j]\rvert$$ |
|---|---|---|---|---|---|
| 0 | 1.0 | 3 (clip) | 0.75 | +0.25 | 0.25 |
| 1 | **0.8** | 3 | 0.75 | +0.05 | **0.125** |
| 2 | −0.8 | −3 | −0.75 | −0.05 | 0.05 |
| 3 | 0.5 | 2 | 0.50 | 0 | 0 |

The column sum is **0.425**. Notice that the salient row's code went from `1` to `3` with the same $$s_\text{int} = 0.25$$ — the row now occupies a higher-resolution part of the integer range.

Column 1 (AWQ):

| $$j$$ | $$W'$$ | code | $$\widehat{W'}$$ | $$\varepsilon'$$ | $$\lvert X'[j]\cdot\varepsilon'[j]\rvert$$ |
|---|---|---|---|---|---|
| 0 | 0.8 | 3 (clip) | 0.60 | +0.20 | 0.20 |
| 1 | **0.4** | 2 | 0.40 | 0 | **0** |
| 2 | −0.4 | −2 | −0.40 | 0 | 0 |
| 3 | 0.3 | 2 | 0.40 | −0.10 | 0.10 |

The column sum is **0.30**. The salient row's code is 2 with *zero* quantization error — it landed exactly on a representable point.

AWQ total: **0.725**. Salient-row contribution: $$0.125 + 0 = 0.125$$.

| | Total $$\sum \lvert X\varepsilon \rvert$$ | Salient-row contribution |
|---|---|---|
| RTN baseline | 2.10 | 1.50 |
| AWQ | 0.725 | 0.125 |
| Improvement | ~3× | 12× |

The salient row's quantization-relevant magnitude has been moved into a higher-resolution part of the integer code range. The non-salient rows in the same group take a small accuracy hit in exchange, but their activations are small enough that this hit does not affect the layer output.

### Why per-output-channel groups matter

The example above relies on a structural choice that is worth stating explicitly: quantization groups run along the input-channel dimension within each output channel, so a group is a vertical slice of a single output column. This is also the standard hardware-favored layout, since matmul kernels parallelize across output channels and the weights of one output column are contiguous in row-major storage. The same convention is what gives AWQ its mathematical foothold.

To see why this matters, suppose groups instead ran within a row (one fixed input channel across all output columns). In that case, the scaling factor $$s_j$$ would scale the entire group uniformly, and the group's integer scale $$s_\text{int}$$ would scale up by the same factor, so the integer codes would be algebraically identical to the no-AWQ case:

$$
\text{round}\!\left(\frac{s_j \cdot W[j, k]}{s_j \cdot s_\text{int}}\right) = \text{round}\!\left(\frac{W[j, k]}{s_\text{int}}\right).
$$

The $$s_j$$ factors cancel, and AWQ has no effect on the result.

In other words, the per-output-channel grouping convention is what allows the per-channel pre-scale $$s_j$$ to redistribute magnitude *within* each group, rather than being absorbed by the group scale.

### Two scales, two granularities

There are two scales involved here, both running along the input-channel axis but serving different roles:

- $$s_j$$ is the AWQ pre-scale, one per input channel (one per row of $$W$$). It multiplies the salient rows up, and the corresponding activation column is divided down to compensate. The values of $$s_j$$ are determined from activation statistics.
- $$s_\text{int}$$ is the integer quantization step, one per (output channel × group of 128 input channels). The values of $$s_\text{int}$$ are determined from the weight magnitudes within each group.

Both scales live along the input-channel axis, but $$s_j$$ sits at finer granularity than $$s_\text{int}$$. This granularity gap is the structural reason AWQ has any effect at all. When the salient row is pre-scaled, its values shift toward the high-magnitude end of the integer code range, but the group scale does not have to grow proportionally (since other rows in the group typically set the group max). The salient elements end up using higher-resolution codes, while the non-salient rows in the same group take a small resolution loss in exchange.

In practice, $$s$$ is chosen via a small grid search per channel on a calibration set, optimizing the layer-output MSE. AWQ's authors found that a simple parametrized form $$s_j = (\max \lvert X_j \rvert)^{\alpha}$$ works essentially as well as a free search, with a single $$\alpha$$ per layer.

AWQ produces the same INT4 grouped on-disk format as GPTQ. There is no mixed precision and no channel reordering, so the dequantization kernels are straightforward to fuse. llama.cpp, vLLM's AWQ path, and TensorRT-LLM all support AWQ checkpoints for W4A16 inference.

## How They Compose in Practice

Putting the three methods together, the modern quantization stack lines up by deployment regime as follows:

| Deployment regime | Weight method | Activation method | Notes |
|---|---|---|---|
| **W4A16 INT4 grouped** | AWQ or GPTQ | — (FP16) | The current community-default low-bit weight format. AWQ and GPTQ produce the same on-disk layout, and the choice between them is usually driven by which kernel runs faster on the target hardware. |
| **W8A8 INT8** | RTN | SmoothQuant + per-tensor scale | Activation outliers are the bottleneck; SmoothQuant migrates them into the weights. |
| **W8A8 FP8 (Hopper, Ada, Blackwell)** | RTN | SmoothQuant + per-tensor scale | Same algorithmic recipe as INT8 above; the win is hardware-native FP8 tensor cores. |
| **NVFP4 / MXFP4 (Blackwell+)** | RTN | per-tensor amax for clipping | Hardware-native low-bit matmul. The algorithm step is mostly trivial; the work is in recipe selection. |
| **W4A4 (general low-bit)** | RTN + QuaRot rotation | RTN + QuaRot rotation | The orthogonal rotation eliminates activation outliers in the rotated frame, which is what makes 4-bit activations practical. |

A few useful patterns are visible in this table. GPTQ and AWQ are interchangeable weight methods producing the same on-disk INT4 format. SmoothQuant is the standard activation preconditioner for any W8A8 deployment. In the Era 3 hardware regimes (FP8, NVFP4, MXFP4), the algorithm step largely collapses to round-to-nearest, and the tuning effort moves to recipe selection — which layers to skip, what KV cache precision to use, and so on. The canonical question for a new model is: which row do we want to be in? That choice picks the format, which in turn picks the calibration recipe.

## What Came Next

Beyond the three methods we have covered, there have been several additional lines of research on LLM quantization in recent years. Below we briefly summarize four of the most influential directions, organized by what each one is attacking.

The first direction is **rotation-based outlier elimination**, including methods like QuaRot and SpinQuant. The role becomes clearer when we look at the lineage on the activation side: SmoothQuant is sufficient for W8A8, where the 256-code activation budget can still absorb the smoothed outliers; **W4A4** is the hard case, where 4-bit activations leave essentially no budget for outliers at all, and the SmoothQuant trick by itself stops working. Rotation methods solve the W4A4 case by applying orthogonal transformations to both the weight and activation matrices, chosen such that the outliers disappear in the rotated coordinate frame. Both rotated tensors then have well-behaved distributions and can be quantized aggressively at 4 bits. This is the approach that currently makes W4A4 quantization work at modern model scales.

The second direction is **pushing weight precision below 4 bits**, using methods like QuIP and QuIP#. These methods combine lattice codebooks with incoherence preprocessing to keep accuracy reasonable at very low bit-widths. Practical quantization at 2–3 bits per weight is achievable today using these techniques.

The third direction is **quantization-aware fine-tuning**, popularized by QLoRA. QLoRA uses NF4 (a 4-bit format with a non-uniform code optimized for normally-distributed weights) together with double quantization (quantizing the scales themselves). This enables fine-tuning a 70B-parameter model on a single GPU without significant quality loss.

The fourth direction is **native low-bit training**, taken to the extreme by BitNet and BitNet b1.58. These methods train models from scratch with ternary $$\{-1, 0, +1\}$$ weights ($$\log_2 3 \approx 1.58$$ bits per weight). Quality holds up well at 3B parameters, and an open question is whether the approach continues to scale.

The lineage across these directions is consistent. Every advance is recovering accuracy at lower bit-widths by getting smarter about one of three things: *which weights matter* (AWQ, GPTQ), *how to reshape the distributions* (SmoothQuant, QuaRot), or *what code to use* (NF4, lattice codebooks).

## Practical Quantization with ModelOpt

In the previous sections, we discussed algorithms like GPTQ, AWQ, and SmoothQuant for quantizing model weights down to low-bit integer formats. These algorithms exist because most hardware cannot natively perform matmul on low-bit integers — the kernel has to dequantize the weights to a higher-precision format like FP16 first and then run the matmul there. The algorithmic work is in choosing the rounding so that this dequantize-then-matmul output stays close to the original FP16 baseline.

The story changes when the hardware natively supports the low-bit format. For instance, NVFP4 on Blackwell tensor cores accepts FP4 weights directly into the matmul, with no intermediate dequantization step. In this case, most of the algorithmic machinery is no longer needed: round-to-nearest is sufficient for weight quantization, activation calibration shrinks to a few hundred samples, and the complexity that remains lives in kernel engineering and recipe selection rather than in the quantization algorithm itself.

In this section, we will walk through an end-to-end NVFP4 deployment using NVIDIA's open-source [Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) library (`nvidia-modelopt`). NVFP4 on Blackwell is the cleanest current example of this pattern, and FP8 on Hopper is the older version of the same idea. We will tie the discussion back to FP8 at the end of the section.

### Why hardware-native formats simplify the algorithm step

The reason hardware-native formats simplify the algorithm step is that the hardware itself is doing what the software algorithms used to do. To see this concretely, let's compare two 4-bit formats. NVFP4 stores weights in 16-element blocks, where each block carries its own FP8 (E4M3) scale, plus an outer per-tensor FP32 scale. The INT4 grouped format (used by AWQ and GPTQ) uses a block size of 128, with one INT scale per block derived from an FP16 value. The two key differences are *block size* (16 vs 128) and *scale type* (FP8 vs INT). Smaller blocks with floating-point scales can absorb activation and weight outliers much more gracefully, so the AWQ-style pre-scaling trick is no longer load-bearing.

As a result, the standard production weight-quantization algorithm for NVFP4 is simply round-to-nearest. The procedure for each 16-element block is:

1. Compute the block-level scale $$s_\text{block} = \max\lvert W_\text{block}\rvert / \text{FP4}_\text{max}$$.
2. Quantize $$s_\text{block}$$ to FP8 E4M3.
3. For each weight $$w$$ in the block, compute the integer code $$\text{round\_to\_nearest\_FP4}(w / s_\text{block})$$.

Notice that there is no grid search, no calibration data, and no pre-scaling involved. The output checkpoint consists of the FP4 codes, the FP8 block scales, and an optional per-tensor FP32 amax.

Activations still require some calibration, but much less than what weight-side methods like AWQ needed. The per-16-element FP8 activation scales are computed at runtime in the producer kernel's epilogue and are never stored on disk. What gets calibrated and stored is a single FP32 per-tensor amax per activation tensor, used for clipping at runtime. A few hundred samples is sufficient since we are only collecting a single scalar per tensor.

### NVFP4 in practice

The end-to-end ModelOpt code to quantize a Hugging Face model to NVFP4 is essentially a single function call:

```python
import modelopt.torch.quantization as mtq

model = AutoModelForCausalLM.from_pretrained(...)

def forward_loop(model):
    for batch in calib_set:
        model(batch)

model = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop)
```

The algorithm step is the easy part. The actual production complexity is in *which preset we pick*. ModelOpt ships around twenty NVFP4 variants, and the ones that come up most often in practice are:

- `NVFP4_DEFAULT_CFG`: quantize everything — attention QKV, MLPs, etc. This gives the smallest checkpoint but the largest accuracy hit.
- `NVFP4_MLP_ONLY_CFG`: leave attention QKV unquantized. This recovers most of the PTQ quality at the cost of a slightly larger checkpoint. ModelOpt's documentation recommends this as the default starting point.
- `NVFP4_EXPERTS_ONLY_CFG`: quantize only the MoE expert layers (`*mlp.experts*`, `*block_sparse_moe*`). Useful for MoE models where the dense MLP and attention layers stay in higher precision.
- `NVFP4_KV_CFG`: adds FP4 KV cache on top of weight and activation FP4.

Recipe selection is where most of the tuning effort goes. Attention QKV projections are the most sensitive to aggressive quantization, and leaving them unquantized recovers most of the PTQ quality at relatively modest footprint cost — in modern decoder-only architectures, the parameter count is dominated by the MLPs anyway. In general, the pattern across hardware-native low-bit deployments is *quantize the bulk, skip the sensitive*.

Exporting the quantized model is also a single call (`export_hf_checkpoint(model, dir)`). The resulting unified Hugging Face checkpoint runs in TensorRT-LLM, vLLM, and SGLang. The engine compilation step takes care of kernel selection — the matmul kernels are fused FP4 tensor-core MMAs with epilogues that produce FP4 activation tiles for the next layer to consume directly.

### How AWQ fits in if you want it

If we still want to use AWQ on top of an NVFP4 deployment, the interesting observation is that AWQ is invisible to the inference engine. The checkpoint produced by AWQ has the exact same layout as an RTN-quantized one (FP4 codes, FP8 block scales, FP32 amax) — what changes are the actual values stored in the checkpoint, not the format. The AWQ machinery happens entirely offline, before quantization.

The way AWQ stays invisible is through offline fusion. Recall that AWQ's per-channel scaling factor $$s_j$$ needs to be applied as $$X / s$$ on the activations and $$W \cdot s$$ on the weights. For the weights, this is straightforward — we multiply the weight tensor by $$\text{diag}(s)$$ before quantization:

```
W_scaled = diag(s) @ W       # row j multiplied by s_j
quantize_to_FP4(W_scaled)    # standard RTN
```

For the activations, we take advantage of the fact that linear layers in modern transformers are typically preceded by an RMSNorm or LayerNorm. The output of these normalization layers is `rms_weight * normalized_x`, where `rms_weight` is a per-channel scale. We can fold the inverse activation scale $$1/s$$ directly into `rms_weight` ahead of time:

```
# before:    out = rms_weight * normalized_x
# after AWQ: out = (rms_weight / s) * normalized_x   # s is per-channel
```

Both the modified RMSNorm parameter and the pre-scaled, quantized weights are stored in the checkpoint, and the inference engine runs the standard RMSNorm and matmul without any AWQ-specific logic.

This fusion strategy works cleanly for any linear layer preceded by an RMSNorm or LayerNorm — for instance, `q_proj`, `k_proj`, `v_proj`, `up_proj`, and `gate_proj`. However, it breaks for `down_proj`, which sits after a SwiGLU activation: `up_proj(x) * SiLU(gate_proj(x))`. The SiLU function is not scale-invariant, so there is no clean upstream operation that can absorb the inverse scale $$1/s$$ for the input of `down_proj`. The workaround used by SmoothQuant is to fuse the scale into the output channels of `up_proj` and accept that the gate path through `SiLU(gate_proj(x))` does not get the matching inverse — this is mathematically lossy. In practice, ModelOpt lets us opt out of AWQ for specific modules, so we typically either accept the lossy fusion or fall back to RTN for `down_proj`.

When is AWQ on NVFP4 actually worth running? In practice, rarely. The accuracy gap between AWQ and RTN on NVFP4 is much smaller than it was on INT4-g128, because the NVFP4 format already absorbs much of the outlier difficulty through its smaller block size and floating-point scales. AWQ also has real costs: a grid search and clipping search per group, sensitivity to the calibration distribution, and various assumptions about clean activations that do not hold for W4A4. For most modern Llama-class models on NVFP4, RTN is sufficient. AWQ still helps for smaller or more outlier-prone models, or when we are pinned to INT4/INT3 weight-only quantization on non-Blackwell hardware.

### A concrete one-layer example (TODO)

> **TODO — placeholder.** The AWQ fusion equations above are abstract; in this subsection, we will ground them in actual numbers from a real layer. The plan, pre-decided so the run is reproducible:
>
> - **Model:** Llama-3-8B (or Qwen-2.5-0.5B if we want something fully open and CPU-runnable). The numbers should reproduce from a public checkpoint.
> - **Layer:** `model.layers.0.self_attn.q_proj` — first attention block's query projection. Preceded by `model.layers.0.input_layernorm` (RMSNorm), which gives AWQ a clean op to absorb the inverse scale into. Shape `[hidden, hidden]`, weights in BF16 on disk.
> - **Calibration:** ~128 sequences from a short corpus, pushed through the model up to layer 0's RMSNorm output. We collect per-input-channel activation statistics there — that's what AWQ's $$s_j$$ derivation needs.
>
> **What we'll show, side by side:**
>
> 1. The raw BF16 weight tensor — a representative row and its distribution stats (min, max, std), plus the original `input_layernorm.weight` parameter.
> 2. **RTN end-to-end:** per-column max, the per-column scale $$s_\text{int}$$, packed INT4 codes (one column shown), dequantized weights for that column, reconstruction error per row.
> 3. **AWQ derivation:** per-input-channel $$s_j$$ computed from the calibration activation magnitudes ($$s_j = (\max\lvert X_j\rvert)^{\alpha}$$ form). Histogram of the resulting scales.
> 4. **The folded RMSNorm weights:** `input_layernorm.weight / s` for each channel, compared with the original. This is the part of AWQ that no other quantization method does — the *upstream parameter* changes, not just the weight matrix.
> 5. **The pre-scaled weight matrix:** `diag(s) @ W` shown for one row, so the row-by-row magnitude shift is visible.
> 6. **AWQ-quantized weights:** same INT4 RTN pipeline applied to the pre-scaled $$W'$$, dequantized values, reconstruction error per row.
> 7. **Output reconstruction on a held-out token:** compute `rms_norm(x) @ W` three ways — FP16 baseline, RTN-quantized, AWQ-quantized — using the (folded) RMSNorm for the AWQ path. Show the activation-weighted output error per output unit. The salient input channels should be where AWQ pulls visibly ahead.
>
> The point of the exercise is to make the *upstream-parameter mutation* — the line `new_rms_weight = rms_weight / s` — concrete. Most quantization writing shows what happens to $$W$$; AWQ is the unusual case where the *preceding op's parameters* change too, and seeing the original vs folded RMSNorm tensors next to each other makes that visceral in a way the math alone doesn't.

### The same pattern on Hopper with FP8

This structural pattern is not new to Blackwell — FP8 on Hopper has been an example of the same idea since 2023. The differences between FP8 and NVFP4 are mostly quantitative.

- **Block size.** FP8 deployments typically use per-tensor or per-channel scales rather than per-block. The wider numeric range of FP8 (1 sign + 4 exp + 3 mantissa, giving 256 representable values) handles dynamic range without needing finer-grained scales.
- **Algorithm.** RTN with SmoothQuant-style activation preconditioning is the default. Pure AWQ is uncommon for FP8 since weight-side outliers are easier to handle at 8 bits.
- **Calibration.** Same shape as NVFP4 — per-tensor amax for activations, computed from a few hundred samples.
- **Preset.** ModelOpt's `FP8_DEFAULT_CFG`. Variants include `FP8_KV_CFG` for FP8 KV cache and `FP8_PER_CHANNEL_PER_TOKEN_CFG` for finer activation granularity.

In short, the mental model is identical between FP8 and NVFP4: the hardware natively consumes the low-bit format, the algorithm step is mostly RTN, calibration is light, and the question that takes most of our tuning time is *which layers to skip* — usually `lm_head` and embeddings, and increasingly attention QKV for the more aggressive deployments.

When the next hardware-native format arrives — MXFP4 expanding past Blackwell, FP6 if it materializes, or whatever follows — we should expect the same pattern: an inference engine update, a new ModelOpt preset, and a recipe-selection conversation about which layers to skip. The interesting algorithmic work moves up the stack to wherever the format does *not* yet have native hardware support.

## What to do today

The previous sections laid out the conceptual map. If we are actually deploying a model today, the practical question is which combination of format and algorithm to pick. The answer is mostly determined by the hardware available and the model size, with smaller decisions about quality and portability layered on top.

A rough decision tree for a typical large-model deployment in 2026:

- **On Blackwell hardware (B100, B200, GB200, RTX 5090):** use NVFP4 via ModelOpt's `NVFP4_DEFAULT_CFG` or `NVFP4_MLP_ONLY_CFG`. This is the highest-throughput option today, and the algorithm step is essentially round-to-nearest. For MoE models, the `NVFP4_EXPERTS_ONLY_CFG` variant keeps the dense layers in higher precision.
- **On Hopper or Ada hardware (H100, H200, L40, RTX 4090):** for maximum throughput, use FP8 via SmoothQuant + ModelOpt's `FP8_DEFAULT_CFG` — the FP8 tensor cores give roughly 2× the FP16 throughput on the matmul itself. For maximum memory savings, use W4A16 INT4 grouped via AWQ or GPTQ; Marlin kernels in vLLM and TensorRT-LLM give good throughput in this configuration.
- **On older hardware (A100, V100, consumer 30-series, or anything without native low-bit tensor cores):** W4A16 INT4 grouped (AWQ or GPTQ) is the standard choice. It gives the memory savings of low-bit weights without requiring low-bit tensor cores at runtime, since the dequant happens inline before the FP16 GEMM.
- **For a single checkpoint that needs to work across heterogeneous hardware:** W4A16 INT4 grouped is the most portable option. It runs anywhere FP16 tensor cores are available, which covers essentially all modern production GPUs.
- **For fine-tuning or training rather than just deployment:** QLoRA (NF4 with double quantization) is the standard for parameter-efficient fine-tuning on memory-constrained hardware. For training-aware quantization at scale, FP8 via NVIDIA's Transformer Engine on Hopper or newer is the standard path.

In all of these cases, the remaining tuning effort goes into recipe selection: which layers to skip, what precision to use for the KV cache, how aggressively to quantize the attention QKV projections, and so on. ModelOpt's preset library covers most of the common choices.

## Takeaways

To summarize the discussion:

- The three on-disk formats we examined — **FP8**, **grouped INT4**, and **NVFP4** — sit on a single design progression. Each step reduces the per-element bit-width and compensates with additional scale metadata at coarser granularity.
- LLM quantization is particularly difficult for two specific reasons: retraining is not feasible at scale (so PTQ is the production approach), and LLMs have persistent activation outliers that make activation quantization much harder than weight quantization.
- Among the three algorithms we covered, **GPTQ** uses second-order information to round each weight in light of the errors from previously quantized columns; **AWQ** identifies salient weights via activation magnitudes and protects them through pre-scaling; and **SmoothQuant** migrates the activation-outlier problem into the weights, where it is much more tractable.
- All three of these methods produce or unlock one of the three formats above. In practice, picking the deployment target effectively picks the calibration recipe.
- Beyond these three, the field is currently moving in several additional directions: **rotation-based methods** (QuaRot, SpinQuant) for W4A4 quantization, **lattice codebooks** (QuIP, QuIP#) for sub-4-bit weights, and **native low-bit training** (BitNet) as the endpoint of the bit-reduction direction.
