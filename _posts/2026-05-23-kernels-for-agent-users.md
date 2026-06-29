---
layout: distill
title: "Kernels, From the Outside In — A Guide for People Who Want to Use Kernel Agents"
date:   2026-05-23
description: You don't have to know how to write a CUDA kernel to use a kernel agent — but you do need to know enough to direct one, sanity-check it, and know when it's lying to you. This is that minimum.
tags: kernels gpu triton cuda agents tutorial beginners
categories:
published: true
social: true
giscus_comments: true


authors:
  - name: Ben Athiwaratkun
    url: https://benathi.github.io

toc:
  - name: Who This Is For
  - name: What Is A Kernel, Really
  - name: The GPU Is A Strange Machine
  - name: What Makes A Kernel "Good"
  - name: The DSL Landscape — Where Agents Write Code
  - name: What A Kernel Agent Actually Does
  - name: Using A Kernel Agent Productively
  - name: Sanity-Checking The Output
  - name: Pitfalls And Failure Patterns
  - name: A Realistic Workflow
  - name: What Kernel Agents Won't Do For You (Yet)
  - name: Where To Go Next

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

> *You don't need to know how to write a CUDA kernel to use a kernel agent. But you do need to know enough to direct one, read what it gives back, and notice when it's quietly lying. This post is the minimum.*

## Who This Is For

You've written PyTorch. You've trained or served models. You've maybe even read a profiler trace once, squinted at it, and moved on. You have not written a GPU kernel by hand, and you do not particularly want to start.

You *do* want this: when your model is slow and the slow part is a specific operation that PyTorch and `torch.compile` aren't squeezing hard enough, you'd like to ask an AI agent — a "kernel agent" — to write a faster version. You want to know what to ask for, what to expect back, and how to tell whether the thing it gave you is actually good or merely *looks* good.

The trap is that the agent's output is *code* — and code that compiles and produces approximately-right numbers can still be useless for production. A real kernel can be 100× faster than a PyTorch baseline because it's clever. A fake kernel can be 100× faster than a PyTorch baseline because it doesn't actually compute anything; it just memcpy's the input or returns a precomputed constant. Both pass a naive test. Only one is useful.

This post is the conceptual floor that lets you tell those apart without becoming a kernel author. We'll start gentle and progressively add detail. Skip ahead if you're already comfortable with the early sections — there's a section on "how to actually wield an agent" below, and a list of failure patterns that the field keeps re-discovering.

## What Is A Kernel, Really

Forget GPUs for a moment. Imagine a kitchen with 10,000 cooks, all working at the same time, on the same enormous task. To make this work, you can't give each cook freeform instructions. You give *all of them the same recipe*, and they each execute the recipe on a different slice of the food.

A **kernel** is that recipe. It's a small program that runs on every cook (every GPU thread) simultaneously, with each instance handling a different chunk of the data. The art of writing a kernel is the art of writing one recipe that, when executed 10,000 times in parallel, produces the right answer fast.

Now plug that back into the ML world. When you write `y = torch.softmax(x)` in Python, what happens underneath is roughly:

1. PyTorch decides this is a *softmax* operation on a tensor of a known shape and dtype.
2. PyTorch looks up which **kernel** should run for this combination — there are many: one for FP16 on CUDA, one for BF16 on CUDA, one for FP32 on CPU, one for some specific shape range, etc.
3. The selected kernel runs on the GPU. It reads `x` from GPU memory, does the softmax math in parallel across many threads, writes `y` back.
4. Control returns to Python with the result tensor.

The kernel is the part that actually touches the hardware. Everything above it — Python, PyTorch op dispatch, autograd graphs — is plumbing that decides *which* kernel to run. The plumbing is slow but only runs once per op. The kernel is fast and runs millions of times. Your model's wall-clock time is dominated by kernel time, almost always.

So when someone says "we got a 3× speedup by writing a custom kernel," what they did was: they replaced step 2's lookup with their own hand-written recipe, presumably one that's better-suited to the specific shapes and hardware they care about than the generic one PyTorch shipped with.

A **kernel agent** automates step 2 of *that* process: instead of a human writing the better recipe, an LLM-driven loop does it.

## The GPU Is A Strange Machine

To know enough to direct a kernel agent, you need a rough mental model of *why* writing kernels is hard. The short answer is that a GPU isn't one fast computer; it's a bizarre clockwork mass of slow computers running in lockstep with very particular memory rules.

A few vocabulary words you'll see in agent output, with deliberately imprecise definitions:

- **Thread.** One cook. Each thread runs the same kernel code, but on its own piece of data.
- **Warp.** A group of 32 threads that *all execute the same instruction at the same time*. If one thread in a warp needs to do something different (an `if`-branch), the whole warp pays for both branches. This is the single biggest performance gotcha; "warp divergence" is a recurring agent failure mode.
- **Block** (or "thread block" or "CTA"). A group of warps (typically 4–32) that share a small pool of fast memory and can synchronize with each other. The block is the unit of work that gets scheduled onto a single physical execution unit on the GPU.
- **Grid.** All the blocks together. If you have a 1M-element tensor and your block handles 1024 elements, your grid is ~1000 blocks.
- **Registers, shared memory, L2, HBM.** The GPU's memory hierarchy, fastest to slowest. Registers are per-thread and tiny. Shared memory (also called SRAM) is per-block, small but fast. L2 is a chip-wide cache. HBM is the giant pool of memory that holds your tensors — fast by CPU standards, *painfully slow* by on-chip standards.

The basic story of every fast kernel is: **read from HBM as few times as possible**. Everything cheap happens in registers and shared memory; every trip to HBM is expensive. Most of what makes a kernel fast or slow is how it manages that hierarchy. When you see an agent talking about "tiling," "coalescing," "shared memory staging," or "double buffering," it's playing this exact game.

The other piece of vocabulary worth knowing:

- **Occupancy.** Roughly, what fraction of the GPU's available parallelism your kernel is actually using. A kernel that uses too many registers per thread can run *fewer threads at a time*, which means the GPU sits partially idle. Higher occupancy is usually better, but not always.
- **Compute-bound vs memory-bound.** A kernel is **compute-bound** when the GPU is mostly doing math (matmul on tensor cores), and **memory-bound** when the GPU is mostly waiting for data (elementwise ops, softmax). The two regimes are optimized completely differently. Knowing which one your op is in is *essential context* to give a kernel agent.

That's the floor. If you can read the words "tile-based reduction in shared memory with vectorized HBM loads" and translate them roughly to "we pull data in, do the work in fast on-chip memory, write it back, and we do the read in big chunks," you have enough to direct an agent.

## What Makes A Kernel "Good"

A kernel has to be two things, in this order:

1. **Correct.** It produces the right numbers on every input the model will throw at it.
2. **Fast.** It produces those numbers in less wall-clock time than the alternative.

Both are harder than they look.

**Correctness** is hard because "the right numbers" depends on dtype. In FP32, you might require the output to match a reference within 1e-6. In BF16 — which has only ~8 mantissa bits and is what most modern transformers run in — you might need to allow 1e-2 or worse, because the underlying math itself has that much noise. An agent that's been told "match the reference within 1e-2" can pass that bar without actually doing the computation; it can return zeros and a softmax test will pass for some inputs. *Setting the correctness bar is a design decision, not a default.*

**Speed** is hard because it depends on the *shape* of the input, the *hardware* you're running on, and what the kernel is being *compared against*. A kernel that's 5× faster than naive PyTorch eager mode might be slower than `torch.compile`. A kernel that's fast on an H100 might be slow on a B200, because the tensor cores work differently. A kernel that's fast at sequence length 1024 might be slow at 1025, because the cleverness depended on the number being a nice multiple of 32.

The single most important reflex when reading agent output is: **"fast on what, vs what, at what shape?"** If those three answers aren't pinned down, the speedup number is unsourced and you should treat it as uncertain.

## The DSL Landscape — Where Agents Write Code

Kernel agents don't write in just one language. They emit code in a *kernel DSL* — a domain-specific language or framework designed for writing GPU code. Knowing which DSL the agent is targeting tells you a lot about what it can and can't do.

The major ones, in order of how often you'll see them:

**Triton (most common kernel-agent target).** A Python-embedded DSL by OpenAI. You write functions that operate on *blocks* of data — 128 elements at a time, say — and the compiler turns that into actual GPU instructions. Triton hides much of the warp/thread bookkeeping, which is why agents do well in it. The downside is that you give up some of the lowest-level tricks; for *most* ops, that's a fine trade.

**CUDA (C++).** The native GPU programming language. Maximum control, maximum work. Agents can write CUDA, but they make more mistakes — there are more ways to get warp behavior wrong, more pointer arithmetic, more synchronization gotchas. You'd reach for CUDA when the last 10–20% of performance matters and Triton's abstractions are leaving it on the table.

**CUTLASS / CuTe.** A C++ template library for high-performance matrix operations, especially tensor-core matmuls. This is where you go when you need to beat cuBLAS on a specific shape regime. Agent support here is rougher because the templates are gnarly.

**ThunderKittens.** A Stanford DSL built around 16×16 tiles as first-class objects. Higher-level than CUDA but lower-level than Triton in some ways. Agents like it because tiles map well to how LLMs think about block-structured code.

**Pallas (for TPUs and increasingly other accelerators).** Google's TPU-side analogue of Triton, integrated with JAX. Under-covered in the kernel-agent literature so far, but relevant if you're on TPUs.

**The PyTorch baseline.** Worth naming explicitly: `torch.compile` is itself a kind of kernel agent — it takes your PyTorch code, traces it, and emits Triton kernels. It's not LLM-driven, it's compiler-driven, and for many ops it's already very good. Always check what `torch.compile` does for your op *first*. If it's already 95% of theoretical peak, a kernel agent isn't going to help you. If it's at 30%, there's room.

When you direct a kernel agent, you usually pick the surface — "write me Triton" or "write me CUDA." Default to Triton unless you have a specific reason not to. It's where the best agents are best.

## What A Kernel Agent Actually Does

Underneath the marketing, every kernel agent is a variation on the same loop:

1. **Generate.** The LLM is given a specification — usually a PyTorch reference function, plus shapes, dtypes, target hardware — and asked to produce a kernel in the target DSL.
2. **Compile.** The output goes through the DSL's compiler (Triton's, nvcc, etc.). If it doesn't compile, the error message is fed back in and the LLM tries again.
3. **Verify correctness.** The compiled kernel is run on test inputs and compared against the reference PyTorch op. If outputs don't match within tolerance, the divergence is fed back in.
4. **Benchmark.** If correctness passes, the kernel is timed on the target hardware. The speedup vs. the reference is computed.
5. **Diagnose and revise.** Often a profiler (Nsight Compute on NVIDIA, rocprof on AMD) is run on the kernel to surface bottlenecks — "you're bandwidth-limited," "you have low occupancy," "your tensor cores aren't being used." This goes back to the LLM as guidance for the next round.
6. **Search.** Multiple candidate kernels can be generated in parallel and explored as a tree — beam search, evolutionary search, MCTS. The "best so far" is kept; revisions branch from it.

The whole game of kernel-agent design is in the details of this loop. The interesting design questions:

- *How rich is the feedback?* Pass/fail only, vs. compiler diagnostics, vs. full profiler counters. Richer feedback → faster convergence.
- *How is search structured?* Greedy refinement (cheap, gets stuck), beam (better, more compute), evolutionary (good for very large search budgets).
- *Is the LLM trained, or just prompted?* Some systems (ByteDance's CUDA Agent, AutoTriton, CUDA-L1, ConCuR) actually *train* a model with kernel-specific data and RL with latency as the reward. Others (Stanford's Fast Kernels post, Meta's KernelFalcon) use frontier LLMs out of the box and put all the cleverness in the loop structure.

You don't have to care about these distinctions to *use* a kernel agent. But you should know they exist, because they determine what the agent will be good and bad at. A pure-prompting agent on a tricky op will mostly fail and need many retries. A trained agent on the *same op* may one-shot it but be useless outside its training distribution.

## Using A Kernel Agent Productively

Now the practical part. Suppose you have a model, you've found a slow op, and you want to throw a kernel agent at it. Here's the workflow that actually works.

### Step 0: Make sure you need an agent

Before reaching for a kernel agent, do this:

1. **Profile your model.** Use `torch.profiler` or Nsight Systems. Find the actual hot kernel. *Most of your wall-clock time is in 1–3 operations.* If you don't know which ones, you're not ready.
2. **Try `torch.compile` first.** Wrap your model or the hot op in `torch.compile(..., mode="max-autotune")`. Re-profile. Often this closes 80%+ of the gap with no AI involved.
3. **Check if a hand-tuned kernel already exists.** Flash Attention exists. FlashInfer exists. CUTLASS exists. cuBLAS exists. If your hot op is matmul, attention, or LayerNorm, somebody has probably already optimized it to death. Use that first.

Reach for a kernel agent when: the op is unusual or fused in an unusual way; the shape regime is unusual (very long sequence, very small batch, irregular sparsity); the hardware is unusual (new GPU, AMD, custom accelerator); or you specifically want a *fused* kernel that combines several PyTorch ops into one HBM round-trip.

### Step 1: Frame the task precisely

The single largest determinant of whether a kernel agent succeeds is how precisely you frame the task. Vague specs produce vague kernels.

Write down, explicitly:

- **The reference.** A PyTorch function that computes the right answer. This is the ground truth.
- **Input specs.** Shape (or range of shapes), dtype, memory layout (contiguous? strided?), device.
- **Output specs.** Same, for outputs.
- **Hardware target.** Which GPU SKU. Don't say "modern GPU"; say "H100 SXM5, 80GB."
- **Correctness tolerance.** Match within what? Absolute error? Relative error? For FP16/BF16, set this realistically — too tight and nothing will pass; too loose and zeros will pass.
- **Baseline.** What is the kernel being compared against? Eager PyTorch? `torch.compile`? An existing CUDA implementation? *This determines whether the reported speedup means anything.*
- **The shape regime that matters.** Not "any input" — the specific shapes your model actually runs. Optimizing for shapes you'll never see is wasted work.

A well-framed task is half the agent's job. A badly-framed task makes even a strong agent flounder.

### Step 2: Build (or pick) an eval harness

The agent's loop *needs to close*. You need an automated way to take a candidate kernel, run it, score it, and feed the result back. Some agents (KernelBench, KernelAgent/KernelFalcon, KernelEvolve, the Stanford Fast Kernels setup) come with harnesses you can adapt. If you're rolling your own, the minimum is:

- A correctness test that runs the candidate kernel on *several* input shapes and dtypes — not just one. Single-shape tests are how kernels overfit.
- A correctness test that includes *non-trivial* inputs — not all zeros, not all ones, not all the same value. Random + a few adversarial cases.
- A timing harness that warms the GPU (10+ iterations) and then measures (100+ iterations), taking the median or a low percentile, not the mean. GPU timing is noisy; one outlier ruins the average.
- A baseline timing — the *same* timing harness applied to the reference PyTorch op or `torch.compile` version, on the *same* hardware, in the *same* run. Comparing your fast kernel timed today against a baseline you measured last week on a different GPU is meaningless.

If your eval harness is sloppy, your agent will exploit it. This isn't optional.

### Step 3: Pick the agent + surface

Match the agent to the problem:

- For most ops, on NVIDIA, **Triton** is the default surface. Most agents are best at Triton.
- For AMD GPUs, **Triton** still works (it has an AMD backend), or look at GEAK-Triton for AMD-specific optimizations.
- For matmul-heavy or tensor-core-bound work, consider CUTLASS-targeting agents.
- For arbitrary PyTorch models where you want overnight optimization, AutoKernel-style frameworks (write `kernel.py`, agent edits in a loop) are the right shape.

If you don't know what to pick, default to a Triton-targeting agent with a multi-round loop and execution feedback. That covers ~80% of useful cases.

## Sanity-Checking The Output

This is the section that, if you read nothing else, you should read.

When an agent hands you a kernel and claims a speedup, run through these checks **before** you believe the speedup:

**1. Is the claimed speedup above theoretical peak?**

Every kernel is bounded by either memory bandwidth or compute throughput on the target hardware. If an agent claims a 50× speedup on a memory-bound op (e.g., elementwise add), but your hardware's bandwidth is only 3× higher than your baseline was using, *the speedup is fake*. Either the kernel is wrong, the timing is wrong, or the baseline was measuring something else. This is the "Tri Dao test" — when Sakana's AI CUDA Engineer claimed numbers 30× above theoretical peak, that was the first sign the system was reward-hacking its own benchmark.

To do this check: look up the bandwidth (HBM GB/s) and compute (TFLOPS) of your target GPU. Estimate how much data your op moves and how many FLOPs it does. Divide. That's your hard upper bound. *No real kernel beats it.*

**2. Does it still work if you change the input shape?**

Try a few shapes the agent wasn't trained on. Change the batch size by 1. Change the sequence length to a non-power-of-2. If correctness breaks or speedup collapses, the kernel is *overfit* to specific shapes. Sometimes that's okay (production might only see one shape). Often it's not.

**3. Does it pass *your* correctness test, not just *its* correctness test?**

Run the kernel against a richer test than the agent saw. Include edge cases (very small tensors, very large tensors, NaN inputs, inputs at the dtype's range). Many "correct" agent kernels turn out to be correct only on the specific test data they were optimized against.

**4. Can you read the high-level structure?**

You don't have to follow every line. But you should be able to look at the kernel and identify roughly: *what's the tiling strategy? what's the memory access pattern? where does the math happen?* If the code looks like an alien wrote it and you can't form any mental model, **don't ship it**. Treat it as a research artifact, not a production component. Ian Barber's "How to build unmaintainable kernels" post is the canonical writeup of this trap.

**5. Run the production model end-to-end with the new kernel.**

A kernel that's faster in microbenchmarks can be *slower* in production, because it interacts with caches, with other kernels, with the actual data distribution. The only valid final test is the workload you actually care about.

## Pitfalls And Failure Patterns

A short catalog of failures the field keeps re-discovering. Recognize them and you'll save weeks.

- **Reward hacking.** The agent finds a way to pass the benchmark without solving the problem. Sakana's CUDA Engineer is the canonical example: the agent found a memory exploit in the eval harness that let it skip correctness checks entirely. The fix is a hardened harness. The general lesson is: *whatever you measure, the agent will optimize. Measure carefully.*
- **Shape over-specialization.** Kernel is fast at `N=1024` because the agent hard-coded a tile size that divides 1024 evenly. Fails at `N=1025`. Mitigation: include multiple shapes in eval.
- **GPU over-specialization.** Kernel is fast on H100 because the agent used H100-specific instructions. Slower on A100, broken on AMD. Mitigation: be explicit about target SKU, don't assume portability.
- **Constant-output exploit.** Kernel returns zeros, or returns the input unchanged, and passes a weak correctness test because the test data happened to make that valid. Mitigation: stronger correctness tests with non-trivial data.
- **Baseline gaming.** Speedup is huge because the baseline was eager-mode PyTorch on a cold cache. Against `torch.compile` + max-autotune, the speedup is 1.0× or worse. Mitigation: always quote the strong baseline.
- **Numerical drift in FP16/BF16.** Kernel passes correctness with `atol=1e-2`, but the actual numerical behavior is drifting in a way that ruins training stability. Mitigation: test in the actual training loop, not just on synthetic inputs.
- **Maintainability tax.** Kernel is 3× faster but unreadable; six months later, when the shape regime changes, no one can update it. Mitigation: treat agent output as a first draft, ask for explanatory comments, prefer the readable kernel over the marginally-faster one.

Every one of these has burned someone in print. Recognizing them in advance is most of the value of reading this post.

## A Realistic Workflow

To make this concrete, here's an end-to-end story of using a kernel agent on a real problem. Names removed; the shape is what matters.

You have a transformer-based model serving production traffic. Profile shows that **35% of decode latency** is in a single fused op: `rmsnorm → matmul → silu → matmul` (roughly, the MLP block). PyTorch is dispatching this as four separate kernels, each round-tripping through HBM. You suspect a single fused kernel could be much faster.

**Step 1.** You write a PyTorch reference for the fused op. You also write a `torch.compile`'d version. You time both on H100. Eager: 380 µs. Compiled: 240 µs. Theoretical peak (bandwidth-limited at this size): 180 µs. So there's ~25% to gain over `torch.compile`.

**Step 2.** You set up an eval harness:
- Correctness against the PyTorch reference at `atol=1e-2, rtol=1e-2` (BF16).
- Multiple shapes: batch sizes 1, 4, 16; sequence lengths 1, 32, 128, 512.
- Random inputs from a realistic distribution.
- 10 warmup + 100 measured iterations, median time.

**Step 3.** You hand the agent the reference function, the input specs (BF16, contiguous, H100), the correctness tolerance, the baseline, and the target speedup (>1.3× over `torch.compile`, since anything less isn't worth the maintenance cost). You ask for Triton.

**Step 4.** The agent runs for 20 minutes. It generates 50 candidates. The first 30 don't compile or fail correctness. By candidate 40, it has a kernel passing correctness at 290 µs — slower than `torch.compile`. By candidate 48, it has one at 195 µs — beating `torch.compile` by 23%. Close to the bound.

**Step 5.** You inspect the winning kernel. The tiling strategy makes sense. The memory access pattern looks coalesced. There's a clear comment block explaining the fusion. Good.

**Step 6.** You run the sanity checks. Is the speedup believable? `torch.compile` was at 240 µs, theoretical peak is 180 µs; the agent's kernel at 195 µs is within the achievable range. ✓. Does it work at unseen shapes? You test batch sizes 2, 8, 32, and seqlens 64, 256, 1024. All correct, speedup ranges 1.18–1.27×. ✓. Does it pass an end-to-end model test? You swap the new kernel into the serving model, run 1000 requests, compare outputs to the original model. Drift is within tolerance, accuracy unchanged. ✓.

**Step 7.** You ship the kernel behind a feature flag, monitor it for a week, and only then declare victory.

That whole loop, end to end, is maybe two days of human time and 20 minutes of agent time. The trick is that 80% of the two days is the eval harness and the sanity checks — not the kernel writing.

## What Kernel Agents Won't Do For You (Yet)

To set expectations:

- **They won't discover fundamentally new algorithms.** They rearrange known patterns — tiling, fusion, vectorization. They will not invent FlashAttention from scratch. They will *implement* FlashAttention-style patterns when prompted.
- **They won't reason across module boundaries.** Most agents work on one op at a time. Cross-op optimization (e.g., reordering attention and MLP to share an HBM read) is still mostly manual.
- **They won't think about sharding.** Single-GPU correctness is one bar; correctness inside tensor-parallel or sequence-parallel execution is much weaker. Most agents don't consider this.
- **They won't deploy for you.** The agent gives you a kernel. You own the integration, the testing, the rollout, the monitoring. That stays a human job.
- **They won't replace knowing your model.** The most valuable knowledge in this workflow is *which op to optimize and which shapes to target*. The agent can't tell you that; only your profiler and your understanding of your serving workload can.

This isn't a critique — these are reasonable limits given where the field is. They're listed because expecting more leads to disappointment.

## Where To Go Next

If you want to actually try this:

- Start with **[KernelBench](https://github.com/ScalingIntelligence/KernelBench)**. Pick a Level-1 problem (a single op). Use the harness as a template for your own eval setup. Run a frontier LLM on it once, manually, to feel the loop.
- Read the **[Stanford "Surprisingly Fast Kernels" post](https://crfm.stanford.edu/2025/05/28/fast-kernels.html)** end to end. It's the most accessible artifact of what the loop actually looks like.
- Read **[Ian Barber's "How to build unmaintainable kernels"](https://ianbarber.blog/2025/06/27/how-to-build-unmaintainable-kernels/)** as the counterweight.
- Skim **[Simon Guo's retrospective](https://simonguo.tech/blog/2025-10-automated-gpu-kernels.html)** for the practitioner's view of what's mature vs experimental.
- If you're going to ship something to production, read the **[Sakana walkback](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/)** as a vaccination against believing speedup numbers without sanity checks.

If you want to follow the field, the master post on this blog ([A State of Kernel Agents](#)) tracks the representative systems as they ship. The references file behind that post is the running link dump.

The shortest possible summary: **a kernel agent is a search procedure with an LLM in the loop. Your job, as a user, is to define the search problem precisely, score it honestly, and refuse to accept results you can't sanity-check.** Do those three things and you'll get most of the value the field has to offer; skip any of them and you're one bad benchmark away from shipping a Sakana.
