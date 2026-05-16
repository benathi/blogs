"""
Quantization staircase visualization.

For each of INT4, NVFP4, and MXFP4, plot the function

    y = dequantize(quantize(x))

as a function of the true input value x. The plot makes the "bin" structure
of each format explicit: any input x in a bin is mapped to the same output y
(the dequantized representative for that bin).

In addition, a wide-range comparison plot shows the benefit of per-block
scaling: under a single global per-tensor scale, small-magnitude blocks get
crushed to a handful of bins, while per-block scales adapt to each block's
local range and preserve resolution.

Usage:
    python quantize_staircase.py [output_dir]

If output_dir is omitted, the SVGs are saved next to this script.

Files generated:
    quant-staircase-int4.svg
    quant-staircase-nvfp4.svg
    quant-staircase-mxfp4.svg
    quant-8-values.svg
"""

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------------------------- #
# INT4 (signed symmetric)                                              #
# -------------------------------------------------------------------- #
# 15 codes used: -7, -6, ..., 0, ..., +6, +7.
# (The -8 code is dropped for the symmetric convention; some impls keep
# it for asymmetric quant. AWQ-style INT4 follows the symmetric form.)
# Scale s = group_max / 7. Bin width = s. Constant width across the range.

def int4_quantize_dequantize(x: np.ndarray, group_max: float) -> np.ndarray:
    s = group_max / 7.0
    code = np.clip(np.round(x / s), -7, 7)
    return code * s


# -------------------------------------------------------------------- #
# NVFP4 (per-element E2M1 with per-block FP8 scale)                    #
# -------------------------------------------------------------------- #
# E2M1 has 15 distinct representable values (we treat +0 and -0 as one).
# The per-block scale is FP8 E4M3, set so that the largest |x| in the
# block maps to the largest representable value (= 6).

NVFP4_LEVELS = np.array([
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5,
     0.0,
     0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0
])

def nvfp4_quantize_dequantize(x: np.ndarray, group_max: float) -> np.ndarray:
    s = group_max / 6.0
    x_scaled = x / s
    # Find nearest representable E2M1 level for each value.
    diff = np.abs(x_scaled[..., None] - NVFP4_LEVELS)
    idx = np.argmin(diff, axis=-1)
    return NVFP4_LEVELS[idx] * s


# -------------------------------------------------------------------- #
# MXFP4 (per-element E2M1 with per-block E8M0 scale)                   #
# -------------------------------------------------------------------- #
# Same per-element E2M1 levels as NVFP4.
# Block scale must be a power of 2 (E8M0 = 8 unsigned exponent bits).
# We pick the power of 2 closest to (group_max / 6) on a log scale.

MXFP4_LEVELS = NVFP4_LEVELS

def mxfp4_quantize_dequantize(x: np.ndarray, group_max: float) -> np.ndarray:
    target = group_max / 6.0
    log2_s = np.round(np.log2(target))
    s = float(2.0 ** log2_s)
    x_scaled = x / s
    diff = np.abs(x_scaled[..., None] - MXFP4_LEVELS)
    idx = np.argmin(diff, axis=-1)
    return MXFP4_LEVELS[idx] * s


# -------------------------------------------------------------------- #
# Plotting: single-block staircase                                     #
# -------------------------------------------------------------------- #

def plot_staircase(quant_fn, group_max, title, subtitle, fname, color,
                   x_range_factor=1.5):
    # x_range_factor > 1 makes the clipping plateaus at the edges visible.
    x = np.linspace(-x_range_factor * group_max,
                     x_range_factor * group_max, 8000)
    y = quant_fn(x, group_max)

    fig, ax = plt.subplots(figsize=(7.8, 5.0))

    # y = x reference line.
    ax.plot(x, x, linestyle="--", color="#888", linewidth=1.0,
            label="true value (y = x)")
    ax.plot(x, y, color=color, linewidth=1.6,
            label="dequant(quant(x))")

    # Mark distinct dequantized output levels with a small tick on the
    # left of the plot so the bin structure is visible at a glance.
    levels = np.unique(np.round(y, 8))
    for lev in levels:
        ax.hlines(lev,
                  -x_range_factor * group_max - 0.06 * group_max,
                  -x_range_factor * group_max - 0.02 * group_max,
                  color=color, linewidth=1.0, alpha=0.55,
                  clip_on=False)

    ax.axhline(0, color="#666", linewidth=0.5)
    ax.axvline(0, color="#666", linewidth=0.5)
    ax.grid(True, alpha=0.25)

    ax.set_xlabel("true value  x")
    ax.set_ylabel("dequantize(quantize(x))")
    ax.set_title(title, fontsize=13, pad=12)
    if subtitle:
        ax.text(0.5, 1.01, subtitle, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=10, color="#666",
                style="italic")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=10)

    ax.set_xlim(-x_range_factor * group_max, x_range_factor * group_max)
    ax.set_ylim(-x_range_factor * group_max, x_range_factor * group_max)
    ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(fname, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {fname}  ({len(levels)} distinct output levels)")


# -------------------------------------------------------------------- #
# Plotting: concrete 8-value demo                                      #
# -------------------------------------------------------------------- #
# A pedagogical demo with a tiny tensor of 8 weights and group size 2
# (so 4 blocks of 2). We quantize the same 8 values two ways:
#
#   per-tensor INT4   : one scale fit to the global max (= max over all 8)
#   per-block  INT4   : four scales, one per pair
#
# The plot shows original vs dequantized values for each position, and
# the table printed to stdout gives the exact numerical comparison.

# Pretend tensor: four pairs at very different magnitudes.
DEMO_VALUES = np.array([0.05, 0.08,
                        0.30, 0.50,
                        1.00, 1.50,
                        8.00, 10.00])
DEMO_GROUP_SIZE = 2

def plot_8_values_demo(out_dir):
    values = DEMO_VALUES
    g = DEMO_GROUP_SIZE
    n_groups = len(values) // g

    # per-tensor: one scale, fit to global max
    global_max = float(np.max(np.abs(values)))
    per_tensor_scale = global_max / 7.0
    per_tensor = int4_quantize_dequantize(values, global_max)

    # per-block: one scale per pair
    per_block = np.zeros_like(values)
    per_block_scales = []
    for k in range(n_groups):
        lo, hi = k * g, (k + 1) * g
        bmax = float(np.max(np.abs(values[lo:hi])))
        per_block_scales.append(bmax / 7.0)
        per_block[lo:hi] = int4_quantize_dequantize(values[lo:hi], bmax)

    # Print numerical table so the same values can be used in the post.
    print()
    print(f"{'pos':>4} {'orig':>8} {'per-tensor':>14} {'per-block':>12}"
          f"  {'pt err':>8} {'pb err':>8}")
    print("-" * 64)
    for i, (v, pt, pb) in enumerate(zip(values, per_tensor, per_block)):
        print(f"{i:>4} {v:>8.4f} {pt:>14.4f} {pb:>12.4f}"
              f"  {abs(v-pt):>8.4f} {abs(v-pb):>8.4f}")
    print(f"per-tensor scale: {per_tensor_scale:.4f}")
    print(f"per-block scales: {[round(s, 4) for s in per_block_scales]}")
    print()

    # Plot.
    positions = np.arange(len(values))
    block_colors = ["#1f6feb", "#3a7d44", "#a23ab5", "#c0392b"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11, 8.5),
        gridspec_kw={"height_ratios": [3, 2], "hspace": 0.35},
    )

    # ----- top panel: values (symlog y) -----
    for k in range(n_groups):
        ax_top.axvspan(k * g - 0.5, (k + 1) * g - 0.5,
                       alpha=0.08, color=block_colors[k], lw=0)

    ax_top.plot(positions, values, "o", color="#222", markersize=12,
                label="original", zorder=4)
    ax_top.plot(positions, per_tensor, "s", color="#666", markersize=11,
                markerfacecolor="white", markeredgewidth=2,
                label=f"per-tensor INT4 (1 scale = {per_tensor_scale:.3f})",
                zorder=3)
    ax_top.plot(positions, per_block, "X", color="#c0392b", markersize=15,
                markeredgewidth=2,
                label="per-block INT4 (4 scales, g = 2)",
                zorder=5)

    # connect with thin gray lines so the snap is visible
    for i in range(len(values)):
        ys = [values[i], per_tensor[i], per_block[i]]
        ax_top.plot([i, i], [min(ys), max(ys)],
                    color="#bbb", linewidth=0.6, alpha=0.7, zorder=1)

    ax_top.set_yscale("symlog", linthresh=0.05, linscale=0.45)
    ax_top.set_xticks(positions)
    ax_top.set_xlabel("weight position in tensor")
    ax_top.set_ylabel("value  (symlog)")
    ax_top.legend(loc="lower right", framealpha=0.95, fontsize=10)
    ax_top.grid(True, which="major", alpha=0.3)
    ax_top.set_ylim(-0.02, 80)

    # per-block scale annotations along the top
    for k in range(n_groups):
        cx = k * g + (g - 1) / 2
        ax_top.text(cx, 60,
                    f"block {k+1}\ns = {per_block_scales[k]:.3f}",
                    ha="center", va="center", fontsize=10,
                    color=block_colors[k], fontweight="bold")

    ax_top.set_title("8 weights, group size 2 — INT4 quantization",
                     fontsize=13, pad=10)

    # ----- bottom panel: absolute reconstruction error -----
    err_pt = np.abs(values - per_tensor)
    err_pb = np.abs(values - per_block)

    for k in range(n_groups):
        ax_bot.axvspan(k * g - 0.5, (k + 1) * g - 0.5,
                       alpha=0.08, color=block_colors[k], lw=0)

    width = 0.38
    ax_bot.bar(positions - width / 2, err_pt, width,
               color="#888", label="per-tensor error", edgecolor="#444")
    ax_bot.bar(positions + width / 2, err_pb, width,
               color="#c0392b", label="per-block error", edgecolor="#7a1d12")

    ax_bot.set_xticks(positions)
    ax_bot.set_xlabel("weight position in tensor")
    ax_bot.set_ylabel("|original − dequant|")
    ax_bot.legend(loc="upper right", fontsize=10)
    ax_bot.grid(True, alpha=0.3, axis="y")
    ax_bot.set_title("Reconstruction error per weight", fontsize=12, pad=8)

    fig.savefig(out_dir / "quant-8-values.svg",
                format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_dir / 'quant-8-values.svg'}")


# -------------------------------------------------------------------- #
# Main                                                                  #
# -------------------------------------------------------------------- #

def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    group_max = 1.0  # take max|x| = 1 in our example block

    plot_staircase(
        int4_quantize_dequantize, group_max,
        title="INT4 quantization staircase",
        subtitle="signed symmetric, 15 codes, uniform bin width = max|x| / 7",
        fname=out_dir / "quant-staircase-int4.svg",
        color="#a23ab5",
    )

    plot_staircase(
        nvfp4_quantize_dequantize, group_max,
        title="NVFP4 quantization staircase",
        subtitle="E2M1 per element, non-uniform bins, finer near zero",
        fname=out_dir / "quant-staircase-nvfp4.svg",
        color="#c0392b",
    )

    plot_staircase(
        mxfp4_quantize_dequantize, group_max,
        title="MXFP4 quantization staircase",
        subtitle="E2M1 per element with power-of-2 block scale (E8M0)",
        fname=out_dir / "quant-staircase-mxfp4.svg",
        color="#3a7d44",
    )

    plot_8_values_demo(out_dir)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    main(out)
