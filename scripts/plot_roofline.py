# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""Plots how far the engine's kernels are from what the machine can do.

    ./build/kernel-bench
    uv run scripts/plot_roofline.py bench.csv

The csv comes from kernel-bench. Three panels are drawn: matrix multiplies
of growing size against the arithmetic ceiling, the model's own products,
and the memory-bound kernels against the memory ceiling. The picture is
saved next to the csv unless --out says otherwise.

A kernel's roofline is the lower of two limits: the arithmetic one core can
do, and the memory it can move times the kernel's operations per byte.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, nargs="?", default=Path("bench.csv"))
    parser.add_argument("--out", type=Path, help="picture to write")
    args = parser.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for name in ("n", "k", "m", "flops", "bytes", "seconds"):
            row[name] = float(row[name])

    ceilings = {r["label"]: r for r in rows if r["kernel"] == "ceiling"}
    peak = ceilings["peak"]["flops"] / 1e9
    bandwidth = ceilings["bandwidth"]["bytes"] / 1e9
    gflops = lambda r: r["flops"] / r["seconds"] / 1e9
    gbs = lambda r: r["bytes"] / r["seconds"] / 1e9
    # the lower of the arithmetic ceiling and memory moved times ops per byte
    roofline = lambda r: min(peak, bandwidth * r["flops"] / r["bytes"])

    fig, (squares, model, memory) = plt.subplots(1, 3, figsize=(18, 5))

    # matrix multiplies of growing size
    square = [r for r in rows if r["label"].startswith("square")]
    for kernel, direction, name in [
        ("matmul", "forward", "engine, forward"),
        ("matmul", "backward", "engine, backward"),
        ("library", "forward", "Apple's library"),
    ]:
        series = [r for r in square if r["kernel"] == kernel and r["pass"] == direction]
        if series:
            squares.plot(
                [r["n"] for r in series], [gflops(r) for r in series],
                marker="o", label=name,
            )
    forward = [r for r in square if r["kernel"] == "matmul" and r["pass"] == "forward"]
    if forward:
        squares.plot(
            [r["n"] for r in forward], [roofline(r) for r in forward],
            linestyle="--", color="gray", label="roofline, one core",
        )
    squares.set_xscale("log", base=2)
    squares.set_yscale("log")
    squares.set_xlabel("matrix size n, for n x n x n")
    squares.set_ylabel("GFLOP/s")
    squares.set_title("Matrix multiply against size")
    squares.legend()

    # the model's own products
    shapes = [r for r in rows if r["kernel"] == "matmul" and r["label"].startswith("model")]
    labels = list(dict.fromkeys(r["label"] for r in shapes))
    for offset, direction in [(-0.2, "forward"), (0.2, "backward")]:
        values = [
            next((gflops(r) for r in shapes if r["label"] == l and r["pass"] == direction), 0)
            for l in labels
        ]
        model.bar([i + offset for i in range(len(labels))], values, width=0.4, label=direction)
    model.axhline(peak, linestyle="--", color="gray", label="one core's arithmetic")
    model.set_xticks(range(len(labels)))
    model.set_xticklabels([l.removeprefix("model ") for l in labels], rotation=20, ha="right")
    model.set_ylabel("GFLOP/s")
    model.set_title("The model's matrix multiplies")
    model.legend()

    # kernels limited by memory
    others = [r for r in rows if r["flops"] == 0 and r["kernel"] != "ceiling"]
    for kernel in dict.fromkeys(r["kernel"] for r in others):
        for direction, style in [("forward", "-"), ("backward", ":")]:
            series = [r for r in others if r["kernel"] == kernel and r["pass"] == direction]
            if series:
                memory.plot(
                    [r["bytes"] for r in series], [gbs(r) for r in series],
                    marker="o", linestyle=style, label=f"{kernel}, {direction}",
                )
    memory.axhline(bandwidth, linestyle="--", color="gray", label="one core's memory")
    memory.set_xscale("log")
    memory.set_yscale("log")
    memory.set_xlabel("bytes read and written per call")
    memory.set_ylabel("GB/s")
    memory.set_title("Memory-bound kernels")
    memory.legend(fontsize=7, ncol=2)

    fig.tight_layout()
    out = args.out or args.csv.with_suffix(".png")
    fig.savefig(out)

    print(f"one core: {peak:.1f} GFLOP/s, {bandwidth:.1f} GB/s")
    print(f"{'kernel':10s} {'pass':9s} {'size':24s} {'rate':>10s} {'of roofline':>12s}")
    for r in rows:
        if r["kernel"] == "ceiling":
            continue
        if r["flops"] > 0:
            rate, limit, unit = gflops(r), roofline(r), "GFLOP/s"
        else:
            rate, limit, unit = gbs(r), bandwidth, "GB/s"
        print(
            f"{r['kernel']:10s} {r['pass']:9s} {r['label']:24s} "
            f"{rate:7.1f} {unit:8s} {100 * rate / limit:6.0f}%"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
