# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""Plots the loss curve that harmony-gpt writes while it trains.

    uv run scripts/plot_loss.py loss.csv --perfect 0.758 --guess 3.466

Several csvs are drawn on the same axes, to compare runs:

    uv run scripts/plot_loss.py sgd.csv adamw.csv --labels sgd adamw

Each csv has a header and one "step,loss" row per training step. A
held_out_loss column, filled on some rows, is drawn as a second line. The picture
is saved next to the first csv unless --out says otherwise.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_losses(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    return [int(r["step"]) for r in rows], [float(r["loss"]) for r in rows]


def read_held_out(path):
    """The steps and values of the held_out_loss column, where it is filled."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("held_out_loss")]

    return [int(r["step"]) for r in rows], [float(r["held_out_loss"]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, nargs="*", default=[Path("loss.csv")])
    parser.add_argument("--labels", nargs="*", help="one name per csv")
    parser.add_argument("--logx", action="store_true", help="log step axis")
    parser.add_argument("--out", type=Path, help="picture to write")
    parser.add_argument("--perfect", type=float, help="loss of a perfect model")
    parser.add_argument("--guess", type=float, help="loss of a uniform guess")
    args = parser.parse_args()

    out = args.out or args.csv[0].with_suffix(".png")
    labels = args.labels or (
        ["loss"] if len(args.csv) == 1 else [path.stem for path in args.csv]
    )
    if len(labels) != len(args.csv):
        parser.error("--labels needs one name per csv")

    for path, label in zip(args.csv, labels):
        steps, losses = read_losses(path)
        plt.plot(steps, losses, label=label)

        held_steps, held_out = read_held_out(path)
        if held_out:
            plt.plot(held_steps, held_out, marker="o", label=f"{label}, held out")

    if args.guess is not None:
        plt.axhline(args.guess, linestyle="--", color="gray", label="guessing")
    if args.perfect is not None:
        plt.axhline(
            args.perfect, linestyle=":", color="gray", label="perfect model"
        )
    if args.logx:
        plt.xscale("log")

    plt.title("Training loss per step")
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss")
    plt.legend()
    plt.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
