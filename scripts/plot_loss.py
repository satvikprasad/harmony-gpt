# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""Plots the loss curve that harmony-gpt writes while it trains.

    uv run scripts/plot_loss.py loss.csv --perfect 0.758 --guess 3.466

Several csvs are drawn on the same axes, to compare runs:

    uv run scripts/plot_loss.py sgd.csv adamw.csv --labels sgd adamw

With --watch the figure opens in a window and is redrawn as the csvs grow:

    uv run scripts/plot_loss.py run/loss.csv --guess 6.1841 --watch

Each csv has a header and one "step,loss" row per training step. A
held_out_loss column, filled on some rows, is drawn as a second line. The picture
is saved next to the first csv unless --out says otherwise.
"""

import argparse
import csv
from pathlib import Path

import matplotlib


def read_rows(path):
    """The csv's rows; none if the file is not there yet."""
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def column(rows, name):
    """The steps and values of one column, skipping rows where it is empty.

    A row the trainer is still writing may be cut short; it is skipped too.
    """
    steps, values = [], []
    for row in rows:
        try:
            step, value = int(row["step"]), float(row.get(name) or "")
        except (TypeError, ValueError):
            continue
        steps.append(step)
        values.append(value)

    return steps, values


def draw(plt, args, labels):
    plt.clf()

    for path, label in zip(args.csv, labels):
        rows = read_rows(path)
        steps, losses = column(rows, "loss")
        if not losses:
            continue
        plt.plot(steps, losses, label=label)

        held_steps, held_out = column(rows, "held_out_loss")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, nargs="*", default=[Path("loss.csv")])
    parser.add_argument("--labels", nargs="*", help="one name per csv")
    parser.add_argument("--logx", action="store_true", help="log step axis")
    parser.add_argument("--out", type=Path, help="picture to write")
    parser.add_argument("--perfect", type=float, help="loss of a perfect model")
    parser.add_argument("--guess", type=float, help="loss of a uniform guess")
    parser.add_argument(
        "--watch",
        type=float,
        nargs="?",
        const=10.0,
        metavar="SECONDS",
        help="show a window and redraw it this often, every 10 seconds if "
        "no number is given, until the window is closed",
    )
    args = parser.parse_args()

    labels = args.labels or (
        ["loss"] if len(args.csv) == 1 else [path.stem for path in args.csv]
    )
    if len(labels) != len(args.csv):
        parser.error("--labels needs one name per csv")

    if args.watch is None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.watch is None:
        out = args.out or args.csv[0].with_suffix(".png")
        draw(plt, args, labels)
        plt.savefig(out)
        print(f"wrote {out}")
        return

    figure = plt.figure()
    while plt.fignum_exists(figure.number):
        draw(plt, args, labels)
        if args.out:
            plt.savefig(args.out)
        plt.pause(args.watch)


if __name__ == "__main__":
    main()
