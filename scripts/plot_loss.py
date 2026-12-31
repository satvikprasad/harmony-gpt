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

Each csv has a header and one "step,loss" row per training step. The loss of
every step is drawn faintly, with the mean of the last 100 steps, or of
--smooth steps, over it; --smooth 1 draws only the steps. A held_out_loss column, filled on some rows, is drawn as a
second line, as measured. The picture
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


def smoothed(values, window):
    """Each value replaced by the mean of it and up to window - 1 before it."""
    out, total = [], 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))

    return out


def draw(plt, args, labels):
    plt.clf()

    for path, label in zip(args.csv, labels):
        rows = read_rows(path)
        steps, losses = column(rows, "loss")
        if not losses:
            continue
        if args.smooth > 1:
            # every step, faintly, behind its running mean in the same colour
            (raw,) = plt.plot(steps, losses, alpha=0.3)
            plt.plot(
                steps,
                smoothed(losses, args.smooth),
                color=raw.get_color(),
                label=label,
            )
        else:
            plt.plot(steps, losses, label=label)

        held_steps, held_out = column(rows, "held_out_loss")
        if held_out:
            plt.plot(held_steps, held_out, label=f"{label}, held out")

    if args.guess is not None:
        plt.axhline(args.guess, linestyle="--", color="gray", label="guessing")
    if args.perfect is not None:
        plt.axhline(
            args.perfect, linestyle=":", color="gray", label="perfect model"
        )
    if args.logx:
        plt.xscale("log")
    if args.logy:
        plt.yscale("log")

    plt.title(
        f"Training loss, mean of {args.smooth} steps"
        if args.smooth > 1
        else "Training loss per step"
    )
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss")
    plt.legend()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, nargs="*", default=[Path("loss.csv")])
    parser.add_argument("--labels", nargs="*", help="one name per csv")
    parser.add_argument("--logx", action="store_true", help="log step axis")
    parser.add_argument("--logy", action="store_true", help="log loss axis")
    parser.add_argument(
        "--smooth",
        type=int,
        default=100,
        metavar="STEPS",
        help="draw the mean of this many steps over the loss of every step, "
        "100 unless given; 1 draws only the steps",
    )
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
    if not args.labels and len(set(labels)) < len(labels):
        # runs that all write loss.csv are told apart by their folders
        labels = [path.resolve().parent.name for path in args.csv]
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
