# /// script
# requires-python = ">=3.10"
# dependencies = ["music21"]
# ///
"""Writes Bach's four-part chorales as plain note lists, for pretraining.

    uv run scripts/extract_chorales.py data/chorales.txt

The chorales come from the corpus that ships with music21. Each one becomes

    piece <name> <length in steps>
    bars <step each bar begins at> ...
    note <voice> <start step> <length in steps> <midi pitch>

on a 16th-note grid, with voice 0 the bass and voice 3 the soprano. A piece
is left out if it does not have exactly four parts or if any note falls off
the grid. The harmony is still in this file; the engine removes it when it
turns a chorale into tokens.
"""

import sys
from pathlib import Path

from music21 import corpus

STEPS_PER_QUARTER = 4


def on_grid(quarters):
    steps = float(quarters) * STEPS_PER_QUARTER
    return round(steps) if abs(steps - round(steps)) < 1e-6 else None


def read_voice(part):
    """The part's notes as [start, length, midi], with ties joined."""
    notes = []
    for element in part.flatten().notes:
        start, length = on_grid(element.offset), on_grid(element.quarterLength)
        if start is None or length is None or length == 0:
            return None

        midi = max(p.midi for p in element.pitches)
        tied = element.tie is not None and element.tie.type in ("continue", "stop")
        if tied and notes and notes[-1][2] == midi and sum(notes[-1][:2]) == start:
            notes[-1][1] += length
        else:
            notes.append([start, length, midi])

    return notes


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/chorales.txt")
    out.parent.mkdir(parents=True, exist_ok=True)

    kept, skipped = 0, 0
    with out.open("w") as f:
        for path in corpus.getComposer("bach"):
            try:
                score = corpus.parse(path)
            except Exception:
                skipped += 1
                continue

            voices = [read_voice(part) for part in score.parts]
            if len(voices) != 4 or any(not v for v in voices):
                skipped += 1
                continue

            bars = sorted(
                {
                    on_grid(m.offset)
                    for m in score.parts[0].getElementsByClass("Measure")
                }
                - {None}
            )
            length = max(n[0] + n[1] for v in voices for n in v)

            f.write(f"piece {Path(str(path)).stem} {length}\n")
            f.write("bars " + " ".join(str(b) for b in bars) + "\n")
            for index, voice in enumerate(voices):
                for start, steps, midi in voice:
                    f.write(f"note {3 - index} {start} {steps} {midi}\n")
            kept += 1

    print(f"wrote {kept} chorales to {out}, left out {skipped}")


if __name__ == "__main__":
    main()
