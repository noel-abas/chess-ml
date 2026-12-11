"""Extract a stratified sample of mating puzzles from Lichess."""

import argparse
import csv
import io
import random
from pathlib import Path

import zstandard as zstd


TARGETS = (
    "mateIn2",
    "mateIn3",
    "mateIn4",
    "mateIn5",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/puzzles/lichess_db_puzzle.csv.zst")
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/puzzles/mate_puzzles_sample.csv")
    )

    parser.add_argument(
        "--per-distance",
        type=int,
        default=250
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.per_distance < 1:
        parser.error("--per-distance must be positive.")

    if args.output.exists():
        parser.error("Output file already exists.")

    rng = random.Random(args.seed)

    samples = {theme: [] for theme in TARGETS}
    counts = {theme: 0 for theme in TARGETS}

    total = 0

    with args.input.open("rb") as source:
        decompressor = zstd.ZstdDecompressor()

        with decompressor.stream_reader(source) as stream:
            text = io.TextIOWrapper(stream, encoding="utf-8")
            reader = csv.DictReader(text)

            fields = reader.fieldnames

            for row in reader:
                total += 1

                themes = set(row["Themes"].split())
                matching = themes.intersection(TARGETS)

                # Skip unrelated or ambiguous mating themes.
                if len(matching) != 1:
                    continue

                theme = next(iter(matching))
                counts[theme] += 1

                # Randomly sample without storing the entire database.
                if len(samples[theme]) < args.per_distance:
                    samples[theme].append(row)
                else:
                    index = rng.randrange(counts[theme])

                    if index < args.per_distance:
                        samples[theme][index] = row

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()

        for theme in TARGETS:
            writer.writerows(samples[theme])

    print(f"Total puzzles scanned: {total:,}")
    print()

    for theme in TARGETS:
        print(
            f"{theme}: "
            f"{counts[theme]:,} available, "
            f"{len(samples[theme]):,} sampled"
        )

    print()
    print(f"Total sampled: {sum(map(len, samples.values())):,}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()