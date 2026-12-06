"""Validate raw benchmark rows, write aggregates, and make the four required plots."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark import ALLGATHER, BROADCAST


SUMMARY_FIELDS = ["operation", "algorithm", "ranks", "message_bytes", "repetitions",
                  "median_ms", "p25_ms", "p75_ms", "mean_ms", "stdev_ms", "min_ms", "max_ms"]
COLORS = {"ring": "#2074a5", "recursive_doubling": "#d47a22", "swing": "#338557",
          "binary_tree": "#2074a5", "binomial_tree": "#d47a22"}
LABELS = {"ring": "Ring", "recursive_doubling": "Recursive doubling", "swing": "Swing",
          "binary_tree": "Binary tree", "binomial_tree": "Binomial tree"}


def summarize(output: Path) -> tuple[dict, list[dict]]:
    metadata = json.loads((output / "metadata.json").read_text())
    with (output / "raw_timings.csv").open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    groups = defaultdict(list)
    trials = defaultdict(set)
    for row in raw:
        key = (row["operation"], row["algorithm"], int(row["ranks"]), int(row["message_bytes"]))
        seconds = float(row["completion_seconds"])
        trial = int(row["trial"])
        if seconds <= 0 or not 0 <= trial < metadata["repetitions"]:
            raise ValueError(f"Invalid timing row: {row}")
        groups[key].append(seconds * 1000)
        if trial in trials[key]:
            raise ValueError(f"Duplicate trial: {key} trial {trial}")
        trials[key].add(trial)
    if len(raw) != metadata["samples"]:
        raise ValueError("Raw sample count differs from metadata")
    expected = set()
    for p in metadata["ranks"]:
        sizes = metadata["message_sizes"] if p == metadata["fixed_ranks"] else [metadata["fixed_message_bytes"]]
        for size in sizes:
            expected.update(("allgather", algorithm, p, size) for algorithm in ALLGATHER)
            expected.update(("broadcast", algorithm, p, size) for algorithm in BROADCAST)
    if set(groups) != expected:
        raise ValueError(f"Configuration mismatch: missing={expected - set(groups)}, extra={set(groups) - expected}")
    summary = []
    for key in sorted(groups):
        values = sorted(groups[key])
        if len(values) != metadata["repetitions"] or trials[key] != set(range(metadata["repetitions"])):
            raise ValueError(f"Missing repetitions: {key}")
        p25, _, p75 = statistics.quantiles(values, n=4, method="inclusive")
        summary.append(dict(zip(SUMMARY_FIELDS, [*key, len(values), statistics.median(values),
                                                 p25, p75, statistics.mean(values),
                                                 statistics.stdev(values) if len(values) > 1 else 0,
                                                 values[0], values[-1]])))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    return metadata, summary


def plot_summary(output: Path, metadata: dict, rows: list[dict]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 140})
    plot_dir = output / "plots"
    plot_dir.mkdir(exist_ok=True)
    for operation, algorithms in (("allgather", ALLGATHER), ("broadcast", BROADCAST)):
        for mode in ("size", "ranks"):
            fig, ax = plt.subplots(figsize=(8.6, 4.3), constrained_layout=True)
            for algorithm in algorithms:
                selected = [r for r in rows if r["operation"] == operation and
                            r["algorithm"] == algorithm and
                            (r["ranks"] == metadata["fixed_ranks"] if mode == "size" else
                             r["message_bytes"] == metadata["fixed_message_bytes"])]
                selected.sort(key=lambda r: r["message_bytes"] if mode == "size" else r["ranks"])
                x = [r["message_bytes"] / 1024 for r in selected] if mode == "size" else [r["ranks"] for r in selected]
                y = [r["median_ms"] for r in selected]
                lower = [r["median_ms"] - r["p25_ms"] for r in selected]
                upper = [r["p75_ms"] - r["median_ms"] for r in selected]
                ax.errorbar(x, y, yerr=[lower, upper], label=LABELS[algorithm],
                            color=COLORS[algorithm], marker="o", linewidth=2,
                            markersize=5, capsize=3)
            if mode == "size":
                x_values = [size / 1024 for size in metadata["message_sizes"]]
                labels = [f"{size // 1024} KiB" if size < 1024 * 1024 else
                          f"{size // (1024 * 1024)} MiB" for size in metadata["message_sizes"]]
                ax.set_xscale("log", base=2)
                ax.set_xticks(x_values, labels)
                ax.set_xlabel("Total AllGather output size" if operation == "allgather" else
                              "Broadcast payload size")
                subtitle = f"{metadata['fixed_ranks']} ranks"
            else:
                ax.set_xticks(metadata["ranks"])
                ax.set_xlabel("Number of ranks")
                subtitle = f"fixed {metadata['fixed_message_bytes'] // (1024 * 1024)} MiB message"
            ax.set_yscale("log")
            ax.set_ylabel("Completion time (ms, log scale)")
            ax.set_title(f"{operation.title()} completion time vs. {mode} - {subtitle}",
                         fontsize=12, fontweight="bold")
            ax.grid(True, alpha=.25, which="both")
            ax.legend(frameon=False, ncol=len(algorithms), loc="upper left", fontsize=9)
            ax.text(.99, .03, f"Median of {metadata['repetitions']} trials; bars = IQR; local Gloo loopback",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#4f5b66")
            path = plot_dir / f"{operation}_vs_{mode}.png"
            fig.savefig(path, dpi=180, facecolor="white")
            plt.close(fig)
            print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    metadata, rows = summarize(args.output)
    plot_summary(args.output, metadata, rows)
    print(f"Validated {metadata['samples']} raw samples in {len(rows)} configurations")


if __name__ == "__main__":
    main()
