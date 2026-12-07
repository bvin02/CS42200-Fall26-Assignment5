"""Independently reconcile every saved timing with the tables and submission PDF.

This file deliberately does not import benchmark.py, analyze.py, or
render_report.py, so it can catch mismatches across those stages.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ALGORITHMS = {
    "allgather": ("ring", "recursive_doubling", "swing"),
    "broadcast": ("binary_tree", "binomial_tree"),
}


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def quartile(sorted_values: list[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def size_label(size: int) -> str:
    if size % (1024 * 1024) == 0:
        return f"{size // (1024 * 1024)} MiB"
    if size % 1024 == 0:
        return f"{size // 1024} KiB"
    return f"{size} B"


def main() -> None:
    metadata = json.loads((RESULTS / "metadata.json").read_text())
    raw = load_csv(RESULTS / "raw_timings.csv")
    summary = load_csv(RESULTS / "summary.csv")
    groups: dict[tuple, list[tuple[int, float]]] = defaultdict(list)
    for row in raw:
        key = (row["operation"], row["algorithm"], int(row["ranks"]), int(row["message_bytes"]))
        value = float(row["completion_seconds"])
        assert math.isfinite(value) and value > 0, (key, value)
        groups[key].append((int(row["trial"]), value * 1000))

    expected = set()
    for p in metadata["ranks"]:
        sizes = (metadata["message_sizes"] if p == metadata["fixed_ranks"]
                 else [metadata["fixed_message_bytes"]])
        for size in sizes:
            for operation, algorithms in ALGORITHMS.items():
                expected.update((operation, algorithm, p, size) for algorithm in algorithms)
    assert set(groups) == expected, ("missing", expected - set(groups), "extra", set(groups) - expected)
    assert len(raw) == metadata["samples"] == len(expected) * metadata["repetitions"]
    for key, items in groups.items():
        assert sorted(trial for trial, _ in items) == list(range(metadata["repetitions"])), key
        assert key[2] == metadata["fixed_ranks"] or key[3] == metadata["fixed_message_bytes"], key

    saved = {(row["operation"], row["algorithm"], int(row["ranks"]),
              int(row["message_bytes"])): row for row in summary}
    assert len(saved) == len(summary) == len(expected) and set(saved) == expected
    for key, items in groups.items():
        values = sorted(value for _, value in items)
        row = saved[key]
        calculated = {
            "median_ms": statistics.median(values),
            "p25_ms": quartile(values, .25),
            "p75_ms": quartile(values, .75),
            "mean_ms": sum(values) / len(values),
            "stdev_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min_ms": values[0],
            "max_ms": values[-1],
        }
        assert int(row["repetitions"]) == len(values)
        for field, value in calculated.items():
            assert math.isclose(float(row[field]), value, rel_tol=1e-12, abs_tol=1e-12), (key, field)

    markdown = (RESULTS / "report.md").read_text()
    table_cells = 0
    for heading, operation in (("## 3. AllGather results", "allgather"),
                               ("## 4. Broadcast results", "broadcast")):
        section = markdown.split(heading, 1)[1].split("## ", 1)[0]
        lines = [line for line in section.splitlines() if line.startswith("| ")
                 and not line.startswith(("|---", "| Total", "| Payload", "| Ranks"))]
        assert len(lines) == len(metadata["message_sizes"]) + len(metadata["ranks"])
        labels = {size_label(size): size for size in metadata["message_sizes"]}
        for line in lines:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0] in {str(rank) for rank in metadata["ranks"]}:
                p, size = int(cells[0]), metadata["fixed_message_bytes"]
            else:
                p, size = metadata["fixed_ranks"], labels[cells[0]]
            correct = [f"{float(saved[operation, algorithm, p, size]['median_ms']):.3f}"
                       for algorithm in ALGORITHMS[operation]]
            assert cells[1:] == correct, (operation, cells[0], cells[1:], correct)
            table_cells += len(correct)

    images = ["allgather_vs_size", "allgather_vs_ranks",
              "broadcast_vs_size", "broadcast_vs_ranks"]
    assert all((RESULTS / "plots" / f"{name}.png").is_file() for name in images)
    pdf = PdfReader(RESULTS / "report.pdf")
    text = re.sub(r"\s+", " ", " ".join(page.extract_text() or "" for page in pdf.pages))
    for phrase in ("Assignment 5: Collective Communication", "AllGather results",
                   "Broadcast results", f"{len(raw)} successful measured samples"):
        assert phrase in text, phrase
    links = []
    for page in pdf.pages:
        for annotation in page.get("/Annots", []):
            action = annotation.get_object().get("/A")
            if action and action.get("/URI"):
                links.append(str(action["/URI"]))
    assert any(url == "https://github.com/bvin02/CS42200-Fall26-Assignment5" for url in links)
    assert sum("#L" in url for url in links) >= 8

    print(f"PASS: {len(raw)} unique, positive raw samples cover all {len(expected)} planned configurations")
    print(f"PASS: all {len(summary)} summary rows match raw statistics, including quartiles and extremes")
    print(f"PASS: all {table_cells} report-table values match raw medians; four plots and PDF links present")
    original = [value for _, value in groups["allgather", "swing", 4, 1048576]]
    print(f"Saved 4-rank Swing 1 MiB: median {statistics.median(original):.3f} ms, "
          f"range {min(original):.3f}-{max(original):.3f} ms")
    diagnostic_path = RESULTS / "diagnostics" / "p4_repeat_raw_timings.csv"
    if diagnostic_path.is_file():
        diagnostic_meta = json.loads((RESULTS / "diagnostics" / "p4_repeat_metadata.json").read_text())
        diagnostic = load_csv(diagnostic_path)
        assert diagnostic_meta["ranks"] == [4]
        assert diagnostic_meta["message_sizes"] == [1048576]
        assert diagnostic_meta["samples"] == len(diagnostic) == 50
        diagnostic_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for row in diagnostic:
            assert int(row["ranks"]) == 4 and int(row["message_bytes"]) == 1048576
            value = float(row["completion_seconds"])
            assert math.isfinite(value) and value > 0
            diagnostic_groups[row["operation"], row["algorithm"]].append(int(row["trial"]))
        assert set(diagnostic_groups) == {(operation, algorithm)
                                          for operation, algorithms in ALGORITHMS.items()
                                          for algorithm in algorithms}
        assert all(sorted(trials) == list(range(10)) for trials in diagnostic_groups.values())
        repeat = [float(row["completion_seconds"]) * 1000 for row in diagnostic
                  if row["operation"] == "allgather" and row["algorithm"] == "swing"
                  and int(row["ranks"]) == 4 and int(row["message_bytes"]) == 1048576]
        assert len(repeat) == 10
        print("PASS: diagnostic contains 10 positive trials for each of all five algorithms")
        print(f"Separate 10-trial diagnostic: median {statistics.median(repeat):.3f} ms, "
              f"range {min(repeat):.3f}-{max(repeat):.3f} ms")


if __name__ == "__main__":
    main()
