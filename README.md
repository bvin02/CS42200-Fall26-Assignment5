# CS 422 - Assignment 5

Bhavin Gupta
Repository: https://github.com/bvin02/CS42200-Fall26-Assignment5

This repository implements and measures the five required collective
communication algorithms with PyTorch Gloo point-to-point operations:

- AllGather: ring, recursive doubling with distance halving, Swing
- Broadcast: binary tree, binomial tree

The saved run uses real local Gloo processes at 2, 4, and 8 ranks. It checks
the complete output tensor on every rank after every call. It includes four
plots, raw timings, aggregates, metadata, and a single submission PDF.

## Install

Use Python 3.10+ and a PyTorch build with the Gloo backend. On the same Mac
used for the measurements:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Verify and regenerate from saved measurements

```bash
./run.sh
```

This runs the tests, validates all saved samples, and rebuilds the plots and
PDF. To collect a new local run first:

```bash
./run.sh --collect
```

The benchmark command can also be run directly:

```bash
.venv/bin/python benchmark.py --output results \
  --ranks 2,4,8 --sizes 1024,16384,262144,1048576,8388608 \
  --fixed-ranks 8 --fixed-size 1048576 --warmups 2 --repetitions 5
```

`message_bytes` means total AllGather output size; each rank begins with
`message_bytes / ranks` bytes. For Broadcast, it means root payload size.
The measured completion time is the span from the earliest process start to
the latest process finish, after a barrier. The barrier and timing reductions
are excluded from the reported duration. Each data point in the plots is the
median of five runs, with interquartile-range bars.

## Files

- `collectives.py` - five point-to-point implementations and Swing schedule
- `benchmark.py` - process-group setup, correctness checks, and raw timing
- `analyze.py` - coverage validation, summary, and four plots
- `render_report.py` - generates the Markdown source and PDF report
- `audit_results.py` - independently checks raw coverage, statistics, report tables, and PDF links
- `tests/test_collectives.py` - schedule checks and live Gloo integration test
- `results/raw_timings.csv` - 175 measured, successful completion times
- `results/summary.csv` - medians, interquartile ranges, and other statistics
- `results/metadata.json` - exact environment and benchmark configuration
- `results/report.pdf` - the single Brightspace submission PDF
- `results/diagnostics/` - separate live 4-rank, 1 MiB repeat run (50 samples)

The maximum saved message size is 8 MiB. Larger repeated sweeps aborted with
Gloo transport errors on this macOS build, so no failed or partial timing
data was included. The optional physical-switch ring bonus was not performed.
The saved 4-rank Swing 1 MiB result is unusually high; the separate repeat
run and its interpretation are documented in the report. The original
175-sample dataset and plots have not been replaced with the repeat values.

## Submit

Submit `results/report.pdf` to Brightspace. The report contains repository
links to the relevant functions and line ranges. Keep this repository
accessible for code review.

AI assistance was used to draft and check code and the report. I reviewed the
implementations and am responsible for explaining them.
