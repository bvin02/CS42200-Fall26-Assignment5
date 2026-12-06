"""Run real local Gloo processes and save checked collective timings."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import socket
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from collectives import (allgather_recursive_doubling, allgather_ring,
                         allgather_swing, broadcast_binary_tree,
                         broadcast_binomial_tree, exchange_plan)


ALLGATHER = {
    "ring": allgather_ring,
    "recursive_doubling": allgather_recursive_doubling,
    "swing": allgather_swing,
}
BROADCAST = {
    "binary_tree": broadcast_binary_tree,
    "binomial_tree": broadcast_binomial_tree,
}
FIELDS = ["operation", "algorithm", "ranks", "message_bytes", "trial", "completion_seconds"]


def choose_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_jobs(p: int, sizes: list[int], fixed_ranks: int, fixed_size: int,
              seed: int) -> list[tuple[str, str, int]]:
    selected_sizes = sorted(set(sizes if p == fixed_ranks else [fixed_size]))
    jobs = [("allgather", alg, size) for size in selected_sizes for alg in ALLGATHER]
    jobs += [("broadcast", alg, size) for size in selected_sizes for alg in BROADCAST]
    random.Random(seed + p).shuffle(jobs)
    return jobs


def _run_collective(operation: str, algorithm: str, buffer: torch.Tensor,
                    rank: int, p: int, plan) -> None:
    if operation == "allgather":
        if algorithm == "ring":
            allgather_ring(buffer, rank, p)
        else:
            ALLGATHER[algorithm](buffer, rank, p, plan)
    else:
        BROADCAST[algorithm](buffer, rank, p)


def _worker(rank: int, p: int, port: int, jobs: list[tuple[str, str, int]],
            warmups: int, repetitions: int, output_path: str) -> None:
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    if platform.system() == "Darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=p, timeout=timedelta(minutes=5))
    rows = []
    try:
        plans = {alg: exchange_plan(alg, p)[rank]
                 for alg in ("recursive_doubling", "swing")}
        for operation, algorithm, size in jobs:
            if operation == "allgather":
                chunk_size = size // p
                expected = torch.arange(1, p + 1, dtype=torch.uint8).view(p, 1).expand(p, chunk_size)
                plan = plans.get(algorithm)
            else:
                expected = torch.arange(size, dtype=torch.uint8)
                plan = None
            for trial in range(-warmups, repetitions):
                if operation == "allgather":
                    buffer = torch.empty((p, chunk_size), dtype=torch.uint8)
                    buffer[rank].fill_(rank + 1)
                else:
                    buffer = expected.clone() if rank == 0 else torch.empty(size, dtype=torch.uint8)
                dist.barrier()
                start_ns = time.perf_counter_ns()
                _run_collective(operation, algorithm, buffer, rank, p, plan)
                end_ns = time.perf_counter_ns()

                # Every process uses the same machine's monotonic clock. The
                # span from the earliest start to latest finish is makespan.
                first = torch.tensor(start_ns, dtype=torch.int64)
                last = torch.tensor(end_ns, dtype=torch.int64)
                dist.all_reduce(first, op=dist.ReduceOp.MIN)
                dist.all_reduce(last, op=dist.ReduceOp.MAX)
                if not torch.equal(buffer, expected):
                    raise AssertionError(f"Incorrect {operation}/{algorithm} rank={rank} "
                                         f"p={p} bytes={size} trial={trial}")
                if rank == 0 and trial >= 0:
                    rows.append({"operation": operation, "algorithm": algorithm,
                                 "ranks": p, "message_bytes": size, "trial": trial,
                                 "completion_seconds": (last.item() - first.item()) / 1e9})
        if rank == 0:
            Path(output_path).write_text(json.dumps(rows))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def benchmark(output: Path, ranks: list[int], sizes: list[int], fixed_ranks: int,
              fixed_size: int, repetitions: int, warmups: int, seed: int) -> None:
    if not ranks or any(p < 2 or p & (p - 1) for p in ranks):
        raise ValueError("Use power-of-two rank counts of at least 2")
    if fixed_ranks not in ranks or fixed_size not in sizes:
        raise ValueError("Fixed rank and fixed message size must be in the sweep lists")
    if any(size <= 0 or any(size % p for p in ranks) for size in sizes):
        raise ValueError("Every total message size must be positive and divisible by each rank count")
    if repetitions < 1 or warmups < 0:
        raise ValueError("Require at least one repetition and nonnegative warmups")
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    all_rows = []
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        for p in sorted(set(ranks)):
            jobs = make_jobs(p, sizes, fixed_ranks, fixed_size, seed)
            path = str(Path(scratch) / f"ranks_{p}.json")
            print(f"Running {len(jobs)} configurations with {p} Gloo ranks...", flush=True)
            mp.spawn(_worker, args=(p, choose_port(), jobs, warmups, repetitions, path),
                     nprocs=p, join=True)
            rows = json.loads(Path(path).read_text())
            if len(rows) != len(jobs) * repetitions:
                raise AssertionError("Missing timing rows")
            all_rows.extend(rows)
            print(f"  {len(rows)} checked timing samples complete", flush=True)
    all_rows.sort(key=lambda row: (row["operation"], row["ranks"],
                                   row["message_bytes"], row["algorithm"], row["trial"]))
    with (output / "raw_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    metadata = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "backend": "gloo",
        "init_method": "tcp://127.0.0.1:<ephemeral port>",
        "network": "single host, loopback TCP; no physical ring",
        "timing": "barrier, then earliest monotonic start to latest monotonic finish across ranks; barriers and timestamp reductions excluded",
        "allgather_message_bytes": "total output bytes across ranks; each rank starts with message_bytes/ranks",
        "broadcast_message_bytes": "root payload bytes",
        "ranks": ranks,
        "message_sizes": sizes,
        "fixed_ranks": fixed_ranks,
        "fixed_message_bytes": fixed_size,
        "warmups": warmups,
        "repetitions": repetitions,
        "seed": seed,
        "samples": len(all_rows),
        "correctness": "full tensor equality checked after every warmup and measured trial on every rank",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(all_rows)} real, verified samples to {output / 'raw_timings.csv'}")


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--ranks", type=parse_ints, default=[2, 4, 8])
    parser.add_argument("--sizes", type=parse_ints,
                        default=[1024, 16 * 1024, 256 * 1024, 1024 * 1024, 8 * 1024 * 1024])
    parser.add_argument("--fixed-ranks", type=int, default=8)
    parser.add_argument("--fixed-size", type=int, default=1024 * 1024)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=422)
    args = parser.parse_args()
    benchmark(args.output, args.ranks, args.sizes, args.fixed_ranks,
              args.fixed_size, args.repetitions, args.warmups, args.seed)


if __name__ == "__main__":
    main()
