"""Point-to-point Gloo implementations for CS 422 Assignment 5.

AllGather accepts one input block per rank and fills a rank-ordered [p, block]
output tensor. Broadcast distributes an existing root-0 tensor in place.
The caller initializes a torch.distributed Gloo process group first.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def _power_of_two(p: int) -> bool:
    return p > 0 and p & (p - 1) == 0


def swing_peer(rank: int, p: int, step: int) -> int:
    """Swing allgather's reverse reduce-scatter peer order (0-based step)."""
    if not _power_of_two(p) or not 0 <= rank < p or not 0 <= step < p.bit_length() - 1:
        raise ValueError("Swing requires a power-of-two rank count and a valid step")
    reverse_step = p.bit_length() - 2 - step
    rho = sum((-2) ** i for i in range(reverse_step + 1))
    return (rank + rho if rank % 2 == 0 else rank - rho) % p


def exchange_plan(algorithm: str, p: int) -> list[list[tuple[int, tuple[int, ...], tuple[int, ...]]]]:
    """Precompute each rank's peer, outgoing blocks, and incoming blocks by stage."""
    if algorithm not in ("recursive_doubling", "swing") or not _power_of_two(p):
        raise ValueError("Exchange plans require recursive_doubling or swing and power-of-two ranks")
    known = [frozenset([rank]) for rank in range(p)]
    plans: list[list[tuple[int, tuple[int, ...], tuple[int, ...]]]] = [[] for _ in range(p)]
    stages = p.bit_length() - 1
    for step in range(stages):
        if algorithm == "recursive_doubling":
            bit = 1 << (stages - step - 1)  # distance halving: p/2, ..., 1
            peers = [rank ^ bit for rank in range(p)]
        else:
            peers = [swing_peer(rank, p, step) for rank in range(p)]
        for rank, peer in enumerate(peers):
            if peer == rank or peers[peer] != rank or not known[rank].isdisjoint(known[peer]):
                raise AssertionError(f"Invalid {algorithm} matching at step {step}")
            plans[rank].append((peer, tuple(sorted(known[rank])), tuple(sorted(known[peer]))))
        known = [known[rank] | known[peers[rank]] for rank in range(p)]
    if any(len(blocks) != p for blocks in known):
        raise AssertionError(f"{algorithm} failed to gather all blocks")
    return plans


def allgather_ring(output: torch.Tensor, rank: int, p: int) -> None:
    """Forward one newly learned block per round to the clockwise rank."""
    right, left = (rank + 1) % p, (rank - 1) % p
    for step in range(p - 1):
        send_index = (rank - step) % p
        recv_index = (rank - step - 1) % p
        recv_request = dist.irecv(output[recv_index], src=left, tag=step)
        send_request = dist.isend(output[send_index], dst=right, tag=step)
        send_request.wait()
        recv_request.wait()


def _allgather_exchange(output: torch.Tensor,
                        rank_plan: list[tuple[int, tuple[int, ...], tuple[int, ...]]]) -> None:
    """Exchange exactly the accumulated block subset in each matching stage."""
    block_size = output.shape[1]
    for step, (peer, send_indices, recv_indices) in enumerate(rank_plan):
        send_buffer = output[list(send_indices)].contiguous().view(-1)
        recv_buffer = torch.empty(len(recv_indices) * block_size, dtype=output.dtype)
        recv_request = dist.irecv(recv_buffer, src=peer, tag=100 + step)
        send_request = dist.isend(send_buffer, dst=peer, tag=100 + step)
        send_request.wait()
        recv_request.wait()
        output[list(recv_indices)] = recv_buffer.view(len(recv_indices), block_size)


def allgather_recursive_doubling(output: torch.Tensor, rank: int, p: int,
                                 plan=None) -> None:
    """Distance-halving recursive doubling: XOR p/2, p/4, ..., 1."""
    if plan is None:
        plan = exchange_plan("recursive_doubling", p)[rank]
    _allgather_exchange(output, plan)


def allgather_swing(output: torch.Tensor, rank: int, p: int, plan=None) -> None:
    """Swing's alternating-direction peer matching in reverse order."""
    if plan is None:
        plan = exchange_plan("swing", p)[rank]
    _allgather_exchange(output, plan)


def broadcast_binary_tree(buffer: torch.Tensor, rank: int, p: int) -> None:
    """Heap-indexed binary tree rooted at rank 0, at most two children."""
    if rank:
        dist.irecv(buffer, src=(rank - 1) // 2, tag=200).wait()
    sends = [dist.isend(buffer, dst=child, tag=200)
             for child in (2 * rank + 1, 2 * rank + 2) if child < p]
    for request in sends:
        request.wait()


def broadcast_binomial_tree(buffer: torch.Tensor, rank: int, p: int) -> None:
    """Stage s: informed ranks below 2^s send to rank + 2^s."""
    for stage in range((p - 1).bit_length()):
        frontier = 1 << stage
        if rank < frontier:
            peer = rank + frontier
            if peer < p:
                dist.isend(buffer, dst=peer, tag=300 + stage).wait()
        elif rank < 2 * frontier:
            dist.irecv(buffer, src=rank - frontier, tag=300 + stage).wait()
