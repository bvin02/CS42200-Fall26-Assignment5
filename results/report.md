# Assignment 5: Collective Communication

Bhavin Gupta | CS 422: Computer Networks | Fall 2026

Repository: [https://github.com/bvin02/CS42200-Fall26-Assignment5](https://github.com/bvin02/CS42200-Fall26-Assignment5)

## 1. Implemented algorithms

All five requested algorithms use PyTorch's Gloo backend with point-to-point `isend`, `irecv`, and request `wait`. No built-in AllGather or Broadcast call implements the algorithms. Rank 0 is the Broadcast root. The AllGather output is in rank order.

- Ring AllGather: for p-1 rounds, each rank sends the newest block clockwise and receives one block from its counterclockwise neighbor. It sends one block of M/p bytes per round.
- Recursive doubling AllGather (distance halving): in log2(p) stages, rank r exchanges its accumulated blocks with r XOR (p/2), then r XOR (p/4), down to r XOR 1. The block count doubles each stage.
- Swing AllGather: the reverse-order Swing partner is `peer(r,s) = r + rho(k)` for even r, `r - rho(k)` for odd r (mod p), where `k = log2(p)-1-s` and `rho(k) = sum(i=0..k) (-2)^i`. Each pair exchanges its currently known block subset. For 8 ranks the partner distances are 3, 1, 1. The schedule is validated as a disjoint matching at every stage.
- Binary tree Broadcast: rank r receives from parent floor((r-1)/2), then forwards to children 2r+1 and 2r+2, if present.
- Binomial tree Broadcast: at stage s, each rank r < 2^s sends to r+2^s when that rank exists; the newly informed ranks receive from r-2^s.

The two doubling algorithms require power-of-two rank counts. This experiment uses p = 2, 4, and 8. The Swing peer rule follows the course's collective-communication lecture and [De Sensi et al., NSDI 2024](https://www.usenix.org/conference/nsdi24/presentation/de-sensi).

## 2. Measurement and correctness

This run used one Apple M2 MacBook Air with 8 logical CPUs, macOS, PyTorch 2.12.0, and Gloo over `127.0.0.1`. There was no physical ring network. The measured rank counts were 2, 4, 8; the message sizes were 1 KiB, 16 KiB, 256 KiB, 1 MiB, 8 MiB. For AllGather, M means total output size, with each rank contributing M/p bytes; for Broadcast, M is the root payload. The rank sweep holds M at 1 MiB.

For each of 35 configurations, there were 2 warmups and 5 measured repetitions, in a shuffled but seeded order (seed 422). Every rank checked complete tensor equality after every warmup and measured call. A barrier precedes the timing window. Completion time is latest finish minus earliest start across ranks, using the same host's monotonic clock. The barrier and two small timing reductions are outside the window. The raw file has 175 successful measured samples, and the plots show medians with interquartile-range bars. These are real local TCP transfers through Gloo; no timing values were simulated.

## 3. AllGather results

Median completion time at 8 ranks (milliseconds):

| Total M | Ring | Recursive doubling | Swing |
|---|---:|---:|---:|
| 1 KiB | 0.873 | 0.521 | 0.570 |
| 16 KiB | 0.908 | 0.557 | 0.835 |
| 256 KiB | 1.024 | 1.042 | 0.987 |
| 1 MiB | 1.419 | 2.459 | 2.434 |
| 8 MiB | 6.251 | 16.054 | 15.714 |

![AllGather by message size](plots/allgather_vs_size.png)

At fixed 1 MiB total output, median completion time was:

| Ranks | Ring | Recursive doubling | Swing |
|---:|---:|---:|---:|
| 2 | 0.279 | 0.767 | 0.696 |
| 4 | 0.876 | 1.490 | 2.898 |
| 8 | 1.419 | 2.459 | 2.434 |

![AllGather by rank count](plots/allgather_vs_ranks.png)

At 1 KiB and 8 ranks, recursive doubling and Swing finish in fewer stages than ring. At 8 MiB, ring's median was 6.251 ms versus Swing's 15.714 ms. The doubling implementations pack and unpack growing noncontiguous block sets, whereas ring sends tensor views of one block. On this single-host Gloo setup, that extra copying can outweigh the lower stage count. It is not a measurement of Swing on the torus networks it was designed for.

The saved 4-rank Swing result at 1 MiB is nonmonotonic: median 2.898 ms, range 1.783-5.061 ms, compared with the saved 8-rank median of 2.434 ms. A separate live 10-trial rerun at 4 ranks measured median 1.631 ms, range 1.336-1.910 ms. This indicates run-to-run variation; it does not establish that 4 ranks are inherently slower than 8. The rerun is saved under `results/diagnostics/` and is excluded from the original 175-sample plots and tables.

## 4. Broadcast results

Median completion time at 8 ranks (milliseconds):

| Payload M | Binary tree | Binomial tree |
|---|---:|---:|
| 1 KiB | 0.267 | 0.275 |
| 16 KiB | 0.399 | 0.253 |
| 256 KiB | 0.414 | 0.420 |
| 1 MiB | 0.877 | 0.832 |
| 8 MiB | 9.844 | 6.660 |

![Broadcast by message size](plots/broadcast_vs_size.png)

At fixed 1 MiB payload, median completion time was:

| Ranks | Binary tree | Binomial tree |
|---:|---:|
| 2 | 0.271 | 0.253 |
| 4 | 0.751 | 0.728 |
| 8 | 0.877 | 0.832 |

![Broadcast by rank count](plots/broadcast_vs_ranks.png)

At 8 MiB and 8 ranks, binomial tree took 6.660 ms versus 9.844 ms for the heap-indexed binary tree. The two trees differ in sender participation by stage; their smaller-message medians are close enough that scheduling noise should be considered. These are local process timings, not network-wide performance estimates.

## 5. Verification, limitations, and reproduction

The unit tests check Swing and recursive-doubling peer matchings, doubling without overlap, and live Gloo correctness for all five algorithms at 2, 4, and 8 ranks. Every saved benchmark call also checks full output bytes on every process. `analyze.py` rejects missing, duplicate, invalid, or unexpected timing rows before plotting. Larger repeated sweeps were attempted, but this macOS Gloo build aborted with `Unexpected opcode` transport errors at 16 MiB and in 32/64 MiB probes. The saved 1 KiB to 8 MiB sweep completed; only those successful calls appear in the report. No switch, Ethernet ring, routing-table configuration, or in-person bonus demonstration was performed.

Reproduce from the repository root:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python benchmark.py --output results
.venv/bin/python analyze.py --output results
.venv/bin/python render_report.py --output results
.venv/bin/python audit_results.py
```

Code links: [ring AllGather](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/collectives.py#L50-L59), [recursive doubling](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/collectives.py#L76-L81), [Swing peer and exchange](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/collectives.py#L18-L24), [Swing AllGather](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/collectives.py#L84-L88), [binary tree](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/collectives.py#L91-L98), [binomial tree](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/collectives.py#L101-L110), [benchmark worker](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/benchmark.py#L64-L112), and [analysis and plots](https://github.com/bvin02/CS42200-Fall26-Assignment5/blob/main/analyze.py#L71-L116).

Saved evidence: `results/raw_timings.csv`, `results/summary.csv`, `results/metadata.json`, four plots in `results/plots/`, and the separate diagnostic under `results/diagnostics/`. Run timestamp: 2026-12-06T20:45:41.109978+00:00 to 2026-12-06T20:45:46.699799+00:00.

AI assistance was used to draft and check the code and report. I reviewed the implementations and am responsible for explaining them.
