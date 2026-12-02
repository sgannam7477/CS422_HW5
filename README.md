# CS 422 Assignment 5: Collective Communication

Repo: https://github.com/sgannam7477/CS422_HW5

Members: Shrenick Gannamani, Francis Wang, Minh Vu

AllGather (ring, recursive doubling, Swing) and Broadcast (binary tree,
binomial tree) on PyTorch's gloo backend, using only `isend`, `irecv` and `wait`.


## Files

| File | Contents |
|---|---|
| `collectives.py` | The five algorithms |
| `launch.py` | Starts local ranks over loopback |
| `test_collectives.py` | Checks outputs byte for byte, including every broadcast root |
| `benchmark.py` | Size sweep and rank sweep |
| `plot.py` | Plots and tables from the CSV |

## Measurement method

- All ranks are processes on one machine, communicating over loopback, with one
  torch thread each.
- Each case runs 3 warm-up iterations, then 20 timed ones (10 for messages of
  4 MB and above). A barrier precedes each iteration.
- An iteration's completion time is that of the slowest rank. Plots show the
  median and the 25th-75th percentile range.
- Message size is the per-rank contribution for AllGather (each rank ends with
  `p * size` bytes) and the whole buffer for Broadcast.
- Size sweep: 8 ranks, 1 KB to 16 MB (AllGather) or 64 MB (Broadcast), in steps
  of 4x. Rank sweep: 1 MB, 2 to 16 ranks.

## Results

All times are medians. Full numbers are in [results/tables.md](results/tables.md)
and [results/results.csv](results/results.csv).

### AllGather:

#### Ranks:

![AllGather completion time vs number of ranks, 1 MB per rank](results/allgather_vs_ranks.png)

At P = 2 (the smallest rank count tested, 1 MB per rank), completion times are
0.36-0.61 ms. All three algorithms reduce to a single pairwise exchange here, so
the spread between them is not an algorithmic difference.

From P = 2 to P = 8, completion times climb to 6.6-8.2 ms, and by P = 16 they
reach 30-36 ms. In AllGather, every rank must receive (P - 1) * M bytes
regardless of algorithm, but growth is faster than linear in P: that per-rank
volume rises 15 times from P = 2 to P = 16, while Ring's time rises about 49
times. The total traffic across all ranks, P(P - 1) * M, grows quadratically
(120 times over the same range), and on one machine all of it shares the same
CPU cores and memory.

No algorithm wins at every rank count. At P = 8, Ring (6.6 ms) beats Recursive
Doubling (8.2 ms) and Swing (8.1 ms), and it also leads at P = 16 (29.8 ms vs
36.5 and 34.7 ms). Recursive Doubling and Swing are ahead at P = 6 and P = 12.
At P values that are not powers of two, both pay for one extra full-result
message to the ranks that sat out.

#### Message Size:

![AllGather completion time vs message size, 8 ranks](results/allgather_vs_bytes.png)

For small payloads (8 ranks, 1-64 KB), Recursive Doubling (0.59-0.88 ms) and
Swing (0.78-1.04 ms) outperform Ring (1.30-1.50 ms). Ring requires P - 1 = 7
sequential latency steps alpha, versus log2(8) = 3 steps for the other two.
Swing trails Recursive Doubling by about 0.15-0.2 ms, which is consistent with
its non-contiguous blocks: in this implementation it sends 2-3 separate messages
in a step where Recursive Doubling sends 1.

The three converge at 256 KB (2.1-2.4 ms). From 1 MB upward Ring is faster: 6.9
ms vs 8.5 ms at 1 MB, and 126 ms vs 235-237 ms at 16 MB, nearly 1.9 times faster.
At large sizes, time grows roughly in proportion to payload size (4 times the
bytes costs about 4-5.5 times the time). All three move the same 7M bytes per
rank, but Ring sends uniform M-byte chunks, while Recursive Doubling and Swing
send M, 2M and then 4M bytes. A likely cause of the gap is that these large
simultaneous transfers contend more for memory and loopback bandwidth, although
we did not measure this directly.

### Broadcast:

#### Ranks:

![Broadcast completion time vs number of ranks, 1 MB](results/broadcast_vs_ranks.png)

At 1 MB, Broadcast is much cheaper than AllGather, rising from 0.13 ms at P = 2
to about 1.0 ms at P = 8 and 2.4 ms at P = 16. It does not level off
logarithmically: although the number of tree levels only grows as O(log P), the
time grows close to linearly in P. The root's data is fixed at M, but the total
bytes delivered, (P - 1) * M, grow linearly, and all of those copies share one
machine.

Binary Tree and Binomial Tree track closely at every rank count. Their medians
are within about 10% of each other, and neither is consistently ahead.

#### Message Size:

![Broadcast completion time vs message size, 8 ranks](results/broadcast_vs_bytes.png)

At 8 ranks, latency is flat from 1 KB to 64 KB (0.26-0.31 ms), so fixed dispatch
and socket latency alpha dominate transfers in this range.

Beyond 64 KB, the per-byte cost beta (serialization and memory copies) takes
over: about 0.43 ms at 256 KB, 1.0 ms at 1 MB and 3.6-3.7 ms at 4 MB, with the
two trees nearly tied. At 16 MB and 64 MB, Binary Tree pulls ahead (19.1 vs 21.7
ms, then 84.6 vs 116.6 ms). This is consistent with how they are implemented: the
binary tree sends to both children concurrently, while the binomial tree waits
for each send to finish before starting the next. Loopback has no per-link
bandwidth limit, so the concurrent sends are not penalized for sharing a link.

### Anomalies:

1 KB vs 4 KB dip: the 1 KB point often takes longer than the 4 KB point (for
example, 1.50 vs 1.30 ms for Ring AllGather). The smallest size is tested first,
so leftover cold-start costs are a possible cause despite the warm-up iterations,
but the differences are small and we did not isolate it.

Ring AllGather is slightly faster at P = 7 (4.9 ms) than at P = 6 (5.2 ms), even
though it has more data to move.

There are high outliers, such as an 84 ms maximum against a 36 ms median for
Recursive Doubling at P = 16, and 43 ms against 20 ms for Ring at P = 12. These
are probably from OS scheduling as the workers compete for CPU cores.

Since everything was tested locally, Swing's topology advantage cannot appear,
and Binomial Tree's fewer sequential rounds give it no clear benefit. Ring's
O(P) step penalty is still visible for small messages, but at large messages Ring
is the fastest AllGather.

AI Tools were used to aid code generation and to supplement report generation.
