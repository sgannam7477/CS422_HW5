# CS 422 Assignment 5: Collective Communication

AllGather (ring, recursive doubling, Swing) and Broadcast (binary tree,
binomial tree) on PyTorch's gloo backend, using only `isend`, `irecv` and `wait`.

## Running

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python test_collectives.py   # correctness: p = 1..9, 12, 16
.venv/bin/python benchmark.py          # writes results/results.csv
.venv/bin/python plot.py               # writes the four plots and results/tables.md
```

`benchmark.py --help` lists options for rank counts, message sizes and repetitions.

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

## Implementation notes

- **Recursive doubling and Swing** share one routine and differ only in the peer
  function. Distance doubles each step for recursive doubling. Swing uses the
  signed distances 1, -1, 3, -5, ... of De Sensi et al. (NSDI 2024), applied from
  largest to smallest in the AllGather.
- **Non-contiguous data**: a Swing step may have to send blocks that are not
  adjacent. Each contiguous run is sent as its own message, with no packing copy.
- **Rank counts that are not powers of two**: for both algorithms, the surplus
  ranks hand their block to a neighbour, sit out, and receive the full result at
  the end. This adds one full-size message. It is a simplification: the Swing
  paper handles these cases differently.
- **Broadcast**: neither tree splits or pipelines the message. The binary tree
  sends to both children concurrently; the binomial tree sends to its children
  one after another, largest subtree first.

## Limitation

Loopback has no links, hop distances or per-link bandwidth. Results therefore
reflect CPU, memory-copy and scheduling costs, and cannot show the
topology advantage Swing is designed for. Runs with more ranks than CPU cores
are also oversubscribed.
