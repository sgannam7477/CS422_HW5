"""Time every algorithm and write results/results.csv.

Two sweeps per collective:
  size  - message size varies, number of ranks fixed
  ranks - number of ranks varies, message size fixed

"Message size" is the per-rank contribution for AllGather (so each rank ends up
with ranks * size bytes) and the whole buffer for Broadcast.

Completion time of one repetition is the time of the slowest rank.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

import collectives
import launch

KB, MB = 1024, 1024 * 1024
FIELDS = ["sweep", "collective", "algorithm", "ranks", "bytes", "reps",
          "median_s", "p25_s", "p75_s", "min_s", "max_s"]


def parse_size(text):
    text = text.upper().removesuffix("B")
    for suffix, factor in (("K", KB), ("M", MB)):
        if text.endswith(suffix):
            return int(text[:-1]) * factor
    return int(text)


def powers(lo, hi, factor=4):
    sizes = []
    while lo <= hi:
        sizes.append(lo)
        lo *= factor
    return sizes


def time_op(op, reps, warmup):
    """Per-repetition completion times (max over ranks), in seconds."""
    times = torch.zeros(reps, dtype=torch.float64)
    for i in range(-warmup, reps):
        dist.barrier()
        start = time.perf_counter()
        op()
        elapsed = time.perf_counter() - start
        if i >= 0:
            times[i] = elapsed
    # Built-in all_reduce is used for measurement only, outside the timed region.
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return times.tolist()


def worker(rank, p, jobs, reps, warmup, path):
    for sweep, collective, size in jobs:
        # Non-zero data, so every page is really allocated before timing.
        data = torch.full((size,), rank + 1, dtype=torch.uint8)
        if collective == "allgather":
            algorithms = collectives.ALLGATHER
            out = torch.ones(p * size, dtype=torch.uint8)
        else:
            algorithms = collectives.BROADCAST
            data.fill_(7 if rank == 0 else 0)

        for name, fn in algorithms.items():
            if collective == "allgather":
                out.zero_()
                op = lambda: fn(data, out)
            else:
                op = lambda: fn(data, 0)
            # Fewer repetitions for large messages, to keep the run short.
            n_reps = reps if size < 4 * MB else max(5, reps // 2)
            times = time_op(op, n_reps, warmup)

            # Sanity check: the data actually arrived.
            if collective == "allgather":
                assert all(out[r * size].item() == r + 1 and
                           out[(r + 1) * size - 1].item() == r + 1
                           for r in range(p)), f"{name}: wrong result"
            else:
                assert data[0].item() == data[-1].item() == 7, f"{name}: wrong result"

            if rank == 0:
                q25, median, q75 = statistics.quantiles(times, n=4, method="inclusive")
                with open(path, "a", newline="") as f:
                    csv.writer(f).writerow([sweep, collective, name, p, size, n_reps,
                                            median, q25, q75, min(times), max(times)])
                print(f"{sweep:5s} {collective:9s} {name:18s} p={p:2d} "
                      f"size={size:>9d}  median={median * 1e3:9.3f} ms", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ranks", type=int, nargs="+",
                    default=[2, 3, 4, 5, 6, 7, 8, 10, 12, 16],
                    help="rank counts for the ranks sweep")
    ap.add_argument("--size-sweep-ranks", type=int, default=8)
    ap.add_argument("--fixed-size", type=parse_size, default=MB)
    ap.add_argument("--min-size", type=parse_size, default=KB)
    ap.add_argument("--allgather-max-size", type=parse_size, default=16 * MB)
    ap.add_argument("--broadcast-max-size", type=parse_size, default=64 * MB)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results/results.csv"))
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerow(FIELDS)

    size_jobs = [("size", c, s)
                 for c, hi in (("allgather", args.allgather_max_size),
                               ("broadcast", args.broadcast_max_size))
                 for s in powers(args.min_size, hi)]
    launch.run(args.size_sweep_ranks, worker, size_jobs,
               args.reps, args.warmup, args.out)

    rank_jobs = [("ranks", c, args.fixed_size) for c in ("allgather", "broadcast")]
    for p in args.ranks:
        launch.run(p, worker, rank_jobs, args.reps, args.warmup, args.out)

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
