"""Check every algorithm's output for many rank counts, sizes and roots."""

import torch

import collectives
import launch

RANKS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16]
SIZES = [1, 7, 1024, 1_000_003]   # bytes; includes odd and multi-packet sizes


def pattern(owner, n):
    """Position- and owner-dependent bytes, so misplaced data is detected."""
    return ((torch.arange(n) + 37 * owner + 1) % 251).to(torch.uint8)


def check(rank, p):
    for n in SIZES:
        expected = torch.cat([pattern(r, n) for r in range(p)])
        for name, fn in collectives.ALLGATHER.items():
            out = torch.zeros(p * n, dtype=torch.uint8)
            fn(pattern(rank, n), out)
            assert torch.equal(out, expected), f"{name} p={p} n={n} rank={rank}"

        for root in range(p):
            for name, fn in collectives.BROADCAST.items():
                buf = (pattern(root, n) if rank == root
                       else torch.zeros(n, dtype=torch.uint8))
                fn(buf, root)
                assert torch.equal(buf, pattern(root, n)), \
                    f"{name} p={p} n={n} root={root} rank={rank}"


if __name__ == "__main__":
    for p in RANKS:
        launch.run(p, check)
        print(f"p={p:2d}: all allgather and broadcast results correct", flush=True)
