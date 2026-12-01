"""AllGather and Broadcast built only on torch.distributed isend / irecv / wait.

All functions work on 1-D tensors and require an initialised process group.

AllGather: `block` is this rank's n elements; `out` has p * n elements and ends
up holding rank i's block at out[i*n:(i+1)*n] on every rank.

Broadcast: `buf` on `root` is copied into `buf` on every other rank.
"""

from functools import lru_cache

import torch.distributed as dist


def _wait_all(requests):
    for request in requests:
        request.wait()


# ---------------------------------------------------------------- AllGather

def allgather_ring(block, out):
    """p-1 steps; each step passes one block to the right-hand neighbour."""
    rank, p = dist.get_rank(), dist.get_world_size()
    n = block.numel()
    out[rank * n:(rank + 1) * n] = block
    right, left = (rank + 1) % p, (rank - 1) % p

    for step in range(p - 1):
        s = (rank - step) % p       # block received last step (own block first)
        r = (rank - step - 1) % p   # block arriving now
        recv = dist.irecv(out[r * n:(r + 1) * n], src=left)
        send = dist.isend(out[s * n:(s + 1) * n], dst=right)
        _wait_all([send, recv])


def recursive_doubling_peer(v, step, q):
    """Partner of v at `step` among q = 2^k ranks: distance 1, 2, 4, ..."""
    return v ^ (1 << step)


def swing_peer(v, step, q):
    """Partner of v at `step` of the Swing allgather among q = 2^k ranks.

    Swing (De Sensi et al., NSDI '24) uses signed distances
    rho(s) = sum_{i=0..s} (-2)^i = 1, -1, 3, -5, 11, ...  Even ranks add rho(s),
    odd ranks subtract it. The allgather runs s from high to low, so the small
    early messages travel far and the large late ones go to near neighbours.
    """
    s = q.bit_length() - 2 - step
    rho = (1 - (-2) ** (s + 1)) // 3
    return (v + rho) % q if v % 2 == 0 else (v - rho) % q


def _runs(blocks):
    """Collapse block indices into sorted contiguous [start, end) runs."""
    runs = []
    for b in sorted(blocks):
        if runs and runs[-1][1] == b:
            runs[-1][1] = b + 1
        else:
            runs.append([b, b + 1])
    return tuple((a, b) for a, b in runs)


@lru_cache(maxsize=None)
def pairwise_schedule(rank, p, peer_fn):
    """Plan a doubling-style allgather for `rank`.

    The algorithm proper runs on q = largest power of two <= p "virtual" ranks.
    With extra = p - q > 0, real ranks 2v and 2v+1 (v < extra) are folded into
    virtual rank v: the odd one hands its block to the even one beforehand and
    receives the full result afterwards.

    Returns (role, partner, steps). role is "extra", "proxy" or "plain";
    steps is a list of (peer_rank, send_runs, recv_runs) in real block indices.
    """
    q = 1 << (p.bit_length() - 1)
    extra = p - q
    if rank < 2 * extra and rank % 2 == 1:
        return "extra", rank - 1, []

    def real(v):
        return 2 * v if v < extra else v + extra

    def owned(v):
        return {2 * v, 2 * v + 1} if v < extra else {v + extra}

    me = rank // 2 if rank < 2 * extra else rank - extra
    held = [owned(v) for v in range(q)]   # simulate what every rank holds
    steps = []
    for step in range(q.bit_length() - 1):
        peers = [peer_fn(v, step, q) for v in range(q)]
        for v, u in enumerate(peers):
            assert u != v and peers[u] == v, "peers must pair up"
            assert not held[v] & held[u], "no block may be received twice"
        steps.append((real(peers[me]), _runs(held[me]), _runs(held[peers[me]])))
        held = [held[v] | held[peers[v]] for v in range(q)]
    assert len(held[me]) == p

    if rank < 2 * extra:
        return "proxy", rank + 1, steps
    return "plain", None, steps


def _pairwise_allgather(block, out, peer_fn):
    rank, p = dist.get_rank(), dist.get_world_size()
    n = block.numel()
    out[rank * n:(rank + 1) * n] = block
    role, partner, steps = pairwise_schedule(rank, p, peer_fn)

    if role == "extra":
        dist.isend(out[rank * n:(rank + 1) * n], dst=partner).wait()
        dist.irecv(out, src=partner).wait()
        return
    if role == "proxy":
        dist.irecv(out[partner * n:(partner + 1) * n], src=partner).wait()

    for peer, send_runs, recv_runs in steps:
        # One message per contiguous run, straight from/into `out` (no packing).
        requests = [dist.irecv(out[a * n:b * n], src=peer, tag=i)
                    for i, (a, b) in enumerate(recv_runs)]
        requests += [dist.isend(out[a * n:b * n], dst=peer, tag=i)
                     for i, (a, b) in enumerate(send_runs)]
        _wait_all(requests)

    if role == "proxy":
        dist.isend(out, dst=partner).wait()


def allgather_recursive_doubling(block, out):
    """log2(p) pairwise exchanges; distance and data size double each step."""
    _pairwise_allgather(block, out, recursive_doubling_peer)


def allgather_swing(block, out):
    """log2(p) pairwise exchanges using the Swing peer pattern."""
    _pairwise_allgather(block, out, swing_peer)


# ---------------------------------------------------------------- Broadcast

def broadcast_binary_tree(buf, root=0):
    """Each node receives from its parent, then sends to up to two children."""
    rank, p = dist.get_rank(), dist.get_world_size()
    v = (rank - root) % p   # position in the tree; the root is 0

    if v != 0:
        dist.irecv(buf, src=((v - 1) // 2 + root) % p).wait()
    _wait_all([dist.isend(buf, dst=(child + root) % p)
               for child in (2 * v + 1, 2 * v + 2) if child < p])


def broadcast_binomial_tree(buf, root=0):
    """Every rank that has the data forwards it each round: ceil(log2 p) rounds."""
    rank, p = dist.get_rank(), dist.get_world_size()
    v = (rank - root) % p

    # Receive from the parent: v with its lowest set bit cleared.
    mask = 1
    while mask < p:
        if v & mask:
            dist.irecv(buf, src=(v - mask + root) % p).wait()
            break
        mask <<= 1

    # Send to children, largest subtree first. Sends are waited one at a time so
    # that each round's transfer gets the whole link.
    mask >>= 1
    while mask > 0:
        if v + mask < p:
            dist.isend(buf, dst=(v + mask + root) % p).wait()
        mask >>= 1


ALLGATHER = {
    "ring": allgather_ring,
    "recursive_doubling": allgather_recursive_doubling,
    "swing": allgather_swing,
}

BROADCAST = {
    "binary_tree": broadcast_binary_tree,
    "binomial_tree": broadcast_binomial_tree,
}
