"""Start p local ranks connected by the gloo backend."""

import os
import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, p, port, fn, args):
    torch.set_num_threads(1)   # ranks share the CPU; avoid thread contention
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=p,
                            timeout=timedelta(seconds=120))
    try:
        fn(rank, p, *args)
    finally:
        dist.destroy_process_group()


def run(p, fn, *args):
    """Run fn(rank, p, *args) on p processes; raises if any rank fails."""
    # Pin gloo to loopback so traffic never leaves the machine.
    os.environ.setdefault("GLOO_SOCKET_IFNAME",
                          "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_worker, args=(p, _free_port(), fn, args), nprocs=p, join=True)
