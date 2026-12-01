"""Measure CPU collective and point-to-point transfers on one machine."""
from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lab.common import RESULTS, fingerprint, now, read_json, write_json


def measure_rank(rank, world_size, sizes_mib, warmup, repeats, directory):
    torch.set_num_threads(1)
    folder = Path(directory)
    store = dist.FileStore(str(folder / "rendezvous"), world_size)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=world_size, timeout=timedelta(seconds=60)
    )
    expected = world_size * (world_size + 1) / 2
    elapsed_max = torch.empty(1, dtype=torch.float64)
    measurements = []
    try:
        for size_mib in sizes_mib:
            size_bytes = size_mib * 1024**2
            buffer = torch.empty(size_bytes // 4, dtype=torch.float32)
            reduce_times, send_times = [], []
            for iteration in range(warmup + repeats):
                buffer.fill_(rank + 1)
                dist.barrier()
                start = time.perf_counter()
                dist.all_reduce(buffer)
                elapsed_max.fill_(time.perf_counter() - start)
                dist.reduce(elapsed_max, dst=0, op=dist.ReduceOp.MAX)
                if rank == 0 and iteration >= warmup:
                    reduce_times.append(elapsed_max.item())
            if not torch.all(buffer == expected).item():
                raise RuntimeError(f"Rank {rank}: incorrect all-reduce result")

            for iteration in range(warmup + repeats):
                dist.barrier()
                if rank == 0:
                    start = time.perf_counter()
                    dist.send(buffer, dst=1)
                    if iteration >= warmup:
                        send_times.append(time.perf_counter() - start)
                elif rank == 1:
                    dist.recv(buffer, src=0)
            if rank == 0:
                bandwidth = size_bytes / statistics.median(send_times)
                measured = statistics.median(reduce_times)
                modeled = 2 * (world_size - 1) / world_size * size_bytes / bandwidth
                measurements.append({
                    "world_size": world_size,
                    "size_bytes": size_bytes,
                    "allreduce_samples_s": reduce_times,
                    "send_samples_s": send_times,
                    "one_way_bandwidth_Bps": bandwidth,
                    "allreduce_median_s": measured,
                    "ring_model_s": modeled,
                    "measured_over_ring": measured / modeled,
                })
        if rank == 0:
            write_json(folder / "measurements.json", measurements)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--sizes-mib", type=int, nargs="+", default=[1, 16, 64])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.ranks) < 2 or min(args.sizes_mib) < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("Use at least two ranks, positive sizes and repeats, and nonnegative warmup")
    rows = []
    for rank_count in args.ranks:
        with tempfile.TemporaryDirectory(prefix="lab17-gloo-") as directory:
            mp.spawn(measure_rank, args=(rank_count, args.sizes_mib, args.warmup, args.repeats, directory),
                     nprocs=rank_count, join=True)
            rows.extend(read_json(Path(directory) / "measurements.json"))
    path = write_json(RESULTS / "bonus" / "gloo_allreduce.json", {
        "backend": "gloo", "device": "cpu", "dtype": "float32", "warmup": args.warmup,
        "repeats": args.repeats, "time": now(), "fingerprint": fingerprint(), "measurements": rows,
    })
    for row in rows:
        print(f"{row['world_size']} ranks, {row['size_bytes'] / 1024**2:g} MiB: "
              f"measured {row['allreduce_median_s']*1000:.3f} ms; "
              f"ring model {row['ring_model_s']*1000:.3f} ms")
    print(path)


if __name__ == "__main__":
    main()
