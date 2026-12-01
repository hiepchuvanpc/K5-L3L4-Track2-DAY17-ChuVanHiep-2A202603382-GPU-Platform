"""Compare process workers and local Ray actors on the same sharded parcel workload."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import statistics
import time
from collections import Counter

from lab.common import RESULTS, fingerprint, now, write_json
from lab.s2.distdata import parcels
from lab.s2.shard import shard_key, shard_of
from lab.s2.workloads import w2_checksum


def process_shard(rank, workers, parcel_ids):
    mine = [parcel for parcel in parcel_ids if shard_of(shard_key(parcel), workers) == rank]
    for parcel in mine:
        w2_checksum(len(parcel), blocks=1)
    return mine


def signal_ready(notifications):
    notifications.put(os.getpid())


class ShardWorker:
    def __init__(self, rank, workers):
        self.rank = rank
        self.workers = workers

    def ready(self):
        return os.getpid()

    def run(self, parcel_ids):
        return process_shard(self.rank, self.workers, parcel_ids)


def measure(run, expected, repeats):
    duration = []
    counts = None
    for iteration in range(repeats + 1):
        start = time.perf_counter()
        chunks = run()
        elapsed = time.perf_counter() - start
        seen = Counter(parcel for chunk in chunks for parcel in chunk)
        if seen != expected:
            raise RuntimeError("A backend omitted or duplicated parcels")
        counts = [len(chunk) for chunk in chunks]
        if iteration > 0:
            duration.append(elapsed)
    return {
        "work_seconds": duration,
        "work_median_s": statistics.median(duration),
        "per_worker": counts,
        "processed_once": len(expected),
        "missing": 0,
        "duplicates": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or args.repeats < 1:
        parser.error("Use a positive worker and repeat count")
    parcel_ids = parcels()
    expected = Counter(parcel_ids)
    jobs = [(rank, args.workers, parcel_ids) for rank in range(args.workers)]
    context = mp.get_context("spawn")
    notifications = context.Queue()
    start = time.perf_counter()
    with context.Pool(args.workers, initializer=signal_ready, initargs=(notifications,)) as pool:
        for _ in range(args.workers):
            notifications.get(timeout=60)
        process_startup = time.perf_counter() - start
        process_results = measure(lambda: pool.starmap(process_shard, jobs), expected, args.repeats)
    notifications.close()

    start = time.perf_counter()
    import ray

    try:
        ray.init(num_cpus=args.workers, include_dashboard=False, log_to_driver=False,
                 _node_ip_address="127.0.0.1")
        worker = ray.remote(num_cpus=1)(ShardWorker)
        actors = [worker.remote(rank, args.workers) for rank in range(args.workers)]
        ray.get([actor.ready.remote() for actor in actors], timeout=120)
        ray_startup = time.perf_counter() - start

        def run_ray():
            parcel_reference = ray.put(parcel_ids)
            return ray.get([actor.run.remote(parcel_reference) for actor in actors], timeout=120)

        ray_results = measure(run_ray, expected, args.repeats)
    finally:
        ray.shutdown()

    if process_results["per_worker"] != ray_results["per_worker"]:
        raise RuntimeError("The backends disagree on partition assignment")
    evidence = {
        "time": now(), "fingerprint": fingerprint(), "ray_version": ray.__version__,
        "workers": args.workers, "parcel_count": len(parcel_ids), "warmup": 1,
        "multiprocessing": {"startup_s": process_startup, **process_results},
        "ray": {"startup_s": ray_startup, **ray_results},
    }
    print(write_json(RESULTS / "bonus" / "ray_shard.json", evidence))
    print(f"Multiprocessing: startup {process_startup:.3f}s, work {process_results['work_median_s']:.3f}s")
    print(f"Ray: startup {ray_startup:.3f}s, work {ray_results['work_median_s']:.3f}s")


if __name__ == "__main__":
    main()
