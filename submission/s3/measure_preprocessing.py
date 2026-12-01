"""Measure one local parcel preprocessing replica using the lab's image transform."""
from __future__ import annotations

from statistics import mean, median
from time import perf_counter

import torch

from lab.common import RESULTS, fingerprint, now, write_json
from lab.s1.pipeline import ParcelImages


def main():
    torch.set_num_threads(1)
    images = ParcelImages("test")
    for index in range(100):
        images[index]

    elapsed = []
    for _ in range(3):
        start = perf_counter()
        for index in range(len(images)):
            images[index]
        elapsed.append(perf_counter() - start)

    result = {
        "workload": "64x64 PIL resize, tensor conversion, and normalization of decoded CIFAR images",
        "workers": 1,
        "torch_threads": torch.get_num_threads(),
        "requests_per_repeat": len(images),
        "warmup_requests": 100,
        "repeat_seconds": elapsed,
        "median_rps": len(images) / median(elapsed),
        "mean_latency_s": mean(elapsed) / len(images),
        "time": now(),
        "fingerprint": fingerprint(),
    }
    print(write_json(RESULTS / "s3" / "preprocess_cpu.json", result))
    print(f"{result['median_rps']:.1f} images/s; {result['mean_latency_s']*1000:.3f} ms/image")


if __name__ == "__main__":
    main()
