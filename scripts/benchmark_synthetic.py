"""Measure the two fits in examples/quick_synthetic.py on CPU and available GPUs."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples import quick_synthetic as example


SAMPLE_INTERVAL_S = 0.01


def measure(backend):
    torch.set_num_threads(1)
    device = torch.device(backend)
    _, samples = example.make_samples()
    accelerator = {"cuda": torch.cuda, "mps": torch.mps}.get(backend)
    if accelerator:
        accelerator.synchronize()
    if backend == "cuda":
        torch.cuda.reset_peak_memory_stats()

    process = psutil.Process()
    peak_rss = peak_mps = 0
    stop = Event()

    def sample_memory():
        nonlocal peak_rss, peak_mps
        peak_rss = max(peak_rss, process.memory_info().rss)
        if backend == "mps":
            peak_mps = max(peak_mps, torch.mps.current_allocated_memory())

    def monitor():
        while not stop.wait(SAMPLE_INTERVAL_S):
            sample_memory()

    sample_memory()
    sampler = Thread(target=monitor)
    sampler.start()
    try:
        start = perf_counter()
        fit = example.fit_dictionary(samples, device)
        if accelerator:
            accelerator.synchronize()
        split = perf_counter()
        grid, trajectory = example.fit_trajectory(fit.weights, device)
        if accelerator:
            accelerator.synchronize()
        end = perf_counter()
    finally:
        stop.set()
        sampler.join()
    sample_memory()
    gpu_peak = None
    if backend == "cuda":
        gpu_peak = torch.cuda.max_memory_allocated()
    elif backend == "mps":
        gpu_peak = peak_mps

    weight_mae = abs(trajectory[:, 1] - example.right_weight(grid)).mean()
    return dict(mmd_s=split - start, node_s=end - split, total_s=end - start,
                rss_mib=peak_rss / 2**20,
                gpu_tensor_mib=None if gpu_peak is None else gpu_peak / 2**20,
                grid_weight_mae=float(weight_mae))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="auto runs CPU and each available GPU backend")
    parser.add_argument("--repeats", type=int, default=3, help="fresh processes per device")
    parser.add_argument("--json", type=Path, help="save the environment and individual runs")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.worker:
        with redirect_stdout(io.StringIO()):  # Keep trainer progress out of the JSON.
            result = measure(args.device)
        print(json.dumps(result, allow_nan=False))
        return

    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if args.device == "auto":
        devices = [d for d, usable in available.items() if usable]
        for d, usable in available.items():
            if not usable:
                print(f"Skipping {d.upper()} (unavailable)")
    elif available[args.device]:
        devices = [args.device]
    else:
        parser.error(f"{args.device.upper()} is unavailable in this PyTorch environment")

    labels = {}
    if "cpu" in devices:
        labels["cpu"] = platform.machine()
    if "cuda" in devices:
        labels["cuda"] = torch.cuda.get_device_name()
    if "mps" in devices:
        labels["mps"] = torch.backends.mps.get_name()
    report = dict(platform=platform.platform(), python=platform.python_version(),
                  torch=torch.__version__, devices=labels, seed=example.SEED,
                  points_per_time=example.N_POINTS, mmd=example.MMD, node=example.NODE,
                  cpu_threads=1, memory_sample_interval_s=SAMPLE_INTERVAL_S, runs={})
    print(f"{report['platform']} | Python {report['python']} | PyTorch {report['torch']}")
    print(f"Median of {args.repeats} fresh fits per device")
    print("Device      MMD s    NODE s   Total s    RSS MiB   GPU tensor MiB")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    for d in devices:
        rows = []
        for _ in range(args.repeats):
            command = [sys.executable, __file__, "--worker", "--device", d]
            raw = subprocess.check_output(command, text=True, env=env)
            rows.append(json.loads(raw))
        report["runs"][d] = rows
        mmd, node, total, rss = (median(r[key] for r in rows)
                                 for key in ("mmd_s", "node_s", "total_s", "rss_mib"))
        gpu = "-" if d == "cpu" else f"{median(r['gpu_tensor_mib'] for r in rows):.3f}"
        print(f"{d.upper():<7} {mmd:9.3f} {node:9.3f} {total:9.3f} {rss:10.1f} {gpu:>16}",
              flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
