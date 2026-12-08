# Synthetic runtime and memory benchmark

```bash
python3 scripts/benchmark_synthetic.py
```

The benchmark runs the quick example on CPU and on each available PyTorch
GPU backend (NVIDIA CUDA or Apple Metal/MPS). Use `--device cpu`,
`--device cuda` or `--device mps` to select one. Use `--repeats 5 --json timings.json`
to save individual measurements and the software configuration.

Each repetition starts a fresh process with the same data, seed, three MMD
iterations of two gradient steps each, and 32 fixed-step RK4 training epochs.
PyTorch and CPU numerical libraries use one thread. Wall times cover the
two fits, including initialization and trajectory prediction. Data generation
and interpreter startup are excluded. The GPU is synchronized at timing
boundaries. On GPU runs, PyTorch handles the dictionary gradient and the ODE,
while NumPy and SciPy still compute the local weights on CPU.

The table gives the median of three runs on an Apple M1 with macOS 14.6.1,
Python 3.12.2 and PyTorch 2.13.0.

| Device | MMD (s) | Neural ODE (s) | Total fit (s) | Peak process RSS (MiB) | Peak GPU tensors (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 1.212 | 0.174 | 1.399 | 356.4 | — |
| Apple M1 GPU (MPS) | 1.819 | 0.975 | 2.794 | 453.7 | 0.500 |

For this small fit, CPU took about half the GPU time. RSS is the worker's
resident memory, including loaded libraries. RSS and live MPS tensor memory
are sampled every 10 ms, so brief peaks can be missed. CUDA reports PyTorch's
peak allocated tensor memory. GPU tensor figures exclude cached allocations.
On Apple Silicon the CPU and GPU share physical memory, so adding the two
memory columns would double-count some allocations.
