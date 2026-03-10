# CUDA Matrix Multiplication Kernels

Cumulative optimization stages for GPU matrix multiplication: from a naive kernel through coalesced access, tiling, shared memory, register blocking, and a cuBLAS reference.

## Prerequisites

- **CUDA Toolkit** (with `nvcc`) — for building the CUDA kernels
- **C++ compiler** — MSVC on Windows, or g++/clang on Linux
- **Python 3** and **matplotlib** — for the benchmark script (`pip install matplotlib`)

## Build

From the project root:

```bash
cmake -B build
cmake --build build
```

On Windows with a multi-config generator you may need to specify a config, e.g. `cmake --build build --config Release`.

## Run

Run any single version (paths use forward slashes; on Windows use `build\name.exe` as needed). Optionally pass the matrix dimension N for an N×N run:

```bash
./build/naive_matmul           # default 1024×1024
./build/naive_matmul 2048      # 2048×2048
./build/coalesced_matmul
# ... etc.
```

## Benchmark

Run all versions at multiple matrix sizes, collect GFLOPS, and generate a **line chart** (x = matrix size, y = GFLOPS, one line per version, dark theme):

```bash
python scripts/run_benchmark.py
```

To build first, then benchmark:

```bash
python scripts/run_benchmark.py --build
```

Options: `--sizes 256 512 1024 2048 4096` (default), `--runs 2`, `--csv`, `--output benchmark_results.png`.

Output: a table in the console and `benchmark_results.png` in the project root.

## Kernel stages

| Stage | Description |
|-------|-------------|
| **1. Naive** | 2D grid, one output element per thread; no shared memory, no coalescing. |
| **2. Coalesced** | Same math, indexing changed so global memory reads are coalesced. |
| **3. Tiled** | Coalesced indexing (sometimes labeled as a separate “tiled” step before shared memory). |
| **4. Shared memory** | 16×16 tiles in shared memory; tile-by-tile along K. |
| **5. Register blocking** | 128×128 output block, 8×8 per-thread micro-tiles in registers. |
| **6. cuBLAS** | Reference: `cublasSgemm`. |
| **7. CPU** | Triple-loop reference on the host. |

Kernels default to 1024×1024; pass the dimension as the first argument to override (e.g. `./build/naive_matmul 2048`).
