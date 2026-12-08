### High-Performance CUDA GEMM Kernel

This is a GPU matrix multiplication (GEMM) kernel built from scratch in CUDA and optimized in four steps. The final version hits **~74% of cuBLAS**, NVIDIA's own tuned library, and runs **~27× faster** than the first working version.

#### Results

| Stage | What changed | GFLOPS | Speedup vs. naive | % of cuBLAS |
|---|---|---:|---:|---:|
| [CPU baseline](src/cpu_matmul.cpp) | Single-threaded triple loop, for scale | < 5 | - | - |
| [1. Naive](src/naive_matmul.cu) | One GPU thread per output element | ~36 | 1× | 3% |
| [2. Coalesced](src/coalesced_matmul.cu) | Neighbouring threads read neighbouring memory | ~185 | 5× | 14% |
| [3. Shared memory](src/shared_memory_matmul.cu) | Inputs cached in fast on-chip memory, one 16×16 tile at a time | ~300 | 8× | 22% |
| **[4. Register blocking](src/register_blocking_matmul.cu)** | **Each thread computes an 8×8 patch of outputs in registers** | **~980** | **27×** | **74%** |
| [cuBLAS (reference)](src/cublas_matmul.cu) | NVIDIA's own tuned library | ~1,330 | 37× | 100% |

<table>
<tr>
<td>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmark_dark.png">
  <img src="docs/benchmark_light.png" width="100%" alt="Bar chart of GFLOPS at 1024×1024. Naive 36, coalesced 185, shared memory 300, register blocking 980, cuBLAS 1,330.">
</picture>

</td>
</tr>
</table>

---

#### How it got fast

**1. Naive** (~36 GFLOPS)

The obvious version. One GPU thread per output element, each reading a row of `A` and a column of `B` straight from global memory. This works, but threads that run together hit memory locations far apart, so every read is its own slow transaction.

**2. Coalesced** (~185 GFLOPS, 5× faster)

Swapped which thread index is the row and which is the column. This two-line change means threads that run together now read memory that sits side by side, so the GPU grabs it all in one transaction.

**3. Shared memory** (~300 GFLOPS, 1.6× faster)

Each 16×16 group of threads copies a tile of `A` and `B` into shared memory before computing. Every value gets pulled from global memory once and reused 16 times.

**4. Register blocking** (~980 GFLOPS, 3.3× faster)

Each thread computes an 8×8 patch of outputs instead of just one and keeps all 64 running sums in registers. Now 16 loads feed 64 multiply-adds, where step 3 needed 2 loads for every one.

---

#### Run it

Needs an NVIDIA GPU with the CUDA Toolkit, plus CMake and Python.

**1. Get the code**

```bash
git clone https://github.com/AneeshGidda/high-performance-cuda-gemm-kernel.git
cd high-performance-cuda-gemm-kernel
pip install matplotlib
```

**2. Build it**

```bash
cmake -B build
cmake --build build --config Release
```

**3. Run the full benchmark**

```bash
python scripts/run_benchmark.py
```

This runs every stage and prints the results table.

Single stages also run on their own, at whatever matrix size you want:

```bash
./build/register_blocking_matmul 2048
```
