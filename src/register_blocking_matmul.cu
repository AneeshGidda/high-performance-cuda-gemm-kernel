#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>

#define TILE_K 16          // K tile
#define TILE_M 128         // block computes 128 rows of C
#define TILE_N 128         // block computes 128 cols of C
#define MICRO_M 8          // per-thread micro tile rows
#define MICRO_N 8          // per-thread micro tile cols

__global__
void matmul_tiled_reg8x8(int width, const float *A, const float *B, float *C)
{
    // 16x16 threads = 256 threads
    int tx = threadIdx.x;               // 0..15
    int ty = threadIdx.y;               // 0..15
    int tid = ty * 16 + tx;             // 0..255

    // Block origin in C
    int blockRow = blockIdx.y * TILE_M;
    int blockCol = blockIdx.x * TILE_N;

    // This thread's 8x8 output origin
    int row0 = blockRow + ty * MICRO_M; // + 0..120
    int col0 = blockCol + tx * MICRO_N; // + 0..120

    // Shared memory tiles
    __shared__ float As[TILE_M][TILE_K];  // 128x16
    __shared__ float Bs[TILE_K][TILE_N];  // 16x128

    // 8x8 accumulators in registers
    float acc[MICRO_M][MICRO_N];
    #pragma unroll
    for (int i = 0; i < MICRO_M; i++) {
        #pragma unroll
        for (int j = 0; j < MICRO_N; j++) {
            acc[i][j] = 0.0f;
        }
    }

    int numTiles = (width + TILE_K - 1) / TILE_K;

    for (int t = 0; t < numTiles; t++) {
        int k0 = t * TILE_K;

        // ---- Load A tile (128x16) cooperatively ----
        // total elements = 2048, threads = 256 => 8 elements per thread
        for (int idx = tid; idx < TILE_M * TILE_K; idx += 256) {
            int r = idx / TILE_K;      // 0..127
            int c = idx % TILE_K;      // 0..15
            int gr = blockRow + r;
            int gc = k0 + c;
            As[r][c] = (gr < width && gc < width) ? A[gr * width + gc] : 0.0f;
        }

        // ---- Load B tile (16x128) cooperatively ----
        // total elements = 2048, threads = 256 => 8 elements per thread
        for (int idx = tid; idx < TILE_K * TILE_N; idx += 256) {
            int r = idx / TILE_N;      // 0..15   (k)
            int c = idx % TILE_N;      // 0..127  (n)
            int gr = k0 + r;
            int gc = blockCol + c;
            Bs[r][c] = (gr < width && gc < width) ? B[gr * width + gc] : 0.0f;
        }

        __syncthreads();

        // ---- Compute: 8 A values and 8 B values per kk -> 64 FMAs ----
        #pragma unroll
        for (int kk = 0; kk < TILE_K; kk++) {
            float aReg[MICRO_M];
            float bReg[MICRO_N];

            // load 8 A values for this thread
            #pragma unroll
            for (int i = 0; i < MICRO_M; i++) {
                int ar = (ty * MICRO_M) + i;  // 0..127
                aReg[i] = As[ar][kk];
            }

            // load 8 B values for this thread
            #pragma unroll
            for (int j = 0; j < MICRO_N; j++) {
                int bc = (tx * MICRO_N) + j;  // 0..127
                bReg[j] = Bs[kk][bc];
            }

            // update 8x8 accumulators
            #pragma unroll
            for (int i = 0; i < MICRO_M; i++) {
                #pragma unroll
                for (int j = 0; j < MICRO_N; j++) {
                    acc[i][j] += aReg[i] * bReg[j];
                }
            }
        }

        __syncthreads();
    }

    // ---- Store this thread's 8x8 results ----
    #pragma unroll
    for (int i = 0; i < MICRO_M; i++) {
        int r = row0 + i;
        if (r < width) {
            #pragma unroll
            for (int j = 0; j < MICRO_N; j++) {
                int c = col0 + j;
                if (c < width) {
                    C[r * width + c] = acc[i][j];
                }
            }
        }
    }
}

double gflops(int width, float ms)
{
    double ops = 2.0 * (double)width * (double)width * (double)width;
    double sec = (double)ms / 1000.0;
    return ops / (sec * 1e9);
}

int main(int argc, char **argv)
{
    int width = (argc >= 2) ? std::atoi(argv[1]) : 1024;
    int N = width * width;
    size_t bytes = (size_t)N * sizeof(float);

    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    float *hC = (float*)malloc(bytes);

    for (int i = 0; i < N; i++) {
        hA[i] = 1.0f;
        hB[i] = 2.0f;
        hC[i] = 0.0f;
    }

    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);

    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, bytes);

    // 16x16 threads; each block computes 128x128 outputs
    dim3 threads(16, 16);
    dim3 blocks((width + TILE_N - 1) / TILE_N,
                (width + TILE_M - 1) / TILE_M);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // warmup
    matmul_tiled_reg8x8<<<blocks, threads>>>(width, dA, dB, dC);
    cudaDeviceSynchronize();

    cudaMemset(dC, 0, bytes);

    // timed run
    cudaEventRecord(start);
    matmul_tiled_reg8x8<<<blocks, threads>>>(width, dA, dB, dC);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << "8x8 Register-Blocked kernel time: " << ms << " ms\n";
    std::cout << "8x8 Register-Blocked GFLOPS: " << gflops(width, ms) << "\n";

    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);

    float maxError = 0.0f;
    for (int i = 0; i < N; i++) {
        maxError = std::max(maxError, std::fabs(hC[i] - 2.0f * width));
    }
    std::cout << "Max error: " << maxError << "\n";

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    free(hA);
    free(hB);
    free(hC);

    return 0;
}
