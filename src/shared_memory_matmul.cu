#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>

#define TILE 16

__global__
void matmul_tiled(int width, const float *A, const float *B, float *C)
{
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int tx = threadIdx.x;                 // 0..15
    int ty = threadIdx.y;                 // 0..15
    int row = blockIdx.y * TILE + ty;     // output row
    int col = blockIdx.x * TILE + tx;     // output col

    float sum = 0.0f;

    // Number of tiles along K dimension
    int numTiles = (width + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; t++) {
        // Global indices for the elements this thread will load
        int Acol = t * TILE + tx;         // moves along K
        int Brow = t * TILE + ty;         // moves along K

        // Load A tile: A[row, Acol]
        if (row < width && Acol < width) {
            tileA[ty][tx] = A[row * width + Acol];
        } else {
            tileA[ty][tx] = 0.0f;
        }

        // Load B tile: B[Brow, col]
        if (Brow < width && col < width) {
            tileB[ty][tx] = B[Brow * width + col];
        } else {
            tileB[ty][tx] = 0.0f;
        }

        __syncthreads();

        // Compute partial dot product for this tile:
        // sum += A[row, t*TILE + k] * B[t*TILE + k, col]
        #pragma unroll
        for (int k = 0; k < TILE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }

        __syncthreads();
    }

    if (row < width && col < width) {
        C[row * width + col] = sum;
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

    dim3 threads(TILE, TILE);
    dim3 blocks((width + TILE - 1) / TILE,
                (width + TILE - 1) / TILE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // warmup
    matmul_tiled<<<blocks, threads>>>(width, dA, dB, dC);
    cudaDeviceSynchronize();

    cudaMemset(dC, 0, bytes);

    // timed run
    cudaEventRecord(start);
    matmul_tiled<<<blocks, threads>>>(width, dA, dB, dC);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << "Tiled Shared Memory kernel time: " << ms << " ms\n";
    std::cout << "Tiled Shared Memory GFLOPS: " << gflops(width, ms) << "\n";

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
