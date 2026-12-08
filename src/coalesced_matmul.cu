#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>

__global__
void matmul(int width, const float *A, const float *B, float *C)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < width && col < width) {
        float sum = 0.0f;
        for (int k = 0; k < width; k++) {
            sum += A[row * width + k] * B[k * width + col];
        }
        C[row * width + col] = sum;
    }
}

double gflops(int width, float ms)
{
    double ops = 2.0 * width * width * width;
    double sec = ms / 1000.0;
    return ops / (sec * 1e9);
}

int main(int argc, char **argv)
{
    int width = (argc >= 2) ? std::atoi(argv[1]) : 1024;
    int N = width * width;
    size_t bytes = N * sizeof(float);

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

    dim3 threads(16, 16);
    dim3 blocks((width + threads.x - 1) / threads.x,
                (width + threads.y - 1) / threads.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // warmup
    matmul<<<blocks, threads>>>(width, dA, dB, dC);
    cudaDeviceSynchronize();

    cudaMemset(dC, 0, bytes);

    // timed run
    cudaEventRecord(start);
    matmul<<<blocks, threads>>>(width, dA, dB, dC);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << "Coalesced kernel time: " << ms << " ms\n";
    std::cout << "Coalesced GFLOPS: " << gflops(width, ms) << "\n";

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
