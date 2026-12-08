#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CHECK_CUDA(call) do {                                      \
    cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                      \
        std::cerr << "CUDA error\n";                               \
        std::exit(1);                                              \
    }                                                              \
} while(0)

#define CHECK_CUBLAS(call) do {                                    \
    cublasStatus_t st = (call);                                    \
    if (st != CUBLAS_STATUS_SUCCESS) {                             \
        std::cerr << "cuBLAS error\n";                             \
        std::exit(1);                                              \
    }                                                              \
} while(0)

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
    CHECK_CUDA(cudaMalloc(&dA, bytes));
    CHECK_CUDA(cudaMalloc(&dB, bytes));
    CHECK_CUDA(cudaMalloc(&dC, bytes));

    CHECK_CUDA(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(dC, 0, bytes));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // warmup
    CHECK_CUBLAS(cublasSgemm(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        width, width, width,
        &alpha,
        dB, width,   // swapped for row-major
        dA, width,
        &beta,
        dC, width
    ));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemset(dC, 0, bytes));

    // timed run
    CHECK_CUDA(cudaEventRecord(start));
    CHECK_CUBLAS(cublasSgemm(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        width, width, width,
        &alpha,
        dB, width,
        dA, width,
        &beta,
        dC, width
    ));
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    std::cout << "cuBLAS time: " << ms << " ms\n";
    std::cout << "cuBLAS GFLOPS: " << gflops(width, ms) << "\n";

    CHECK_CUDA(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));

    float maxError = 0.0f;
    for (int i = 0; i < N; i++) {
        maxError = std::max(maxError, std::fabs(hC[i] - 2.0f * width));
    }
    std::cout << "Max error: " << maxError << "\n";

    cublasDestroy(handle);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    free(hA);
    free(hB);
    free(hC);

    return 0;
}
