#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>

double gflops(int width, double ms)
{
    double ops = 2.0 * width * width * width;
    double sec = ms / 1000.0;
    return ops / (sec * 1e9);
}

void matmul_cpu(int width, const float *A, const float *B, float *C)
{
    for (int row = 0; row < width; row++) {
        for (int col = 0; col < width; col++) {
            float sum = 0.0f;
            for (int k = 0; k < width; k++) {
                sum += A[row * width + k] * B[k * width + col];
            }
            C[row * width + col] = sum;
        }
    }
}

int main(int argc, char **argv)
{
    int width = (argc >= 2) ? std::atoi(argv[1]) : 1024;
    int N = width * width;
    size_t bytes = (size_t)N * sizeof(float);

    float *A = (float*)malloc(bytes);
    float *B = (float*)malloc(bytes);
    float *C = (float*)malloc(bytes);

    for (int i = 0; i < N; i++) {
        A[i] = 1.0f;
        B[i] = 2.0f;
        C[i] = 0.0f;
    }

    // warmup
    matmul_cpu(width, A, B, C);

    std::fill(C, C + N, 0.0f);

    auto start = std::chrono::high_resolution_clock::now();
    matmul_cpu(width, A, B, C);
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "CPU time: " << ms << " ms\n";
    std::cout << "CPU GFLOPS: " << gflops(width, ms) << "\n";

    float maxError = 0.0f;
    for (int i = 0; i < N; i++) {
        maxError = std::max(maxError, std::fabs(C[i] - 2.0f * width));
    }
    std::cout << "Max error: " << maxError << "\n";

    free(A);
    free(B);
    free(C);

    return 0;
}
