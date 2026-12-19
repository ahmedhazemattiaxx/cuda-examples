#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

__global__ void registerKernel(const float *A, float *B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float regVal = A[i];
        float sum = 0.0f;
        for (int step = 0; step < 64; step++) {
            regVal = regVal * 1.001f + 1.0f;
            sum += regVal;
        }
        B[i] = sum;
    }
}

int main() {
    int n = 1000000;
    float *A, *B;

    cudaMallocManaged(&A, n * sizeof(float));
    cudaMallocManaged(&B, n * sizeof(float));

    for (int i = 0; i < n; i++) {
        A[i] = 1.0f;
    }

    registerKernel<<<3907, 256>>>(A, B, n);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();
    registerKernel<<<3907, 256>>>(A, B, n);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Memory Space: Registers (On-Chip, Fastest, 1-thread scope)\n");
    printf("B[0] = %.2f, B[last] = %.2f\n", B[0], B[n - 1]);
    printf("GPU time: %f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    return 0;
}
