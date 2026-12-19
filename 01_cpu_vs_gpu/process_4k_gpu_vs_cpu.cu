#include <cstdio>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

__global__ void process(float *A, float *B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        B[i] = sqrtf(A[i]) * sinf(A[i]) + cosf(A[i]);
    }
}

int main() {
    int n = 3840 * 2160;
    float *A, *B;

    cudaMallocManaged(&A, n * sizeof(float));
    cudaMallocManaged(&B, n * sizeof(float));

    for (int i = 0; i < n; i++) {
        A[i] = i % 256;
    }

    auto cpuStart = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n; i++) {
        B[i] = sqrtf(A[i]) * sinf(A[i]) + cosf(A[i]);
    }
    auto cpuEnd = std::chrono::high_resolution_clock::now();

    process<<<32400, 256>>>(A, B, n);
    cudaDeviceSynchronize();

    auto gpuStart = std::chrono::high_resolution_clock::now();
    process<<<32400, 256>>>(A, B, n);
    cudaDeviceSynchronize();
    auto gpuEnd = std::chrono::high_resolution_clock::now();

    double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
    double gpuMs = std::chrono::duration<double, std::milli>(gpuEnd - gpuStart).count();

    double cpuThroughput = n / (cpuMs / 1000.0) / 1000000.0;
    double gpuThroughput = n / (gpuMs / 1000.0) / 1000000.0;

    printf("CPU time: %.2f ms\n", cpuMs);
    printf("GPU time: %.2f ms\n", gpuMs);
    printf("CPU throughput: %.1f million pixels/s\n", cpuThroughput);
    printf("GPU throughput: %.1f million pixels/s\n", gpuThroughput);
    printf("GPU is %.1fx faster\n", cpuMs / gpuMs);

    cudaFree(A);
    cudaFree(B);
    return 0;
}
