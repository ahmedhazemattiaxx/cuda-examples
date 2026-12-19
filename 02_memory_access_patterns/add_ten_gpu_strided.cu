#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

__global__ void addTenStrided(int *A, int *B, int n, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = i * stride;
    if (i < n) {
        B[idx] = A[idx] + 10;
    }
}

int main() {
    int n = 1000000;
    int stride = 3;
    int totalSize = n * stride;
    int *A, *B;

    cudaMallocManaged(&A, totalSize * sizeof(int));
    cudaMallocManaged(&B, totalSize * sizeof(int));

    for (int i = 0; i < n; i++) {
        A[i * stride] = i;
    }

    addTenStrided<<<3907, 256>>>(A, B, n, stride);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();

    addTenStrided<<<3907, 256>>>(A, B, n, stride);
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Mode: Strided Access (stride = %d)\n", stride);
    printf("B[0] = %d, B[last] = %d\n", B[0], B[(n - 1) * stride]);
    printf("GPU time: %f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    return 0;
}
