#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

__global__ void addTenCoalesced(int *A, int *B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        B[i] = A[i] + 10;
    }
}

int main() {
    int n = 1000000;
    int *A, *B;

    cudaMallocManaged(&A, n * sizeof(int));
    cudaMallocManaged(&B, n * sizeof(int));

    for (int i = 0; i < n; i++) {
        A[i] = i;
    }

    addTenCoalesced<<<3907, 256>>>(A, B, n);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();

    addTenCoalesced<<<3907, 256>>>(A, B, n);
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Mode: Coalesced Access (stride = 1)\n");
    printf("B[0] = %d, B[last] = %d\n", B[0], B[n - 1]);
    printf("GPU time: %f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    return 0;
}
