#include <cstdio>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

// Slide 43 — UNOPTIMIZED Host-Device Transfers:
// 1. Pageable host memory (new[]) instead of pinned memory
// 2. Many small transfers (64 small chunks)
// 3. Unnecessary intermediate GPU -> CPU -> GPU round-trip between kernels
// 4. Blocking cudaMemcpy on default stream (no copy/compute overlap)

__global__ void stage1(const float *in, float *mid, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        mid[i] = in[i] * 2.0f + 1.0f;
    }
}

__global__ void stage2(const float *mid, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = sqrtf(mid[i]) + 10.0f;
    }
}

int main() {
    int N = 16 * 1024 * 1024; // 16.77 million floats (64 MB per array)
    size_t bytes = N * sizeof(float);

    // Pageable host memory (slower PCIe transfers, cannot overlap)
    float *h_in  = new float[N];
    float *h_mid = new float[N];
    float *h_out = new float[N];

    for (int i = 0; i < N; i++) {
        h_in[i] = (float)(i % 100);
    }

    float *d_in, *d_mid, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_mid, bytes);
    cudaMalloc(&d_out, bytes);
    cudaDeviceSynchronize();

    int numSmallChunks = 64;
    int chunkElems = N / numSmallChunks;
    size_t chunkBytes = chunkElems * sizeof(float);
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    auto start = std::chrono::high_resolution_clock::now();

    // Many small blocking copies: Host -> Device
    for (int c = 0; c < numSmallChunks; c++) {
        int offset = c * chunkElems;
        cudaMemcpy(d_in + offset, h_in + offset, chunkBytes, cudaMemcpyHostToDevice);
    }

    // Kernel 1
    stage1<<<blocks, threads>>>(d_in, d_mid, N);

    // Wasted round-trip: copy intermediate data back to CPU and to GPU again
    cudaMemcpy(h_mid, d_mid, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(d_mid, h_mid, bytes, cudaMemcpyHostToDevice);

    // Kernel 2
    stage2<<<blocks, threads>>>(d_mid, d_out, N);

    // Many small blocking copies: Device -> Host
    for (int c = 0; c < numSmallChunks; c++) {
        int offset = c * chunkElems;
        cudaMemcpy(h_out + offset, d_out + offset, chunkBytes, cudaMemcpyDeviceToHost);
    }

    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Mode: WITHOUT Transfer Optimization (Pageable + Small Copies + Extra Round-Trip)\n");
    printf("out[0] = %.2f, out[last] = %.2f\n", h_out[0], h_out[N - 1]);
    printf("Real-time consumed: %.2f ms\n", ms);

    cudaFree(d_in);
    cudaFree(d_mid);
    cudaFree(d_out);
    delete[] h_in;
    delete[] h_mid;
    delete[] h_out;
    return 0;
}
