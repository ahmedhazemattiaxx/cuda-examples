#include <cstdio>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

// Slide 43 — OPTIMIZED Host-Device Transfers (All 4 Rules Applied):
// 1. Minimize transfers: keep intermediate data (d_mid) on the GPU between kernels
// 2. Batch transfers: 4 large stream chunks instead of many tiny copies
// 3. Pinned host memory: cudaMallocHost() for maximum PCIe DMA bandwidth
// 4. Overlap copy & compute: cudaMemcpyAsync() across 4 non-default CUDA streams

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

    // Pinned (page-locked) host memory for fast DMA & async overlap
    float *h_in, *h_out;
    cudaMallocHost(&h_in, bytes);
    cudaMallocHost(&h_out, bytes);

    for (int i = 0; i < N; i++) {
        h_in[i] = (float)(i % 100);
    }

    float *d_in, *d_mid, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_mid, bytes);
    cudaMalloc(&d_out, bytes);

    const int NUM_STREAMS = 4;
    cudaStream_t streams[NUM_STREAMS];
    for (int s = 0; s < NUM_STREAMS; s++) {
        cudaStreamCreate(&streams[s]);
    }
    cudaDeviceSynchronize();

    int streamElems = N / NUM_STREAMS;
    size_t streamBytes = streamElems * sizeof(float);
    int threads = 256;
    int blocks = (streamElems + threads - 1) / threads;

    auto start = std::chrono::high_resolution_clock::now();

    // Overlap H->D copy, Stage 1 + Stage 2 on GPU (no CPU round-trip), and D->H copy
    for (int s = 0; s < NUM_STREAMS; s++) {
        int offset = s * streamElems;
        cudaMemcpyAsync(d_in + offset, h_in + offset, streamBytes, cudaMemcpyHostToDevice, streams[s]);
        stage1<<<blocks, threads, 0, streams[s]>>>(d_in + offset, d_mid + offset, streamElems);
        stage2<<<blocks, threads, 0, streams[s]>>>(d_mid + offset, d_out + offset, streamElems);
        cudaMemcpyAsync(h_out + offset, d_out + offset, streamBytes, cudaMemcpyDeviceToHost, streams[s]);
    }

    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Mode: WITH Transfer Optimization (Pinned Memory + GPU-Resident Intermediate + Async Streams)\n");
    printf("out[0] = %.2f, out[last] = %.2f\n", h_out[0], h_out[N - 1]);
    printf("Real-time consumed: %.2f ms\n", ms);

    for (int s = 0; s < NUM_STREAMS; s++) {
        cudaStreamDestroy(streams[s]);
    }
    cudaFree(d_in);
    cudaFree(d_mid);
    cudaFree(d_out);
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    return 0;
}
