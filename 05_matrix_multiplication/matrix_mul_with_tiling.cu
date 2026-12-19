#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

#define TILE_SIZE 32

// Slides 46 & 47 — Matrix Multiplication WITH Shared-Memory Tiling (32x32):
// 1. LOAD: Copy a 32x32 tile of A and B from Global DRAM into fast on-chip __shared__ memory
// 2. SYNC: __syncthreads() ensures the full tile is loaded
// 3. COMPUTE: Reuse each loaded tile 32 times on-chip before sliding to the next tile

__global__ void matMulTiled(const float *A, const float *B, float *C, int N) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float sum = 0.0f;
    int numTiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < numTiles; t++) {
        // 1. Cooperative load of one 32x32 tile into fast On-Chip Shared Memory
        int aCol = t * TILE_SIZE + tx;
        int bRow = t * TILE_SIZE + ty;
        tileA[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        tileB[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        // 2. Wait until all threads in the block finish loading the tile
        __syncthreads();

        // 3. Compute partial product from fast On-Chip Shared Memory (32x reuse!)
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }

        // Wait before overwriting shared memory in the next tile iteration
        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

int main() {
    int N = 2048; // 2048 x 2048 matrices (16 MB each -> exceeds 2 MB L2 cache)
    size_t bytes = (size_t)N * N * sizeof(float);

    float *A, *B, *C;
    cudaMallocManaged(&A, bytes);
    cudaMallocManaged(&B, bytes);
    cudaMallocManaged(&C, bytes);

    for (int i = 0; i < N * N; i++) {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }

    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);

    // Warm-up so Unified Memory pages reside in GPU VRAM before timing
    matMulTiled<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();

    matMulTiled<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Matrix Multiplication (2048 x 2048): WITH Shared-Memory Tiling (32x32)\n");
    printf("C[0] = %.2f, C[last] = %.2f\n", C[0], C[N * N - 1]);
    printf("GPU time: %.3f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    return 0;
}
