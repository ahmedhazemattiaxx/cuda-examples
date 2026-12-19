# CUDA Programming Examples

A collection of C++ and CUDA C++ benchmarks demonstrating core GPU programming concepts, memory hierarchy trade-offs, memory coalescing, host–device transfer optimization, and shared-memory tiled matrix multiplication.

## Repository Structure

### 1. CPU vs. GPU Basics (`01_cpu_vs_gpu/`)
| File | Description |
| --- | --- |
| [`add_ten_cpu.cpp`](01_cpu_vs_gpu/add_ten_cpu.cpp) | Sequential CPU baseline that adds `10` to 1,000,000 integers. |
| [`add_ten_gpu.cu`](01_cpu_vs_gpu/add_ten_gpu.cu) | Basic CUDA kernel adding `10` to 1,000,000 integers using Unified Memory (`cudaMallocManaged`). |
| [`process_4k_gpu_vs_cpu.cu`](01_cpu_vs_gpu/process_4k_gpu_vs_cpu.cu) | Compares CPU vs. GPU throughput (`sqrtf(x) * sinf(x) + cosf(x)`) across a 4K frame (`3840 × 2160` floats). |

### 2. Global Memory Access Patterns (`02_memory_access_patterns/`)
| File | Description |
| --- | --- |
| [`add_ten_gpu_coalesced.cu`](02_memory_access_patterns/add_ten_gpu_coalesced.cu) | Coalesced global memory access (`stride = 1`) where adjacent threads access contiguous elements. |
| [`add_ten_gpu_strided.cu`](02_memory_access_patterns/add_ten_gpu_strided.cu) | Non-coalesced strided global memory access (`stride = 3`) demonstrating bandwidth degradation. |

### 3. CUDA Memory Hierarchy (`03_memory_hierarchy/`)
| File | Description |
| --- | --- |
| [`memory_registers.cu`](03_memory_hierarchy/memory_registers.cu) | On-chip **register** storage (fastest, per-thread scope) accumulating across 64 iterations. |
| [`memory_shared.cu`](03_memory_hierarchy/memory_shared.cu) | On-chip **`__shared__` memory** (block scope with `__syncthreads()`) for a 1D 3-point stencil. |
| [`memory_local.cu`](03_memory_hierarchy/memory_local.cu) | Off-chip **local memory** spill triggered by runtime-indexed per-thread array access (`localBuf[64]`). |

### 4. Host–Device Transfer Optimization (`04_transfer_optimization/`)
| File | Description |
| --- | --- |
| [`transfer_without_optimization.cu`](04_transfer_optimization/transfer_without_optimization.cu) | Unoptimized two-stage pipeline using pageable host memory, 64 small blocking copies, and an unnecessary GPU → CPU → GPU round-trip. |
| [`transfer_with_optimization.cu`](04_transfer_optimization/transfer_with_optimization.cu) | Optimized pipeline using pinned host memory (`cudaMallocHost`), GPU-resident intermediates, and 4 CUDA streams with `cudaMemcpyAsync` to overlap transfers and compute. |

### 5. Matrix Multiplication (`05_matrix_multiplication/`)
| File | Description |
| --- | --- |
| [`matrix_mul_without_tiling.cu`](05_matrix_multiplication/matrix_mul_without_tiling.cu) | Naive `2048 × 2048` matrix multiplication reading directly from off-chip global memory. |
| [`matrix_mul_with_tiling.cu`](05_matrix_multiplication/matrix_mul_with_tiling.cu) | Tiled `2048 × 2048` matrix multiplication using `32 × 32` `__shared__` memory tiles for 32× data reuse. |

## Prerequisites

- **NVIDIA GPU** with CUDA support
- **NVIDIA CUDA Toolkit** (`nvcc`)
- **C++11+ compiler** (`g++`, `clang++`, or MSVC `cl`) for the CPU baseline

## How to Build and Run

### CPU Baseline (`add_ten_cpu.cpp`)
```bash
# Linux / macOS (g++)
g++ -O2 01_cpu_vs_gpu/add_ten_cpu.cpp -o add_ten_cpu
./add_ten_cpu

# Windows (MSVC Developer Command Prompt)
cl /O2 /EHsc 01_cpu_vs_gpu\add_ten_cpu.cpp
add_ten_cpu.exe
```

### CUDA Programs (`.cu`)
Compile any `.cu` file with `nvcc`:

```bash
nvcc -O2 01_cpu_vs_gpu/process_4k_gpu_vs_cpu.cu -o process_4k_gpu_vs_cpu
./process_4k_gpu_vs_cpu
```

Example for tiled vs. naive matrix multiplication:
```bash
nvcc -O2 05_matrix_multiplication/matrix_mul_without_tiling.cu -o matmul_naive
nvcc -O2 05_matrix_multiplication/matrix_mul_with_tiling.cu -o matmul_tiled

./matmul_naive
./matmul_tiled
```
