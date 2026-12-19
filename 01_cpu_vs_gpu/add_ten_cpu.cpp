#include <cstdio>
#include <chrono>

int main() {
    int n = 1000000;
    int *A = new int[n];
    int *B = new int[n];

    for (int i = 0; i < n; i++) {
        A[i] = i;
    }

    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < n; i++) {
        B[i] = A[i] + 10;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("B[0] = %d, B[last] = %d\n", B[0], B[n - 1]);
    printf("CPU time: %f ms\n", ms);

    delete[] A;
    delete[] B;
    return 0;
}
