#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void add(const float *a, const float *b, float *c, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int size = 1'000'003;
    const size_t bytes = size * sizeof(float);
    std::vector<float> a(size, 2.0f), b(size, 3.0f), output(size);
    float *left, *right, *result;
    check(cudaMalloc(&left, bytes));
    check(cudaMalloc(&right, bytes));
    check(cudaMalloc(&result, bytes));
    check(cudaMemcpy(left, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(right, b.data(), bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (size + threads - 1) / threads;
    add<<<blocks, threads>>>(left, right, result, size);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    cudaEvent_t before, after;
    check(cudaEventCreate(&before));
    check(cudaEventCreate(&after));
    check(cudaEventRecord(before));
    add<<<blocks, threads>>>(left, right, result, size);
    check(cudaGetLastError());
    check(cudaEventRecord(after));
    check(cudaEventSynchronize(after));
    float elapsed;
    check(cudaEventElapsedTime(&elapsed, before, after));
    check(cudaMemcpy(output.data(), result, bytes, cudaMemcpyDeviceToHost));
    for (float value : output) {
        if (value != 5.0f) {
            std::fprintf(stderr, "Unexpected output value\n");
            return EXIT_FAILURE;
        }
    }

    std::printf("OK: %d elements, %d blocks, kernel %.3f ms\n", size, blocks, elapsed);
    check(cudaEventDestroy(before));
    check(cudaEventDestroy(after));
    check(cudaFree(left));
    check(cudaFree(right));
    check(cudaFree(result));
}
