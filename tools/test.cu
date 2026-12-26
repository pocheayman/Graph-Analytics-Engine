#include <cstdio>

__global__ void add(int n, const float* a, const float* b, float* c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    int n = 1 << 20;
    float *a, *b, *c;
    cudaMallocManaged(&a, n * sizeof(float));        // memory visible to CPU and GPU
    cudaMallocManaged(&b, n * sizeof(float));
    cudaMallocManaged(&c, n * sizeof(float));
    for (int i = 0; i < n; i++) { a[i] = 1.0f; b[i] = 2.0f; }
    add<<<(n + 255) / 256, 256>>>(n, a, b, c);       // enough blocks to cover n elements
    cudaDeviceSynchronize();
    printf("c[0]=%f c[n-1]=%f\n", c[0], c[n - 1]);
    return 0;
}
