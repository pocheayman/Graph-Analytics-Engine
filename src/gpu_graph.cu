#include <cstddef>
#include "gpu_algos.h"
#include "util.h"

GpuGraph gpu_upload(const CSR& c) {
    GpuGraph g;
    g.n = c.n;
    g.m = c.m;
    CUDA_CHECK(cudaMalloc(&g.row, (size_t)(c.n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g.col, (size_t)c.m * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(g.row, c.row.data(), (size_t)(c.n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.col, c.col.data(), (size_t)c.m * sizeof(int), cudaMemcpyHostToDevice));
    return g;
}

void gpu_free(GpuGraph& g) {
    cudaFree(g.row);
    cudaFree(g.col);
}