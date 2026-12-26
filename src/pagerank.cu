#include <utility>
#include "gpu_algos.h"
#include "util.h"

static const int   TPB  = 256;
static const float DAMP = 0.85f;

__global__ void fill_k(int n, float* a, float val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = val;
}

// ---------------------------------------------------------------------------
// Variant 1: push. Thread per vertex, atomicAdd into every neighbor.
// ---------------------------------------------------------------------------
__global__ void pr_push_k(const int* row, const int* col, int n,
                          const float* r, float* next, float d) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int deg = row[u + 1] - row[u];
    if (deg == 0) return;
    float share = d * r[u] / (float)deg;
    for (int e = row[u]; e < row[u + 1]; e++)
        atomicAdd(&next[col[e]], share);       // many threads may hit the same address
}

void pagerank_gpu_push(const GpuGraph& g, int iters, float* d_rank) {
    float *a, *b;
    CUDA_CHECK(cudaMalloc(&a, (size_t)g.n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b, (size_t)g.n * sizeof(float)));
    int blocks = (g.n + TPB - 1) / TPB;
    fill_k<<<blocks, TPB>>>(g.n, a, 1.0f / g.n);
    for (int it = 0; it < iters; it++) {
        fill_k<<<blocks, TPB>>>(g.n, b, (1.0f - DAMP) / g.n);   // base term first
        pr_push_k<<<blocks, TPB>>>(g.row, g.col, g.n, a, b, DAMP);
        KERNEL_CHECK();
        std::swap(a, b);
    }
    CUDA_CHECK(cudaMemcpy(d_rank, a, (size_t)g.n * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
}

// ---------------------------------------------------------------------------
// Shared by the pull variants: contribution[u] = rank[u] / deg(u), computed once
// per iteration instead of once per edge.
// ---------------------------------------------------------------------------
__global__ void pr_contrib_k(const int* row, int n, const float* r, float* contrib) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int deg = row[u + 1] - row[u];
    contrib[u] = deg ? r[u] / (float)deg : 0.0f;
}

// Variant 2: pull, thread per vertex.
__global__ void pr_pull_k(const int* row, const int* col, int n,
                          const float* contrib, float* next, float d) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    float sum = 0.0f;
    for (int e = row[v]; e < row[v + 1]; e++) sum += contrib[col[e]];
    next[v] = (1.0f - d) / n + d * sum;
}

// Variant 3: pull, warp per vertex. Lanes sum a strided slice of the neighbor list,
// then combine with a shuffle reduction (no shared memory, no atomics).
__global__ void pr_pull_warp_k(const int* row, const int* col, int n,
                               const float* contrib, float* next, float d) {
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int v    = tid >> 5;
    int lane = tid & 31;
    if (v >= n) return;                         // warp-uniform exit
    float sum = 0.0f;
    for (int e = row[v] + lane; e < row[v + 1]; e += 32) sum += contrib[col[e]];
    for (int off = 16; off > 0; off >>= 1)      // add values from the lanes above
        sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) next[v] = (1.0f - d) / n + d * sum;
}

static void pagerank_pull(const GpuGraph& g, int iters, float* d_rank, bool warp) {
    float *a, *b, *c;
    CUDA_CHECK(cudaMalloc(&a, (size_t)g.n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b, (size_t)g.n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c, (size_t)g.n * sizeof(float)));
    int blocks = (g.n + TPB - 1) / TPB;
    long long wthreads = (long long)g.n * 32;
    int wblocks = (int)((wthreads + TPB - 1) / TPB);
    fill_k<<<blocks, TPB>>>(g.n, a, 1.0f / g.n);
    for (int it = 0; it < iters; it++) {
        pr_contrib_k<<<blocks, TPB>>>(g.row, g.n, a, c);
        if (warp) pr_pull_warp_k<<<wblocks, TPB>>>(g.row, g.col, g.n, c, b, DAMP);
        else      pr_pull_k     <<<blocks,  TPB>>>(g.row, g.col, g.n, c, b, DAMP);
        KERNEL_CHECK();
        std::swap(a, b);
    }
    CUDA_CHECK(cudaMemcpy(d_rank, a, (size_t)g.n * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(c));
}
void pagerank_gpu_pull     (const GpuGraph& g, int iters, float* d_rank) { pagerank_pull(g, iters, d_rank, false); }
void pagerank_gpu_pull_warp(const GpuGraph& g, int iters, float* d_rank) { pagerank_pull(g, iters, d_rank, true);  }