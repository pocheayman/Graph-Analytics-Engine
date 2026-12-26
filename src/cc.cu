#include "gpu_algos.h"
#include "util.h"

static const int TPB = 256;

__global__ void iota_k(int n, int* a) {          // a[i] = i
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = i;
}

// ---------------------------------------------------------------------------
// Variant 1: label propagation (thread per vertex).
// ---------------------------------------------------------------------------
__global__ void cc_lp_k(const int* row, const int* col, int n, int* label, int* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    int best = label[v];
    for (int e = row[v]; e < row[v + 1]; e++) {
        int l = label[col[e]];
        if (l < best) best = l;
    }
    if (best < label[v]) {
        label[v] = best;          // only thread v writes label[v]
        *changed = 1;
    }
}

void cc_gpu_labelprop(const GpuGraph& g, int* d_label) {
    int blocks = (g.n + TPB - 1) / TPB;
    iota_k<<<blocks, TPB>>>(g.n, d_label);
    int* d_changed;
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));
    int h_changed = 1;
    while (h_changed) {
        CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(int)));
        cc_lp_k<<<blocks, TPB>>>(g.row, g.col, g.n, d_label, d_changed);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(d_changed));
}

// ---------------------------------------------------------------------------
// Variant 2: hook + compress.
// Invariant at the start of every round: parent[] describes stars (every vertex
// points directly at a root).
// ---------------------------------------------------------------------------
__global__ void cc_hook_k(const int* row, const int* col, int n, int* parent, int* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    int pv = parent[v];                              // root of v's tree
    for (int e = row[v]; e < row[v + 1]; e++) {
        int pu = parent[col[e]];                     // root of the neighbor's tree
        if (pu != pv) {                              // edge joins two different trees
            int hi = max(pu, pv), lo = min(pu, pv);
            int old = atomicMin(&parent[hi], lo);    // hang the larger root under the smaller
            if (lo < old) *changed = 1;
        }
    }
}

__global__ void cc_compress_k(int n, int* parent, int* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    int p  = parent[v];
    int gp = parent[p];
    if (p != gp) {                                   // not yet pointing at the root
        parent[v] = gp;                              // jump to grandparent
        *changed = 1;
    }
}

void cc_gpu_sv(const GpuGraph& g, int* d_label) {
    int blocks = (g.n + TPB - 1) / TPB;
    iota_k<<<blocks, TPB>>>(g.n, d_label);           // every vertex starts as its own root
    int* d_changed;
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));
    while (true) {
        int h_changed = 0;
        CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(int)));
        cc_hook_k<<<blocks, TPB>>>(g.row, g.col, g.n, d_label, d_changed);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        if (!h_changed) break;                       // no two trees were merged: done
        do {                                         // flatten trees back into stars
            CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(int)));
            cc_compress_k<<<blocks, TPB>>>(g.n, d_label, d_changed);
            KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        } while (h_changed);
    }
    CUDA_CHECK(cudaFree(d_changed));
}