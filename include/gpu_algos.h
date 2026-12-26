#pragma once
#include "graph.h"

// Device copy of the CSR graph.
struct GpuGraph {
    int n, m;
    int* row;   // device pointer, n+1 ints
    int* col;   // device pointer, m ints
};
GpuGraph gpu_upload(const CSR& g);
void gpu_free(GpuGraph& g);

// ---- BFS: d_dist is a device array of n ints (output). -1 = unreachable.
void bfs_gpu_naive   (const GpuGraph& g, int src, int* d_dist);  // thread per vertex
void bfs_gpu_warp    (const GpuGraph& g, int src, int* d_dist);  // warp per vertex
void bfs_gpu_frontier(const GpuGraph& g, int src, int* d_dist);  // frontier queue + warp per vertex
void bfs_gpu_diropt  (const GpuGraph& g, int src, int* d_dist);  // top-down / bottom-up switching

// ---- PageRank: d_rank is a device array of n floats (output), fixed iteration count.
void pagerank_gpu_push     (const GpuGraph& g, int iters, float* d_rank);
void pagerank_gpu_pull     (const GpuGraph& g, int iters, float* d_rank);
void pagerank_gpu_pull_warp(const GpuGraph& g, int iters, float* d_rank);

// ---- Connected components: d_label is a device array of n ints (output).
void cc_gpu_labelprop(const GpuGraph& g, int* d_label);
void cc_gpu_sv       (const GpuGraph& g, int* d_label);