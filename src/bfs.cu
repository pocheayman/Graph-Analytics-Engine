#include <utility>
#include "gpu_algos.h"
#include "util.h"

static const int TPB = 256;   // threads per block

// dist[] = -1 everywhere, 0 at the source.
static void init_dist(const GpuGraph& g, int src, int* d_dist) {
    CUDA_CHECK(cudaMemset(d_dist, 0xff, (size_t)g.n * sizeof(int)));   // 0xffffffff == -1
    int zero = 0;
    CUDA_CHECK(cudaMemcpy(d_dist + src, &zero, sizeof(int), cudaMemcpyHostToDevice));
}

// ---------------------------------------------------------------------------
// Variant 1: thread per vertex. Every thread checks "am I in the current level?"
// ---------------------------------------------------------------------------
__global__ void bfs_naive_k(const int* row, const int* col, int n,
                            int* dist, int level, int* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || dist[v] != level) return;
    for (int e = row[v]; e < row[v + 1]; e++) {
        int u = col[e];
        if (dist[u] == -1) {          // unvisited neighbor
            dist[u] = level + 1;      // several threads may write the same value: harmless
            *changed = 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Variant 2: warp per vertex. The 32 lanes of a warp share one vertex and walk
// its edge list together, so consecutive lanes read consecutive col[] entries.
// ---------------------------------------------------------------------------
__global__ void bfs_warp_k(const int* row, const int* col, int n,
                           int* dist, int level, int* changed) {
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int v    = tid >> 5;              // warp index = vertex
    int lane = tid & 31;              // position inside the warp
    if (v >= n || dist[v] != level) return;   // whole warp exits together
    for (int e = row[v] + lane; e < row[v + 1]; e += 32) {
        int u = col[e];
        if (dist[u] == -1) {
            dist[u] = level + 1;
            *changed = 1;
        }
    }
}

// Host loop shared by variants 1 and 2: one kernel launch per level.
static void bfs_levelsync(const GpuGraph& g, int src, int* d_dist, bool warp) {
    init_dist(g, src, d_dist);
    int* d_changed;
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));
    int level = 0, h_changed = 1;
    while (h_changed) {
        CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(int)));
        if (warp) {
            long long threads = (long long)g.n * 32;
            bfs_warp_k<<<(int)((threads + TPB - 1) / TPB), TPB>>>(
                g.row, g.col, g.n, d_dist, level, d_changed);
        } else {
            bfs_naive_k<<<(g.n + TPB - 1) / TPB, TPB>>>(
                g.row, g.col, g.n, d_dist, level, d_changed);
        }
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        level++;
    }
    CUDA_CHECK(cudaFree(d_changed));
}
void bfs_gpu_naive(const GpuGraph& g, int src, int* d_dist) { bfs_levelsync(g, src, d_dist, false); }
void bfs_gpu_warp (const GpuGraph& g, int src, int* d_dist) { bfs_levelsync(g, src, d_dist, true);  }

// ---------------------------------------------------------------------------
// Variant 3: frontier queue. Only vertices discovered in the last level are
// processed. atomicCAS makes sure each vertex is claimed (and queued) once.
// ---------------------------------------------------------------------------
__global__ void bfs_frontier_k(const int* row, const int* col,
                               const int* in_q, int in_size,
                               int* out_q, int* out_size,
                               int* dist, int level) {
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int w    = tid >> 5;              // which frontier entry this warp handles
    int lane = tid & 31;
    if (w >= in_size) return;
    int v = in_q[w];
    for (int e = row[v] + lane; e < row[v + 1]; e += 32) {
        int u = col[e];
        if (atomicCAS(&dist[u], -1, level + 1) == -1) {   // first thread to arrive wins
            int pos = atomicAdd(out_size, 1);             // reserve a queue slot
            out_q[pos] = u;
        }
    }
}

void bfs_gpu_frontier(const GpuGraph& g, int src, int* d_dist) {
    init_dist(g, src, d_dist);
    int *q_in, *q_out, *d_cnt;
    CUDA_CHECK(cudaMalloc(&q_in,  (size_t)g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&q_out, (size_t)g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(q_in, &src, sizeof(int), cudaMemcpyHostToDevice));
    int fsize = 1, level = 0;
    while (fsize > 0) {
        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
        long long threads = (long long)fsize * 32;
        bfs_frontier_k<<<(int)((threads + TPB - 1) / TPB), TPB>>>(
            g.row, g.col, q_in, fsize, q_out, d_cnt, d_dist, level);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&fsize, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
        std::swap(q_in, q_out);
        level++;
    }
    CUDA_CHECK(cudaFree(q_in));
    CUDA_CHECK(cudaFree(q_out));
    CUDA_CHECK(cudaFree(d_cnt));
}

// ---------------------------------------------------------------------------
// Variant 4: direction-optimizing. When the frontier is huge, it is cheaper for
// every UNVISITED vertex to look for ANY neighbor in the frontier (and stop at
// the first hit) than for every frontier vertex to push along all its edges.
// ---------------------------------------------------------------------------
__global__ void bfs_bottomup_k(const int* row, const int* col, int n,
                               int* dist, int level, int* count) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || dist[v] != -1) return;
    for (int e = row[v]; e < row[v + 1]; e++) {
        if (dist[col[e]] == level) {      // a neighbor is in the current frontier
            dist[v] = level + 1;
            atomicAdd(count, 1);
            break;                        // one parent is enough
        }
    }
}

// Rebuild the queue of vertices at distance 'level' (needed when switching back).
__global__ void build_queue_k(int n, const int* dist, int level, int* q, int* cnt) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n && dist[v] == level) q[atomicAdd(cnt, 1)] = v;
}

void bfs_gpu_diropt(const GpuGraph& g, int src, int* d_dist) {
    init_dist(g, src, d_dist);
    int *q_in, *q_out, *d_cnt;
    CUDA_CHECK(cudaMalloc(&q_in,  (size_t)g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&q_out, (size_t)g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(q_in, &src, sizeof(int), cudaMemcpyHostToDevice));

    const int GO_BOTTOM_UP = g.n / 14;   // frontier bigger than this -> bottom-up
    const int GO_TOP_DOWN  = g.n / 24;   // frontier smaller than this -> back to queue
    int fsize = 1, level = 0;
    bool bottom_up = false;

    while (fsize > 0){
        if (!bottom_up && fsize > GO_BOTTOM_UP) bottom_up = true;
        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
        if (bottom_up) {
            bfs_bottomup_k<<<(g.n + TPB - 1) / TPB, TPB>>>(g.row, g.col, g.n, d_dist, level, d_cnt);
            KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(&fsize, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
            level++;
            if (fsize > 0 && fsize < GO_TOP_DOWN) {        // frontier shrank: switch back
                CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(int)));
                build_queue_k<<<(g.n + TPB - 1) / TPB, TPB>>>(g.n, d_dist, level, q_in, d_cnt);
                KERNEL_CHECK();
                bottom_up = false;
            }
        }else{
            long long threads = (long long)fsize * 32;
            bfs_frontier_k<<<(int)((threads + TPB - 1) / TPB), TPB>>>(
                g.row, g.col, q_in, fsize, q_out, d_cnt, d_dist, level);
            KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(&fsize, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
            std::swap(q_in, q_out);
            level++;
        }
    }
    
    CUDA_CHECK(cudaFree(q_in));
    CUDA_CHECK(cudaFree(q_out));
    CUDA_CHECK(cudaFree(d_cnt));
}