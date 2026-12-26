#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>
#include "algos.h"
#include "gpu_algos.h"
#include "graph.h"
#include "util.h"

// Median wall-clock time in ms of f(), after one untimed warm-up call.
// Median wall-clock time in ms of f(), after one untimed warm-up call.
template <typename F>
static double median_ms(int runs, F f) {
    f();
    std::vector<double> t;
    for (int i = 0; i < runs; i++) {
        auto a = std::chrono::steady_clock::now();
        f();
        auto b = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static void report(const std::string& graph, const char* algo, const char* variant,
                   double ms, double cpu_ms, bool ok) {
    printf("%s,%s,%s,%.3f,%.2f,%s\n", graph.c_str(), algo, variant, ms, cpu_ms / ms,
           ok ? "OK" : "FAIL");
    fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <graph.txt> <bfs|pr|cc|all> [runs=5]\n", argv[0]);
        return 1;
    }
    std::string path = argv[1], algo = argv[2];
    int runs = argc > 3 ? atoi(argv[3]) : 5;
    if (algo != "bfs" && algo != "pr" && algo != "cc" && algo != "all") {
        fprintf(stderr, "unknown algorithm '%s'\n", algo.c_str());
        return 1;
    }
    bool all = (algo == "all");

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "GPU: %s\n", prop.name);

    CSR g = load_graph(path, true);          // always undirected in this project
    fprintf(stderr, "graph: n=%d arcs=%d\n", g.n, g.m);
    std::string name = path.substr(path.find_last_of('/') + 1);

    auto u0 = std::chrono::steady_clock::now();
    GpuGraph dg = gpu_upload(g);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto u1 = std::chrono::steady_clock::now();
    fprintf(stderr, "host->device copy of graph: %.2f ms\n",
            std::chrono::duration<double, std::milli>(u1 - u0).count());

    printf("graph,algo,variant,median_ms,speedup_vs_cpu,check\n");

    // ------------------------------------------------------------- BFS
    if (all || algo == "bfs") {
        int src = 0;                                   // start from the highest-degree vertex
        for (int v = 1; v < g.n; v++) if (g.degree(v) > g.degree(src)) src = v;

        std::vector<int> ref;
        double cpu_ms = median_ms(runs, [&] { ref = bfs_cpu(g, src); });
        int reach = 0, ecc = 0;
        for (int x : ref) if (x >= 0) { reach++; ecc = std::max(ecc, x); }
        fprintf(stderr, "bfs: src=%d reachable=%d max_dist=%d\n", src, reach, ecc);
        report(name, "bfs", "cpu", cpu_ms, cpu_ms, true);

        int* d_dist;
        CUDA_CHECK(cudaMalloc(&d_dist, (size_t)g.n * sizeof(int)));
        struct V { const char* name; void (*fn)(const GpuGraph&, int, int*); };
        V variants[] = {{"naive", bfs_gpu_naive}, {"warp", bfs_gpu_warp},
                        {"frontier", bfs_gpu_frontier}, {"diropt", bfs_gpu_diropt}};
        for (auto& v : variants) {
            double ms = median_ms(runs, [&] {
                v.fn(dg, src, d_dist);
                CUDA_CHECK(cudaDeviceSynchronize());   // wait for the GPU before stopping the clock
            });
            std::vector<int> out(g.n);
            CUDA_CHECK(cudaMemcpy(out.data(), d_dist, (size_t)g.n * sizeof(int), cudaMemcpyDeviceToHost));
            report(name, "bfs", v.name, ms, cpu_ms, out == ref);   // exact match required
        }
        CUDA_CHECK(cudaFree(d_dist));
    }

    // -------------------------------------------------------- PageRank
    if (all || algo == "pr") {
        const int ITERS = 20;
        std::vector<float> ref;
        double cpu_ms = median_ms(runs, [&] { ref = pagerank_cpu(g, ITERS); });
        std::vector<int> idx(g.n);
        std::iota(idx.begin(), idx.end(), 0);
        int k = std::min(5, g.n);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return ref[a] > ref[b]; });
        fprintf(stderr, "pr: top5 vertices:");
        for (int i = 0; i < k; i++) fprintf(stderr, " %d", idx[i]);
        fprintf(stderr, "\n");
        report(name, "pr", "cpu", cpu_ms, cpu_ms, true);

        float* d_rank;
        CUDA_CHECK(cudaMalloc(&d_rank, (size_t)g.n * sizeof(float)));
        struct P { const char* name; void (*fn)(const GpuGraph&, int, float*); };
        P variants[] = {{"push", pagerank_gpu_push}, {"pull", pagerank_gpu_pull},
                        {"pull_warp", pagerank_gpu_pull_warp}};
        for (auto& v : variants) {
            double ms = median_ms(runs, [&] {
                v.fn(dg, ITERS, d_rank);
                CUDA_CHECK(cudaDeviceSynchronize());
            });
            std::vector<float> out(g.n);
            CUDA_CHECK(cudaMemcpy(out.data(), d_rank, (size_t)g.n * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok = true;                              // floats: allow small relative error
            for (int i = 0; i < g.n && ok; i++)
                if (fabsf(out[i] - ref[i]) > 1e-3f * ref[i] + 1e-10f) ok = false;
            report(name, "pr", v.name, ms, cpu_ms, ok);
        }
        CUDA_CHECK(cudaFree(d_rank));
    }

    // ------------------------------------------- Connected components
    if (all || algo == "cc") {
        std::vector<int> ref;
        double cpu_ms = median_ms(runs, [&] { ref = cc_cpu(g); });
        int comps = 0;
        for (int v = 0; v < g.n; v++) if (ref[v] == v && g.degree(v) > 0) comps++;
        fprintf(stderr, "cc: components=%d (ignoring isolated ids)\n", comps);
        report(name, "cc", "cpu", cpu_ms, cpu_ms, true);

        int* d_label;
        CUDA_CHECK(cudaMalloc(&d_label, (size_t)g.n * sizeof(int)));
        struct C { const char* name; void (*fn)(const GpuGraph&, int*); };
        C variants[] = {{"labelprop", cc_gpu_labelprop}, {"sv", cc_gpu_sv}};
        for (auto& v : variants) {
            double ms = median_ms(runs, [&] {
                v.fn(dg, d_label);
                CUDA_CHECK(cudaDeviceSynchronize());
            });
            std::vector<int> out(g.n);
            CUDA_CHECK(cudaMemcpy(out.data(), d_label, (size_t)g.n * sizeof(int), cudaMemcpyDeviceToHost));
            report(name, "cc", v.name, ms, cpu_ms, out == ref);
        }
        CUDA_CHECK(cudaFree(d_label));
    }

    gpu_free(dg);
    return 0;
}