#include "algos.h"

std::vector<int> bfs_cpu(const CSR& g, int src) {
    std::vector<int> dist(g.n, -1);
    std::vector<int> queue;
    queue.reserve(g.n);
    dist[src] = 0;
    queue.push_back(src);
    for (size_t head = 0; head < queue.size(); head++) {
        int u = queue[head];
        for (int e = g.row[u]; e < g.row[u + 1]; e++) {
            int v = g.col[e];
            if (dist[v] < 0) {
                dist[v] = dist[u] + 1;
                queue.push_back(v);
            }
        }
    }
    return dist;
}

std::vector<float> pagerank_cpu(const CSR& g, int iters, float d) {
    int n = g.n;
    std::vector<float> r(n, 1.0f / n), next(n);
    for (int it = 0; it < iters; it++) {
        for (int v = 0; v < n; v++) {
            float sum = 0.0f;
            for (int e = g.row[v]; e < g.row[v + 1]; e++) {
                int u = g.col[e];
                sum += r[u] / (float)g.degree(u);   // u's rank split over its edges
            }
            next[v] = (1.0f - d) / n + d * sum;
        }
        r.swap(next);
    }
    return r;
}

std::vector<int> cc_cpu(const CSR& g) {
    std::vector<int> label(g.n, -1);
    std::vector<int> stack;
    for (int s = 0; s < g.n; s++) {
        if (label[s] != -1) continue;
        label[s] = s;                 // s is the smallest id in its component
        stack.push_back(s);
        while (!stack.empty()) {
            int u = stack.back(); stack.pop_back();
            for (int e = g.row[u]; e < g.row[u + 1]; e++) {
                int v = g.col[e];
                if (label[v] == -1) { label[v] = s; stack.push_back(v); }
            }
        }
    }
    return label;
}