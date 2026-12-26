#include "graph.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

CSR load_graph(const std::string& path, bool undirected) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { perror(path.c_str()); exit(1); }

    std::vector<std::pair<int, int>> edges;
    char line[256];
    int maxv = -1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;               // SNAP comment lines
        int u, v;
        if (sscanf(line, "%d %d", &u, &v) != 2) continue;
        if (u == v) continue;                       // drop self-loops
        edges.emplace_back(u, v);
        if (undirected) edges.emplace_back(v, u);
        maxv = std::max(maxv, std::max(u, v));
    }
    fclose(f);

    // Sorting by (u, v) groups each vertex's neighbors together and makes
    // duplicates adjacent, so unique() removes them.
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    CSR g;
    g.n = maxv + 1;
    g.m = (int)edges.size();
    g.row.assign(g.n + 1, 0);
    for (auto& e : edges) g.row[e.first + 1]++;             // count out-degree
    for (int i = 0; i < g.n; i++) g.row[i + 1] += g.row[i]; // prefix sum -> offsets
    g.col.resize(g.m);
    for (int i = 0; i < g.m; i++) g.col[i] = edges[i].second; // already in order
    return g;
}
