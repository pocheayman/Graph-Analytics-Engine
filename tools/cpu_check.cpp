#include "algos.h"
#include <cstdio>

int main(int argc, char** argv) {
    CSR g = load_graph(argv[1], true);
    printf("n=%d m=%d\n", g.n, g.m);
    auto d = bfs_cpu(g, 0);
    int reach = 0, ecc = 0;
    for (int x : d) if (x >= 0) { reach++; if (x > ecc) ecc = x; }
    printf("bfs from 0: reachable=%d max_dist=%d\n", reach, ecc);
    auto l = cc_cpu(g);
    int comps = 0;
    for (int v = 0; v < g.n; v++) if (l[v] == v && g.degree(v) > 0) comps++;
    printf("components (ignoring isolated ids)=%d\n", comps);
    auto p = pagerank_cpu(g, 20);
    float s = 0; for (float x : p) s += x;
    printf("pagerank sum=%f (should be close to 1)\n", s);
}