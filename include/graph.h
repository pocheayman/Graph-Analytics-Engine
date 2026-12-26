#pragma once
#include <string>
#include <vector>

// Graph in CSR (Compressed Sparse Row) form.
// Neighbors of vertex v are col[row[v] .. row[v+1]-1].
struct CSR {
    int n = 0;              // number of vertices (max id + 1)
    int m = 0;              // number of stored directed edges (arcs)
    std::vector<int> row;   // size n+1: offsets into col
    std::vector<int> col;   // size m: neighbor ids
    int degree(int v) const { return row[v + 1] - row[v]; }
};

// Reads a SNAP edge list ("u v" per line, '#' comments).
// If undirected is true, every edge is stored in both directions.
// Self-loops and duplicate edges are removed.
CSR load_graph(const std::string& path, bool undirected);
