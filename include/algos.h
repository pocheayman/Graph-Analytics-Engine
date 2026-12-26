#pragma once
#include <vector>
#include "graph.h"

// Reference CPU implementations. Every GPU result is checked against these.
std::vector<int>   bfs_cpu(const CSR& g, int src);                        // distance, -1 = unreachable
std::vector<float> pagerank_cpu(const CSR& g, int iters, float d = 0.85f);
std::vector<int>   cc_cpu(const CSR& g);                                  // label = smallest vertex id in the component