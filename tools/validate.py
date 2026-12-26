import sys
import networkx as nx

path = sys.argv[1]
G = nx.read_edgelist(path, comments="#", nodetype=int, create_using=nx.Graph)
G.remove_edges_from(list(nx.selfloop_edges(G)))

src = max(G.nodes, key=lambda v: (G.degree(v), -v))   # same rule as main.cu
dist = nx.single_source_shortest_path_length(G, src)
print(f"bfs: src={src} reachable={len(dist)} max_dist={max(dist.values())}")
print(f"cc: components={nx.number_connected_components(G)}")
pr = nx.pagerank(G, alpha=0.85, max_iter=200, tol=1e-12)
top = sorted(pr, key=pr.get, reverse=True)[:5]
print("pr: top5 vertices:", *top)