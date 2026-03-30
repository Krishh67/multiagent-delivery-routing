"""Quick verification script for Phase 1."""
from routing.map_loader import load_graph, graph_stats
from routing.pathfinder import gps_to_node, shortest_path, path_length

G = load_graph()
stats = graph_stats(G)
print(f"Nodes: {stats['nodes']}, Edges: {stats['edges']}")

orig = gps_to_node(G, 19.0771, 72.9987)
dest = gps_to_node(G, 19.0230, 73.0394)
route = shortest_path(G, orig, dest)
dist = path_length(G, route) / 1000

print(f"Route: {orig} -> {dest}")
print(f"Distance: {dist:.2f} km")
print(f"Path nodes: {len(route)}")
