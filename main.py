"""
main.py — Phase 1 Demo: Real Map + Routing

Demonstrates end-to-end routing on the Navi Mumbai road network:
  1. Downloads / loads the road graph.
  2. Picks two GPS coordinates (Vashi Station → Belapur Station).
  3. Snaps them to the nearest road nodes.
  4. Computes the shortest driving path.
  5. Prints the distance.
  6. Generates a static PNG and an interactive Folium HTML map.
"""

from routing.map_loader import load_graph, graph_stats
from routing.pathfinder import gps_to_node, shortest_path, path_length
from routing.visualizer import plot_route_static, plot_route_interactive


def main():
    # ── 1. Load the road network ──────────────────────────────────────
    print("=" * 60)
    print("  Phase 1 — Real Map + Routing Demo")
    print("=" * 60)

    G = load_graph(place="Navi Mumbai, India", network_type="drive")
    stats = graph_stats(G)
    print(f"\n📊 Graph statistics:")
    for k, v in stats.items():
        print(f"   {k}: {v}")

    # ── 2. Define two GPS points ──────────────────────────────────────
    # Vashi Station
    start_lat, start_lon = 19.0771, 72.9987
    # Belapur Station
    end_lat, end_lon = 19.0230, 73.0394

    print(f"\n📍 Start:  Vashi Station      ({start_lat}, {start_lon})")
    print(f"📍 End:    Belapur Station    ({end_lat}, {end_lon})")

    # ── 3. Snap GPS to nearest road nodes ─────────────────────────────
    orig_node = gps_to_node(G, start_lat, start_lon)
    dest_node = gps_to_node(G, end_lat, end_lon)
    print(f"\n🔗 Nearest graph nodes:  {orig_node}  →  {dest_node}")

    # ── 4. Compute shortest path ──────────────────────────────────────
    route = shortest_path(G, orig_node, dest_node)
    if route is None:
        print("❌ No route found. Exiting.")
        return

    dist_m = path_length(G, route)
    dist_km = dist_m / 1000.0
    print(f"\n🛣️  Shortest road distance: {dist_km:.2f} km  ({dist_m:.0f} m)")
    print(f"   Path passes through {len(route)} nodes")

    # ── 5. Visualise ──────────────────────────────────────────────────
    print("\n🎨 Generating visualisations ...")
    png_path = plot_route_static(G, route)
    html_path = plot_route_interactive(
        G,
        route,
        start_label="Vashi Station",
        end_label="Belapur Station",
    )

    print("\n" + "=" * 60)
    print("  ✅  Phase 1 complete!")
    print(f"  📷 Static map  → {png_path}")
    print(f"  🌐 Interactive → {html_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
