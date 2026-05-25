"""
main_phase2.py — Phase 2 Demo: Delivery Environment + Greedy Agent

Demonstrates:
  1. Loading the Navi Mumbai road network (Phase 1)
  2. Generating a delivery scenario with customers and demands
  3. Solving with the greedy nearest-neighbour agent
  4. Visualising the delivery route on the real map
"""

from routing.map_loader import load_graph
from environment.scenario import generate_navi_mumbai_scenario
from environment.vrp_env import VRPEnv
from agents.greedy_agent import GreedyAgent
from visualization.delivery_viz import plot_delivery_route


def main():
    print("=" * 60)
    print("  Phase 2 — Delivery Environment Demo")
    print("=" * 60)

    # 1. Load road network
    G = load_graph(place="Navi Mumbai, India", network_type="drive")

    # 2. Generate delivery scenario
    print("\n📦 Generating delivery scenario (10 customers) ...")
    scenario = generate_navi_mumbai_scenario(
        G, n_customers=10, vehicle_capacity=30.0, seed=42
    )

    print(f"\n📊 Scenario details:")
    print(f"   Depot:      {scenario.node_labels[0]} (OSM {scenario.osm_node_ids[0]})")
    print(f"   Customers:  {scenario.n_customers}")
    print(f"   Capacity:   {scenario.vehicle_capacity}")
    print(f"   Demands:    {scenario.demands[1:].astype(int).tolist()}")

    # 3. Solve with greedy agent
    print("\n🤖 Running Greedy (nearest-neighbour) agent ...")
    env = VRPEnv(scenario, use_road_distances=True)
    agent = GreedyAgent()
    result = agent.solve(env)

    dist_km = result["total_distance"] / 1000.0
    print(f"\n🛣️  Greedy route distance: {dist_km:.2f} km")
    print(f"   Route: {result['route']}")

    # 4. Visualise
    print("\n🎨 Generating delivery map ...")
    html_path = plot_delivery_route(
        G,
        osm_node_ids=scenario.osm_node_ids,
        route=result["route"],
        node_labels=scenario.node_labels,
        demands=scenario.demands,
        total_distance=result["total_distance"],
        title="Greedy Agent",
        filename="delivery_greedy.html",
    )

    print("\n" + "=" * 60)
    print("  ✅  Phase 2 complete!")
    print(f"  🌐 Delivery map → {html_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
