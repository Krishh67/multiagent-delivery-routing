"""
main_phase4.py — Phase 4 Demo: Multi-Agent Fleet + Dynamic Events

Demonstrates:
  1. Greedy Fleet (3 vehicles) on real Navi Mumbai road network
  2. DL Fleet (3 vehicles) using the Phase-3 trained model — split-tour
  3. Fleet comparison: single DL agent vs 3-vehicle DL fleet
  4. Dynamic event: mid-delivery new customer + congestion
  5. Time-window (VRPTW) scenario
  6. All routes visualised on interactive Folium maps
"""

import os
import torch
import copy

from routing.map_loader import load_graph
from environment.scenario import generate_navi_mumbai_scenario, generate_time_windows
from environment.multi_vrp_env import MultiVRPEnv
from environment.dynamic_events import DynamicEventManager
from agents.multi_agent_solver import GreedyFleetSolver, DLFleetSolver
from agents.attention_model import AttentionModel
from visualization.fleet_viz import plot_fleet_routes


CACHE_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
MODEL_PATH = os.path.join(CACHE_DIR, "best_model.pt")
N_VEHICLES = 3
N_CUSTOMERS = 15      # more customers to showcase the fleet
VEHICLE_CAP = 30.0


# ============================================================
# Helper: print fleet summary
# ============================================================

def _print_fleet(label: str, result: dict):
    print(f"\n  {'─'*55}")
    print(f"  {label}")
    print(f"  {'─'*55}")
    print(f"  Fleet total : {result['fleet_distance_km']:.2f} km")
    print(f"  Late deliv. : {result['late_deliveries']}")
    for vid, (r, d) in enumerate(
        zip(result["vehicle_routes"], result["vehicle_distances_km"])
    ):
        print(f"    Van {vid+1}: {d:.2f} km  |  Route: {r}")


# ============================================================
# Demo 1 — Greedy Fleet vs DL Fleet
# ============================================================

def demo_fleet_comparison(G, scenario):
    print("\n" + "=" * 60)
    print("  Demo 1 — Greedy Fleet vs DL Fleet  (3 vehicles)")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Greedy Fleet ─────────────────────────────────────────
    print("\n🟢 Greedy Fleet solver ...")
    env_g = MultiVRPEnv(scenario, n_vehicles=N_VEHICLES, use_road_distances=True)
    greedy_result = GreedyFleetSolver().solve(env_g)
    _print_fleet("Greedy Fleet", greedy_result)

    # ── DL Fleet ─────────────────────────────────────────────
    print("\n🔵 DL Fleet solver (split-tour from Phase-3 model) ...")
    env_dl = MultiVRPEnv(scenario, n_vehicles=N_VEHICLES, use_road_distances=True)
    dl_solver = DLFleetSolver.load(MODEL_PATH, device=device)
    dl_result = dl_solver.solve(env_dl)
    _print_fleet("DL Fleet", dl_result)

    # ── Comparison ───────────────────────────────────────────
    g_km  = greedy_result["fleet_distance_km"]
    dl_km = dl_result["fleet_distance_km"]
    imp   = ((g_km - dl_km) / g_km * 100) if g_km > 0 else 0.0
    print(f"\n📈 Fleet comparison:")
    print(f"   Greedy fleet : {g_km:.2f} km")
    print(f"   DL fleet     : {dl_km:.2f} km")
    print(f"   Improvement  : {imp:+.1f}%")

    # Visualise both
    print("\n🎨 Generating fleet maps ...")
    html_g = plot_fleet_routes(
        G, scenario,
        vehicle_routes=greedy_result["vehicle_routes"],
        vehicle_distances_km=greedy_result["vehicle_distances_km"],
        title="Greedy Fleet",
        filename="phase4_greedy_fleet.html",
    )
    html_dl = plot_fleet_routes(
        G, scenario,
        vehicle_routes=dl_result["vehicle_routes"],
        vehicle_distances_km=dl_result["vehicle_distances_km"],
        title="DL Fleet",
        filename="phase4_dl_fleet.html",
    )

    return greedy_result, dl_result, html_g, html_dl


# ============================================================
# Demo 2 — Dynamic Events (new customer + congestion)
# ============================================================

def demo_dynamic_events(G, scenario_base):
    print("\n" + "=" * 60)
    print("  Demo 2 — Dynamic Events (mid-delivery re-routing)")
    print("=" * 60)

    import copy, numpy as np
    sc = copy.deepcopy(scenario_base)

    manager = DynamicEventManager(sc, G=G)

    # Baseline Greedy Fleet before events
    print("\n📦 Baseline (no events) ...")
    env_base = MultiVRPEnv(sc, n_vehicles=N_VEHICLES, use_road_distances=True)
    base_result = GreedyFleetSolver().solve(env_base)
    base_km = base_result["fleet_distance_km"]
    print(f"   Baseline fleet: {base_km:.2f} km")

    # Event 1: New customer appears mid-route
    print("\n🔔 Event: New urgent customer appears near Vashi ...")
    new_idx = manager.add_customer(
        G,
        lat=19.0771, lon=72.9987,  # near Vashi Station
        demand=3,
        label="URGENT",
    )

    # Event 2: Congestion (road works near CBD)
    print("\n🚦 Event: Heavy congestion — speeds reduced by 50% ...")
    manager.apply_congestion(factor=1.5)

    # Re-solve after events
    print("\n🔄 Re-solving with updated scenario ...")
    env_new = MultiVRPEnv(sc, n_vehicles=N_VEHICLES, use_road_distances=True)
    new_result = GreedyFleetSolver().solve(env_new)
    new_km = new_result["fleet_distance_km"]
    print(f"   Post-event fleet: {new_km:.2f} km  (was {base_km:.2f} km)")

    # Clear congestion
    manager.clear_congestion()
    print(f"\n📋 Event log:")
    for entry in manager.event_log():
        print(f"   {entry}")

    # Visualise
    html_dyn = plot_fleet_routes(
        G, sc,
        vehicle_routes=new_result["vehicle_routes"],
        vehicle_distances_km=new_result["vehicle_distances_km"],
        title="Dynamic Re-route",
        filename="phase4_dynamic.html",
    )
    return html_dyn


# ============================================================
# Demo 3 — Time-Window Fleet (VRPTW)
# ============================================================

def demo_time_windows(G, scenario_base):
    print("\n" + "=" * 60)
    print("  Demo 3 — Time-Window Fleet (VRPTW)")
    print("=" * 60)

    import copy
    sc = copy.deepcopy(scenario_base)

    # Attach time windows
    tw = generate_time_windows(sc, seed=99)
    sc.time_windows = tw

    print(f"\n⏱️  Time windows generated (1-hr slots, 08:00–18:00):")
    for i in range(1, sc.n_nodes):
        h_open  = int(tw[i, 0] // 3600)
        m_open  = int((tw[i, 0] % 3600) // 60)
        h_close = int(tw[i, 1] // 3600)
        m_close = int((tw[i, 1] % 3600) // 60)
        lbl = sc.node_labels[i] if sc.node_labels else f"C{i}"
        print(f"   {lbl}: {h_open:02d}:{m_open:02d} – {h_close:02d}:{m_close:02d}")

    print("\n🟢 Greedy Fleet with time windows ...")
    env_tw = MultiVRPEnv(sc, n_vehicles=N_VEHICLES, use_road_distances=True)
    tw_result = GreedyFleetSolver().solve(env_tw)

    _print_fleet("VRPTW Greedy Fleet", tw_result)
    print(f"   Late deliveries: {tw_result['late_deliveries']}")

    html_tw = plot_fleet_routes(
        G, sc,
        vehicle_routes=tw_result["vehicle_routes"],
        vehicle_distances_km=tw_result["vehicle_distances_km"],
        title="VRPTW Fleet",
        filename="phase4_vrptw.html",
        late_deliveries=tw_result["late_deliveries"],
    )
    return html_tw


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Phase 4 — Multi-Agent Fleet + Dynamic Events")
    print("=" * 60)

    if not os.path.exists(MODEL_PATH):
        print("\n❌ Model not found. Run main_phase3.py first to train.")
        return

    # ── Load map ─────────────────────────────────────────────
    G = load_graph(place="Navi Mumbai, India", network_type="drive")

    # ── Generate base scenario (15 customers) ────────────────
    print(f"\n📦 Generating scenario ({N_CUSTOMERS} customers, {N_VEHICLES} vehicles) ...")
    scenario = generate_navi_mumbai_scenario(
        G, n_customers=N_CUSTOMERS, vehicle_capacity=VEHICLE_CAP, seed=42
    )
    print(f"   Demands: {scenario.demands[1:].astype(int).tolist()}")

    # ── Run demos ────────────────────────────────────────────
    greedy_res, dl_res, html_g, html_dl = demo_fleet_comparison(G, scenario)
    html_dyn = demo_dynamic_events(G, scenario)
    html_tw  = demo_time_windows(G, scenario)

    # ── Final summary ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅  Phase 4 complete!")
    print(f"  🟢 Greedy fleet map    → {html_g}")
    print(f"  🔵 DL fleet map        → {html_dl}")
    print(f"  🔔 Dynamic re-route    → {html_dyn}")
    print(f"  ⏱️  Time-window fleet   → {html_tw}")
    print("=" * 60)


if __name__ == "__main__":
    main()
