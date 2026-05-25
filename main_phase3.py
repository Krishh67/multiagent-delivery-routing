"""
main_phase3.py — Phase 3 Demo: DL Agent for Delivery Routing

Demonstrates:
  1. Training the Attention Model on random CVRP instances (if not cached)
  2. Evaluating Greedy vs. DL agent on the real Navi Mumbai road network
  3. Multi-seed benchmark comparison via the evaluation module
  4. Visualising both agent solutions on the interactive map
"""

import os
import torch

from routing.map_loader import load_graph
from environment.scenario import generate_navi_mumbai_scenario
from environment.vrp_env import VRPEnv
from agents.attention_model import AttentionModel
from agents.greedy_agent import GreedyAgent
from agents.dl_agent import DLAgent
from training.trainer import REINFORCETrainer
from visualization.delivery_viz import plot_delivery_route
from evaluation.benchmarker import run_benchmark, print_benchmark_report


CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
MODEL_PATH = os.path.join(CACHE_DIR, "best_model.pt")


# ============================================================
# Step 1: Train (or skip if model already cached)
# ============================================================

def train_model(n_epochs=50, batch_size=128, n_customers=20):
    """Train the attention model (or skip if already trained)."""

    if os.path.exists(MODEL_PATH):
        print(f"  📦 Found trained model at {MODEL_PATH}, skipping training.")
        print(f"     Delete the file to retrain.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  🧠 Training Attention Model on {device} ...")
    print(f"     Epochs: {n_epochs}  |  Batch: {batch_size}  |  Customers: {n_customers}")
    print()

    model = AttentionModel(d_model=128, n_heads=8, n_encoder_layers=3)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  📐 Model parameters: {n_params:,}\n")

    trainer = REINFORCETrainer(model, lr=1e-4, device=device)
    trainer.train(
        n_epochs=n_epochs,
        epoch_size=2560,
        batch_size=batch_size,
        n_customers=n_customers,
        vehicle_capacity=50.0,
        save_dir=CACHE_DIR,
    )


# ============================================================
# Step 2: Single-scenario evaluation with map visualisation
# ============================================================

def evaluate_on_real_map():
    """Evaluate greedy vs DL agent on one real Navi Mumbai scenario."""

    G = load_graph(place="Navi Mumbai, India", network_type="drive")

    print("\n📦 Generating real-map delivery scenario (10 customers) ...")
    scenario = generate_navi_mumbai_scenario(
        G, n_customers=10, vehicle_capacity=30.0, seed=7
    )

    print(f"\n📊 Scenario:")
    print(f"   Customers:  {scenario.n_customers}")
    print(f"   Capacity:   {scenario.vehicle_capacity}")
    print(f"   Demands:    {scenario.demands[1:].astype(int).tolist()}")

    # --- Greedy agent ---
    print("\n🟢 Running Greedy agent ...")
    env_greedy = VRPEnv(scenario, use_road_distances=True)
    greedy_agent = GreedyAgent()
    greedy_result = greedy_agent.solve(env_greedy)
    greedy_km = greedy_result["total_distance"] / 1000.0
    print(f"   Greedy distance: {greedy_km:.2f} km")
    print(f"   Route: {greedy_result['route']}")

    # --- DL agent ---
    print("\n🔵 Running DL agent ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AttentionModel(d_model=128, n_heads=8, n_encoder_layers=3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)

    dl_agent = DLAgent(model, device=device)
    env_dl = VRPEnv(scenario, use_road_distances=True)
    dl_result = dl_agent.solve(env_dl)
    dl_km = dl_result["total_distance"] / 1000.0
    print(f"   DL distance:     {dl_km:.2f} km")
    print(f"   Route: {dl_result['route']}")

    # --- Comparison ---
    if greedy_km > 0:
        improvement = ((greedy_km - dl_km) / greedy_km) * 100
    else:
        improvement = 0.0

    print(f"\n📈 Single-scenario comparison:")
    print(f"   Greedy:      {greedy_km:.2f} km")
    print(f"   DL Agent:    {dl_km:.2f} km")
    print(f"   Improvement: {improvement:+.1f}%")
    if improvement > 0:
        print(f"   🎉 DL agent found a {improvement:.1f}% shorter route!")
    else:
        print(f"   ℹ️  Greedy was better by {-improvement:.1f}% on this scenario")

    # --- Visualise both ---
    print("\n🎨 Generating delivery maps ...")

    html_greedy = plot_delivery_route(
        G,
        osm_node_ids=scenario.osm_node_ids,
        route=greedy_result["route"],
        node_labels=scenario.node_labels,
        demands=scenario.demands,
        total_distance=greedy_result["total_distance"],
        title="Greedy Agent",
        filename="phase3_greedy.html",
    )

    html_dl = plot_delivery_route(
        G,
        osm_node_ids=scenario.osm_node_ids,
        route=dl_result["route"],
        node_labels=scenario.node_labels,
        demands=scenario.demands,
        total_distance=dl_result["total_distance"],
        title="DL Agent",
        filename="phase3_dl_agent.html",
    )

    return html_greedy, html_dl


# ============================================================
# Step 3: Multi-seed benchmark
# ============================================================

def run_multi_seed_benchmark():
    """Run a 5-seed benchmark and print summary statistics."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = run_benchmark(
        model_path=MODEL_PATH,
        n_seeds=5,
        n_customers=10,
        vehicle_capacity=30.0,
        device=device,
        verbose=True,
    )
    print_benchmark_report(results)
    return results


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Phase 3 — DL Agent for Delivery Routing")
    print("=" * 60)

    # 1. Train (or load cached model)
    train_model(n_epochs=50, batch_size=128, n_customers=20)

    # 2. Single-scenario evaluation + map visualisation
    html_greedy, html_dl = evaluate_on_real_map()

    # 3. Multi-seed benchmark
    print("\n" + "=" * 60)
    print("  Running multi-seed benchmark ...")
    print("=" * 60)
    run_multi_seed_benchmark()

    print("\n" + "=" * 60)
    print("  ✅  Phase 3 complete!")
    print(f"  🟢 Greedy route  → {html_greedy}")
    print(f"  🔵 DL agent route → {html_dl}")
    print("=" * 60)


if __name__ == "__main__":
    main()
