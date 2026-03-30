"""
benchmarker.py — Evaluation module for comparing VRP agents.

Runs multiple scenarios (seeds) and aggregates statistics to give a
reliable comparison between agents (e.g. Greedy vs. DL).
"""

import os
import time
import numpy as np
from typing import Dict, List

import torch

from routing.map_loader import load_graph
from environment.scenario import generate_navi_mumbai_scenario
from environment.vrp_env import VRPEnv
from agents.greedy_agent import GreedyAgent
from agents.dl_agent import DLAgent
from agents.attention_model import AttentionModel


# ---------------------------------------------------------------------------
# Core benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(
    model_path: str,
    n_seeds: int = 5,
    n_customers: int = 10,
    vehicle_capacity: float = 30.0,
    device: str = "cpu",
    verbose: bool = True,
) -> Dict:
    """
    Run a multi-seed benchmark comparing Greedy vs. DL agent.

    Parameters
    ----------
    model_path : str
        Path to the saved AttentionModel state-dict (.pt file).
    n_seeds : int
        Number of independent scenarios (random seeds) to evaluate.
    n_customers : int
        Customers per scenario.
    vehicle_capacity : float
        Vehicle capacity.
    device : str
        Torch device ('cpu' or 'cuda').
    verbose : bool
        Print per-seed results.

    Returns
    -------
    dict with keys:
        seeds            list of seeds used
        greedy_km        list of greedy distances (km) per seed
        dl_km            list of DL distances (km) per seed
        improvements_pct list of % improvements (DL vs Greedy) per seed
        avg_greedy_km    float
        avg_dl_km        float
        avg_improvement  float
        win_rate         float  (fraction of seeds where DL < Greedy)
    """
    # Load graph once
    if verbose:
        print(f"\n{'─'*60}")
        print(f"  Benchmark: {n_seeds} scenarios | {n_customers} customers")
        print(f"{'─'*60}")
    G = load_graph(place="Navi Mumbai, India", network_type="drive")

    # Load DL model once
    model = AttentionModel(d_model=128, n_heads=8, n_encoder_layers=3)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    dl_agent = DLAgent(model, device=device)

    greedy_agent = GreedyAgent()

    seeds = list(range(n_seeds))
    greedy_km_list = []
    dl_km_list = []
    improvements = []

    for seed in seeds:
        t0 = time.time()

        # Generate scenario
        scenario = generate_navi_mumbai_scenario(
            G,
            n_customers=n_customers,
            vehicle_capacity=vehicle_capacity,
            seed=seed,
        )

        # Greedy solve
        env_g = VRPEnv(scenario, use_road_distances=True)
        g_result = greedy_agent.solve(env_g)
        g_km = g_result["total_distance"] / 1000.0

        # DL solve
        env_dl = VRPEnv(scenario, use_road_distances=True)
        dl_result = dl_agent.solve(env_dl)
        d_km = dl_result["total_distance"] / 1000.0

        # Improvement
        if g_km > 0:
            imp = ((g_km - d_km) / g_km) * 100.0
        else:
            imp = 0.0

        greedy_km_list.append(g_km)
        dl_km_list.append(d_km)
        improvements.append(imp)

        elapsed = time.time() - t0
        if verbose:
            marker = "🟢" if imp > 0 else "🔴"
            print(
                f"  Seed {seed:2d}: "
                f"Greedy {g_km:6.2f} km | "
                f"DL {d_km:6.2f} km | "
                f"{marker} {imp:+.1f}%  ({elapsed:.1f}s)"
            )

    avg_g = float(np.mean(greedy_km_list))
    avg_dl = float(np.mean(dl_km_list))
    avg_imp = float(np.mean(improvements))
    win_rate = float(np.mean([x > 0 for x in improvements]))

    return {
        "seeds": seeds,
        "greedy_km": greedy_km_list,
        "dl_km": dl_km_list,
        "improvements_pct": improvements,
        "avg_greedy_km": avg_g,
        "avg_dl_km": avg_dl,
        "avg_improvement": avg_imp,
        "win_rate": win_rate,
    }


# ---------------------------------------------------------------------------
# Pretty-print report
# ---------------------------------------------------------------------------

def print_benchmark_report(results: Dict) -> None:
    """Print a formatted summary of benchmark results."""
    n = len(results["seeds"])
    avg_g = results["avg_greedy_km"]
    avg_dl = results["avg_dl_km"]
    avg_imp = results["avg_improvement"]
    win_rate = results["win_rate"] * 100

    print(f"\n{'═'*60}")
    print(f"  📊 Benchmark Summary ({n} scenarios)")
    print(f"{'─'*60}")
    print(f"  {'Metric':<28}  {'Greedy':>10}  {'DL Agent':>10}")
    print(f"  {'─'*28}  {'─'*10}  {'─'*10}")
    print(f"  {'Avg distance (km)':<28}  {avg_g:>10.2f}  {avg_dl:>10.2f}")

    best_seed_idx = int(np.argmax(results["improvements_pct"]))
    worst_seed_idx = int(np.argmin(results["improvements_pct"]))
    print(
        f"  {'Best improvement':<28}  "
        f"{'seed ' + str(results['seeds'][best_seed_idx]):>10}  "
        f"{results['improvements_pct'][best_seed_idx]:>+9.1f}%"
    )
    print(
        f"  {'Worst improvement':<28}  "
        f"{'seed ' + str(results['seeds'][worst_seed_idx]):>10}  "
        f"{results['improvements_pct'][worst_seed_idx]:>+9.1f}%"
    )
    print(f"{'─'*60}")
    print(f"  Avg improvement : {avg_imp:+.1f}%")
    print(f"  DL win rate     : {win_rate:.0f}% of scenarios")

    if avg_imp > 0:
        print(f"\n  🎉 DL agent finds {avg_imp:.1f}% shorter routes on average!")
    else:
        print(f"\n  ℹ️  Greedy is currently better by {-avg_imp:.1f}%. More training may help.")
    print(f"{'═'*60}")
