"""
trainer.py — REINFORCE training loop for the Attention Model on CVRP.

Uses greedy-rollout baseline: the advantage for each sampled tour is
(sampled_cost - greedy_cost), which reduces gradient variance.
"""

import os
import time
import torch
import torch.nn as nn
from agents.attention_model import AttentionModel
from environment.scenario import generate_batch_tensors


class REINFORCETrainer:
    """Train AttentionModel with REINFORCE + greedy baseline."""

    def __init__(
        self,
        model: AttentionModel,
        lr: float = 1e-4,
        max_grad_norm: float = 1.0,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.max_grad_norm = max_grad_norm

    def train(
        self,
        n_epochs: int = 100,
        epoch_size: int = 5120,
        batch_size: int = 128,
        n_customers: int = 20,
        vehicle_capacity: float = 50.0,
        save_dir: str = "cache",
        verbose: bool = True,
    ) -> dict:
        """
        Run the full training loop.

        Returns dict with training history.
        """
        os.makedirs(save_dir, exist_ok=True)
        n_batches = max(1, epoch_size // batch_size)

        history = {"epoch": [], "sample_cost": [], "greedy_cost": [], "loss": []}
        best_greedy = float("inf")

        for epoch in range(1, n_epochs + 1):
            epoch_sample_cost = 0.0
            epoch_greedy_cost = 0.0
            epoch_loss = 0.0
            t0 = time.time()

            self.model.train()
            for _ in range(n_batches):
                coords, demands = generate_batch_tensors(
                    batch_size, n_customers, vehicle_capacity, self.device
                )

                # Sampled rollout
                _, log_probs, sample_costs = self.model(
                    coords, demands, greedy=False
                )

                # Greedy baseline
                with torch.no_grad():
                    _, _, greedy_costs = self.model(
                        coords, demands, greedy=True
                    )

                # REINFORCE loss
                advantage = (sample_costs - greedy_costs).detach()
                loss = (advantage * log_probs).mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                epoch_sample_cost += sample_costs.mean().item()
                epoch_greedy_cost += greedy_costs.mean().item()
                epoch_loss += loss.item()

            # Averages
            avg_sample = epoch_sample_cost / n_batches
            avg_greedy = epoch_greedy_cost / n_batches
            avg_loss = epoch_loss / n_batches
            elapsed = time.time() - t0

            history["epoch"].append(epoch)
            history["sample_cost"].append(avg_sample)
            history["greedy_cost"].append(avg_greedy)
            history["loss"].append(avg_loss)

            # Save best
            if avg_greedy < best_greedy:
                best_greedy = avg_greedy
                torch.save(
                    self.model.state_dict(),
                    os.path.join(save_dir, "best_model.pt"),
                )

            if verbose and (epoch % 5 == 0 or epoch == 1):
                print(
                    f"  Epoch {epoch:3d}/{n_epochs} | "
                    f"sample {avg_sample:.4f} | "
                    f"greedy {avg_greedy:.4f} | "
                    f"loss {avg_loss:+.4f} | "
                    f"{elapsed:.1f}s"
                )

        # Save final
        torch.save(
            self.model.state_dict(),
            os.path.join(save_dir, "final_model.pt"),
        )
        if verbose:
            print(f"\n  ✅ Training complete. Best greedy cost: {best_greedy:.4f}")
            print(f"  📦 Models saved to {save_dir}/")

        return history
