"""
train.py — CLI entry point for training the attention model.

Usage:
    python -m training.train [--epochs 100] [--batch 128] [--customers 20]
"""

import argparse
import torch
from agents.attention_model import AttentionModel
from training.trainer import REINFORCETrainer


def main():
    parser = argparse.ArgumentParser(description="Train attention model for CVRP")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epoch-size", type=int, default=5120)
    parser.add_argument("--customers", type=int, default=20)
    parser.add_argument("--capacity", type=float, default=50.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--save-dir", type=str, default="cache")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = AttentionModel(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_layers,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    trainer = REINFORCETrainer(model, lr=args.lr, device=device)
    trainer.train(
        n_epochs=args.epochs,
        epoch_size=args.epoch_size,
        batch_size=args.batch,
        n_customers=args.customers,
        vehicle_capacity=args.capacity,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
