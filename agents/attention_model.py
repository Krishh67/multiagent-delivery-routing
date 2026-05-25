"""
attention_model.py — Attention-based encoder-decoder for Capacitated VRP.

Architecture (simplified Kool et al. 2019):
  Encoder : node features -> embeddings via multi-head self-attention
  Decoder : auto-regressively selects next node via pointer attention
  Training: REINFORCE with greedy-rollout baseline
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================================================================
# Encoder components
# ===================================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, q, k, v, mask=None):
        B, N, _ = q.shape
        Q = self.W_q(q).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, N, -1)
        return self.W_o(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        h = self.norm1(x + self.self_attn(x, x, x))
        h = self.norm2(h + self.ff(h))
        return h


# ===================================================================
# Full Attention Model
# ===================================================================

class AttentionModel(nn.Module):
    """
    Attention Model for Capacitated VRP.

    Input features per node: [x, y, demand/capacity].
    Output: auto-regressive tour with log-probabilities.
    """

    def __init__(
        self,
        n_features: int = 3,
        d_model: int = 128,
        n_heads: int = 8,
        n_encoder_layers: int = 3,
        tanh_clipping: float = 10.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.tanh_clipping = tanh_clipping

        # --- Encoder ---
        self.input_embed = nn.Linear(n_features, d_model)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads) for _ in range(n_encoder_layers)]
        )

        # --- Decoder ---
        self.project_fixed = nn.Linear(d_model, d_model, bias=False)
        self.project_step = nn.Linear(d_model + 1, d_model, bias=False)
        self.project_query = nn.Linear(d_model, d_model, bias=False)
        self.project_key = nn.Linear(d_model, d_model, bias=False)

    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, 3) -> embeddings: (B, N, d_model)"""
        h = self.input_embed(x)
        for layer in self.encoder_layers:
            h = layer(h)
        return h

    # ------------------------------------------------------------------
    def forward(self, coords, demands, greedy=False):
        """
        Solve a batch of CVRP instances.

        Parameters
        ----------
        coords  : (B, N, 2) — node coordinates (depot at index 0)
        demands : (B, N)    — demand normalised by capacity (depot = 0)
        greedy  : bool      — argmax vs. sampling

        Returns
        -------
        actions    : (B, T)  — tour node indices
        log_prob   : (B,)    — total log-probability of sampled tour
        total_cost : (B,)    — total Euclidean tour distance
        """
        B, N, _ = coords.shape
        device = coords.device

        # Build features [x, y, demand]
        features = torch.cat([coords, demands.unsqueeze(-1)], dim=-1)
        embeddings = self.encode(features)  # (B, N, d)

        graph_emb = embeddings.mean(dim=1)               # (B, d)
        fixed_ctx = self.project_fixed(graph_emb)         # (B, d)
        keys = self.project_key(embeddings)               # (B, N, d)

        # --- Decoding state ---
        current = torch.zeros(B, dtype=torch.long, device=device)
        visited = torch.zeros(B, N, dtype=torch.bool, device=device)
        capacity = torch.ones(B, device=device)
        live_demands = demands.clone()

        actions_list = []
        total_log_prob = torch.zeros(B, device=device)
        prev_pos = coords[:, 0]            # (B, 2) — depot
        total_cost = torch.zeros(B, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(N * 2):
            if done.all():
                break

            # Context vector
            cur_emb = embeddings[torch.arange(B, device=device), current]
            ctx_input = torch.cat([cur_emb, capacity.unsqueeze(-1)], dim=-1)
            step_ctx = self.project_step(ctx_input)
            query = self.project_query(fixed_ctx + step_ctx).unsqueeze(1)  # (B,1,d)

            logits = torch.bmm(query, keys.transpose(1, 2)).squeeze(1)    # (B, N)
            logits = logits / math.sqrt(self.d_model)
            logits = self.tanh_clipping * torch.tanh(logits)

            # --- Masking ---
            mask = visited.clone()
            exceed = live_demands > capacity.unsqueeze(-1) + 1e-6
            mask[:, 1:] = mask[:, 1:] | exceed[:, 1:]

            at_depot = current == 0
            has_feasible = (~mask[:, 1:]).any(dim=1)
            mask[:, 0] = at_depot & has_feasible

            all_masked = mask.all(dim=1)
            mask[all_masked, 0] = False

            mask[done] = True
            mask[done, 0] = False

            logits[mask] = float("-inf")
            probs = F.softmax(logits, dim=-1)

            if greedy:
                action = probs.argmax(dim=-1)
            else:
                action = torch.multinomial(probs, 1).squeeze(-1)

            lp = torch.log(probs[torch.arange(B, device=device), action] + 1e-8)
            total_log_prob = total_log_prob + lp * (~done).float()
            actions_list.append(action)

            # --- Update cost ---
            new_pos = coords[torch.arange(B, device=device), action]
            total_cost = total_cost + (new_pos - prev_pos).norm(dim=-1) * (~done).float()
            prev_pos = new_pos

            # --- Update state ---
            is_customer = action != 0
            idx = torch.arange(B, device=device)
            visited[idx, action] = visited[idx, action] | is_customer
            capacity = capacity - live_demands[idx, action]
            live_demands[idx, action] = 0.0
            capacity[action == 0] = 1.0
            current = action

            # --- Done check ---
            newly_done = visited[:, 1:].all(dim=1) & (~done)
            if newly_done.any():
                depot_pos = coords[:, 0]
                total_cost = total_cost + (prev_pos - depot_pos).norm(dim=-1) * newly_done.float()
                done = done | newly_done

        actions = torch.stack(actions_list, dim=1)
        return actions, total_log_prob, total_cost
