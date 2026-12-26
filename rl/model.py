"""Masked PPO + Local GNN Actor-Critic for event-driven railway junction dispatching."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ResidualGraphAttentionLayer(nn.Module):
    """Lightweight batched Graph Attention / Message-Passing block over dense [B, N, D]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.w_self = nn.Linear(dim, dim)
        self.w_neigh = nn.Linear(dim, dim)
        self.attn_src = nn.Linear(dim, 1, bias=False)
        self.attn_dst = nn.Linear(dim, 1, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, adj_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D], adj_mask: [B, N, N] (1.0 for valid edges incl. self-loops, 0.0 else)
        h_self = self.w_self(x)
        h_neigh = self.w_neigh(x)

        e_src = self.attn_src(h_neigh)  # [B, N, 1]
        e_dst = self.attn_dst(h_neigh).transpose(1, 2)  # [B, 1, N]
        e = F.leaky_relu(e_src + e_dst, negative_slope=0.2)  # [B, N, N]

        # Mask non-edges to -1e9; keep isolated padded nodes safe via self-attention fallback
        has_edge = adj_mask > 0.5
        eye = torch.eye(x.size(1), device=x.device, dtype=torch.bool).unsqueeze(0)
        safe_mask = has_edge | eye
        e_masked = torch.where(safe_mask, e, torch.full_like(e, -1e9))
        alpha = torch.softmax(e_masked, dim=-1)
        alpha = alpha * has_edge.to(alpha.dtype)  # zero out padded rows cleanly

        agg = torch.bmm(alpha, h_neigh)
        return self.norm(x + F.silu(h_self + agg))


class LocalGnnActorCritic(nn.Module):
    """Parameter-shared Local GNN Actor-Critic with strict EI action masking."""

    def __init__(
        self,
        node_dim: int = 16,
        focal_dim: int = 18,
        action_dim: int = 5,
        gnn_dim: int = 64,
        mlp_dim: int = 128,
    ) -> None:
        super().__init__()
        self.node_in = nn.Sequential(
            nn.Linear(node_dim, gnn_dim),
            nn.LayerNorm(gnn_dim),
            nn.SiLU(),
        )
        self.gnn1 = ResidualGraphAttentionLayer(gnn_dim)
        self.gnn2 = ResidualGraphAttentionLayer(gnn_dim)

        trunk_in = gnn_dim * 2 + focal_dim
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
        )
        self.actor_head = nn.Linear(mlp_dim + focal_dim, action_dim)
        self.critic_head = nn.Linear(mlp_dim + focal_dim, 1)

        # Orthogonal initialization (standard PPO best practice)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def load_state_dict_compat(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Loads a state_dict, zero-padding new focal feature columns if focal_dim expanded (e.g. 12 -> 18)."""
        cur = self.state_dict()
        adapted = {}
        for k, v in state_dict.items():
            if k in cur and cur[k].shape != v.shape and v.ndim == 2 and cur[k].shape[0] == v.shape[0] and cur[k].shape[1] > v.shape[1]:
                padded = torch.zeros_like(cur[k])
                padded[:, : v.shape[1]] = v
                adapted[k] = padded
            else:
                adapted[k] = v
        self.load_state_dict(adapted)

    def encode(
        self,
        node_feats: torch.Tensor,
        adj_mask: torch.Tensor,
        focal_feats: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_in(node_feats)
        h = self.gnn1(h, adj_mask)
        h = self.gnn2(h, adj_mask)

        # Node 0 is always the focal junction's entry/Home circuit
        focal_node = h[:, 0, :]
        # Mean-pool over valid (non-padded) local nodes
        valid_nodes = (adj_mask.diagonal(dim1=1, dim2=2) > 0.5).to(h.dtype).unsqueeze(-1)
        pool = (h * valid_nodes).sum(dim=1) / valid_nodes.sum(dim=1).clamp(min=1.0)

        z = torch.cat([focal_node, pool, focal_feats], dim=-1)
        return self.trunk(z)

    def forward(
        self,
        node_feats: torch.Tensor,
        adj_mask: torch.Tensor,
        focal_feats: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(node_feats, adj_mask, focal_feats)
        zf = torch.cat([z, focal_feats], dim=-1)
        logits = self.actor_head(zf)
        masked_logits = torch.where(
            action_mask.bool(), logits, torch.full_like(logits, -1e9)
        )
        value = self.critic_head(zf).squeeze(-1)
        return masked_logits, value

    def get_action_and_value(
        self,
        node_feats: torch.Tensor,
        adj_mask: torch.Tensor,
        focal_feats: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        masked_logits, value = self.forward(node_feats, adj_mask, focal_feats, action_mask)
        dist = Categorical(logits=masked_logits)
        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value
