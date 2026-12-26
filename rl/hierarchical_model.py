"""Two-Level Hierarchical GNN + RL Architecture for Howrah Division Dispatching."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from model import LocalGnnActorCritic


class CoordinatorPolicy(nn.Module):
    """Level 1 Division Coordinator: routes reroutable Express/Freight via Chord (0) or Main (1)."""

    def __init__(self, coord_dim: int = 20, hidden_dim: int = 64, action_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(coord_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.actor_head = nn.Linear(hidden_dim + coord_dim, action_dim)
        self.critic_head = nn.Linear(hidden_dim + coord_dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.05)

    def encode(self, coord_feats: torch.Tensor) -> torch.Tensor:
        return self.net(coord_feats)

    def forward(
        self, coord_feats: torch.Tensor, coord_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(coord_feats)
        hf = torch.cat([h, coord_feats], dim=-1)
        logits = self.actor_head(hf)
        masked_logits = torch.where(
            coord_mask.bool(), logits, torch.full_like(logits, -1e9)
        )
        value = self.critic_head(hf).squeeze(-1)
        return masked_logits, value

    def get_action_and_value(
        self,
        coord_feats: torch.Tensor,
        coord_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        masked_logits, value = self.forward(coord_feats, coord_mask)
        dist = Categorical(logits=masked_logits)
        if action is None:
            action = masked_logits.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


class HierarchicalDivisionAgent(nn.Module):
    """Combines Level 1 CoordinatorPolicy + Level 2 parameter-shared LocalGnnActorCritic."""

    def __init__(
        self,
        coord_dim: int = 20,
        node_dim: int = 16,
        focal_dim: int = 18,
    ) -> None:
        super().__init__()
        self.coordinator = CoordinatorPolicy(coord_dim=coord_dim, hidden_dim=64, action_dim=2)
        self.local_gnn = LocalGnnActorCritic(
            node_dim=node_dim, focal_dim=focal_dim, action_dim=5
        )

    def load_state_dict_compat(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Loads a checkpoint cleanly even when focal_dim expanded (e.g., 12 -> 18) by zero-padding new input columns."""
        cur = self.state_dict()
        adapted = {}
        for k, v in state_dict.items():
            if (
                k in cur
                and cur[k].shape != v.shape
                and v.ndim == 2
                and cur[k].shape[0] == v.shape[0]
                and cur[k].shape[1] > v.shape[1]
            ):
                padded = torch.zeros_like(cur[k])
                padded[:, : v.shape[1]] = v
                adapted[k] = padded
            else:
                adapted[k] = v
        self.load_state_dict(adapted)

    @torch.no_grad()
    def act_batch(self, obs: dict, device: torch.device, deterministic: bool = True):
        """Dispatches each env in batch to Level 1 Coordinator or Level 2 Local GNN."""
        levels = obs["decision_level"]
        n = levels.shape[0]
        acts = torch.zeros(n, dtype=torch.long, device=device)

        is_coord = torch.as_tensor(levels == 1, dtype=torch.bool, device=device)
        if is_coord.any():
            cf = torch.as_tensor(obs["coord_feats"], dtype=torch.float32, device=device)[is_coord]
            cm = torch.as_tensor(obs["coord_mask"], dtype=torch.bool, device=device)[is_coord]
            c_acts, _, _, _ = self.coordinator.get_action_and_value(
                cf, cm, deterministic=deterministic
            )
            acts[is_coord] = c_acts

        is_local = ~is_coord
        if is_local.any():
            nf = torch.as_tensor(obs["node_feats"], dtype=torch.float32, device=device)[is_local]
            am = torch.as_tensor(obs["adj_mask"], dtype=torch.float32, device=device)[is_local]
            ff = torch.as_tensor(obs["focal_feats"], dtype=torch.float32, device=device)[is_local]
            mk = torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device)[is_local]
            l_acts, _, _, _ = self.local_gnn.get_action_and_value(
                nf, am, ff, mk, deterministic=deterministic
            )
            acts[is_local] = l_acts

        return acts.cpu().numpy().astype("int64")
