"""Export trained HierarchicalDivisionAgent actor weights to a flat little-endian binary for Rust/WASM."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rl"))

from hierarchical_model import HierarchicalDivisionAgent

MAGIC = b"IRGN"
FORMAT_VERSION = 1

DEFAULT_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
DEFAULT_OUT = ROOT / "viewer" / "assets" / "best_multidiv_gnn.bin"


def tensor_keys() -> list[str]:
    keys = [
        "coordinator.net.0.weight",
        "coordinator.net.0.bias",
        "coordinator.net.1.weight",
        "coordinator.net.1.bias",
        "coordinator.net.3.weight",
        "coordinator.net.3.bias",
        "coordinator.net.4.weight",
        "coordinator.net.4.bias",
        "coordinator.actor_head.weight",
        "coordinator.actor_head.bias",
        "local_gnn.node_in.0.weight",
        "local_gnn.node_in.0.bias",
        "local_gnn.node_in.1.weight",
        "local_gnn.node_in.1.bias",
    ]
    for layer in ("gnn1", "gnn2"):
        keys.extend(
            [
                f"local_gnn.{layer}.w_self.weight",
                f"local_gnn.{layer}.w_self.bias",
                f"local_gnn.{layer}.w_neigh.weight",
                f"local_gnn.{layer}.w_neigh.bias",
                f"local_gnn.{layer}.attn_src.weight",
                f"local_gnn.{layer}.attn_dst.weight",
                f"local_gnn.{layer}.norm.weight",
                f"local_gnn.{layer}.norm.bias",
            ]
        )
    keys.extend(
        [
            "local_gnn.trunk.0.weight",
            "local_gnn.trunk.0.bias",
            "local_gnn.trunk.1.weight",
            "local_gnn.trunk.1.bias",
            "local_gnn.trunk.3.weight",
            "local_gnn.trunk.3.bias",
            "local_gnn.trunk.4.weight",
            "local_gnn.trunk.4.bias",
            "local_gnn.actor_head.weight",
            "local_gnn.actor_head.bias",
        ]
    )
    return keys


def infer_dims(sd: dict[str, torch.Tensor]) -> dict[str, int]:
    coord_hidden, coord_dim = map(int, sd["coordinator.net.0.weight"].shape)
    coord_actions, coord_actor_in = map(int, sd["coordinator.actor_head.weight"].shape)
    assert coord_actor_in == coord_hidden + coord_dim, (
        f"Unexpected coordinator.actor_head in_dim {coord_actor_in} != {coord_hidden + coord_dim}"
    )
    gnn_dim, node_dim = map(int, sd["local_gnn.node_in.0.weight"].shape)
    mlp_dim, trunk_in = map(int, sd["local_gnn.trunk.0.weight"].shape)
    focal_dim = trunk_in - 2 * gnn_dim
    assert focal_dim > 0, f"Invalid inferred focal_dim {focal_dim}"
    local_actions, local_actor_in = map(int, sd["local_gnn.actor_head.weight"].shape)
    assert local_actor_in == mlp_dim + focal_dim, (
        f"Unexpected local_gnn.actor_head in_dim {local_actor_in} != {mlp_dim + focal_dim}"
    )
    return {
        "coord_dim": coord_dim,
        "coord_hidden": coord_hidden,
        "coord_actions": coord_actions,
        "node_dim": node_dim,
        "focal_dim": focal_dim,
        "gnn_dim": gnn_dim,
        "mlp_dim": mlp_dim,
        "local_actions": local_actions,
    }


def export_weights(ckpt_path: Path, out_path: Path) -> tuple[dict[str, int], dict[str, torch.Tensor]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd: dict[str, torch.Tensor] = ckpt["agent_state_dict"]
    dims = infer_dims(sd)

    header = MAGIC + struct.pack(
        "<9I",
        FORMAT_VERSION,
        dims["coord_dim"],
        dims["coord_hidden"],
        dims["coord_actions"],
        dims["node_dim"],
        dims["focal_dim"],
        dims["gnn_dim"],
        dims["mlp_dim"],
        dims["local_actions"],
    )

    chunks = [header]
    total_floats = 0
    for k in tensor_keys():
        if k not in sd:
            raise KeyError(f"Missing expected weight tensor: {k}")
        arr = sd[k].detach().cpu().contiguous().numpy().astype("<f4", copy=False)
        chunks.append(arr.tobytes())
        total_floats += arr.size

    blob = b"".join(chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    sha256 = hashlib.sha256(blob).hexdigest()
    print(f"Exported: {out_path}")
    print(f"  Size   : {len(blob):,} bytes ({len(blob) / 1024.0:.2f} KiB, {total_floats:,} f32 params)")
    print(f"  SHA256 : {sha256}")
    print(f"  Dims   : {dims}")
    return dims, sd


@torch.no_grad()
def dump_parity_fixture(
    dims: dict[str, int],
    sd: dict[str, torch.Tensor],
    fixture_path: Path,
    num_cases: int = 16,
) -> None:
    agent = HierarchicalDivisionAgent(
        coord_dim=dims["coord_dim"],
        node_dim=dims["node_dim"],
        focal_dim=dims["focal_dim"],
    )
    agent.load_state_dict(sd)
    agent.eval()

    rng = np.random.default_rng(20261227)
    n_nodes = 16

    coord_cases = []
    local_cases = []

    coord_masks = [
        [True, True],
        [True, False],
        [False, True],
        [True, True],
    ]
    local_masks = [
        [True, True, False, False, False],
        [True, False, True, False, False],
        [False, False, False, True, True],
        [True, True, True, True, True],
        [True, False, False, False, False],
        [False, False, False, True, False],
    ]

    for i in range(num_cases):
        # Coordinator case
        if i == 0:
            cf = np.zeros(dims["coord_dim"], dtype=np.float32)
        elif i == 1:
            cf = np.ones(dims["coord_dim"], dtype=np.float32) * 0.75
            cf[4] = 1.0  # Chord hard outage
            cf[12] = 0.0
        else:
            cf = rng.normal(0.0, 1.2, size=(dims["coord_dim"],)).astype(np.float32)
        cm = coord_masks[i % len(coord_masks)]
        cf_t = torch.from_numpy(cf).unsqueeze(0)
        cm_t = torch.tensor([cm], dtype=torch.bool)
        c_logits, _ = agent.coordinator(cf_t, cm_t)
        c_logits_np = c_logits.squeeze(0).numpy().astype(np.float32)
        c_act = int(np.argmax(c_logits_np))
        coord_cases.append(
            {
                "coord_feats": [float(x) for x in cf],
                "coord_mask": cm,
                "expected_logits": [float(x) for x in c_logits_np],
                "expected_action": c_act,
            }
        )

        # Local GNN case (including padded nodes and sparse/dense adjacency)
        valid_count = 1 if i == 0 else (n_nodes if i == 1 else int(rng.integers(3, n_nodes + 1)))
        nf = np.zeros((n_nodes, dims["node_dim"]), dtype=np.float32)
        nf[:valid_count] = rng.normal(0.0, 1.0, size=(valid_count, dims["node_dim"])).astype(
            np.float32
        )
        adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        for u in range(valid_count):
            adj[u, u] = 1.0
            if u + 1 < valid_count:
                adj[u, u + 1] = 1.0
                adj[u + 1, u] = 1.0
            if i % 3 == 0 and u + 2 < valid_count:
                adj[u, u + 2] = 1.0
                adj[u + 2, u] = 1.0
        if i == 2:
            # Edge case: completely zeroed adjacency (all padded)
            adj.fill(0.0)
        ff = rng.normal(0.0, 1.0, size=(dims["focal_dim"],)).astype(np.float32)
        lm = local_masks[i % len(local_masks)]

        nf_t = torch.from_numpy(nf).unsqueeze(0)
        adj_t = torch.from_numpy(adj).unsqueeze(0)
        ff_t = torch.from_numpy(ff).unsqueeze(0)
        lm_t = torch.tensor([lm], dtype=torch.bool)
        l_logits, _ = agent.local_gnn(nf_t, adj_t, ff_t, lm_t)
        l_logits_np = l_logits.squeeze(0).numpy().astype(np.float32)
        l_act = int(np.argmax(l_logits_np))
        local_cases.append(
            {
                "num_nodes": n_nodes,
                "node_feats": [float(x) for x in nf.reshape(-1)],
                "adj_mask": [float(x) for x in adj.reshape(-1)],
                "focal_feats": [float(x) for x in ff],
                "action_mask": lm,
                "expected_logits": [float(x) for x in l_logits_np],
                "expected_action": l_act,
            }
        )

    fixture = {
        "dims": dims,
        "coord_cases": coord_cases,
        "local_cases": local_cases,
    }
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(
        f"Dumped parity fixture: {fixture_path} "
        f"({len(coord_cases)} coordinator + {len(local_cases)} local cases)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export distilled GNN weights to flat binary.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Input .pt checkpoint path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output .bin weights path")
    parser.add_argument(
        "--dump-parity-fixture",
        type=Path,
        default=None,
        help="Optional path to dump 16-case PyTorch parity JSON fixture",
    )
    args = parser.parse_args()

    dims, sd = export_weights(args.ckpt, args.out)
    if args.dump_parity_fixture is not None:
        dump_parity_fixture(dims, sd, args.dump_parity_fixture)


if __name__ == "__main__":
    main()
