use std::path::PathBuf;

use ir_sim::{DistilledGnnPolicy, F_COORD, F_FOCAL, F_NODE, N_ACTIONS, N_COORD_ACTIONS, N_LOCAL};
use serde::Deserialize;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_exported_policy() -> DistilledGnnPolicy {
    let bin_path = workspace_root().join("viewer/assets/best_multidiv_gnn.bin");
    let bytes = std::fs::read(&bin_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", bin_path.display()));
    DistilledGnnPolicy::from_bytes(&bytes).expect("exported IRGN binary must parse cleanly")
}

#[test]
fn exported_gnn_binary_sanity_and_masking() {
    let policy = load_exported_policy();
    let d = policy.dims();
    assert_eq!(d.coord_dim, F_COORD);
    assert_eq!(d.coord_actions, N_COORD_ACTIONS);
    assert_eq!(d.node_dim, F_NODE);
    assert_eq!(d.focal_dim, F_FOCAL);
    assert_eq!(d.local_actions, N_ACTIONS);

    // Deterministic + respects partial coordinator masks
    let cf = vec![0.25_f32; F_COORD];
    let (a1, l1) = policy.act_coordinator(&cf, &[true, true]);
    let (a2, l2) = policy.act_coordinator(&cf, &[true, true]);
    assert_eq!(a1, a2);
    assert_eq!(l1, l2);
    assert!(l1.iter().all(|v| v.is_finite()));

    let (only_0, l0) = policy.act_coordinator(&cf, &[true, false]);
    assert_eq!(only_0, 0);
    assert_eq!(l0[1], -1e9);

    let (only_1, l_only1) = policy.act_coordinator(&cf, &[false, true]);
    assert_eq!(only_1, 1);
    assert_eq!(l_only1[0], -1e9);

    // Deterministic + respects local masks and padded graphs
    let nf = vec![0.1_f32; N_LOCAL * F_NODE];
    let mut adj = vec![0.0_f32; N_LOCAL * N_LOCAL];
    for i in 0..4 {
        adj[i * N_LOCAL + i] = 1.0;
    }
    let ff = vec![0.3_f32; F_FOCAL];
    let (la1, ll1) = policy.act_local(&nf, N_LOCAL, &adj, &ff, &[true, true, false, false, false]);
    let (la2, ll2) = policy.act_local(&nf, N_LOCAL, &adj, &ff, &[true, true, false, false, false]);
    assert_eq!(la1, la2);
    assert_eq!(ll1, ll2);
    assert!(la1 == 0 || la1 == 1);
    assert!(ll1.iter().all(|v| v.is_finite()));
    assert_eq!(ll1[2], -1e9);
    assert_eq!(ll1[3], -1e9);
    assert_eq!(ll1[4], -1e9);
}

#[derive(Deserialize)]
struct CoordCase {
    coord_feats: Vec<f32>,
    coord_mask: Vec<bool>,
    expected_logits: Vec<f32>,
    expected_action: usize,
}

#[derive(Deserialize)]
struct LocalCase {
    num_nodes: usize,
    node_feats: Vec<f32>,
    adj_mask: Vec<f32>,
    focal_feats: Vec<f32>,
    action_mask: Vec<bool>,
    expected_logits: Vec<f32>,
    expected_action: usize,
}

#[derive(Deserialize)]
struct ParityFixture {
    coord_cases: Vec<CoordCase>,
    local_cases: Vec<LocalCase>,
}

#[test]
fn pytorch_parity_fixture_matches_within_1e4() {
    let Ok(fixture_path) = std::env::var("IR_PARITY_FIXTURE") else {
        // Optional external fixture gate; run with IR_PARITY_FIXTURE=/tmp/gnn_parity_fixture.json
        return;
    };
    let raw = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed to read fixture {fixture_path}: {e}"));
    let fixture: ParityFixture =
        serde_json::from_str(&raw).expect("parity fixture JSON must parse");
    let policy = load_exported_policy();

    let mut max_coord_diff = 0.0_f32;
    let mut coord_exact = 0usize;
    for (idx, c) in fixture.coord_cases.iter().enumerate() {
        let (act, logits) = policy.act_coordinator(&c.coord_feats, &c.coord_mask);
        assert_eq!(
            act, c.expected_action,
            "Coordinator case {idx} argmax mismatch: rust={act} torch={}",
            c.expected_action
        );
        coord_exact += 1;
        for (&r, &t) in logits.iter().zip(c.expected_logits.iter()) {
            let diff = (r - t).abs();
            if diff > max_coord_diff {
                max_coord_diff = diff;
            }
            assert!(
                diff < 1e-4,
                "Coordinator case {idx} logit diff {diff:.3e} >= 1e-4 (rust={r}, torch={t})"
            );
        }
    }

    let mut max_local_diff = 0.0_f32;
    let mut local_exact = 0usize;
    for (idx, c) in fixture.local_cases.iter().enumerate() {
        let (act, logits) = policy.act_local(
            &c.node_feats,
            c.num_nodes,
            &c.adj_mask,
            &c.focal_feats,
            &c.action_mask,
        );
        assert_eq!(
            act, c.expected_action,
            "Local GNN case {idx} argmax mismatch: rust={act} torch={}",
            c.expected_action
        );
        local_exact += 1;
        for (&r, &t) in logits.iter().zip(c.expected_logits.iter()) {
            let diff = (r - t).abs();
            if diff > max_local_diff {
                max_local_diff = diff;
            }
            assert!(
                diff < 1e-4,
                "Local GNN case {idx} logit diff {diff:.3e} >= 1e-4 (rust={r}, torch={t})"
            );
        }
    }

    println!(
        "[PyTorch vs Rust Parity] Coord: {}/{} exact (max |diff| = {:.3e}) | Local GNN: {}/{} exact (max |diff| = {:.3e})",
        coord_exact,
        fixture.coord_cases.len(),
        max_coord_diff,
        local_exact,
        fixture.local_cases.len(),
        max_local_diff,
    );
}
