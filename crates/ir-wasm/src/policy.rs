//! Live browser policy dispatchers matching `rl/eval_multidiv_final.py` 1-to-1.

use ir_sim::{DistilledGnnPolicy, DivisionObservation, DivisionRlEnv, N_LOCAL};

/// Live dispatch policy selectable in the browser Web Worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LivePolicy {
    Fcfs,
    HeuristicPriority,
    HeuristicStaticReroute,
    DistilledGnnFast,
    DistilledGnnRollout,
}

impl LivePolicy {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fcfs" => Ok(Self::Fcfs),
            "heuristic" | "heuristic_priority" | "heur" => Ok(Self::HeuristicPriority),
            "static_reroute" | "heuristic_static_reroute" | "statr" => {
                Ok(Self::HeuristicStaticReroute)
            }
            "gnn_fast" | "distilled_gnn_fast" | "gnn" => Ok(Self::DistilledGnnFast),
            "gnn_rollout" | "distilled_gnn_rollout" | "rollout" => Ok(Self::DistilledGnnRollout),
            other => Err(format!(
                "unknown policy `{other}` (expected fcfs, heuristic, static_reroute, gnn_fast, gnn_rollout)"
            )),
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Fcfs => "FCFS",
            Self::HeuristicPriority => "Heuristic-Priority",
            Self::HeuristicStaticReroute => "Heuristic-StaticReroute",
            Self::DistilledGnnFast => "Distilled GNN (Fast)",
            Self::DistilledGnnRollout => "Distilled GNN + Rollout",
        }
    }
}

/// Selects the next legal action for `obs`, optionally running 30-min counterfactual rollout
/// verification when `policy == LivePolicy::DistilledGnnRollout`.
///
/// Returns `(action, was_vetoed)`.
pub fn select_action(
    policy: LivePolicy,
    obs: &DivisionObservation,
    env: &DivisionRlEnv,
    gnn: Option<&DistilledGnnPolicy>,
) -> (usize, bool) {
    match policy {
        LivePolicy::Fcfs => (fcfs_action(obs), false),
        LivePolicy::HeuristicPriority => (heuristic_priority_action(obs), false),
        LivePolicy::HeuristicStaticReroute => (heuristic_static_reroute_action(obs), false),
        LivePolicy::DistilledGnnFast => {
            let Some(model) = gnn else {
                return (heuristic_static_reroute_action(obs), false);
            };
            (gnn_action(model, obs), false)
        }
        LivePolicy::DistilledGnnRollout => {
            let Some(model) = gnn else {
                return (heuristic_static_reroute_action(obs), false);
            };
            let gnn_act = gnn_action(model, obs);

            // Level-1 Coordinator 30-min counterfactual rollout when both Chord (0) and Main (1) are legal
            if obs.decision_level == 1 && obs.coord_mask[0] && obs.coord_mask[1] {
                let (pwd_main, pwd_chord) = env.rollout_pair_pwd(1, 0, 1_800.0);
                if pwd_main < pwd_chord {
                    return (1, false);
                } else if pwd_chord < pwd_main {
                    return (0, false);
                }
                return (gnn_act, false);
            }

            // Level-2 density-gated RouteLoop counterfactual rollout verification (0.0 s margin)
            let ff = &obs.focal_feats;
            let m = &obs.local_mask;
            let is_loop_ctx = ff[17] < 0.25;
            let density_risk = ff[12] > 0.30 || (ff[10] > 0.0 && ff[10] < 0.35);
            if obs.decision_level == 2
                && is_loop_ctx
                && m[0]
                && m[1]
                && gnn_act == 1
                && density_risk
            {
                let (pwd_loop, pwd_main) = env.rollout_pair_pwd(1, 0, 1_800.0);
                if pwd_loop >= pwd_main {
                    return (0, true);
                }
            }
            (gnn_act, false)
        }
    }
}

fn fcfs_action(obs: &DivisionObservation) -> usize {
    if obs.decision_level == 1 {
        return if obs.coord_mask[0] { 0 } else { 1 };
    }
    let m = &obs.local_mask;
    if m[0] {
        0
    } else if m[3] {
        3
    } else if m[1] {
        1
    } else if m[4] {
        4
    } else {
        2
    }
}

fn heuristic_local_action(obs: &DivisionObservation) -> usize {
    let ff = &obs.focal_feats;
    let m = &obs.local_mask;
    // SL Token / Converging Merge masks ([true, false, true, false, false]): default to Clear (0)
    if m[0] && m[2] && !m[1] && !m[3] {
        return 0;
    }
    if m[0] && m[1] {
        if ff[4] > ff[0] + 0.05 && ff[3] < 0.45 {
            1
        } else {
            0
        }
    } else if m[3] && m[4] {
        if ff[4] > ff[0] + 0.05 && ff[3] < 0.25 && ff[6] < 0.60 {
            4
        } else {
            3
        }
    } else {
        m.iter().position(|&b| b).unwrap_or(0)
    }
}

fn heuristic_priority_action(obs: &DivisionObservation) -> usize {
    if obs.decision_level == 1 {
        return if obs.coord_mask[0] { 0 } else { 1 };
    }
    heuristic_local_action(obs)
}

fn heuristic_static_reroute_action(obs: &DivisionObservation) -> usize {
    if obs.decision_level == 1 {
        let cf = &obs.coord_feats;
        let cm = &obs.coord_mask;
        return if cf[4] > 0.5 && cf[12] <= 0.5 && cm[1] {
            1
        } else if cm[0] {
            0
        } else {
            1
        };
    }
    heuristic_local_action(obs)
}

fn gnn_action(model: &DistilledGnnPolicy, obs: &DivisionObservation) -> usize {
    if obs.decision_level == 1 {
        let (act, _) = model.act_coordinator(&obs.coord_feats, &obs.coord_mask);
        return act;
    }
    let mut node_flat = Vec::with_capacity(N_LOCAL * obs.node_feats[0].len());
    for row in &obs.node_feats {
        node_flat.extend_from_slice(row);
    }
    let mut adj_flat = Vec::with_capacity(N_LOCAL * N_LOCAL);
    for row in &obs.adj_mask {
        adj_flat.extend_from_slice(row);
    }
    let (act, _) = model.act_local(
        &node_flat,
        N_LOCAL,
        &adj_flat,
        &obs.focal_feats,
        &obs.local_mask,
    );
    act
}
