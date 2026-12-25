use std::collections::{HashMap, HashSet};

use ir_core::{CircuitId, MultiBlockTrain, TrackGraph};
use ir_interlocking::{DispatchAction, InterlockingState, RouteId, SignalId};

use crate::timetable::{CorridorDirection, TrainPriority};

/// Configuration for the deterministic FCFS / Priority-aware dispatcher.
#[derive(Debug, Clone, Copy)]
pub struct DispatcherConfig {
    /// Look-ahead signals ahead of each active train to clear (enables Green/DoubleYellow cascading).
    pub lookahead_signals: usize,
    /// Distance behind a lower-priority train within which an approaching higher-priority train
    /// triggers diversion into an overtaking loop (meters).
    pub overtake_lookbehind_m: f64,
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        Self {
            lookahead_signals: 3,
            overtake_lookbehind_m: 6_000.0,
        }
    }
}

/// Lightweight view of an active train passed to the dispatcher.
#[derive(Debug, Clone, Copy)]
pub struct DispatchTrainView {
    pub active_idx: usize,
    pub direction: CorridorDirection,
    pub priority: TrainPriority,
    pub head_s: f64,
    pub next_signal_idx: usize,
}

/// Action taken by the dispatcher on a train, including whether it diverted onto a loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchDecision {
    pub active_idx: usize,
    pub route_id: RouteId,
    pub is_diverging: bool,
}

/// Deterministic FCFS / Priority-aware baseline dispatcher.
/// Operates strictly through `InterlockingState::get_action_mask()` and `apply_action()`.
#[derive(Debug, Clone)]
pub struct FcfsPriorityDispatcher {
    pub config: DispatcherConfig,
    /// Maps `SignalId` -> list of `(RouteId, action_idx, is_diverging)` for `SetRoute` actions.
    signal_routes: HashMap<SignalId, Vec<(RouteId, usize, bool)>>,
}

impl FcfsPriorityDispatcher {
    pub fn new(ei: &InterlockingState, config: DispatcherConfig) -> Self {
        let mut signal_routes: HashMap<SignalId, Vec<(RouteId, usize, bool)>> = HashMap::new();
        for (action_idx, action) in ei.action_table().into_iter().enumerate() {
            if let DispatchAction::SetRoute(rid) = action {
                let def = &ei.routes[rid.index()];
                signal_routes
                    .entry(def.entry_signal)
                    .or_default()
                    .push((rid, action_idx, def.is_diverging));
            }
        }
        Self {
            config,
            signal_routes,
        }
    }

    /// Evaluates the current action mask and applies valid `SetRoute` actions for active trains,
    /// returning all routes successfully set (so the engine can splice loop routes if diverted).
    pub fn dispatch_step(
        &self,
        ei: &mut InterlockingState,
        graph: &mut TrackGraph,
        occupied: &HashSet<CircuitId>,
        trains: &[MultiBlockTrain],
        views: &[DispatchTrainView],
        train_signals: &[Vec<(SignalId, f64)>],
    ) -> Result<Vec<DispatchDecision>, String> {
        let mut decisions = Vec::new();
        if views.is_empty() {
            return Ok(decisions);
        }

        // Deterministic priority-first, then front-most (FCFS) ordering
        let mut order: Vec<usize> = (0..views.len()).collect();
        order.sort_by(|&a, &b| {
            views[a]
                .priority
                .cmp(&views[b].priority)
                .then_with(|| views[b].head_s.total_cmp(&views[a].head_s))
                .then_with(|| views[a].active_idx.cmp(&views[b].active_idx))
        });

        let mut mask = ei.get_action_mask(graph, occupied, trains);

        for &idx in &order {
            let v = views[idx];
            let sigs = &train_signals[idx];
            if v.next_signal_idx >= sigs.len() {
                continue;
            }

            // Check if a higher-priority train in the same direction is closing in behind
            let higher_prio_behind = views.iter().any(|other| {
                other.active_idx != v.active_idx
                    && other.direction == v.direction
                    && other.priority < v.priority
                    && other.head_s < v.head_s
                    && (v.head_s - other.head_s) <= self.config.overtake_lookbehind_m
            });

            let end_sig = (v.next_signal_idx + self.config.lookahead_signals).min(sigs.len());
            for &(sig_id, sig_s) in &sigs[v.next_signal_idx..end_sig] {
                if sig_s < v.head_s - 1.0 {
                    continue;
                }
                // Never claim a signal that lies ahead of another train in front of us in the same direction
                let train_in_front_before_sig = views.iter().any(|other| {
                    other.active_idx != v.active_idx
                        && other.direction == v.direction
                        && other.head_s > v.head_s
                        && other.head_s <= sig_s + 50.0
                });
                if train_in_front_before_sig {
                    break;
                }
                let Some(candidates) = self.signal_routes.get(&sig_id) else {
                    continue;
                };

                // Skip if an unpassed route from this signal is already active
                let already_cleared = candidates.iter().any(|&(rid, _, _)| {
                    ei.active_routes
                        .get(&rid)
                        .is_some_and(|ar| !ar.signal_passed)
                });
                if already_cleared {
                    continue;
                }

                // Choose straight vs diverging (loop) preference
                let prefer_loop = higher_prio_behind && candidates.len() > 1;
                let mut ordered_cands = candidates.clone();
                ordered_cands.sort_by_key(|&(_, _, is_div)| {
                    if prefer_loop {
                        !is_div // diverging first
                    } else {
                        is_div // straight first
                    }
                });

                for (rid, action_idx, is_div) in ordered_cands {
                    if mask.get(action_idx).copied().unwrap_or(false) {
                        // Strict masked execution through EI
                        ei.apply_action(action_idx, graph, occupied, trains)
                            .map_err(|e| {
                                format!("masked action {action_idx} ({rid:?}) failed: {e:?}")
                            })?;
                        decisions.push(DispatchDecision {
                            active_idx: v.active_idx,
                            route_id: rid,
                            is_diverging: is_div,
                        });
                        // Refresh mask after state change so subsequent decisions stay valid
                        mask = ei.get_action_mask(graph, occupied, trains);
                        break;
                    }
                }
            }
        }

        Ok(decisions)
    }
}
