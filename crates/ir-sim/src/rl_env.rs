use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::TAU;

use ir_core::{CircuitId, MultiBlockTrain, TrackGraph, TrackKind, TraversalDir};
use ir_interlocking::{
    kavach::count_spads_in_step, supervise_control, Aspect, DispatchAction, InterlockingState,
    KavachConfig, PointPosition, RouteId, SignalId, SpeedRestriction,
};
use ir_physics::{step_train, TrainConsist, TrainControl};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::clock::{EventClock, SimEventKind};
use crate::disruptions::{
    generate_caution_orders, is_fog_window, CautionOrder, DelayProfile, ScenarioConfig,
    SeasonalRegime,
};
use crate::engine::SimConfig;
use crate::freight::generate_freight_services;
use crate::snapshot::SimWorld;
use crate::timetable::{CorridorDirection, TrainPriority, TrainService};
use crate::trace::{FrameTrainSample, TraceRecorder};

pub const N_LOCAL: usize = 24;
pub const F_NODE: usize = 16;
pub const F_FOCAL: usize = 18;
pub const N_ACTIONS: usize = 5;

/// Fixed-shape local k-hop graph observation for the focal junction decision event.
#[derive(Debug, Clone)]
pub struct RlObservation {
    pub node_feats: [[f32; F_NODE]; N_LOCAL],
    pub adj_mask: [[f32; N_LOCAL]; N_LOCAL],
    pub focal_feats: [f32; F_FOCAL],
    pub action_mask: [bool; N_ACTIONS],
}

impl Default for RlObservation {
    fn default() -> Self {
        Self {
            node_feats: [[0.0; F_NODE]; N_LOCAL],
            adj_mask: [[0.0; N_LOCAL]; N_LOCAL],
            focal_feats: [0.0; F_FOCAL],
            action_mask: [false, false, true, false, false],
        }
    }
}

/// Terminal episode summary metrics returned in `infos` when an episode completes.
#[derive(Debug, Clone, Default)]
pub struct EpisodeSummary {
    pub seed: u64,
    pub trains_scheduled: usize,
    pub trains_completed: usize,
    pub completion_rate: f64,
    pub priority_weighted_delay_s: f64,
    pub express_p50_delay_s: f64,
    pub express_p90_delay_s: f64,
    pub emu_p50_delay_s: f64,
    pub emu_p90_delay_s: f64,
    pub freight_scheduled: usize,
    pub freight_completed: usize,
    pub loop_overtakes: usize,
    pub spads: usize,
    pub collisions: usize,
    pub decision_steps: usize,
    pub sim_train_hours: f64,
}

#[derive(Debug, Clone)]
pub struct StepOutcome {
    pub obs: RlObservation,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub terminal_info: Option<EpisodeSummary>,
}

/// Precomputed overtaking-junction descriptor (e.g. DKAE/KQU/MSAE/SKG x UP/DOWN).
#[derive(Debug, Clone)]
struct JunctionSpec {
    home_app_circuit: CircuitId,
    loop_circuits: Vec<CircuitId>,
    main_in_route: RouteId,
    main_in_action: usize,
    loop_in_route: RouteId,
    loop_in_action: usize,
    loop_out_route: RouteId,
    loop_out_action: usize,
}

#[derive(Debug, Clone, Copy)]
struct PendingDecision {
    active_idx: usize,
    junction_idx: usize,
    action_mask: [bool; N_ACTIONS],
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DwellState {
    Running,
    Dwelling { depart_at_s: f64 },
}

struct RlActiveTrain {
    service_idx: usize,
    train: MultiBlockTrain,
    consist: TrainConsist,
    stop_signals: Vec<(SignalId, f64)>,
    speed_restrictions: Vec<SpeedRestriction>,
    next_signal_idx: usize,
    next_stop_idx: usize,
    dwell: DwellState,
    last_eoa_dir_s: f64,
    last_kavach_braking: bool,
    last_delay_s: f64,
    prev_reward_delay_s: f64,
    hold_until_s: f64,
    continuous_hold_s: f64,
}

#[derive(Debug, Clone)]
struct CompletedRec {
    priority: TrainPriority,
    source: String,
    final_delay_s: f64,
}

/// Event-driven, parameter-shared junction RL environment built directly on `ir-sim` + `ir-interlocking`.
pub struct CorridorRlEnv {
    sim_cfg: SimConfig,
    scenario_template: ScenarioConfig,
    mixed_regime: bool,
    active_regime: SeasonalRegime,
    active_fog_cap_m_s: Option<f64>,
    base_world: SimWorld,
    delay_profile: Option<DelayProfile>,

    // Static corridor indices
    junctions: Vec<JunctionSpec>,
    home_sig_to_junction: HashMap<SignalId, usize>,
    loop_sig_to_junction: HashMap<SignalId, usize>,
    signal_routes: HashMap<SignalId, Vec<(RouteId, usize, bool)>>,
    circuit_stop_signals: HashMap<CircuitId, Vec<(SignalId, f64, TraversalDir)>>,
    base_mps: Vec<f64>,
    up_main_route: Vec<CircuitId>,
    down_main_route: Vec<CircuitId>,
    /// Precomputed local k-hop subgraph circuit lists & adjacency masks per junction.
    junction_subgraphs: Vec<(Vec<CircuitId>, [[f32; N_LOCAL]; N_LOCAL])>,

    // Episode mutable state
    current_seed: u64,
    graph: TrackGraph,
    ei: InterlockingState,
    services: Vec<TrainService>,
    freight_scheduled: usize,
    caution_orders: Vec<CautionOrder>,
    active_tsrs: Vec<bool>,
    fog_active: bool,
    clock: EventClock,
    t: f64,
    end_time: f64,
    delayed_spawns: Vec<usize>,
    active: Vec<RlActiveTrain>,
    completed: Vec<CompletedRec>,
    prev_occupied: HashSet<CircuitId>,
    pending_decision: Option<PendingDecision>,
    loop_overtakes: usize,
    spads: usize,
    collisions: usize,
    decision_steps: usize,
    total_train_sim_s: f64,
    episode_done: bool,
    trace: Option<TraceRecorder>,
}

impl CorridorRlEnv {
    pub fn new(
        world: SimWorld,
        delay_profile: Option<DelayProfile>,
        scenario_template: ScenarioConfig,
    ) -> Self {
        let sim_cfg = SimConfig::default();
        let base_mps = world.graph.mps.clone();

        let mut circuit_stop_signals: HashMap<CircuitId, Vec<(SignalId, f64, TraversalDir)>> =
            HashMap::new();
        for sig in &world.ei.signals {
            if sig.signal_type.is_stop_signal() {
                circuit_stop_signals.entry(sig.circuit_id).or_default().push((
                    sig.id,
                    sig.offset_m,
                    sig.dir,
                ));
            }
        }

        let mut signal_routes: HashMap<SignalId, Vec<(RouteId, usize, bool)>> = HashMap::new();
        for (act_idx, act) in world.ei.action_table().into_iter().enumerate() {
            if let DispatchAction::SetRoute(rid) = act {
                let def = &world.ei.routes[rid.index()];
                signal_routes
                    .entry(def.entry_signal)
                    .or_default()
                    .push((rid, act_idx, def.is_diverging));
            }
        }

        // Discover overtaking junctions (Home signals with both straight Main and diverging Loop routes)
        let mut junctions = Vec::new();
        let mut home_sig_to_junction = HashMap::new();
        let mut loop_sig_to_junction = HashMap::new();
        for (&sig_id, cands) in &signal_routes {
            if cands.len() == 2 {
                let main_opt = cands.iter().find(|&&(_, _, is_div)| !is_div).copied();
                let loop_opt = cands.iter().find(|&&(_, _, is_div)| is_div).copied();
                if let (Some((m_rid, m_act, _)), Some((l_rid, l_act, _))) = (main_opt, loop_opt) {
                    let l_def = &world.ei.routes[l_rid.index()];
                    if let Some(loop_starter) = l_def.exit_signal {
                        if let Some(out_cands) = signal_routes.get(&loop_starter) {
                            if let Some(&(lo_rid, lo_act, _)) = out_cands.first() {
                                let loop_circuits: Vec<CircuitId> = l_def
                                    .path_circuits
                                    .iter()
                                    .copied()
                                    .filter(|c| world.graph.kinds[c.index()] == TrackKind::Loop)
                                    .collect();
                                let j_idx = junctions.len();
                                junctions.push(JunctionSpec {
                                    home_app_circuit: l_def.path_circuits[0],
                                    loop_circuits,
                                    main_in_route: m_rid,
                                    main_in_action: m_act,
                                    loop_in_route: l_rid,
                                    loop_in_action: l_act,
                                    loop_out_route: lo_rid,
                                    loop_out_action: lo_act,
                                });
                                home_sig_to_junction.insert(sig_id, j_idx);
                                loop_sig_to_junction.insert(loop_starter, j_idx);
                            }
                        }
                    }
                }
            }
        }

        // Precompute local k-hop subgraphs for every junction
        let junction_subgraphs: Vec<_> = junctions
            .iter()
            .map(|j| build_local_subgraph(&world.graph, j.home_app_circuit))
            .collect();

        let mut g_init = world.graph.clone();
        g_init.switch_positions.fill(PointPosition::Normal);
        let up_main_route = g_init.trace_route(world.up_start);
        let down_main_route = g_init.trace_route(world.down_start);

        let graph = world.graph.clone();
        let ei = world.ei.clone();

        let active_regime = scenario_template.regime;
        let active_fog_cap_m_s = scenario_template.fog_speed_cap_m_s;
        let mut env = Self {
            sim_cfg,
            scenario_template,
            mixed_regime: false,
            active_regime,
            active_fog_cap_m_s,
            base_world: world,
            delay_profile,
            junctions,
            home_sig_to_junction,
            loop_sig_to_junction,
            signal_routes,
            circuit_stop_signals,
            base_mps,
            up_main_route,
            down_main_route,
            junction_subgraphs,
            current_seed: 0,
            graph,
            ei,
            services: Vec::new(),
            freight_scheduled: 0,
            caution_orders: Vec::new(),
            active_tsrs: Vec::new(),
            fog_active: false,
            clock: EventClock::new(),
            t: 0.0,
            end_time: sim_cfg.horizon_s + sim_cfg.drain_s,
            delayed_spawns: Vec::new(),
            active: Vec::new(),
            completed: Vec::new(),
            prev_occupied: HashSet::new(),
            pending_decision: None,
            loop_overtakes: 0,
            spads: 0,
            collisions: 0,
            decision_steps: 0,
            total_train_sim_s: 0.0,
            episode_done: false,
            trace: None,
        };
        let seed = env.scenario_template.seed;
        let _ = env.reset(seed, false);
        env
    }

    /// Enables or disables mixed-regime training (`Normal 40% / Monsoon 30% / WinterFog 30%`).
    pub fn with_mixed_regime(mut self, mixed: bool) -> Self {
        self.mixed_regime = mixed;
        if mixed {
            let seed = self.current_seed;
            let _ = self.reset(seed, false);
        }
        self
    }

    /// Resets the environment with `seed`, optionally enabling trace recording, and advances
    /// to the first junction decision event.
    pub fn reset(&mut self, seed: u64, record_trace: bool) -> RlObservation {
        self.reset_with_label(seed, record_trace, None)
    }

    /// Resets the environment with `seed` and an optional dispatcher label for trace metadata.
    pub fn reset_with_label(
        &mut self,
        seed: u64,
        record_trace: bool,
        dispatcher_label: Option<&str>,
    ) -> RlObservation {
        self.current_seed = seed;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        // Deterministically sample episode regime in mixed mode (40% Normal, 30% Monsoon, 30% WinterFog)
        if self.mixed_regime {
            let bucket = (seed.wrapping_mul(2_654_435_761) >> 16) % 100;
            self.active_regime = if bucket < 40 {
                SeasonalRegime::Normal
            } else if bucket < 70 {
                SeasonalRegime::Monsoon
            } else {
                SeasonalRegime::WinterFog
            };
            self.active_fog_cap_m_s = if self.active_regime == SeasonalRegime::WinterFog {
                Some(75.0 / 3.6)
            } else {
                None
            };
        } else {
            self.active_regime = self.scenario_template.regime;
            self.active_fog_cap_m_s = self.scenario_template.fog_speed_cap_m_s;
        }

        self.graph = self.base_world.graph.clone();
        self.graph.switch_positions.fill(PointPosition::Normal);
        self.ei = self.base_world.ei.clone();

        let mut services = self.base_world.timetable.clone();
        if self.scenario_template.enable_delays {
            if let Some(prof) = &self.delay_profile {
                for svc in &mut services {
                    let entry_d = prof.sample_entry_delay(
                        self.active_regime,
                        svc.direction,
                        svc.priority,
                        &mut rng,
                    );
                    svc.origin_spawn_s += entry_d.round();
                    for st in svc.stops.iter_mut().skip(1) {
                        let extra = prof.sample_dwell_overrun(self.active_regime, &mut rng);
                        st.dwell_s += extra.round();
                    }
                }
            }
        }

        self.freight_scheduled = 0;
        if self.scenario_template.enable_freight && self.scenario_template.freight_trains_per_day > 0
        {
            let freight = generate_freight_services(
                self.base_world.corridor_length_m,
                &self.base_world.stations,
                self.scenario_template.freight_trains_per_day,
                &mut rng,
            );
            self.freight_scheduled = freight.len();
            services.extend(freight);
        }
        self.services = services;

        let mut caution_orders = self.scenario_template.explicit_caution_orders.clone();
        if self.scenario_template.enable_tsrs {
            caution_orders.extend(generate_caution_orders(
                &self.graph,
                self.active_regime,
                &mut rng,
            ));
        }
        self.active_tsrs = vec![false; caution_orders.len()];
        self.caution_orders = caution_orders;

        self.clock = EventClock::new();
        let mut order: Vec<usize> = (0..self.services.len()).collect();
        order.sort_by(|&a, &b| {
            self.services[a]
                .origin_spawn_s
                .total_cmp(&self.services[b].origin_spawn_s)
                .then_with(|| self.services[a].train_no.cmp(&self.services[b].train_no))
        });
        for &idx in &order {
            self.clock
                .push(self.services[idx].origin_spawn_s, SimEventKind::TrainSpawn(idx));
        }
        for (i, co) in self.caution_orders.iter().enumerate() {
            self.clock
                .push(co.start_s, SimEventKind::CautionOrderStart(i));
            self.clock.push(co.end_s, SimEventKind::CautionOrderEnd(i));
        }
        if self.active_fog_cap_m_s.is_some() {
            self.clock.push(0.0, SimEventKind::FogCapChange(true));
            self.clock.push(28_800.0, SimEventKind::FogCapChange(false));
            self.clock.push(75_600.0, SimEventKind::FogCapChange(true));
        }

        self.fog_active = self.active_fog_cap_m_s.is_some() && is_fog_window(0.0);
        self.t = 0.0;
        self.end_time = self.sim_cfg.horizon_s + self.sim_cfg.drain_s;
        self.delayed_spawns.clear();
        self.active.clear();
        self.completed.clear();
        self.prev_occupied.clear();
        self.pending_decision = None;
        self.loop_overtakes = 0;
        self.spads = 0;
        self.collisions = 0;
        self.decision_steps = 0;
        self.total_train_sim_s = 0.0;
        self.episode_done = false;
        let label = dispatcher_label.unwrap_or("Masked-PPO+GNN");
        self.trace = if record_trace {
            Some(TraceRecorder::new(
                &self.base_world,
                5.0,
                format!("{label} ({:?}, seed={seed})", self.active_regime),
            ))
        } else {
            None
        };

        self.refresh_mps();
        let _ = self.advance_until_decision();
        self.build_observation()
    }

    /// Pure check: returns true iff `action` is currently legal under the EI action mask.
    #[inline]
    pub fn is_action_legal(&self, action: usize) -> bool {
        if action >= N_ACTIONS {
            return false;
        }
        self.pending_decision
            .is_some_and(|dec| dec.action_mask[action])
    }

    /// Applies discrete action `action` in `0..5` with strict EI mask enforcement.
    /// Returns `Err` with ZERO state mutation if `action` is out of range or masked `false`.
    pub fn step(&mut self, action: usize) -> Result<StepOutcome, String> {
        if action >= N_ACTIONS {
            return Err(format!("action {action} out of range 0..{N_ACTIONS}"));
        }
        let Some(dec) = self.pending_decision else {
            return Err("no pending decision (episode already terminated)".to_string());
        };
        if !dec.action_mask[action] {
            return Err(format!(
                "illegal action {action} rejected by EI action mask {:?}",
                dec.action_mask
            ));
        }

        self.decision_steps += 1;
        let mut reward = 0.0_f64;

        let occ = self.collect_occupied();
        let train_refs: Vec<MultiBlockTrain> = self.active.iter().map(|a| a.train.clone()).collect();
        let j = &self.junctions[dec.junction_idx];

        match action {
            0 => {
                // RouteMain
                self.ei
                    .apply_action(j.main_in_action, &mut self.graph, &occ, &train_refs)
                    .map_err(|e| format!("EI rejected RouteMain: {e:?}"))?;
                self.active[dec.active_idx].continuous_hold_s = 0.0;
            }
            1 => {
                // RouteLoop: mild diversion cost to discourage unnecessary EMU detours
                let route_id = j.loop_in_route;
                self.ei
                    .apply_action(j.loop_in_action, &mut self.graph, &occ, &train_refs)
                    .map_err(|e| format!("EI rejected RouteLoop: {e:?}"))?;
                self.loop_overtakes += 1;
                self.active[dec.active_idx].continuous_hold_s = 0.0;
                self.splice_route(dec.active_idx, route_id);
                reward -= 0.05;
            }
            2 => {
                // HoldAtHome (60 s)
                self.active[dec.active_idx].hold_until_s = self.t + 60.0;
                self.active[dec.active_idx].continuous_hold_s += 60.0;
                if dec.action_mask[0] || dec.action_mask[1] {
                    reward -= 2.0; // Never stall Main approach when a route is clear
                }
            }
            3 => {
                // ReleaseLoop
                self.ei
                    .apply_action(j.loop_out_action, &mut self.graph, &occ, &train_refs)
                    .map_err(|e| format!("EI rejected ReleaseLoop: {e:?}"))?;
                self.active[dec.active_idx].continuous_hold_s = 0.0;
            }
            4 => {
                // HoldInLoop (60 s)
                self.active[dec.active_idx].hold_until_s = self.t + 60.0;
                self.active[dec.active_idx].continuous_hold_s += 60.0;
                if self.active[dec.active_idx].continuous_hold_s > 900.0 && dec.action_mask[3] {
                    reward -= 2.0; // Anti-starvation guard
                }
            }
            _ => unreachable!(),
        }

        self.pending_decision = None;
        reward += self.advance_until_decision();

        let obs = self.build_observation();
        let terminated = self.episode_done;
        let terminal_info = if terminated {
            Some(self.build_summary())
        } else {
            None
        };
        let min_rew = if terminated { -500.0 } else { -25.0 };

        Ok(StepOutcome {
            obs,
            reward: (reward as f32).clamp(min_rew, 25.0),
            terminated,
            truncated: false,
            terminal_info,
        })
    }

    /// Exports the recorded trace (if `reset(..., true)` was called) to JSON.
    pub fn export_trace(&mut self, out_path: &str) -> Result<(), String> {
        let Some(rec) = self.trace.take() else {
            return Err("trace recording was not enabled for this episode".to_string());
        };
        let summary = self.build_summary();
        let metrics = crate::engine::SimMetrics {
            trains_scheduled: summary.trains_scheduled,
            trains_spawned: summary.trains_scheduled,
            trains_completed: summary.trains_completed,
            passenger_completed: summary.trains_completed.saturating_sub(summary.freight_completed),
            freight_scheduled: summary.freight_scheduled,
            freight_completed: summary.freight_completed,
            completion_rate: summary.completion_rate,
            loop_overtakes: summary.loop_overtakes,
            spad_count: summary.spads,
            collision_count: summary.collisions,
            double_occupancy_count: summary.collisions,
            illegal_switch_throws: 0,
            runtime_ratio_p10: 1.0,
            runtime_ratio_p50: 1.0,
            runtime_ratio_p90: 1.0,
            arrival_delay_p50_s: summary.express_p50_delay_s,
            arrival_delay_p90_s: summary.express_p90_delay_s,
            arrival_delay_max_s: summary.express_p90_delay_s,
            total_delay_s: summary.priority_weighted_delay_s,
            freight_delay_p50_s: 0.0,
            sim_wall_ms: 0,
            train_hours_per_sec: 0.0,
            completed_records: Vec::new(),
        };
        let trace = rec.finish(&metrics, self.end_time);
        trace.to_json_file(out_path)
    }

    /// Advances the event-driven simulation until the next genuine junction decision event
    /// or episode completion, accumulating dense priority-weighted rewards.
    fn advance_until_decision(&mut self) -> f64 {
        let mut reward_acc = 0.0_f64;
        let mut last_check_t = -1e9_f64;
        let mut first_iter = true;

        while self.t <= self.end_time {
            // O(1) idle-gap fast-forward
            if self.active.is_empty() && self.delayed_spawns.is_empty() {
                match self.clock.next_time() {
                    Some(next_t) if next_t <= self.end_time => {
                        self.t = self.t.max(next_t);
                    }
                    _ => {
                        self.episode_done = true;
                        return reward_acc;
                    }
                }
            }

            // 1. Pop due events
            let mut mps_dirty = false;
            let mut event_fired = first_iter;
            first_iter = false;
            for ev in self.clock.pop_due(self.t) {
                event_fired = true;
                match ev.kind {
                    SimEventKind::TrainSpawn(svc_idx) => self.delayed_spawns.push(svc_idx),
                    SimEventKind::CautionOrderStart(i) => {
                        self.active_tsrs[i] = true;
                        mps_dirty = true;
                    }
                    SimEventKind::CautionOrderEnd(i) => {
                        self.active_tsrs[i] = false;
                        mps_dirty = true;
                    }
                    SimEventKind::FogCapChange(on) => {
                        self.fog_active = on;
                        mps_dirty = true;
                    }
                    SimEventKind::DwellComplete(_) | SimEventKind::DispatchDecision => {}
                }
            }
            if mps_dirty {
                self.refresh_mps();
            }

            // 2. Attempt spawns
            let mut occupied = self.collect_occupied();
            if !self.delayed_spawns.is_empty() {
                let mut still_waiting = Vec::new();
                let waiting = std::mem::take(&mut self.delayed_spawns);
                for svc_idx in waiting {
                    let svc = &self.services[svc_idx];
                    let base_route = match svc.direction {
                        CorridorDirection::Up => &self.up_main_route,
                        CorridorDirection::Down => &self.down_main_route,
                    };
                    let consist = svc.consist_kind.to_consist();
                    let spawn_s = svc.stops[0].chainage_m.max(consist.length_m + 10.0);
                    let route_len: f64 = base_route
                        .iter()
                        .map(|c| self.graph.lengths[c.index()])
                        .sum();
                    let spawn_s = spawn_s.min(route_len - 100.0);

                    if let Ok(candidate) = MultiBlockTrain::new(
                        base_route.clone(),
                        &self.graph,
                        consist.length_m,
                        spawn_s,
                        0.0,
                    ) {
                        let (stop_signals, speed_restrictions) = index_route_features(
                            &candidate,
                            &self.graph,
                            &self.circuit_stop_signals,
                        );
                        let next_signal_idx =
                            stop_signals.partition_point(|&(_, s)| s < candidate.head_s());
                        let next_sig_s = stop_signals
                            .get(next_signal_idx)
                            .map_or(candidate.route_length(), |&(_, s)| s);

                        let clear = candidate.occupied_circuits().iter().all(|c| {
                            if occupied.contains(c) {
                                return false;
                            }
                            !self.ei.active_routes.values().any(|ar| {
                                let rdef = &self.ei.routes[ar.route_id.index()];
                                rdef.path_circuits[ar.released_up_to..].contains(c)
                                    || (!ar.overlap_released
                                        && (rdef.signal_overlap_circuits.contains(c)
                                            || rdef.block_overlap_circuits.contains(c)))
                            })
                        }) && !self.active.iter().any(|a| {
                            self.services[a.service_idx].direction == svc.direction
                                && a.train.tail_s() < next_sig_s + 50.0
                                && a.train.head_s() > candidate.tail_s() - 50.0
                        });

                        if clear {
                            for &c in candidate.occupied_circuits() {
                                occupied.insert(c);
                            }
                            let first_depart = self.t.max(svc.stops[0].sch_departure_s);
                            let dwell = if first_depart > self.t {
                                self.clock
                                    .push(first_depart, SimEventKind::DwellComplete(svc_idx));
                                DwellState::Dwelling {
                                    depart_at_s: first_depart,
                                }
                            } else {
                                DwellState::Running
                            };
                            let init_delay = (self.t - svc.stops[0].sch_departure_s).max(0.0);
                            if let Some(rec) = self.trace.as_mut() {
                                if svc_idx < self.base_world.timetable.len() {
                                    rec.record_stringline_event(
                                        self.t,
                                        svc_idx,
                                        svc.direction,
                                        candidate.head_s(),
                                        0.0,
                                        init_delay,
                                    );
                                }
                            }
                            self.active.push(RlActiveTrain {
                                service_idx: svc_idx,
                                train: candidate,
                                consist,
                                stop_signals,
                                speed_restrictions,
                                next_signal_idx,
                                next_stop_idx: 1,
                                dwell,
                                last_eoa_dir_s: spawn_s,
                                last_kavach_braking: false,
                                last_delay_s: init_delay,
                                prev_reward_delay_s: init_delay,
                                hold_until_s: 0.0,
                                continuous_hold_s: 0.0,
                            });
                        } else {
                            still_waiting.push(svc_idx);
                        }
                    }
                }
                self.delayed_spawns = still_waiting;
            }

            if self.active.is_empty() && self.delayed_spawns.is_empty() && self.clock.is_empty() {
                self.episode_done = true;
                return reward_acc;
            }

            // 3. Event-driven EI update & decision check (skip redundant full mask scans when cruising)
            let occ_changed = occupied != self.prev_occupied;
            let periodic_due = (self.t - last_check_t) >= 4.0 - 1e-9;
            if occ_changed || event_fired || periodic_due {
                let train_refs: Vec<MultiBlockTrain> =
                    self.active.iter().map(|a| a.train.clone()).collect();
                self.ei.update_train_progress(&occupied, &train_refs);
                self.prev_occupied = occupied.clone();
                last_check_t = self.t;

                // 4. Auto-clear all non-choice mid-section signals & check for a junction decision event
                if let Some(dec) = self.auto_advance_and_find_decision(&occupied, &train_refs) {
                    self.pending_decision = Some(dec);
                    return reward_acc;
                }
            }

            // 5. Adaptive physics step
            let need_fine = self.active.iter().any(|a| {
                a.last_kavach_braking
                    || a.train
                        .occupied_circuits()
                        .iter()
                        .any(|c| self.graph.kinds[c.index()] == TrackKind::SwitchZone)
            });
            let mut dt = if need_fine {
                self.sim_cfg.fine_dt_s
            } else {
                self.sim_cfg.dt_s
            };
            if let Some(next_ev) = self.clock.next_time() {
                let gap = next_ev - self.t;
                if gap > 1e-6 && gap < dt {
                    dt = gap;
                }
            }

            // Charge exact PWD delay for trains blocked in spawn queue
            for &svc_idx in &self.delayed_spawns {
                let w = priority_weight(self.services[svc_idx].priority);
                reward_acc -= 0.002 * w * dt;
            }

            // 6. Step all active trains with Kavach ATP
            let mut finished_indices = Vec::new();
            for idx in 0..self.active.len() {
                self.total_train_sim_s += dt;
                let act = &mut self.active[idx];
                let svc = &self.services[act.service_idx];

                while act.next_signal_idx < act.stop_signals.len()
                    && act.stop_signals[act.next_signal_idx].1 < act.train.head_s() - 1e-6
                {
                    act.next_signal_idx += 1;
                }

                if let DwellState::Dwelling { depart_at_s } = act.dwell {
                    if self.t >= depart_at_s - 1e-6 {
                        if act.next_stop_idx >= svc.stops.len() {
                            finished_indices.push(idx);
                            continue;
                        }
                        act.dwell = DwellState::Running;
                    } else {
                        act.train.set_speed(0.0);
                        act.last_kavach_braking = false;
                        continue;
                    }
                }

                let target_stop = &svc.stops[act.next_stop_idx];
                let stop_s = target_stop.chainage_m;
                let prev_head = act.train.head_s();

                let mut red_eoa_raw = act.train.route_length();
                let mut nearest_red = None;
                for &(sid, sig_s) in &act.stop_signals[act.next_signal_idx..] {
                    if sig_s >= prev_head - 1e-6 && self.ei.aspect(sid) == Aspect::Red {
                        red_eoa_raw = sig_s;
                        nearest_red = Some((sid, sig_s));
                        break;
                    }
                }

                let signal_eoa_s = (red_eoa_raw - self.sim_cfg.kavach.safety_buffer_m).max(0.0);
                let effective_eoa_s = signal_eoa_s.min(stop_s);
                let worst_grade = worst_grade_ahead(&act.train, &self.graph, prev_head + 2_000.0);

                let sup = supervise_control(
                    &act.train,
                    &act.consist,
                    TrainControl::Throttle(1.0),
                    effective_eoa_s,
                    worst_grade,
                    &act.speed_restrictions,
                    KavachConfig::default(),
                );

                let _ = step_train(&mut act.train, &act.consist, &self.graph, sup.control, dt);
                act.last_eoa_dir_s = signal_eoa_s;
                act.last_kavach_braking = sup.override_active;

                let prev_st = &svc.stops[act.next_stop_idx - 1];
                let seg_span = (target_stop.chainage_m - prev_st.chainage_m).max(1.0);
                let frac = ((act.train.head_s() - prev_st.chainage_m) / seg_span).clamp(0.0, 1.0);
                let expected_t = prev_st.sch_departure_s
                    + frac * (target_stop.sch_arrival_s - prev_st.sch_departure_s);
                act.last_delay_s = self.t - expected_t;

                // Exact PWD-aligned telescoping incremental delay penalty
                let cur_pos_d = act.last_delay_s.max(0.0);
                let prev_pos_d = act.prev_reward_delay_s.max(0.0);
                let delta_pos_d = cur_pos_d - prev_pos_d;
                if delta_pos_d.abs() > 1e-6 {
                    reward_acc -= 0.002 * priority_weight(svc.priority) * delta_pos_d;
                }
                act.prev_reward_delay_s = act.last_delay_s;

                if let Some((sid, sig_s)) = nearest_red {
                    self.spads += count_spads_in_step(prev_head, act.train.head_s(), &[(sid, sig_s)]);
                }

                let at_stop = act.train.head_s() >= stop_s - 60.0 && act.train.speed() <= 0.15;
                let past_end = act.train.head_s() >= act.train.route_length() - 60.0
                    && act.train.speed() <= 0.15;
                if at_stop || past_end {
                    act.train.set_speed(0.0);
                    act.last_kavach_braking = false;
                    let arr_delay = self.t - target_stop.sch_arrival_s;
                    act.last_delay_s = arr_delay;
                    if let Some(rec) = self.trace.as_mut() {
                        if act.service_idx < self.base_world.timetable.len() {
                            rec.record_stringline_event(
                                self.t,
                                act.service_idx,
                                svc.direction,
                                act.train.head_s(),
                                0.0,
                                arr_delay,
                            );
                        }
                    }

                    if act.next_stop_idx + 1 >= svc.stops.len() {
                        let w = priority_weight(svc.priority);
                        let final_pos_d = arr_delay.max(0.0);
                        let prev_pos_d = act.prev_reward_delay_s.max(0.0);
                        reward_acc -= 0.002 * w * (final_pos_d - prev_pos_d);
                        act.prev_reward_delay_s = arr_delay;
                        reward_acc += w * 0.25;
                        self.completed.push(CompletedRec {
                            priority: svc.priority,
                            source: svc.source.clone(),
                            final_delay_s: arr_delay,
                        });
                        act.next_stop_idx += 1;
                        let despawn_at = self.t + target_stop.dwell_s.min(30.0);
                        self.clock
                            .push(despawn_at, SimEventKind::DwellComplete(act.service_idx));
                        act.dwell = DwellState::Dwelling {
                            depart_at_s: despawn_at,
                        };
                    } else {
                        let depart_at =
                            (self.t + target_stop.dwell_s).max(target_stop.sch_departure_s);
                        act.next_stop_idx += 1;
                        self.clock
                            .push(depart_at, SimEventKind::DwellComplete(act.service_idx));
                        act.dwell = DwellState::Dwelling {
                            depart_at_s: depart_at,
                        };
                    }
                }
            }

            for &idx in finished_indices.iter().rev() {
                self.active.swap_remove(idx);
            }

            // Record trace if enabled
            if self.trace.is_some() {
                let occ_now = self.collect_occupied();
                let samples: Vec<FrameTrainSample> = self
                    .active
                    .iter()
                    .filter(|a| a.service_idx < self.base_world.timetable.len())
                    .map(|a| {
                        let svc = &self.services[a.service_idx];
                        let on_loop = a
                            .train
                            .occupied_circuits()
                            .iter()
                            .any(|c| self.graph.kinds[c.index()] == TrackKind::Loop);
                        FrameTrainSample {
                            service_idx: a.service_idx,
                            direction: svc.direction,
                            head_dir_s: a.train.head_s(),
                            tail_dir_s: a.train.tail_s(),
                            speed_m_s: a.train.speed(),
                            delay_s: a.last_delay_s,
                            eoa_dir_s: a.last_eoa_dir_s,
                            kavach_braking: a.last_kavach_braking,
                            dwelling: matches!(a.dwell, DwellState::Dwelling { .. }),
                            on_loop,
                        }
                    })
                    .collect();
                if let Some(rec) = self.trace.as_mut() {
                    rec.maybe_record_step(self.t, &self.graph, &self.ei, &occ_now, &samples);
                }
            }

            // Double occupancy safety check
            let mut seen: HashSet<CircuitId> = HashSet::new();
            for a in &self.active {
                for &cid in a.train.occupied_circuits() {
                    if !seen.insert(cid) {
                        self.collisions += 1;
                    }
                }
            }

            self.t += dt;
        }

        self.episode_done = true;
        // Penalize any unfinished trains at horizon end so RL cannot game PWD by stalling trains
        for a in &self.active {
            if a.next_stop_idx >= self.services[a.service_idx].stops.len() {
                continue;
            }
            let w = priority_weight(self.services[a.service_idx].priority);
            reward_acc -= 0.002 * w * 3_600.0;
        }
        for &svc_idx in &self.delayed_spawns {
            let w = priority_weight(self.services[svc_idx].priority);
            reward_acc -= 0.002 * w * 3_600.0;
        }
        reward_acc
    }

    /// Auto-clears non-choice straight block signals and returns the first genuine junction
    /// decision event (`AtHome` or `InLoop`) where at least one movement action is legal.
    fn auto_advance_and_find_decision(
        &mut self,
        occupied: &HashSet<CircuitId>,
        train_refs: &[MultiBlockTrain],
    ) -> Option<PendingDecision> {
        if self.active.is_empty() {
            return None;
        }

        let mut mask = self.ei.get_action_mask(&self.graph, occupied, train_refs);

        // Deterministic front-most ordering per direction
        let mut order: Vec<usize> = (0..self.active.len()).collect();
        order.sort_by(|&a, &b| {
            self.active[b]
                .train
                .head_s()
                .total_cmp(&self.active[a].train.head_s())
                .then_with(|| a.cmp(&b))
        });

        for &idx in &order {
            let head_s = self.active[idx].train.head_s();
            let dir = self.services[self.active[idx].service_idx].direction;
            let next_sig_idx = self.active[idx].next_signal_idx;
            let sigs_len = self.active[idx].stop_signals.len();
            if next_sig_idx >= sigs_len {
                continue;
            }

            let end_sig = (next_sig_idx + 3).min(sigs_len);
            for k in next_sig_idx..end_sig {
                let (sig_id, sig_s) = self.active[idx].stop_signals[k];
                if sig_s < head_s - 1.0 {
                    continue;
                }
                // Front-train signal ownership (ignore trains parked/running on a parallel Loop track!)
                let focal_on_loop = self.graph.kinds[self.active[idx].train.head_circuit().index()]
                    == TrackKind::Loop;
                let blocked_by_front = self.active.iter().enumerate().any(|(oi, o)| {
                    if oi == idx || self.services[o.service_idx].direction != dir {
                        return false;
                    }
                    let o_on_loop =
                        self.graph.kinds[o.train.head_circuit().index()] == TrackKind::Loop;
                    if o_on_loop != focal_on_loop {
                        return false; // Parallel track (Main vs Loop) does not block overtaking!
                    }
                    o.train.head_s() > head_s && o.train.head_s() <= sig_s + 50.0
                });
                if blocked_by_front {
                    break;
                }

                // Check if this signal is a junction Home signal
                if let Some(&j_idx) = self.home_sig_to_junction.get(&sig_id) {
                    if k == next_sig_idx && (sig_s - head_s) <= 2_500.0 {
                        let j = &self.junctions[j_idx];
                        let already_cleared = self
                            .ei
                            .active_routes
                            .get(&j.main_in_route)
                            .is_some_and(|ar| !ar.signal_passed)
                            || self
                                .ei
                                .active_routes
                                .get(&j.loop_in_route)
                                .is_some_and(|ar| !ar.signal_passed);
                        if !already_cleared && self.active[idx].hold_until_s <= self.t + 1e-6 {
                            let can_main = mask.get(j.main_in_action).copied().unwrap_or(false);
                            let can_loop = mask.get(j.loop_in_action).copied().unwrap_or(false);
                            if can_main || can_loop {
                                return Some(PendingDecision {
                                    active_idx: idx,
                                    junction_idx: j_idx,
                                    action_mask: [can_main, can_loop, false, false, false],
                                });
                            }
                        }
                    }
                    // Do not look past an un-decided junction Home signal
                    break;
                }

                // Check if this signal is a junction Loop Starter
                if let Some(&j_idx) = self.loop_sig_to_junction.get(&sig_id) {
                    if k == next_sig_idx && self.active[idx].train.speed() <= 0.5 {
                        let j = &self.junctions[j_idx];
                        let already_cleared = self
                            .ei
                            .active_routes
                            .get(&j.loop_out_route)
                            .is_some_and(|ar| !ar.signal_passed);
                        if !already_cleared && self.active[idx].hold_until_s <= self.t + 1e-6 {
                            let can_rel = mask.get(j.loop_out_action).copied().unwrap_or(false);
                            if can_rel {
                                let can_hold = self.active[idx].continuous_hold_s < 900.0;
                                return Some(PendingDecision {
                                    active_idx: idx,
                                    junction_idx: j_idx,
                                    action_mask: [false, false, false, true, can_hold],
                                });
                            }
                        }
                    }
                    break;
                }

                // Otherwise: non-choice straight block signal -> auto-clear through EI mask!
                if let Some(cands) = self.signal_routes.get(&sig_id) {
                    let already_cleared = cands.iter().any(|&(rid, _, _)| {
                        self.ei
                            .active_routes
                            .get(&rid)
                            .is_some_and(|ar| !ar.signal_passed)
                    });
                    if !already_cleared {
                        if let Some(&(_rid, act_idx, _)) = cands.first() {
                            if mask.get(act_idx).copied().unwrap_or(false) {
                                let _ = self.ei.apply_action(
                                    act_idx,
                                    &mut self.graph,
                                    occupied,
                                    train_refs,
                                );
                                mask = self.ei.get_action_mask(&self.graph, occupied, train_refs);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Builds the dense fixed-shape local k-hop graph observation for `pending_decision`.
    fn build_observation(&self) -> RlObservation {
        let Some(dec) = self.pending_decision else {
            return RlObservation::default();
        };

        let (sub_circuits, adj_mask) = &self.junction_subgraphs[dec.junction_idx];
        let mut node_feats = [[0.0_f32; F_NODE]; N_LOCAL];

        let focal = &self.active[dec.active_idx];
        let focal_svc = &self.services[focal.service_idx];
        let focal_dir = focal_svc.direction;

        // Build quick circuit -> occupying active train map
        let mut occ_by_cid: HashMap<CircuitId, usize> = HashMap::new();
        for (i, a) in self.active.iter().enumerate() {
            for &cid in a.train.occupied_circuits() {
                occ_by_cid.insert(cid, i);
            }
        }

        let mut locked_cids: HashSet<CircuitId> = HashSet::new();
        let mut overlap_cids: HashSet<CircuitId> = HashSet::new();
        for ar in self.ei.active_routes.values() {
            let def = &self.ei.routes[ar.route_id.index()];
            for &c in &def.path_circuits[ar.released_up_to..] {
                locked_cids.insert(c);
            }
            if !ar.overlap_released {
                for &c in def
                    .signal_overlap_circuits
                    .iter()
                    .chain(def.block_overlap_circuits.iter())
                {
                    overlap_cids.insert(c);
                }
            }
        }

        for (n_idx, &cid) in sub_circuits.iter().enumerate().take(N_LOCAL) {
            let c_idx = cid.index();
            let f = &mut node_feats[n_idx];
            match self.graph.kinds[c_idx] {
                TrackKind::Main => f[0] = 1.0,
                TrackKind::Loop => f[1] = 1.0,
                TrackKind::SwitchZone => f[2] = 1.0,
                TrackKind::OverlapZone => f[3] = 1.0,
            }
            f[4] = (self.graph.lengths[c_idx] / 1_500.0).clamp(0.0, 2.0) as f32;
            f[5] = (self.graph.mps[c_idx] / (160.0 / 3.6)).clamp(0.0, 1.5) as f32;
            f[6] = if self.graph.mps[c_idx] < self.base_mps[c_idx] - 0.1 {
                1.0
            } else {
                0.0
            };
            let is_occ = occ_by_cid.contains_key(&cid);
            f[7] = if is_occ { 1.0 } else { 0.0 };
            f[8] = if locked_cids.contains(&cid) { 1.0 } else { 0.0 };
            f[9] = if overlap_cids.contains(&cid) { 1.0 } else { 0.0 };

            if let Some(&t_idx) = occ_by_cid.get(&cid) {
                let a = &self.active[t_idx];
                let svc = &self.services[a.service_idx];
                f[10] = priority_norm(svc.priority);
                f[11] = (a.train.speed() / a.consist.max_speed_m_s.max(1.0)).clamp(0.0, 1.0) as f32;
                f[12] = (a.last_delay_s / 1_800.0).clamp(-1.0, 5.0) as f32;
                let stopping_near = matches!(a.dwell, DwellState::Dwelling { .. })
                    || svc
                        .stops
                        .get(a.next_stop_idx)
                        .is_some_and(|st| (st.chainage_m - a.train.head_s()).abs() <= 800.0);
                f[13] = if stopping_near { 1.0 } else { 0.0 };
                f[14] = if a.last_kavach_braking { 1.0 } else { 0.0 };
                f[15] = if svc.direction == focal_dir { 1.0 } else { 0.0 };
            }
        }

        // Focal features (18 dims)
        let mut best_gap_s = 900.0_f64;
        let mut faster_prio = 0.0_f32;
        let mut faster_delay_s = 0.0_f64;
        let mut ahead_gap_s = 900.0_f64;
        let mut platoon_w = 0.0_f64;
        let mut best_catchup_s = 1_800.0_f64;

        // Effective vs nominal speed on upcoming corridor circuits (captures fog & TSRs)
        let route = focal.train.route();
        let h_idx = focal.train.head_circuit_idx().min(route.len().saturating_sub(1));
        let end_idx = (h_idx + 12).min(route.len());
        let (mut cur_mps_sum, mut base_mps_sum, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &cid in &route[h_idx..end_idx] {
            let ci = cid.index();
            cur_mps_sum += self.graph.mps[ci];
            base_mps_sum += self.base_mps[ci];
            cnt += 1.0;
        }
        let corridor_eff_mps = if cnt > 0.0 {
            cur_mps_sum / cnt
        } else {
            focal.consist.max_speed_m_s
        };
        let corridor_nom_mps = if cnt > 0.0 {
            base_mps_sum / cnt
        } else {
            focal.consist.max_speed_m_s
        };
        let v_focal_eff = focal.consist.max_speed_m_s.min(corridor_eff_mps).max(5.0);
        let v_focal_nom = focal.consist.max_speed_m_s.min(corridor_nom_mps).max(5.0);
        let eff_speed_ratio = (v_focal_eff / v_focal_nom).clamp(0.0, 1.0) as f32;

        for (i, other) in self.active.iter().enumerate() {
            if i == dec.active_idx {
                continue;
            }
            let osvc = &self.services[other.service_idx];
            if osvc.direction != focal_dir {
                continue;
            }
            if other.train.head_s() < focal.train.head_s() {
                let dist = focal.train.head_s() - other.train.head_s();
                let v_other_eff = other.consist.max_speed_m_s.min(corridor_eff_mps).max(5.0);
                if dist / v_other_eff <= 900.0 {
                    platoon_w += priority_weight(osvc.priority);
                }
                if osvc.priority < focal_svc.priority && dist <= 25_000.0 {
                    let est_gap = dist / other.consist.max_speed_m_s.max(15.0);
                    if est_gap < best_gap_s {
                        best_gap_s = est_gap;
                        faster_prio = priority_norm(osvc.priority);
                        faster_delay_s = other.last_delay_s;
                    }
                    let catchup_s = dist / (v_other_eff - v_focal_eff).max(1.0);
                    if catchup_s < best_catchup_s {
                        best_catchup_s = catchup_s;
                    }
                }
            } else if other.train.head_s() > focal.train.head_s() {
                let dist = other.train.head_s() - focal.train.head_s();
                if dist <= 25_000.0 {
                    let est_gap = dist / focal.consist.max_speed_m_s.max(15.0);
                    if est_gap < ahead_gap_s {
                        ahead_gap_s = est_gap;
                    }
                }
            }
        }

        let j = &self.junctions[dec.junction_idx];
        let loop_occ = j.loop_circuits.iter().any(|c| occ_by_cid.contains_key(c));
        let tod_angle = TAU * (self.t.rem_euclid(86_400.0) / 86_400.0);
        let regime_id = match self.active_regime {
            SeasonalRegime::Normal => 0.0,
            SeasonalRegime::Monsoon => 0.5,
            SeasonalRegime::WinterFog => 1.0,
        };
        let loop_restart_cost_norm = match focal_svc.priority {
            TrainPriority::Freight => 240.0_f32 / 300.0,
            TrainPriority::Premium | TrainPriority::Express => 120.0_f32 / 300.0,
            TrainPriority::SuburbanEmu => 45.0_f32 / 300.0,
        };

        let focal_feats = [
            priority_norm(focal_svc.priority),
            (focal.train.speed() / focal.consist.max_speed_m_s.max(1.0)).clamp(0.0, 1.0) as f32,
            (focal.last_delay_s / 1_800.0).clamp(-1.0, 5.0) as f32,
            (best_gap_s / 900.0).clamp(0.0, 1.0) as f32,
            faster_prio,
            if loop_occ { 1.0 } else { 0.0 },
            (focal.continuous_hold_s / 1_200.0).clamp(0.0, 2.0) as f32,
            tod_angle.sin() as f32,
            tod_angle.cos() as f32,
            regime_id,
            (ahead_gap_s / 900.0).clamp(0.0, 1.0) as f32,
            (faster_delay_s / 1_800.0).clamp(-1.0, 5.0) as f32,
            (platoon_w / 25.0).clamp(0.0, 2.0) as f32,
            (best_catchup_s / 900.0).clamp(0.0, 2.0) as f32,
            eff_speed_ratio,
            loop_restart_cost_norm,
            0.0_f32,
            0.0_f32,
        ];

        RlObservation {
            node_feats,
            adj_mask: *adj_mask,
            focal_feats,
            action_mask: dec.action_mask,
        }
    }

    fn build_summary(&self) -> EpisodeSummary {
        let trains_scheduled = self.services.len();
        let trains_completed = self.completed.len();
        let freight_completed = self
            .completed
            .iter()
            .filter(|r| r.source == "freight")
            .count();

        let priority_weighted_delay_s: f64 = self
            .completed
            .iter()
            .map(|r| priority_weight(r.priority) * r.final_delay_s.max(0.0))
            .sum();

        let mut exp_delays: Vec<f64> = self
            .completed
            .iter()
            .filter(|r| matches!(r.priority, TrainPriority::Premium | TrainPriority::Express))
            .map(|r| r.final_delay_s)
            .collect();
        let mut emu_delays: Vec<f64> = self
            .completed
            .iter()
            .filter(|r| r.priority == TrainPriority::SuburbanEmu)
            .map(|r| r.final_delay_s)
            .collect();
        exp_delays.sort_by(|a, b| a.total_cmp(b));
        emu_delays.sort_by(|a, b| a.total_cmp(b));

        EpisodeSummary {
            seed: self.current_seed,
            trains_scheduled,
            trains_completed,
            completion_rate: if trains_scheduled > 0 {
                trains_completed as f64 / trains_scheduled as f64
            } else {
                1.0
            },
            priority_weighted_delay_s,
            express_p50_delay_s: quantile(&exp_delays, 0.50),
            express_p90_delay_s: quantile(&exp_delays, 0.90),
            emu_p50_delay_s: quantile(&emu_delays, 0.50),
            emu_p90_delay_s: quantile(&emu_delays, 0.90),
            freight_scheduled: self.freight_scheduled,
            freight_completed,
            loop_overtakes: self.loop_overtakes,
            spads: self.spads,
            collisions: self.collisions,
            decision_steps: self.decision_steps,
            sim_train_hours: self.total_train_sim_s / 3600.0,
        }
    }

    fn refresh_mps(&mut self) {
        let fog_cap = if self.fog_active {
            self.active_fog_cap_m_s
        } else {
            None
        };
        for (i, &bm) in self.base_mps.iter().enumerate() {
            self.graph.mps[i] = match fog_cap {
                Some(fc) => bm.min(fc),
                None => bm,
            };
        }
        for (co, &is_on) in self.caution_orders.iter().zip(self.active_tsrs.iter()) {
            if is_on {
                let idx = co.circuit_id.index();
                if idx < self.graph.mps.len() {
                    self.graph.mps[idx] = self.graph.mps[idx].min(co.speed_limit_m_s);
                }
            }
        }
        for act in &mut self.active {
            let mut cum_s = 0.0;
            act.speed_restrictions.clear();
            for &cid in act.train.route() {
                act.speed_restrictions.push(SpeedRestriction {
                    start_s: cum_s,
                    limit_m_s: self.graph.mps[cid.index()],
                });
                cum_s += self.graph.lengths[cid.index()];
            }
        }
    }

    fn collect_occupied(&self) -> HashSet<CircuitId> {
        let mut occ = HashSet::new();
        for a in &self.active {
            for &cid in a.train.occupied_circuits() {
                occ.insert(cid);
            }
        }
        occ
    }

    fn splice_route(&mut self, active_idx: usize, route_id: RouteId) {
        let def = &self.ei.routes[route_id.index()];
        if def.path_circuits.is_empty() {
            return;
        }
        let act = &mut self.active[active_idx];
        let cur_route = act.train.route();
        let Some(start_pos) = cur_route.iter().position(|&c| c == def.path_circuits[0]) else {
            return;
        };
        let end_pos = start_pos + def.path_circuits.len();
        if end_pos > cur_route.len() {
            return;
        }
        let head_pos = cur_route
            .iter()
            .position(|&c| c == act.train.head_circuit())
            .unwrap_or(0);
        if head_pos >= start_pos {
            return;
        }
        if end_pos < cur_route.len() {
            let last_c = def.path_circuits[def.path_circuits.len() - 1];
            let next_c = cur_route[end_pos];
            let connected = match act.train.traversal_dir() {
                TraversalDir::Forward => {
                    self.graph.next_normal[last_c.index()] == Some(next_c)
                        || self.graph.next_reverse[last_c.index()] == Some(next_c)
                }
                TraversalDir::Backward => {
                    self.graph.prev_normal[last_c.index()] == Some(next_c)
                        || self.graph.prev_reverse[last_c.index()] == Some(next_c)
                }
            };
            if !connected {
                return;
            }
        }

        let mut new_route = cur_route.to_vec();
        new_route[start_pos..end_pos].copy_from_slice(&def.path_circuits);
        if let Ok(updated) = MultiBlockTrain::new_with_dir(
            new_route,
            &self.graph,
            act.train.length(),
            act.train.head_s(),
            act.train.speed(),
            act.train.traversal_dir(),
        ) {
            let (stop_signals, speed_restrictions) =
                index_route_features(&updated, &self.graph, &self.circuit_stop_signals);
            let next_signal_idx = stop_signals.partition_point(|&(_, s)| s < updated.head_s());
            act.train = updated;
            act.stop_signals = stop_signals;
            act.speed_restrictions = speed_restrictions;
            act.next_signal_idx = next_signal_idx;
        }
    }
}

fn build_local_subgraph(
    graph: &TrackGraph,
    center: CircuitId,
) -> (Vec<CircuitId>, [[f32; N_LOCAL]; N_LOCAL]) {
    let mut visited: Vec<CircuitId> = Vec::with_capacity(N_LOCAL);
    let mut seen: HashSet<CircuitId> = HashSet::new();
    let mut q: VecDeque<(CircuitId, usize)> = VecDeque::new();
    seen.insert(center);
    q.push_back((center, 0));

    while let Some((cid, depth)) = q.pop_front() {
        visited.push(cid);
        if visited.len() >= N_LOCAL {
            break;
        }
        if depth >= 8 {
            continue;
        }
        let idx = cid.index();
        for &nb in &[
            graph.next_normal[idx],
            graph.next_reverse[idx],
            graph.prev_normal[idx],
            graph.prev_reverse[idx],
        ] {
            if let Some(nc) = nb {
                if seen.insert(nc) {
                    q.push_back((nc, depth + 1));
                }
            }
        }
    }

    let mut pos_map: HashMap<CircuitId, usize> = HashMap::new();
    for (i, &c) in visited.iter().enumerate() {
        pos_map.insert(c, i);
    }

    let mut adj = [[0.0_f32; N_LOCAL]; N_LOCAL];
    for (i, &c) in visited.iter().enumerate() {
        adj[i][i] = 1.0; // self-loop
        let idx = c.index();
        for &nb in &[
            graph.next_normal[idx],
            graph.next_reverse[idx],
            graph.prev_normal[idx],
            graph.prev_reverse[idx],
        ] {
            if let Some(nc) = nb {
                if let Some(&j) = pos_map.get(&nc) {
                    adj[i][j] = 1.0;
                    adj[j][i] = 1.0;
                }
            }
        }
    }

    (visited, adj)
}

fn index_route_features(
    train: &MultiBlockTrain,
    graph: &TrackGraph,
    circuit_stop_signals: &HashMap<CircuitId, Vec<(SignalId, f64, TraversalDir)>>,
) -> (Vec<(SignalId, f64)>, Vec<SpeedRestriction>) {
    let mut stop_signals = Vec::new();
    let mut restrictions = Vec::new();
    let mut cum_s = 0.0;
    let dir = train.traversal_dir();

    for &cid in train.route() {
        if let Some(sigs) = circuit_stop_signals.get(&cid) {
            for &(sid, offset_m, sdir) in sigs {
                if sdir == dir {
                    stop_signals.push((sid, cum_s + offset_m));
                }
            }
        }
        restrictions.push(SpeedRestriction {
            start_s: cum_s,
            limit_m_s: graph.mps[cid.index()],
        });
        cum_s += graph.lengths[cid.index()];
    }
    stop_signals.sort_by(|a, b| a.1.total_cmp(&b.1));
    (stop_signals, restrictions)
}

fn worst_grade_ahead(train: &MultiBlockTrain, graph: &TrackGraph, lookahead_end_s: f64) -> f64 {
    let head_s = train.head_s();
    let dir = train.traversal_dir();
    let mut worst = 0.0_f64;
    let mut cum_s = 0.0;
    for &cid in train.route() {
        let len = graph.lengths[cid.index()];
        let seg_end = cum_s + len;
        if seg_end >= head_s && cum_s <= lookahead_end_s {
            worst = worst.min(graph.grade_in_dir(cid, dir));
        }
        cum_s = seg_end;
        if cum_s > lookahead_end_s {
            break;
        }
    }
    worst
}

#[inline]
fn priority_weight(p: TrainPriority) -> f64 {
    match p {
        TrainPriority::Premium => 4.0,
        TrainPriority::Express => 3.0,
        TrainPriority::SuburbanEmu => 1.5,
        TrainPriority::Freight => 0.5,
    }
}

#[inline]
fn priority_norm(p: TrainPriority) -> f32 {
    match p {
        TrainPriority::Premium => 1.0,
        TrainPriority::Express => 0.75,
        TrainPriority::SuburbanEmu => 0.40,
        TrainPriority::Freight => 0.15,
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}
