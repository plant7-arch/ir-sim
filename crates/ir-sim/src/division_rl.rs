use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::TAU;

use ir_core::{CircuitId, Direction, MultiBlockTrain, TrackGraph, TrackKind, TraversalDir};
use ir_interlocking::{
    kavach::count_spads_in_step, supervise_control, Aspect, DispatchAction, InterlockingState,
    KavachConfig, PointPosition, RouteId, SignalId, SpeedRestriction,
};
use ir_physics::{step_train, TrainConsist, TrainControl};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::clock::{EventClock, SimEventKind};
use crate::disruptions::{
    generate_caution_orders, generate_division_disruptions, generate_stress_preset_disruptions,
    is_fog_window, CautionOrder, DelayProfile, DivisionDisruption, ScenarioConfig, SeasonalRegime,
    StressPreset,
};
use crate::engine::SimConfig;
use crate::freight::generate_freight_services;
use crate::rl_env::{F_FOCAL, F_NODE, N_ACTIONS, N_LOCAL};
use crate::snapshot::{SectionId, SimWorld};
use crate::timetable::{CorridorDirection, TrainPriority, TrainService};
use crate::trace::{
    FrameTrainSample, TraceFrame, TraceGeometry, TraceMeta, TraceRecorder, TraceTrainMeta,
};

pub const F_COORD: usize = 20;
pub const N_COORD_ACTIONS: usize = 2;

/// Audited section-boundary transition record for conservation verification.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionHandoff {
    pub train_id: usize,
    pub from_section: SectionId,
    pub to_section: SectionId,
    pub t_s: f64,
    pub speed_m_s: f64,
    pub length_m: f64,
    pub delay_s: f64,
}

/// Two-level hierarchical observation returned by `DivisionRlEnv`.
#[derive(Debug, Clone)]
pub struct DivisionObservation {
    /// `1` = Level 1 Division Coordinator (`Discrete(2)`), `2` = Level 2 Local Junction (`Discrete(5)`).
    pub decision_level: u8,
    pub coord_feats: [f32; F_COORD],
    pub coord_mask: [bool; N_COORD_ACTIONS],
    pub node_feats: [[f32; F_NODE]; N_LOCAL],
    pub adj_mask: [[f32; N_LOCAL]; N_LOCAL],
    pub focal_feats: [f32; F_FOCAL],
    pub local_mask: [bool; N_ACTIONS],
}

impl Default for DivisionObservation {
    fn default() -> Self {
        Self {
            decision_level: 2,
            coord_feats: [0.0; F_COORD],
            coord_mask: [true, false],
            node_feats: [[0.0; F_NODE]; N_LOCAL],
            adj_mask: [[0.0; N_LOCAL]; N_LOCAL],
            focal_feats: [0.0; F_FOCAL],
            local_mask: [true, false, false, false, false],
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct DivisionEpisodeSummary {
    pub seed: u64,
    pub trains_scheduled: usize,
    pub trains_completed: usize,
    pub completion_rate: f64,
    pub priority_weighted_delay_s: f64,
    pub express_p50_delay_s: f64,
    pub express_p90_delay_s: f64,
    pub emu_p50_delay_s: f64,
    pub emu_p90_delay_s: f64,
    pub freight_p50_delay_s: f64,
    pub freight_scheduled: usize,
    pub freight_completed: usize,
    pub loop_overtakes: usize,
    pub dynamic_reroutes: usize,
    pub handoffs_logged: usize,
    pub handoff_violations: usize,
    pub spads: usize,
    pub collisions: usize,
    pub decision_steps: usize,
    pub coord_decisions: usize,
    pub local_decisions: usize,
    pub sl_token_decisions: usize,
    pub sl_yields: usize,
    pub merge_decisions: usize,
    pub merge_yields: usize,
    pub sim_train_hours: f64,
}

#[derive(Debug, Clone)]
pub struct DivisionStepOutcome {
    pub obs: DivisionObservation,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub terminal_info: Option<DivisionEpisodeSummary>,
}

/// Real-time KPI snapshot emitted during live interactive browser simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveKpiSnapshot {
    pub t_s: f64,
    pub active_trains: usize,
    pub completed_trains: usize,
    pub scheduled_trains: usize,
    pub pwd_s: f64,
    pub p50_delay_s: f64,
    pub p90_delay_s: f64,
    pub max_delay_s: f64,
    pub kavach_interventions: usize,
    pub spads: usize,
    pub collisions: usize,
    pub handoff_violations: usize,
    pub dynamic_reroutes: usize,
    pub loop_overtakes: usize,
    pub sl_yields: usize,
    pub merge_yields: usize,
    pub active_disruptions: Vec<String>,
}

#[derive(Debug, Clone)]
struct JunctionSpec {
    home_app_circuit: CircuitId,
    loop_circuits: Vec<CircuitId>,
    main_in_route: RouteId,
    loop_in_route: RouteId,
    loop_out_route: RouteId,
    is_single_line: bool,
}

#[derive(Debug, Clone)]
struct MergeSpec {
    target_tc: CircuitId,
    route_id: RouteId,
    approach_circuit: Option<CircuitId>,
}

#[derive(Debug, Clone, Copy)]
enum LocalDecisionContext {
    DoubleTrackOvertake,
    SingleLineToken { opp_prio_diff: f32 },
    ConvergingMerge { opp_prio_diff: f32 },
}

#[derive(Debug, Clone, Copy)]
enum PendingDecision {
    Coordinator {
        service_idx: usize,
        coord_mask: [bool; N_COORD_ACTIONS],
    },
    LocalJunction {
        active_idx: usize,
        junction_idx: usize,
        local_mask: [bool; N_ACTIONS],
        context: LocalDecisionContext,
    },
    SingleLineTokenEntry {
        active_idx: usize,
        sl_idx: usize,
        route_id: RouteId,
        local_mask: [bool; N_ACTIONS],
        opp_prio_diff: f32,
    },
    ConvergingMerge {
        active_idx: usize,
        merge_idx: usize,
        local_mask: [bool; N_ACTIONS],
        opp_prio_diff: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DwellState {
    Running,
    Dwelling { depart_at_s: f64 },
}

#[derive(Clone)]
struct DivActiveTrain {
    service_idx: usize,
    assigned_corridor: String,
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
    last_section: SectionId,
    expected_length_m: f64,
}

#[derive(Debug, Clone)]
struct CompletedRec {
    priority: TrainPriority,
    source: String,
    final_delay_s: f64,
}

/// Event-driven, Two-Level Hierarchical Multi-Corridor Division RL Environment.
pub struct DivisionRlEnv {
    sim_cfg: SimConfig,
    scenario_template: ScenarioConfig,
    mixed_regime: bool,
    stress_preset: StressPreset,
    enable_disruptions: bool,
    explicit_disruptions: Vec<DivisionDisruption>,
    active_regime: SeasonalRegime,
    active_fog_cap_m_s: Option<f64>,
    base_world: SimWorld,
    delay_profile: Option<DelayProfile>,

    // Static division indices
    junctions: Vec<JunctionSpec>,
    home_sig_to_junction: HashMap<SignalId, usize>,
    loop_sig_to_junction: HashMap<SignalId, usize>,
    merge_specs: Vec<MergeSpec>,
    merge_sig_to_spec: HashMap<SignalId, usize>,
    junction_merge_target: HashMap<usize, (CircuitId, Option<CircuitId>)>,
    signal_routes: HashMap<SignalId, Vec<(RouteId, usize, bool)>>,
    circuit_stop_signals: HashMap<CircuitId, Vec<(SignalId, f64, TraversalDir)>>,
    base_mps: Vec<f64>,
    junction_subgraphs: Vec<(Vec<CircuitId>, [[f32; N_LOCAL]; N_LOCAL])>,
    merge_subgraphs: Vec<(Vec<CircuitId>, [[f32; N_LOCAL]; N_LOCAL])>,
    sl_subgraphs: Vec<(Vec<CircuitId>, [[f32; N_LOCAL]; N_LOCAL])>,

    // Episode mutable state
    current_seed: u64,
    graph: TrackGraph,
    ei: InterlockingState,
    services: Vec<TrainService>,
    freight_scheduled: usize,
    caution_orders: Vec<CautionOrder>,
    active_tsrs: Vec<bool>,
    disruptions: Vec<DivisionDisruption>,
    blocked_circuits: HashSet<CircuitId>,
    hwh_platform_cap: usize,
    bwn_platform_cap: usize,
    fog_active: bool,
    clock: EventClock,
    t: f64,
    end_time: f64,
    delayed_spawns: Vec<usize>,
    pending_coord_spawns: VecDeque<usize>,
    active: Vec<DivActiveTrain>,
    completed: Vec<CompletedRec>,
    handoffs: Vec<SectionHandoff>,
    handoff_violations: usize,
    seen_completed_ids: HashSet<usize>,
    prev_occupied: HashSet<CircuitId>,
    occ_stamp: Vec<u32>,
    stamp_counter: u32,
    pending_decision: Option<PendingDecision>,
    loop_overtakes: usize,
    dynamic_reroutes: usize,
    spads: usize,
    collisions: usize,
    decision_steps: usize,
    coord_decisions: usize,
    local_decisions: usize,
    sl_token_decisions: usize,
    sl_yields: usize,
    merge_decisions: usize,
    merge_yields: usize,
    total_train_sim_s: f64,
    episode_done: bool,
    trace_interval_s: f64,
    trace: Option<TraceRecorder>,
}

impl Clone for DivisionRlEnv {
    fn clone(&self) -> Self {
        Self {
            sim_cfg: self.sim_cfg,
            scenario_template: self.scenario_template.clone(),
            mixed_regime: self.mixed_regime,
            stress_preset: self.stress_preset,
            enable_disruptions: self.enable_disruptions,
            explicit_disruptions: self.explicit_disruptions.clone(),
            active_regime: self.active_regime,
            active_fog_cap_m_s: self.active_fog_cap_m_s,
            base_world: self.base_world.clone(),
            delay_profile: self.delay_profile.clone(),
            junctions: self.junctions.clone(),
            home_sig_to_junction: self.home_sig_to_junction.clone(),
            loop_sig_to_junction: self.loop_sig_to_junction.clone(),
            merge_specs: self.merge_specs.clone(),
            merge_sig_to_spec: self.merge_sig_to_spec.clone(),
            junction_merge_target: self.junction_merge_target.clone(),
            signal_routes: self.signal_routes.clone(),
            circuit_stop_signals: self.circuit_stop_signals.clone(),
            base_mps: self.base_mps.clone(),
            junction_subgraphs: self.junction_subgraphs.clone(),
            merge_subgraphs: self.merge_subgraphs.clone(),
            sl_subgraphs: self.sl_subgraphs.clone(),
            current_seed: self.current_seed,
            graph: self.graph.clone(),
            ei: self.ei.clone(),
            services: self.services.clone(),
            freight_scheduled: self.freight_scheduled,
            caution_orders: self.caution_orders.clone(),
            active_tsrs: self.active_tsrs.clone(),
            disruptions: self.disruptions.clone(),
            blocked_circuits: self.blocked_circuits.clone(),
            hwh_platform_cap: self.hwh_platform_cap,
            bwn_platform_cap: self.bwn_platform_cap,
            fog_active: self.fog_active,
            clock: self.clock.clone(),
            t: self.t,
            end_time: self.end_time,
            delayed_spawns: self.delayed_spawns.clone(),
            pending_coord_spawns: self.pending_coord_spawns.clone(),
            active: self.active.clone(),
            completed: self.completed.clone(),
            handoffs: Vec::new(),
            handoff_violations: self.handoff_violations,
            seen_completed_ids: self.seen_completed_ids.clone(),
            prev_occupied: self.prev_occupied.clone(),
            occ_stamp: self.occ_stamp.clone(),
            stamp_counter: self.stamp_counter,
            pending_decision: self.pending_decision,
            loop_overtakes: self.loop_overtakes,
            dynamic_reroutes: self.dynamic_reroutes,
            spads: self.spads,
            collisions: self.collisions,
            decision_steps: self.decision_steps,
            coord_decisions: self.coord_decisions,
            local_decisions: self.local_decisions,
            sl_token_decisions: self.sl_token_decisions,
            sl_yields: self.sl_yields,
            merge_decisions: self.merge_decisions,
            merge_yields: self.merge_yields,
            total_train_sim_s: self.total_train_sim_s,
            episode_done: self.episode_done,
            trace_interval_s: self.trace_interval_s,
            trace: None,
        }
    }
}

impl DivisionRlEnv {
    pub fn new(
        world: SimWorld,
        delay_profile: Option<DelayProfile>,
        scenario_template: ScenarioConfig,
    ) -> Self {
        let mut sim_cfg = SimConfig::default();
        if world.graph.num_circuits() > 1_000 {
            // Long ~275 km northern trunks need a 6h drain window for 23:55 departures;
            // 1.0 s fine_dt_s keeps Kavach braking exact (0 SPADs) while doubling full-division speed.
            sim_cfg.drain_s = 21_600.0;
            sim_cfg.fine_dt_s = 1.0;
        }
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

        let mut junctions = Vec::new();
        let mut home_sig_to_junction = HashMap::new();
        let mut loop_sig_to_junction = HashMap::new();
        for (&sig_id, cands) in &signal_routes {
            if cands.len() == 2 {
                let main_opt = cands.iter().find(|&&(_, _, is_div)| !is_div).copied();
                let loop_opt = cands.iter().find(|&&(_, _, is_div)| is_div).copied();
                if let (Some((m_rid, _, _)), Some((l_rid, _, _))) = (main_opt, loop_opt) {
                    let l_def = &world.ei.routes[l_rid.index()];
                    if let Some(loop_starter) = l_def.exit_signal {
                        if let Some(out_cands) = signal_routes.get(&loop_starter) {
                            if let Some(&(lo_rid, _, _)) = out_cands.first() {
                                let loop_circuits: Vec<CircuitId> = l_def
                                    .path_circuits
                                    .iter()
                                    .copied()
                                    .filter(|c| world.graph.kinds[c.index()] == TrackKind::Loop)
                                    .collect();
                                let is_sl = world.ei.routes[lo_rid.index()]
                                    .single_line_section
                                    .is_some();
                                let j_idx = junctions.len();
                                junctions.push(JunctionSpec {
                                    home_app_circuit: l_def.path_circuits[0],
                                    loop_circuits,
                                    main_in_route: m_rid,
                                    loop_in_route: l_rid,
                                    loop_out_route: lo_rid,
                                    is_single_line: is_sl,
                                });
                                home_sig_to_junction.insert(sig_id, j_idx);
                                loop_sig_to_junction.insert(loop_starter, j_idx);
                            }
                        }
                    }
                }
            }
        }

        let junction_subgraphs: Vec<_> = junctions
            .iter()
            .map(|j| build_local_subgraph(&world.graph, j.home_app_circuit))
            .collect();

        // Discover converging-junction merge signals: any target_tc shared as path_circuits[0]
        // by >= 2 distinct non-loop-exit entry signals (e.g. MERGE_* branch + mainline peer).
        let mut target_tc_entries: HashMap<CircuitId, Vec<(SignalId, RouteId, Option<CircuitId>)>> =
            HashMap::new();
        for (&sig_id, cands) in &signal_routes {
            if loop_sig_to_junction.contains_key(&sig_id) {
                continue;
            }
            for &(rid, _, is_div) in cands {
                if is_div {
                    continue;
                }
                let rdef = &world.ei.routes[rid.index()];
                if rdef.single_line_section.is_some() {
                    continue;
                }
                if let Some(&target_tc) = rdef.path_circuits.first() {
                    target_tc_entries.entry(target_tc).or_default().push((
                        sig_id,
                        rid,
                        rdef.approach_circuit,
                    ));
                }
            }
        }
        let mut merge_specs = Vec::new();
        let mut merge_sig_to_spec = HashMap::new();
        let mut junction_merge_target = HashMap::new();
        for (target_tc, entries) in &target_tc_entries {
            let distinct_sigs: HashSet<SignalId> = entries.iter().map(|&(s, _, _)| s).collect();
            if distinct_sigs.len() >= 2 {
                for &(sig_id, rid, app_tc) in entries {
                    if let Some(&j_idx) = home_sig_to_junction.get(&sig_id) {
                        junction_merge_target.insert(j_idx, (*target_tc, app_tc));
                    } else {
                        merge_sig_to_spec.entry(sig_id).or_insert_with(|| {
                            let m_idx = merge_specs.len();
                            merge_specs.push(MergeSpec {
                                target_tc: *target_tc,
                                route_id: rid,
                                approach_circuit: app_tc,
                            });
                            m_idx
                        });
                    }
                }
            }
        }
        let merge_subgraphs: Vec<_> = merge_specs
            .iter()
            .map(|m| build_local_subgraph(&world.graph, m.target_tc))
            .collect();
        let sl_subgraphs: Vec<_> = world
            .ei
            .single_line_sections
            .iter()
            .map(|sl| {
                let center = sl.circuits.first().copied().unwrap_or(CircuitId(0));
                build_local_subgraph(&world.graph, center)
            })
            .collect();

        let num_circuits = base_mps.len();
        let graph = world.graph.clone();
        let ei = world.ei.clone();
        let active_regime = scenario_template.regime;
        let active_fog_cap_m_s = scenario_template.fog_speed_cap_m_s;
        let hwh_cap = world
            .terminal_platforms
            .get("HWH")
            .map_or(6, |v| v.len().max(2));
        let bwn_cap = world
            .terminal_platforms
            .get("BWN")
            .map_or(4, |v| v.len().max(2));

        let mut env = Self {
            sim_cfg,
            scenario_template,
            mixed_regime: false,
            stress_preset: StressPreset::None,
            enable_disruptions: true,
            explicit_disruptions: Vec::new(),
            active_regime,
            active_fog_cap_m_s,
            base_world: world,
            delay_profile,
            junctions,
            home_sig_to_junction,
            loop_sig_to_junction,
            merge_specs,
            merge_sig_to_spec,
            junction_merge_target,
            signal_routes,
            circuit_stop_signals,
            base_mps,
            junction_subgraphs,
            merge_subgraphs,
            sl_subgraphs,
            current_seed: 0,
            graph,
            ei,
            services: Vec::new(),
            freight_scheduled: 0,
            caution_orders: Vec::new(),
            active_tsrs: Vec::new(),
            disruptions: Vec::new(),
            blocked_circuits: HashSet::new(),
            hwh_platform_cap: hwh_cap,
            bwn_platform_cap: bwn_cap,
            fog_active: false,
            clock: EventClock::new(),
            t: 0.0,
            end_time: sim_cfg.horizon_s + sim_cfg.drain_s,
            delayed_spawns: Vec::new(),
            pending_coord_spawns: VecDeque::new(),
            active: Vec::new(),
            completed: Vec::new(),
            handoffs: Vec::new(),
            handoff_violations: 0,
            seen_completed_ids: HashSet::new(),
            prev_occupied: HashSet::new(),
            occ_stamp: vec![0; num_circuits],
            stamp_counter: 0,
            pending_decision: None,
            loop_overtakes: 0,
            dynamic_reroutes: 0,
            spads: 0,
            collisions: 0,
            decision_steps: 0,
            coord_decisions: 0,
            local_decisions: 0,
            sl_token_decisions: 0,
            sl_yields: 0,
            merge_decisions: 0,
            merge_yields: 0,
            total_train_sim_s: 0.0,
            episode_done: false,
            trace_interval_s: 5.0,
            trace: None,
        };
        let seed = env.scenario_template.seed;
        let _ = env.reset(seed, false);
        env
    }

    pub fn with_mixed_regime(mut self, mixed: bool) -> Self {
        self.mixed_regime = mixed;
        if mixed {
            let seed = self.current_seed;
            let _ = self.reset(seed, false);
        }
        self
    }

    pub fn with_disruptions(mut self, enabled: bool) -> Self {
        self.enable_disruptions = enabled;
        self
    }

    pub fn with_explicit_disruptions(mut self, disruptions: Vec<DivisionDisruption>) -> Self {
        self.explicit_disruptions = disruptions;
        self
    }

    pub fn with_stress_preset(mut self, preset: StressPreset) -> Self {
        self.stress_preset = preset;
        if preset != StressPreset::None {
            let seed = self.current_seed;
            let _ = self.reset(seed, false);
        }
        self
    }

    pub fn with_trace_interval(mut self, interval_s: f64) -> Self {
        self.trace_interval_s = interval_s.max(1.0);
        self
    }

    /// Updates scenario regime, stress preset, and disruption toggle prior to `reset`.
    pub fn configure_scenario(
        &mut self,
        regime: SeasonalRegime,
        stress_preset: StressPreset,
        enable_disruptions: bool,
    ) {
        self.scenario_template.regime = regime;
        self.scenario_template.fog_speed_cap_m_s = if regime == SeasonalRegime::WinterFog {
            Some(75.0 / 3.6)
        } else {
            None
        };
        self.stress_preset = stress_preset;
        self.enable_disruptions = enable_disruptions;
    }

    #[inline]
    pub fn sim_time_s(&self) -> f64 {
        self.t
    }

    /// Earliest scheduled start time (seconds since midnight) among configured scenario disruptions.
    pub fn first_disruption_start_s(&self) -> Option<f64> {
        self.disruptions
            .iter()
            .map(|d| match d {
                DivisionDisruption::CorridorOutage { start_s, .. }
                | DivisionDisruption::TerminalPlatformOutage { start_s, .. } => *start_s,
            })
            .min_by(|a, b| a.total_cmp(b))
    }

    /// Returns a live KPI snapshot for streaming UI / Web Worker telemetry.
    pub fn live_kpis(&self) -> LiveKpiSnapshot {
        let mut pwd_s = 0.0_f64;
        let mut delays = Vec::with_capacity(self.completed.len() + self.active.len());
        for r in &self.completed {
            pwd_s += priority_weight(r.priority) * r.final_delay_s.max(0.0);
            delays.push(r.final_delay_s);
        }
        let mut kavach_interventions = 0usize;
        for a in &self.active {
            if a.last_kavach_braking {
                kavach_interventions += 1;
            }
            if a.next_stop_idx >= self.services[a.service_idx].stops.len() {
                continue;
            }
            let w = priority_weight(self.services[a.service_idx].priority);
            pwd_s += w * a.last_delay_s.max(0.0);
            delays.push(a.last_delay_s);
        }
        for &svc_idx in self
            .delayed_spawns
            .iter()
            .chain(self.pending_coord_spawns.iter())
        {
            let svc = &self.services[svc_idx];
            let w = priority_weight(svc.priority);
            pwd_s += w * (self.t - svc.stops[0].sch_departure_s).max(0.0);
        }
        delays.sort_by(|a, b| a.total_cmp(b));
        let max_delay_s = delays.last().copied().unwrap_or(0.0);

        let mut active_disruptions = Vec::new();
        for d in &self.disruptions {
            match d {
                DivisionDisruption::CorridorOutage {
                    corridor,
                    start_s,
                    end_s,
                    speed_cap_m_s,
                    ..
                } if self.t >= *start_s && self.t < *end_s => {
                    let rem_min = ((*end_s - self.t) / 60.0).ceil() as u64;
                    if *speed_cap_m_s <= 0.01 {
                        active_disruptions.push(format!("{corridor} hard outage ({rem_min}m left)"));
                    } else {
                        let kmh = (*speed_cap_m_s * 3.6).round() as u32;
                        active_disruptions
                            .push(format!("{corridor} {kmh} km/h TSR ({rem_min}m left)"));
                    }
                }
                DivisionDisruption::TerminalPlatformOutage {
                    terminal,
                    start_s,
                    end_s,
                    ..
                } if self.t >= *start_s && self.t < *end_s => {
                    let rem_min = ((*end_s - self.t) / 60.0).ceil() as u64;
                    active_disruptions
                        .push(format!("{terminal} platform outage ({rem_min}m left)"));
                }
                _ => {}
            }
        }
        if self.fog_active {
            active_disruptions.push("Winter Fog 75 km/h cap".to_string());
        }

        LiveKpiSnapshot {
            t_s: self.t,
            active_trains: self.active.len(),
            completed_trains: self.completed.len(),
            scheduled_trains: self.services.len(),
            pwd_s,
            p50_delay_s: quantile(&delays, 0.50),
            p90_delay_s: quantile(&delays, 0.90),
            max_delay_s,
            kavach_interventions,
            spads: self.spads,
            collisions: self.collisions,
            handoff_violations: self.handoff_violations,
            dynamic_reroutes: self.dynamic_reroutes,
            loop_overtakes: self.loop_overtakes,
            sl_yields: self.sl_yields,
            merge_yields: self.merge_yields,
            active_disruptions,
        }
    }

    /// Returns `{ meta, geometry, trains_meta }` for live browser VDU initialization.
    pub fn trace_header(
        &self,
        dispatcher_name: &str,
    ) -> Result<(TraceMeta, TraceGeometry, Vec<TraceTrainMeta>), String> {
        let Some(rec) = self.trace.as_ref() else {
            return Err("trace recording is not enabled on this DivisionRlEnv".to_string());
        };
        Ok(rec.header_parts(
            &self.base_world.name,
            self.end_time,
            self.services.len(),
            dispatcher_name,
        ))
    }

    /// Drains incremental `TraceFrame`s accumulated since the last call without clearing geometry.
    pub fn drain_trace_frames(&mut self) -> Vec<TraceFrame> {
        self.trace
            .as_mut()
            .map(TraceRecorder::drain_frames)
            .unwrap_or_default()
    }

    /// Drains dynamic corridor reassignments (e.g. Chord->Main reroutes) since the last call.
    pub fn drain_corridor_updates(&mut self) -> Vec<(u32, String)> {
        self.trace
            .as_mut()
            .map(TraceRecorder::drain_corridor_updates)
            .unwrap_or_default()
    }

    /// Injects a live disruption starting at `self.t` for `duration_s` seconds.
    ///
    /// Supported `kind` values: `"chord_outage"`, `"chord_tsr"`, `"main_outage"`, `"winter_fog"`.
    pub fn inject_live_disruption(
        &mut self,
        kind: &str,
        corridor_hint: &str,
        duration_s: f64,
    ) -> Result<String, String> {
        let dur = duration_s.max(60.0);
        let start_s = self.t;
        let end_s = start_s + dur;
        let is_full = self.base_world.corridor_routes.contains_key("hwh_bwn_chordUp");

        match kind {
            "winter_fog" => {
                self.active_regime = SeasonalRegime::WinterFog;
                self.active_fog_cap_m_s = Some(75.0 / 3.6);
                self.fog_active = true;
                self.clock.push(end_s, SimEventKind::FogCapChange(false));
                self.refresh_mps_and_disruptions();
                Ok(format!(
                    "Injected Winter Fog (75 km/h cap) for {:.0}m",
                    dur / 60.0
                ))
            }
            "chord_outage" | "chord_tsr" | "main_outage" => {
                let (default_corr, default_keys): (&str, [&str; 2]) = match kind {
                    "main_outage" => {
                        if is_full {
                            (
                                "hwh_bdc_bwn_main",
                                ["hwh_bdc_bwn_mainUp", "hwh_bdc_bwn_mainDown"],
                            )
                        } else {
                            ("Main", ["MainUp", "MainDown"])
                        }
                    }
                    _ => {
                        if is_full {
                            ("hwh_bwn_chord", ["hwh_bwn_chordUp", "hwh_bwn_chordDown"])
                        } else {
                            ("Chord", ["ChordUp", "ChordDown"])
                        }
                    }
                };

                let hint_up = format!("{corridor_hint}Up");
                let hint_dn = format!("{corridor_hint}Down");
                let (corridor_name, keys, target_frac, station_tag): (String, Vec<String>, f64, Option<String>) =
                    if let Some(st_code) = corridor_hint.strip_prefix("station:") {
                        let st_code = st_code.trim();
                        let mut counts: std::collections::BTreeMap<String, (usize, f64)> =
                            std::collections::BTreeMap::new();
                        for svc in &self.base_world.timetable {
                            if let Some(stop) =
                                svc.stops.iter().find(|s| s.station_code == st_code)
                            {
                                let entry = counts
                                    .entry(svc.corridor.clone())
                                    .or_insert((0, stop.chainage_m));
                                entry.0 += 1;
                            }
                        }
                        let (corr, stop_m) = if let Some((best_c, (_, m))) =
                            counts.into_iter().max_by_key(|(_, (cnt, _))| *cnt)
                        {
                            (best_c, m)
                        } else {
                            let st_m = self
                                .base_world
                                .stations
                                .iter()
                                .find(|s| s.code == st_code)
                                .map(|s| s.chainage_m)
                                .unwrap_or(self.base_world.corridor_length_m * 0.5);
                            let fallback_corr = [
                                default_corr,
                                "sdah_rha_gede",
                                "hwh_kgp_rhe_main",
                                "hwh_bdc_bwn_main",
                                "kgp_bls_bhc_main",
                            ]
                            .iter()
                            .copied()
                            .find(|c| {
                                self.base_world
                                    .corridor_routes
                                    .contains_key(&format!("{c}Up"))
                                    || self
                                        .base_world
                                        .corridor_routes
                                        .contains_key(&format!("{c}Down"))
                            })
                            .map(|s| s.to_string())
                            .or_else(|| {
                                self.base_world
                                    .corridor_routes
                                    .iter()
                                    .max_by_key(|(_, r)| r.len())
                                    .map(|(k, _)| {
                                        k.trim_end_matches("Up")
                                            .trim_end_matches("Down")
                                            .trim_end_matches("_slow")
                                            .to_string()
                                    })
                            })
                            .unwrap_or_else(|| default_corr.to_string());
                            (fallback_corr, st_m)
                        };
                        let clen = self
                            .base_world
                            .corridor_lengths_m
                            .get(&corr)
                            .copied()
                            .unwrap_or(self.base_world.corridor_length_m)
                            .max(1.0);
                        let frac = (stop_m / clen).clamp(0.0, 1.0);
                        let mut ks = vec![format!("{corr}Up"), format!("{corr}Down")];
                        let slow_u = format!("{corr}_slowUp");
                        let slow_d = format!("{corr}_slowDown");
                        if self.base_world.corridor_routes.contains_key(&slow_u) {
                            ks.push(slow_u);
                        }
                        if self.base_world.corridor_routes.contains_key(&slow_d) {
                            ks.push(slow_d);
                        }
                        (corr, ks, frac, Some(st_code.to_string()))
                    } else if !corridor_hint.is_empty()
                        && (self.base_world.corridor_routes.contains_key(&hint_up)
                            || self.base_world.corridor_routes.contains_key(&hint_dn))
                    {
                        (corridor_hint.to_string(), vec![hint_up, hint_dn], 0.5, None)
                    } else if self.base_world.corridor_routes.contains_key(default_keys[0])
                        || self.base_world.corridor_routes.contains_key(default_keys[1])
                    {
                        (
                            default_corr.to_string(),
                            vec![default_keys[0].to_string(), default_keys[1].to_string()],
                            0.5,
                            None,
                        )
                    } else {
                        let trunks = [
                            "sdah_rha_gede",
                            "hwh_kgp_rhe_main",
                            "hwh_bdc_bwn_main",
                            "kgp_bls_bhc_main",
                            "ddj_bt_bnj",
                        ];
                        let fallback = trunks
                            .iter()
                            .copied()
                            .find(|c| {
                                self.base_world
                                    .corridor_routes
                                    .contains_key(&format!("{c}Up"))
                                    || self
                                        .base_world
                                        .corridor_routes
                                        .contains_key(&format!("{c}Down"))
                            })
                            .map(|s| s.to_string())
                            .or_else(|| {
                                self.base_world
                                    .corridor_routes
                                    .iter()
                                    .max_by_key(|(_, r)| r.len())
                                    .map(|(k, _)| {
                                        k.trim_end_matches("Up")
                                            .trim_end_matches("Down")
                                            .trim_end_matches("_slow")
                                            .to_string()
                                    })
                            })
                            .unwrap_or_else(|| default_corr.to_string());
                        let up_k = format!("{fallback}Up");
                        let dn_k = format!("{fallback}Down");
                        (fallback, vec![up_k, dn_k], 0.5, None)
                    };

                let mut cids = Vec::new();
                for key in &keys {
                    if let Some(route) = self.base_world.corridor_routes.get(key) {
                        if !route.is_empty() {
                            let is_down = key.ends_with("Down");
                            let pos_frac = if is_down {
                                1.0 - target_frac
                            } else {
                                target_frac
                            };
                            let center =
                                ((pos_frac * route.len() as f64).round() as usize).min(route.len() - 1);
                            let span = 3.min(route.len());
                            let start_idx = center
                                .saturating_sub(span / 2)
                                .min(route.len().saturating_sub(span));
                            for &c in &route[start_idx..start_idx + span] {
                                cids.push(c);
                            }
                        }
                    }
                }
                if cids.is_empty() {
                    return Err(format!(
                        "no matching corridor circuits found for `{kind}` (hint=`{corridor_hint}`)"
                    ));
                }

                let speed_cap_m_s = if kind == "chord_tsr" {
                    25.0 / 3.6
                } else {
                    0.0
                };
                let disr_corridor = match &station_tag {
                    Some(st) => format!("{corridor_name}@{st}"),
                    None => corridor_name.clone(),
                };
                self.disruptions.push(DivisionDisruption::CorridorOutage {
                    corridor: disr_corridor,
                    circuit_ids: cids,
                    start_s,
                    end_s,
                    speed_cap_m_s,
                });
                self.clock.push(end_s, SimEventKind::DispatchDecision);
                self.refresh_mps_and_disruptions();

                let where_txt = match &station_tag {
                    Some(st) => format!("{st} ({corridor_name})"),
                    None => corridor_name,
                };
                let desc = if speed_cap_m_s <= 0.01 {
                    format!(
                        "Injected hard block outage at {where_txt} for {:.0}m",
                        dur / 60.0
                    )
                } else {
                    format!(
                        "Injected 25 km/h severe TSR at {where_txt} for {:.0}m",
                        dur / 60.0
                    )
                };
                Ok(desc)
            }
            other => Err(format!(
                "unknown disruption kind `{other}` (expected chord_outage, chord_tsr, main_outage, winter_fog)"
            )),
        }
    }

    /// Clear all active corridor outages, severe TSRs, and Winter Fog speed caps immediately.
    pub fn clear_live_disruptions(&mut self) -> String {
        let had_disr = !self.disruptions.is_empty();
        let had_fog = self.fog_active || self.active_fog_cap_m_s.is_some();
        self.disruptions.clear();
        self.active_regime = SeasonalRegime::Normal;
        self.active_fog_cap_m_s = None;
        self.fog_active = false;
        self.refresh_mps_and_disruptions();
        if had_disr || had_fog {
            "Cleared all active faults".to_string()
        } else {
            "No active faults to clear".to_string()
        }
    }

    /// Switch scenario live at the current simulation timestamp `self.t` without resetting the clock.
    pub fn apply_live_scenario(
        &mut self,
        regime: SeasonalRegime,
        stress_preset: StressPreset,
        enable_disruptions: bool,
    ) -> String {
        self.configure_scenario(regime, stress_preset, enable_disruptions);
        self.disruptions.clear();
        self.active_regime = regime;
        if regime == SeasonalRegime::WinterFog {
            self.active_fog_cap_m_s = Some(75.0 / 3.6);
            self.fog_active = true;
        } else {
            self.active_fog_cap_m_s = None;
            self.fog_active = false;
        }

        let start_s = self.t;
        match stress_preset {
            StressPreset::None | StressPreset::StressMix => {
                self.refresh_mps_and_disruptions();
                if regime == SeasonalRegime::WinterFog {
                    "Scenario -> Winter fog (75 km/h cap)".to_string()
                } else {
                    "Scenario -> Normal + TSRs".to_string()
                }
            }
            StressPreset::ChordOutage3h => {
                let _ = self.inject_live_disruption("chord_outage", "", 10_800.0);
                "Scenario -> Trunk outage (3h) active now".to_string()
            }
            StressPreset::ChordSevereTsr4h => {
                let _ = self.inject_live_disruption("chord_tsr", "", 14_400.0);
                "Scenario -> Severe TSR (4h) active now".to_string()
            }
            StressPreset::FogCompoundStress => {
                let _ = self.inject_live_disruption("chord_outage", "", 7_200.0);
                if let Some(plats) = self.base_world.terminal_platforms.get("HWH") {
                    if let Some(&pc) = plats.first() {
                        self.disruptions
                            .push(DivisionDisruption::TerminalPlatformOutage {
                                terminal: "HWH".to_string(),
                                platform_circuit: pc,
                                start_s,
                                end_s: start_s + 10_800.0,
                            });
                        self.clock.push(start_s + 10_800.0, SimEventKind::DispatchDecision);
                    }
                }
                self.refresh_mps_and_disruptions();
                "Scenario -> Fog + compound active now".to_string()
            }
        }
    }

    /// 1-step counterfactual rollout: clones `self`, applies `first_action`, rolls out with exact FCFS
    /// local + Outage-Aware Coordinator up to `start_t + horizon_s`, and returns total weighted delay at horizon.
    pub fn rollout_fcfs_pwd(&self, first_action: usize, horizon_s: f64) -> f64 {
        let mut sim = self.clone();
        let target_t = (sim.t + horizon_s).min(sim.end_time);
        sim.end_time = target_t;

        let Ok(mut outcome) = sim.step(first_action) else {
            return f64::INFINITY;
        };
        while !outcome.terminated && sim.t < target_t {
            let obs = &outcome.obs;
            let act = if obs.decision_level == 1 {
                let cf = obs.coord_feats;
                let cm = obs.coord_mask;
                if cf[4] > 0.5 && cf[12] <= 0.5 && cm[1] {
                    1
                } else if cm[0] {
                    0
                } else {
                    1
                }
            } else {
                let m = obs.local_mask;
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
            };
            match sim.step(act) {
                Ok(next) => outcome = next,
                Err(_) => break,
            }
        }

        let mut pwd = 0.0_f64;
        for r in &sim.completed {
            pwd += priority_weight(r.priority) * r.final_delay_s.max(0.0);
        }
        for a in &sim.active {
            if a.next_stop_idx >= sim.services[a.service_idx].stops.len() {
                continue;
            }
            let w = priority_weight(sim.services[a.service_idx].priority);
            pwd += w * a.last_delay_s.max(0.0);
        }
        for &svc_idx in sim
            .delayed_spawns
            .iter()
            .chain(sim.pending_coord_spawns.iter())
        {
            let svc = &sim.services[svc_idx];
            let w = priority_weight(svc.priority);
            pwd += w * (sim.t - svc.stops[0].sch_departure_s).max(0.0);
        }
        pwd
    }

    /// Evaluates `action_a` and `action_b` in parallel (`rayon::join`, or sequentially when
    /// `parallel` is disabled) over `horizon_s` simulated seconds.
    pub fn rollout_pair_pwd(&self, action_a: usize, action_b: usize, horizon_s: f64) -> (f64, f64) {
        #[cfg(feature = "parallel")]
        {
            rayon::join(
                || self.rollout_fcfs_pwd(action_a, horizon_s),
                || self.rollout_fcfs_pwd(action_b, horizon_s),
            )
        }
        #[cfg(not(feature = "parallel"))]
        {
            (
                self.rollout_fcfs_pwd(action_a, horizon_s),
                self.rollout_fcfs_pwd(action_b, horizon_s),
            )
        }
    }

    fn primary_chord_id(&self) -> &str {
        if self.base_world.corridor_routes.contains_key("hwh_bwn_chordUp") {
            "hwh_bwn_chord"
        } else {
            "Chord"
        }
    }

    fn primary_main_id(&self) -> &str {
        if self.base_world.corridor_routes.contains_key("hwh_bdc_bwn_mainUp") {
            "hwh_bdc_bwn_main"
        } else {
            "Main"
        }
    }

    pub fn handoffs(&self) -> &[SectionHandoff] {
        &self.handoffs
    }

    pub fn debug_unfinished(&self) -> (HashMap<String, usize>, HashMap<String, usize>) {
        let mut act_map: HashMap<String, usize> = HashMap::new();
        for a in &self.active {
            let svc = &self.services[a.service_idx];
            let sch_dep = svc.stops.first().map_or(0.0, |s| s.sch_departure_s);
            let sch_arr = svc.stops.last().map_or(0.0, |s| s.sch_arrival_s);
            let total_km = a.train.route_length() / 1000.0;
            let cur_km = a.train.head_s() / 1000.0;
            let next_sig = a.stop_signals.get(a.next_signal_idx).map(|&(sid, s)| {
                (self.ei.signals[sid.index()].name.clone(), s, self.ei.aspect(sid))
            });
            let state_str = if a.train.speed() > 0.5 {
                format!("moving ({:.1} m/s)", a.train.speed())
            } else if matches!(a.dwell, DwellState::Dwelling { .. }) {
                format!("{:?}", a.dwell)
            } else {
                format!("held at {:?}", next_sig)
            };
            println!(
                "  [ACTIVE]  id={} | class={:?} ({}) | corr={} ({:?}) | sch_dep={:.0}s | sch_arr={:.0}s | {:.2}/{:.2} km | state={} | end_time={:.0}s",
                svc.train_no, svc.priority, svc.name, a.assigned_corridor, svc.direction, sch_dep, sch_arr, cur_km, total_km, state_str, self.end_time
            );
            *act_map.entry(a.assigned_corridor.clone()).or_default() += 1;
        }
        let mut del_map: HashMap<String, usize> = HashMap::new();
        for &si in self.delayed_spawns.iter().chain(self.pending_coord_spawns.iter()) {
            let svc = &self.services[si];
            let sch_dep = svc.stops.first().map_or(0.0, |s| s.sch_departure_s);
            let sch_arr = svc.stops.last().map_or(0.0, |s| s.sch_arrival_s);
            let total_km = self
                .base_world
                .corridor_lengths_m
                .get(&svc.corridor)
                .copied()
                .unwrap_or(0.0)
                / 1000.0;
            println!(
                "  [DELAYED] id={} | class={:?} ({}) | corr={} ({:?}) | sch_dep={:.0}s | sch_arr={:.0}s | 0.00/{:.2} km | state=waiting to spawn | end_time={:.0}s",
                svc.train_no, svc.priority, svc.name, svc.corridor, svc.direction, sch_dep, sch_arr, total_km, self.end_time
            );
            *del_map.entry(svc.corridor.clone()).or_default() += 1;
        }
        (act_map, del_map)
    }

    pub fn reset(&mut self, seed: u64, record_trace: bool) -> DivisionObservation {
        self.reset_with_label(seed, record_trace, None)
    }

    pub fn reset_with_label(
        &mut self,
        seed: u64,
        record_trace: bool,
        dispatcher_label: Option<&str>,
    ) -> DivisionObservation {
        self.current_seed = seed;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        // Resolve episode preset (supporting 25/25/25/25 StressMix training mode)
        let ep_preset = match self.stress_preset {
            StressPreset::StressMix => {
                let b = (seed.wrapping_mul(2_654_435_761) >> 16) % 4;
                match b {
                    0 => StressPreset::None,
                    1 => StressPreset::ChordOutage3h,
                    2 => StressPreset::ChordSevereTsr4h,
                    _ => StressPreset::FogCompoundStress,
                }
            }
            other => other,
        };

        let mut freight_count = self.scenario_template.freight_trains_per_day;
        match ep_preset {
            StressPreset::ChordOutage3h => {
                self.active_regime = SeasonalRegime::Normal;
                self.active_fog_cap_m_s = None;
                freight_count = freight_count.max(60);
            }
            StressPreset::ChordSevereTsr4h => {
                self.active_regime = SeasonalRegime::Monsoon;
                self.active_fog_cap_m_s = None;
                freight_count = freight_count.max(60);
            }
            StressPreset::FogCompoundStress => {
                self.active_regime = SeasonalRegime::WinterFog;
                self.active_fog_cap_m_s = Some(75.0 / 3.6);
                freight_count = freight_count.max(60);
            }
            StressPreset::None | StressPreset::StressMix => {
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
            }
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
        if self.scenario_template.enable_freight && freight_count > 0
        {
            let hwh_st = self
                .base_world
                .stations
                .iter()
                .find(|s| s.code == "HWH")
                .cloned()
                .unwrap_or_else(|| self.base_world.stations[0].clone());
            let bwn_st = self
                .base_world
                .stations
                .iter()
                .find(|s| s.code == "BWN")
                .cloned()
                .unwrap_or_else(|| self.base_world.stations.last().unwrap().clone());
            let chord_id = self.primary_chord_id().to_string();
            let chord_len = self
                .base_world
                .corridor_lengths_m
                .get(&chord_id)
                .copied()
                .unwrap_or(self.base_world.corridor_length_m);
            let mut freight = generate_freight_services(
                chord_len,
                &[hwh_st, bwn_st],
                freight_count,
                &mut rng,
            );
            let is_mega = self
                .base_world
                .corridor_routes
                .contains_key("kgp_adl_dkae_bwn_thruUp")
                && self
                    .base_world
                    .corridor_routes
                    .contains_key("kgp_adl_dkae_rha_thruUp");
            let has_north = self
                .base_world
                .corridor_routes
                .contains_key("bwn_bhw_sahibganjUp")
                && self
                    .base_world
                    .corridor_routes
                    .contains_key("bdc_kwae_az_bhwUp");
            let has_chord = self
                .base_world
                .corridor_routes
                .contains_key(&format!("{chord_id}Up"));

            // For non-Howrah divisions (e.g., Sealdah, Kharagpur), auto-select up to 3 longest
            // double-track trunk corridors (those whose Up route has no single-line sections).
            let generic_trunks: Vec<String> = if !is_mega && !has_north && !has_chord {
                let mut cands: Vec<(String, f64)> = self
                    .base_world
                    .corridor_lengths_m
                    .iter()
                    .filter(|(cid, _)| {
                        if let Some(up_r) = self.base_world.corridor_routes.get(&format!("{cid}Up")) {
                            let is_sl = up_r.iter().any(|&c| {
                                self.base_world
                                    .ei
                                    .single_line_sections
                                    .iter()
                                    .any(|sl| sl.circuits.contains(&c))
                            });
                            !is_sl && up_r.len() >= 4
                        } else {
                            false
                        }
                    })
                    .map(|(cid, &len)| (cid.clone(), len))
                    .collect();
                cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                cands.into_iter().take(3).map(|(cid, _)| cid).collect()
            } else {
                Vec::new()
            };

            let route_len_for = |corr: &str, dir: CorridorDirection| -> f64 {
                if let Some(&l) = self.base_world.corridor_lengths_m.get(corr) {
                    return l;
                }
                let d = match dir {
                    CorridorDirection::Up => "Up",
                    CorridorDirection::Down => "Down",
                };
                self.base_world
                    .corridor_routes
                    .get(&format!("{corr}{d}"))
                    .map(|r| r.iter().map(|c| self.graph.lengths[c.index()]).sum())
                    .unwrap_or(self.base_world.corridor_length_m)
            };

            for (fi, fsvc) in freight.iter_mut().enumerate() {
                if is_mega {
                    // 20% (= 40 of 200 rakes/day) cross-zone freight via ACCL (ADL-DKAE) & Vivekananda Setu
                    let target_corr = match fi % 10 {
                        0 => "kgp_adl_dkae_bwn_thru",
                        1 => "kgp_adl_dkae_rha_thru",
                        2 | 3 => chord_id.as_str(),
                        4 => "bwn_bhw_sahibganj",
                        5 => "bdc_kwae_az_bhw",
                        6 => "sdah_rha_gede",
                        7 | 8 => "hwh_kgp_rhe_main",
                        _ => "kgp_bls_bhc_main",
                    };
                    fsvc.corridor = target_corr.to_string();
                    fsvc.reroutable = target_corr == chord_id;
                    let clen = route_len_for(target_corr, fsvc.direction);
                    if let Some(last) = fsvc.stops.last_mut() {
                        last.chainage_m = clen;
                        let avg_v = if fsvc.consist_kind == crate::timetable::ConsistKind::Wag9hBoxn58 {
                            60.0 / 3.6
                        } else {
                            70.0 / 3.6
                        };
                        let rt = (clen / avg_v).round();
                        last.sch_arrival_s = fsvc.origin_spawn_s + rt;
                        last.sch_departure_s = last.sch_arrival_s;
                    }
                } else if has_north {
                    let target_corr = match fi % 3 {
                        0 => chord_id.as_str(),
                        1 => "bwn_bhw_sahibganj",
                        _ => "bdc_kwae_az_bhw",
                    };
                    fsvc.corridor = target_corr.to_string();
                    fsvc.reroutable = target_corr == chord_id;
                    if let Some(&clen) = self.base_world.corridor_lengths_m.get(target_corr) {
                        if let Some(last) = fsvc.stops.last_mut() {
                            last.chainage_m = clen;
                            let avg_v = if fsvc.consist_kind == crate::timetable::ConsistKind::Wag9hBoxn58 {
                                60.0 / 3.6
                            } else {
                                70.0 / 3.6
                            };
                            let rt = (clen / avg_v).round();
                            last.sch_arrival_s = fsvc.origin_spawn_s + rt;
                            last.sch_departure_s = last.sch_arrival_s;
                        }
                    }
                } else if has_chord {
                    fsvc.corridor = chord_id.clone();
                } else if !generic_trunks.is_empty() {
                    let target_corr = &generic_trunks[fi % generic_trunks.len()];
                    fsvc.corridor = target_corr.clone();
                    fsvc.reroutable = false;
                    if let Some(&clen) = self.base_world.corridor_lengths_m.get(target_corr) {
                        if let Some(last) = fsvc.stops.last_mut() {
                            last.chainage_m = clen;
                            let avg_v = if fsvc.consist_kind == crate::timetable::ConsistKind::Wag9hBoxn58 {
                                60.0 / 3.6
                            } else {
                                70.0 / 3.6
                            };
                            let rt = (clen / avg_v).round();
                            last.sch_arrival_s = fsvc.origin_spawn_s + rt;
                            last.sch_departure_s = last.sch_arrival_s;
                        }
                    }
                }
            }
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

        self.disruptions = self.explicit_disruptions.clone();
        if self.enable_disruptions {
            if ep_preset == StressPreset::None {
                self.disruptions.extend(generate_division_disruptions(
                    &self.base_world.corridor_routes,
                    &self.base_world.terminal_platforms,
                    &mut rng,
                ));
            } else {
                self.disruptions.extend(generate_stress_preset_disruptions(
                    ep_preset,
                    &self.base_world.corridor_routes,
                    &self.base_world.terminal_platforms,
                    &mut rng,
                ));
            }
        }
        self.blocked_circuits.clear();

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
        for d in &self.disruptions {
            let (s, e) = match d {
                DivisionDisruption::CorridorOutage { start_s, end_s, .. }
                | DivisionDisruption::TerminalPlatformOutage { start_s, end_s, .. } => {
                    (*start_s, *end_s)
                }
            };
            self.clock.push(s, SimEventKind::DispatchDecision);
            self.clock.push(e, SimEventKind::DispatchDecision);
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
        self.pending_coord_spawns.clear();
        self.active.clear();
        self.completed.clear();
        self.handoffs.clear();
        self.handoff_violations = 0;
        self.seen_completed_ids.clear();
        self.prev_occupied.clear();
        self.pending_decision = None;
        self.loop_overtakes = 0;
        self.dynamic_reroutes = 0;
        self.spads = 0;
        self.collisions = 0;
        self.decision_steps = 0;
        self.coord_decisions = 0;
        self.local_decisions = 0;
        self.sl_token_decisions = 0;
        self.sl_yields = 0;
        self.merge_decisions = 0;
        self.merge_yields = 0;
        self.total_train_sim_s = 0.0;
        self.episode_done = false;
        let label = dispatcher_label.unwrap_or("Hierarchical-GNN+RL");
        self.trace = if record_trace {
            Some(TraceRecorder::new_with_services(
                &self.base_world,
                &self.services,
                self.trace_interval_s,
                format!("{label} ({:?}, seed={seed})", self.active_regime),
            ))
        } else {
            None
        };

        self.refresh_mps_and_disruptions();
        let _ = self.advance_until_decision();
        self.build_observation()
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.episode_done
    }

    #[inline]
    pub fn is_action_legal(&self, action: usize) -> bool {
        match self.pending_decision {
            Some(PendingDecision::Coordinator { coord_mask, .. }) => {
                action < N_COORD_ACTIONS && coord_mask[action]
            }
            Some(PendingDecision::LocalJunction { local_mask, .. })
            | Some(PendingDecision::SingleLineTokenEntry { local_mask, .. })
            | Some(PendingDecision::ConvergingMerge { local_mask, .. }) => {
                action < N_ACTIONS && local_mask[action]
            }
            None => false,
        }
    }

    pub fn step(&mut self, action: usize) -> Result<DivisionStepOutcome, String> {
        let Some(dec) = self.pending_decision else {
            return Err("no pending decision (episode already terminated)".to_string());
        };
        if !self.is_action_legal(action) {
            return Err(format!("illegal action {action} rejected by EI/Coordinator mask"));
        }

        self.decision_steps += 1;
        let mut reward = 0.0_f64;

        match dec {
            PendingDecision::Coordinator { service_idx, .. } => {
                self.coord_decisions += 1;
                let orig = self.services[service_idx].corridor.clone();
                let is_sdah_diamond =
                    orig == "sdah_dkae_bwn_thru" || orig == "sdah_nh_bdc_bwn_thru";
                let chosen = if is_sdah_diamond {
                    if action == 0 {
                        "sdah_dkae_bwn_thru".to_string()
                    } else {
                        "sdah_nh_bdc_bwn_thru".to_string()
                    }
                } else if action == 0 {
                    self.primary_chord_id().to_string()
                } else {
                    self.primary_main_id().to_string()
                };
                if chosen != orig {
                    self.dynamic_reroutes += 1;
                    let svc_dir = self.services[service_idx].direction;
                    let svc_prio = self.services[service_idx].priority;
                    let rkey = self.route_key_for(&chosen, svc_dir, svc_prio);
                    let new_len = self
                        .base_world
                        .corridor_lengths_m
                        .get(&chosen)
                        .copied()
                        .or_else(|| {
                            self.base_world.corridor_routes.get(&rkey).map(|r| {
                                r.iter().map(|c| self.graph.lengths[c.index()]).sum()
                            })
                        })
                        .unwrap_or(self.base_world.corridor_length_m);
                    if let Some(last_stop) = self.services[service_idx].stops.last_mut() {
                        last_stop.chainage_m = new_len;
                    }
                    self.services[service_idx].corridor = chosen.clone();
                    if let Some(rec) = self.trace.as_mut() {
                        rec.set_train_corridor(service_idx, &chosen);
                    }
                }
                let mut occ = self.collect_occupied();
                if !self.try_spawn_service(service_idx, &chosen, &mut occ) {
                    self.delayed_spawns.push(service_idx);
                }
            }
            PendingDecision::LocalJunction {
                active_idx,
                junction_idx,
                local_mask,
                context,
            } => {
                self.local_decisions += 1;
                match context {
                    LocalDecisionContext::SingleLineToken { .. } => self.sl_token_decisions += 1,
                    LocalDecisionContext::ConvergingMerge { .. } => self.merge_decisions += 1,
                    LocalDecisionContext::DoubleTrackOvertake => {}
                }
                let occ = self.collect_occupied();
                let j = &self.junctions[junction_idx];
                let is_conflict_yield = !matches!(context, LocalDecisionContext::DoubleTrackOvertake);

                match action {
                    0 => {
                        self.ei
                            .set_route(j.main_in_route, &mut self.graph, &occ)
                            .map_err(|e| format!("EI rejected RouteMain: {e:?}"))?;
                        self.active[active_idx].continuous_hold_s = 0.0;
                    }
                    1 => {
                        let route_id = j.loop_in_route;
                        self.ei
                            .set_route(route_id, &mut self.graph, &occ)
                            .map_err(|e| format!("EI rejected RouteLoop: {e:?}"))?;
                        self.loop_overtakes += 1;
                        self.active[active_idx].continuous_hold_s = 0.0;
                        self.splice_route(active_idx, route_id);
                        reward -= 0.05;
                    }
                    2 => {
                        let hold_dt = if is_conflict_yield { 30.0 } else { 60.0 };
                        self.active[active_idx].hold_until_s = self.t + hold_dt;
                        self.active[active_idx].continuous_hold_s += hold_dt;
                        match context {
                            LocalDecisionContext::SingleLineToken { .. } => self.sl_yields += 1,
                            LocalDecisionContext::ConvergingMerge { .. } => self.merge_yields += 1,
                            LocalDecisionContext::DoubleTrackOvertake => {
                                if local_mask[0] || local_mask[1] {
                                    reward -= 2.0;
                                }
                            }
                        }
                    }
                    3 => {
                        self.ei
                            .set_route(j.loop_out_route, &mut self.graph, &occ)
                            .map_err(|e| format!("EI rejected ReleaseLoop: {e:?}"))?;
                        self.active[active_idx].continuous_hold_s = 0.0;
                    }
                    4 => {
                        let hold_dt = if is_conflict_yield { 30.0 } else { 60.0 };
                        self.active[active_idx].hold_until_s = self.t + hold_dt;
                        self.active[active_idx].continuous_hold_s += hold_dt;
                        if matches!(context, LocalDecisionContext::SingleLineToken { .. }) {
                            self.sl_yields += 1;
                        }
                        if !is_conflict_yield
                            && self.active[active_idx].continuous_hold_s > 900.0
                            && local_mask[3]
                        {
                            reward -= 2.0;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            PendingDecision::SingleLineTokenEntry {
                active_idx,
                route_id,
                ..
            } => {
                self.local_decisions += 1;
                self.sl_token_decisions += 1;
                let occ = self.collect_occupied();
                match action {
                    0 => {
                        self.ei
                            .set_route(route_id, &mut self.graph, &occ)
                            .map_err(|e| format!("EI rejected SingleLine RouteMain: {e:?}"))?;
                        self.active[active_idx].continuous_hold_s = 0.0;
                    }
                    2 => {
                        self.active[active_idx].hold_until_s = self.t + 30.0;
                        self.active[active_idx].continuous_hold_s += 30.0;
                        self.sl_yields += 1;
                    }
                    _ => unreachable!(),
                }
            }
            PendingDecision::ConvergingMerge {
                active_idx,
                merge_idx,
                ..
            } => {
                self.local_decisions += 1;
                self.merge_decisions += 1;
                let occ = self.collect_occupied();
                let rid = self.merge_specs[merge_idx].route_id;
                match action {
                    0 => {
                        self.ei
                            .set_route(rid, &mut self.graph, &occ)
                            .map_err(|e| format!("EI rejected Merge RouteMain: {e:?}"))?;
                        self.active[active_idx].continuous_hold_s = 0.0;
                    }
                    2 => {
                        self.active[active_idx].hold_until_s = self.t + 30.0;
                        self.active[active_idx].continuous_hold_s += 30.0;
                        self.merge_yields += 1;
                    }
                    _ => unreachable!(),
                }
            }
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

        Ok(DivisionStepOutcome {
            obs,
            reward: (reward as f32).clamp(min_rew, 25.0),
            terminated,
            truncated: false,
            terminal_info,
        })
    }

    pub fn export_trace(&mut self, out_path: &str) -> Result<(), String> {
        let Some(rec) = self.trace.take() else {
            return Err("trace recording was not enabled for this episode".to_string());
        };
        let summary = self.build_summary();
        let metrics = crate::engine::SimMetrics {
            trains_scheduled: summary.trains_scheduled,
            trains_spawned: summary.trains_scheduled,
            trains_completed: summary.trains_completed,
            passenger_completed: summary
                .trains_completed
                .saturating_sub(summary.freight_completed),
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
            freight_delay_p50_s: summary.freight_p50_delay_s,
            sim_wall_ms: 0,
            train_hours_per_sec: 0.0,
            completed_records: Vec::new(),
        };
        let trace = rec.finish(&metrics, self.end_time);
        trace.to_json_file(out_path)
    }

    fn route_key_for(&self, corridor: &str, dir: CorridorDirection, priority: TrainPriority) -> String {
        let d = match dir {
            CorridorDirection::Up => "Up",
            CorridorDirection::Down => "Down",
        };
        if priority == TrainPriority::SuburbanEmu {
            let slow_key = format!("{corridor}_slow{d}");
            if self.base_world.corridor_routes.contains_key(&slow_key) {
                return slow_key;
            }
        }
        format!("{corridor}{d}")
    }

    fn receiving_station_has_free_berth(
        &self,
        active_idx: usize,
        rid: RouteId,
        occupied: &HashSet<CircuitId>,
    ) -> bool {
        let rdef = &self.ei.routes[rid.index()];
        let Some((sl_id, _sl_dir)) = rdef.single_line_section else {
            return true;
        };
        // Absolute Block single-line token: only 1 train in a SingleLineSection at a time.
        let sl = &self.ei.single_line_sections[sl_id.index()];
        if sl.circuits.iter().any(|c| occupied.contains(c)) {
            return false;
        }
        let Some(exit_sig) = rdef.exit_signal else {
            return true;
        };
        let Some(&recv_j_idx) = self.home_sig_to_junction.get(&exit_sig) else {
            return true;
        };
        let recv_j = &self.junctions[recv_j_idx];
        let main_r = &self.ei.routes[recv_j.main_in_route.index()];
        let main_occ = main_r.path_circuits.iter().any(|&c| {
            self.graph.kinds[c.index()] == TrackKind::Main && occupied.contains(&c)
        });
        let loop_occ = recv_j.loop_circuits.iter().any(|c| occupied.contains(c));
        if main_occ && loop_occ {
            return false;
        }
        // Classic 2-berth crossing invariant: never send a second same-direction train
        // into a crossing station that already holds a train of the same direction,
        // guaranteeing the 2nd berth stays reserved for an opposing crossing train.
        let my_act = &self.active[active_idx];
        let my_dir = self.services[my_act.service_idx].direction;
        let same_dir_at_recv = self.active.iter().enumerate().any(|(oi, other)| {
            if oi == active_idx
                || other.assigned_corridor != my_act.assigned_corridor
                || self.services[other.service_idx].direction != my_dir
            {
                return false;
            }
            other.train.occupied_circuits().iter().any(|c| {
                recv_j.loop_circuits.contains(c)
                    || (self.graph.kinds[c.index()] == TrackKind::Main
                        && main_r.path_circuits.contains(c))
            })
        });
        !same_dir_at_recv
    }

    fn can_spawn_on_corridor(
        &self,
        svc_idx: usize,
        corridor: &str,
        occupied: &HashSet<CircuitId>,
    ) -> bool {
        let svc = &self.services[svc_idx];
        let key = self.route_key_for(corridor, svc.direction, svc.priority);
        let Some(base_route) = self.base_world.corridor_routes.get(&key) else {
            return false;
        };
        if base_route.is_empty() {
            return false;
        }
        let is_single_line =
            self.graph.directions[base_route[0].index()] == Direction::Bidirectional;
        if is_single_line {
            let n_sl_blocks = self
                .ei
                .single_line_sections
                .iter()
                .filter(|sl| sl.circuits.first().is_some_and(|c| base_route.contains(c)))
                .count();
            let max_same_dir = (n_sl_blocks / 2).clamp(1, 4);
            let same_dir_sl = self
                .active
                .iter()
                .filter(|a| {
                    a.assigned_corridor == corridor
                        && self.services[a.service_idx].direction == svc.direction
                })
                .count();
            if same_dir_sl >= max_same_dir {
                return false;
            }
            let route_len_sl: f64 = base_route
                .iter()
                .map(|c| self.graph.lengths[c.index()])
                .sum();
            let opp_near_throat = self.active.iter().any(|a| {
                a.assigned_corridor == corridor
                    && self.services[a.service_idx].direction != svc.direction
                    && a.train.head_s() > route_len_sl - 9_000.0
            });
            if opp_near_throat {
                return false;
            }
            if svc.stops[0].chainage_m > 1_200.0 {
                let sp = svc.stops[0].chainage_m;
                let near_mid_spawn = self.active.iter().any(|a| {
                    if a.assigned_corridor != corridor {
                        return false;
                    }
                    let other_pos = if self.services[a.service_idx].direction == svc.direction {
                        a.train.head_s()
                    } else {
                        route_len_sl - a.train.head_s()
                    };
                    (other_pos - sp).abs() < 9_000.0
                });
                if near_mid_spawn {
                    return false;
                }
            }
        }
        if !is_single_line {
            let spawn_sec = self.circuit_section(base_route[0]);
            if matches!(spawn_sec, SectionId::HwhTerminal | SectionId::BwnTerminal) {
                let cap = match spawn_sec {
                    SectionId::HwhTerminal => self.hwh_platform_cap,
                    SectionId::BwnTerminal => self.bwn_platform_cap,
                    _ => 99,
                };
                let in_term = self
                    .active
                    .iter()
                    .filter(|a| a.last_section == spawn_sec)
                    .count();
                if in_term >= cap {
                    return false;
                }
            }
        }

        let consist = svc.consist_kind.to_consist();
        let spawn_s = svc.stops[0].chainage_m.max(consist.length_m + 10.0);
        let route_len: f64 = base_route
            .iter()
            .map(|c| self.graph.lengths[c.index()])
            .sum();
        let spawn_s = spawn_s.min(route_len - 100.0);
        let is_single_line =
            self.graph.directions[base_route[0].index()] == Direction::Bidirectional;
        let tdir = if is_single_line && svc.direction == CorridorDirection::Down {
            TraversalDir::Backward
        } else {
            TraversalDir::Forward
        };
        let Ok(candidate) = MultiBlockTrain::new_with_dir(
            base_route.clone(),
            &self.graph,
            consist.length_m,
            spawn_s,
            0.0,
            tdir,
        ) else {
            return false;
        };
        self.circuits_clear_for_spawn(candidate.occupied_circuits(), occupied)
    }

    fn circuits_clear_for_spawn(
        &self,
        cids: &[CircuitId],
        occupied: &HashSet<CircuitId>,
    ) -> bool {
        cids.iter().all(|c| {
            if occupied.contains(c) || self.blocked_circuits.contains(c) {
                return false;
            }
            !self.ei.active_routes.values().any(|ar| {
                let rdef = &self.ei.routes[ar.route_id.index()];
                rdef.path_circuits[ar.released_up_to..].contains(c)
                    || (!ar.overlap_released
                        && (rdef.signal_overlap_circuits.contains(c)
                            || rdef.block_overlap_circuits.contains(c)))
            })
        })
    }

    fn try_spawn_service(
        &mut self,
        svc_idx: usize,
        corridor: &str,
        occupied: &mut HashSet<CircuitId>,
    ) -> bool {
        if !self.can_spawn_on_corridor(svc_idx, corridor, occupied) {
            return false;
        }
        let svc = &self.services[svc_idx];
        let key = self.route_key_for(corridor, svc.direction, svc.priority);
        let base_route = self.base_world.corridor_routes[&key].clone();
        let consist = svc.consist_kind.to_consist();
        let spawn_s = svc.stops[0].chainage_m.max(consist.length_m + 10.0);
        let route_len: f64 = base_route
            .iter()
            .map(|c| self.graph.lengths[c.index()])
            .sum();
        let spawn_s = spawn_s.min(route_len - 100.0);
        let is_single_line =
            self.graph.directions[base_route[0].index()] == Direction::Bidirectional;
        let tdir = if is_single_line && svc.direction == CorridorDirection::Down {
            TraversalDir::Backward
        } else {
            TraversalDir::Forward
        };
        let mut candidate = match MultiBlockTrain::new_with_dir(
            base_route.clone(),
            &self.graph,
            consist.length_m,
            spawn_s,
            0.0,
            tdir,
        ) {
            Ok(c) => c,
            Err(_) => return false,
        };

        let (mut stop_signals, mut speed_restrictions) = index_route_features(
            &candidate,
            &self.graph,
            &self.ei,
            &self.signal_routes,
            &self.circuit_stop_signals,
        );
        // Avoid spawning a train's nose directly on top of a stop signal's circuit boundary
        // (e.g., head_s == 750.0m where the signal is at 750.0m on TC 3), which would make the
        // train occupy its own route's entry circuit and block route-setting forever.
        if stop_signals
            .iter()
            .any(|&(_, s)| (s - spawn_s).abs() < 15.0)
        {
            let nudged_s = (spawn_s - 20.0).max(consist.length_m + 5.0);
            if (nudged_s - spawn_s).abs() > 1.0 {
                if let Ok(nudged) = MultiBlockTrain::new_with_dir(
                    base_route,
                    &self.graph,
                    consist.length_m,
                    nudged_s,
                    0.0,
                    tdir,
                ) {
                    if self.circuits_clear_for_spawn(nudged.occupied_circuits(), occupied) {
                        candidate = nudged;
                        let (ss, sr) = index_route_features(
                            &candidate,
                            &self.graph,
                            &self.ei,
                            &self.signal_routes,
                            &self.circuit_stop_signals,
                        );
                        stop_signals = ss;
                        speed_restrictions = sr;
                    }
                }
            }
        }
        let next_signal_idx = stop_signals.partition_point(|&(_, s)| s <= candidate.head_s() + 1e-6);
        let next_sig_s = stop_signals
            .get(next_signal_idx)
            .map_or(candidate.route_length(), |&(_, s)| s);

        let spawn_tcs = candidate.occupied_circuits();
        let same_corr_conflict = self.active.iter().any(|a| {
            let other_svc = &self.services[a.service_idx];
            if a.assigned_corridor == corridor
                && other_svc.direction == svc.direction
                && self.route_key_for(&a.assigned_corridor, other_svc.direction, other_svc.priority)
                    == key
            {
                let rear_margin = if candidate.tail_s() > 500.0 {
                    3_000.0
                } else {
                    50.0
                };
                return a.train.tail_s() < next_sig_s + 50.0
                    && a.train.head_s() > candidate.tail_s() - rear_margin;
            }
            // Cross-corridor & fast/slow shared-throat safety: prevent spawning onto any shared
            // physical circuit if another train is already approaching that circuit within 5.5 km
            // (covering the maximum 2-segment automatic block length of ~4.4 km).
            for &stc in spawn_tcs {
                if let Some(pos_idx) = a.train.route().iter().position(|&c| c == stc) {
                    let mut tc_s = 0.0;
                    for &c in &a.train.route()[..pos_idx] {
                        tc_s += self.graph.lengths[c.index()];
                    }
                    if a.train.head_s() > tc_s - 5_500.0 && a.train.tail_s() < tc_s + 5_500.0 {
                        return true;
                    }
                }
            }
            false
        });
        if same_corr_conflict {
            return false;
        }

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
        let head_sec = self.circuit_section(candidate.head_circuit());

        if let Some(rec) = self.trace.as_mut() {
            rec.record_stringline_event(
                self.t,
                svc_idx,
                svc.direction,
                candidate.head_s(),
                0.0,
                init_delay,
            );
        }
        let expected_length_m = candidate.length();
        self.active.push(DivActiveTrain {
            service_idx: svc_idx,
            assigned_corridor: corridor.to_string(),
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
            last_section: head_sec,
            expected_length_m,
        });
        true
    }

    #[inline]
    fn circuit_section(&self, cid: CircuitId) -> SectionId {
        self.base_world
            .circuit_sections
            .get(cid.index())
            .copied()
            .unwrap_or(SectionId::ChordLine)
    }

    fn advance_until_decision(&mut self) -> f64 {
        let mut reward_acc = 0.0_f64;
        let mut last_check_t = -1e9_f64;
        let mut first_iter = true;

        while self.t <= self.end_time {
            if self.active.is_empty()
                && self.delayed_spawns.is_empty()
                && self.pending_coord_spawns.is_empty()
            {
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

            let mut mps_dirty = false;
            let mut event_fired = first_iter;
            first_iter = false;
            for ev in self.clock.pop_due(self.t) {
                event_fired = true;
                match ev.kind {
                    SimEventKind::TrainSpawn(svc_idx) => {
                        if self.services[svc_idx].reroutable {
                            self.pending_coord_spawns.push_back(svc_idx);
                        } else {
                            self.delayed_spawns.push(svc_idx);
                        }
                    }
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
                    SimEventKind::DispatchDecision => {
                        mps_dirty = true;
                    }
                    SimEventKind::DwellComplete(_) => {}
                }
            }
            if mps_dirty {
                self.refresh_mps_and_disruptions();
            }

            let mut occupied = self.collect_occupied();

            let n_coord = self.pending_coord_spawns.len();
            let chord_id = self.primary_chord_id().to_string();
            let main_id = self.primary_main_id().to_string();
            for _ in 0..n_coord {
                if let Some(svc_idx) = self.pending_coord_spawns.pop_front() {
                    let corr = self.services[svc_idx].corridor.clone();
                    let (opt0, opt1) = if corr == "sdah_dkae_bwn_thru"
                        || corr == "sdah_nh_bdc_bwn_thru"
                    {
                        ("sdah_dkae_bwn_thru", "sdah_nh_bdc_bwn_thru")
                    } else if corr == chord_id || corr == main_id {
                        (chord_id.as_str(), main_id.as_str())
                    } else {
                        self.delayed_spawns.push(svc_idx);
                        continue;
                    };
                    let can_0 = self.can_spawn_on_corridor(svc_idx, opt0, &occupied);
                    let can_1 = self.can_spawn_on_corridor(svc_idx, opt1, &occupied);
                    if can_0 || can_1 {
                        self.pending_decision = Some(PendingDecision::Coordinator {
                            service_idx: svc_idx,
                            coord_mask: [can_0, can_1],
                        });
                        return reward_acc;
                    } else {
                        self.pending_coord_spawns.push_back(svc_idx);
                    }
                }
            }

            let occ_changed = occupied != self.prev_occupied;
            let periodic_due = (self.t - last_check_t) >= 4.0 - 1e-9;

            // Spawn non-reroutable trains on their scheduled corridor (only retry when state changed)
            let mut spawned_any = false;
            if !self.delayed_spawns.is_empty() && (occ_changed || event_fired || periodic_due) {
                let mut still_waiting = Vec::new();
                let waiting = std::mem::take(&mut self.delayed_spawns);
                for svc_idx in waiting {
                    let corr = self.services[svc_idx].corridor.clone();
                    if self.try_spawn_service(svc_idx, &corr, &mut occupied) {
                        spawned_any = true;
                    } else {
                        still_waiting.push(svc_idx);
                    }
                }
                self.delayed_spawns = still_waiting;
            }

            if self.active.is_empty()
                && self.delayed_spawns.is_empty()
                && self.pending_coord_spawns.is_empty()
                && self.clock.is_empty()
            {
                self.episode_done = true;
                return reward_acc;
            }

            // Event-driven EI update & Level 2 local junction check (zero MultiBlockTrain clones!)
            if occ_changed || spawned_any || event_fired || periodic_due {
                let train_refs: Vec<&MultiBlockTrain> =
                    self.active.iter().map(|a| &a.train).collect();
                self.ei.update_train_progress_refs(&occupied, &train_refs);
                last_check_t = self.t;

                let dec_opt = self.auto_advance_and_find_decision(&occupied);
                self.prev_occupied = occupied;
                if let Some(dec) = dec_opt {
                    self.pending_decision = Some(dec);
                    return reward_acc;
                }
            }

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

            for &svc_idx in self
                .delayed_spawns
                .iter()
                .chain(self.pending_coord_spawns.iter())
            {
                let w = priority_weight(self.services[svc_idx].priority);
                reward_acc -= 0.002 * w * dt;
            }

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
                let stop_s = target_stop.chainage_m.min(act.train.route_length());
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
                let worst_grade = act.train.worst_grade_ahead(&self.graph, prev_head + 2_000.0);
                let sr_start = act.train.head_circuit_idx().min(act.speed_restrictions.len());

                let sup = supervise_control(
                    &act.train,
                    &act.consist,
                    TrainControl::Throttle(1.0),
                    effective_eoa_s,
                    worst_grade,
                    &act.speed_restrictions[sr_start..],
                    KavachConfig::default(),
                );

                let _ = step_train(&mut act.train, &act.consist, &self.graph, sup.control, dt);
                act.last_eoa_dir_s = signal_eoa_s;
                act.last_kavach_braking = sup.override_active;

                // Section boundary conservation auditing
                let cur_sec = self
                    .base_world
                    .circuit_sections
                    .get(act.train.head_circuit().index())
                    .copied()
                    .unwrap_or(SectionId::ChordLine);
                if cur_sec != act.last_section {
                    let len_err = (act.train.length() - act.expected_length_m).abs();
                    if len_err > 1e-3 || !act.train.speed().is_finite() || act.train.speed() < 0.0 {
                        self.handoff_violations += 1;
                    }
                    self.handoffs.push(SectionHandoff {
                        train_id: act.service_idx,
                        from_section: act.last_section,
                        to_section: cur_sec,
                        t_s: self.t,
                        speed_m_s: act.train.speed(),
                        length_m: act.train.length(),
                        delay_s: act.last_delay_s,
                    });
                    act.last_section = cur_sec;
                }

                let prev_st = &svc.stops[act.next_stop_idx - 1];
                let seg_span = (stop_s - prev_st.chainage_m).max(1.0);
                let frac = ((act.train.head_s() - prev_st.chainage_m) / seg_span).clamp(0.0, 1.0);
                let expected_t = prev_st.sch_departure_s
                    + frac * (target_stop.sch_arrival_s - prev_st.sch_departure_s);
                act.last_delay_s = self.t - expected_t;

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
                        rec.record_stringline_event(
                            self.t,
                            act.service_idx,
                            svc.direction,
                            act.train.head_s(),
                            0.0,
                            arr_delay,
                        );
                    }

                    if act.next_stop_idx + 1 >= svc.stops.len() {
                        let w = priority_weight(svc.priority);
                        let final_pos_d = arr_delay.max(0.0);
                        let prev_pos_d = act.prev_reward_delay_s.max(0.0);
                        reward_acc -= 0.002 * w * (final_pos_d - prev_pos_d);
                        act.prev_reward_delay_s = arr_delay;
                        reward_acc += w * 0.25;
                        if !self.seen_completed_ids.insert(act.service_idx) {
                            self.handoff_violations += 1;
                        }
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

            if self.trace.is_some() {
                let occ_now = self.collect_occupied();
                let samples: Vec<FrameTrainSample> = self
                    .active
                    .iter()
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

            // Zero-allocation indexed double-occupancy check
            self.stamp_counter = self.stamp_counter.wrapping_add(1);
            if self.stamp_counter == 0 {
                self.occ_stamp.fill(0);
                self.stamp_counter = 1;
            }
            let stamp = self.stamp_counter;
            for a in &self.active {
                for &cid in a.train.occupied_circuits() {
                    let slot = &mut self.occ_stamp[cid.index()];
                    if *slot == stamp {
                        self.collisions += 1;
                    } else {
                        *slot = stamp;
                    }
                }
            }

            self.t += dt;
        }

        self.episode_done = true;
        for a in &self.active {
            if a.next_stop_idx >= self.services[a.service_idx].stops.len() {
                continue;
            }
            let w = priority_weight(self.services[a.service_idx].priority);
            reward_acc -= 0.002 * w * 3_600.0;
        }
        for &svc_idx in self
            .delayed_spawns
            .iter()
            .chain(self.pending_coord_spawns.iter())
        {
            let w = priority_weight(self.services[svc_idx].priority);
            reward_acc -= 0.002 * w * 3_600.0;
        }
        reward_acc
    }

    fn route_hits_outage(&self, rid: RouteId) -> bool {
        if self.blocked_circuits.is_empty() {
            return false;
        }
        self.ei.routes[rid.index()]
            .path_circuits
            .iter()
            .any(|c| self.blocked_circuits.contains(c))
    }

    fn find_sl_opponent_prio_diff(
        &self,
        active_idx: usize,
        sl_id: ir_interlocking::SingleLineSectionId,
    ) -> Option<f32> {
        let sl = &self.ei.single_line_sections[sl_id.index()];
        let sl_c0 = *sl.circuits.first()?;
        let focal = &self.active[active_idx];
        let focal_svc = &self.services[focal.service_idx];
        let focal_dir = focal_svc.direction;
        let focal_w = priority_weight(focal_svc.priority);

        let mut best_opp_w: Option<f64> = None;
        for (oi, other) in self.active.iter().enumerate() {
            if oi == active_idx || other.assigned_corridor != focal.assigned_corridor {
                continue;
            }
            let osvc = &self.services[other.service_idx];
            if osvc.direction == focal_dir {
                continue;
            }
            let Some(pos_idx) = other.train.route().iter().position(|&c| c == sl_c0) else {
                continue;
            };
            let mut sl_s = 0.0_f64;
            for &c in &other.train.route()[..pos_idx] {
                sl_s += self.graph.lengths[c.index()];
            }
            if sl_s >= other.train.head_s() - 50.0 {
                let dist = (sl_s - other.train.head_s()).max(0.0);
                let v_est = other
                    .consist
                    .max_speed_m_s
                    .min(self.graph.mps[sl_c0.index()])
                    .max(10.0);
                if dist / v_est <= 300.0 {
                    let ow = priority_weight(osvc.priority);
                    best_opp_w = Some(best_opp_w.map_or(ow, |prev| prev.max(ow)));
                }
            }
        }
        best_opp_w.map(|ow| ((ow - focal_w) / 10.0).clamp(-1.0, 1.0) as f32)
    }

    fn find_merge_opponent_prio_diff(
        &self,
        active_idx: usize,
        target_tc: CircuitId,
        my_app_tc: Option<CircuitId>,
    ) -> Option<f32> {
        let focal = &self.active[active_idx];
        let focal_svc = &self.services[focal.service_idx];
        let focal_w = priority_weight(focal_svc.priority);

        let mut best_opp_w: Option<f64> = None;
        for (oi, other) in self.active.iter().enumerate() {
            if oi == active_idx {
                continue;
            }
            let Some(pos_idx) = other.train.route().iter().position(|&c| c == target_tc) else {
                continue;
            };
            let other_prev = if pos_idx > 0 {
                Some(other.train.route()[pos_idx - 1])
            } else {
                None
            };
            let different_branch =
                other_prev != my_app_tc || other.assigned_corridor != focal.assigned_corridor;
            if !different_branch {
                continue;
            }
            let mut merge_s = 0.0_f64;
            for &c in &other.train.route()[..pos_idx] {
                merge_s += self.graph.lengths[c.index()];
            }
            if merge_s >= other.train.head_s() - 50.0 {
                let dist = (merge_s - other.train.head_s()).max(0.0);
                let v_est = other
                    .consist
                    .max_speed_m_s
                    .min(self.graph.mps[target_tc.index()])
                    .max(10.0);
                if dist / v_est <= 240.0 {
                    let ow = priority_weight(self.services[other.service_idx].priority);
                    best_opp_w = Some(best_opp_w.map_or(ow, |prev| prev.max(ow)));
                }
            }
        }
        best_opp_w.map(|ow| ((ow - focal_w) / 10.0).clamp(-1.0, 1.0) as f32)
    }

    fn auto_advance_and_find_decision(
        &mut self,
        occupied: &HashSet<CircuitId>,
    ) -> Option<PendingDecision> {
        if self.active.is_empty() {
            return None;
        }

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
            let corr = self.active[idx].assigned_corridor.as_str();
            let next_sig_idx = self.active[idx].next_signal_idx;
            let sigs_len = self.active[idx].stop_signals.len();
            if next_sig_idx >= sigs_len {
                continue;
            }

            let final_stop_s = self.services[self.active[idx].service_idx]
                .stops
                .last()
                .map_or(f64::INFINITY, |st| st.chainage_m);
            let focal_on_loop = self.graph.kinds[self.active[idx].train.head_circuit().index()]
                == TrackKind::Loop;
            let focal_head_tc = self.active[idx].train.head_circuit();
            let focal_head_pos = self.active[idx]
                .train
                .route()
                .iter()
                .position(|&c| c == focal_head_tc);
            let end_sig = (next_sig_idx + 3).min(sigs_len);
            for k in next_sig_idx..end_sig {
                let (sig_id, sig_s) = self.active[idx].stop_signals[k];
                if sig_s < head_s - 1.0 {
                    continue;
                }
                if sig_s > final_stop_s + 20.0 {
                    break;
                }
                let mut blocked_by_front = self.active.iter().enumerate().any(|(oi, o)| {
                    if oi == idx
                        || o.assigned_corridor != corr
                        || self.services[o.service_idx].direction != dir
                    {
                        return false;
                    }
                    let o_on_loop =
                        self.graph.kinds[o.train.head_circuit().index()] == TrackKind::Loop;
                    if o_on_loop != focal_on_loop {
                        return false;
                    }
                    o.train.head_s() > head_s && o.train.head_s() <= sig_s + 50.0
                });
                // Shared-trunk cross-corridor front-train ownership (O(1) fast-path via `occupied`):
                // only scan `self.active` if an ahead circuit up to `sig_tc` is actually occupied.
                if !blocked_by_front {
                    if let Some(hp) = focal_head_pos {
                        let focal_route = self.active[idx].train.route();
                        let sig_tc = self.ei.signals[sig_id.index()].circuit_id;
                        let search_end = (hp + 24).min(focal_route.len());
                        if let Some(off) = focal_route[hp..search_end]
                            .iter()
                            .position(|&c| c == sig_tc)
                        {
                            let sp = hp + off;
                            if sp > hp {
                                let ahead_slice = &focal_route[(hp + 1)..=sp];
                                if ahead_slice.iter().any(|c| occupied.contains(c)) {
                                    blocked_by_front =
                                        self.active.iter().enumerate().any(|(oi, o)| {
                                            if oi == idx
                                                || o.assigned_corridor == corr
                                                || self.services[o.service_idx].direction != dir
                                            {
                                                return false;
                                            }
                                            let o_on_loop = self.graph.kinds
                                                [o.train.head_circuit().index()]
                                                == TrackKind::Loop;
                                            if o_on_loop != focal_on_loop {
                                                return false;
                                            }
                                            ahead_slice.contains(&o.train.head_circuit())
                                        });
                                }
                            }
                        }
                    }
                }
                if blocked_by_front {
                    break;
                }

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
                            let can_main = !self.route_hits_outage(j.main_in_route)
                                && self
                                    .ei
                                    .can_set_route(j.main_in_route, &self.graph, occupied)
                                    .is_ok();
                            let can_loop = self.route_supports_loop(idx, j)
                                && !self.route_hits_outage(j.loop_in_route)
                                && self
                                    .ei
                                    .can_set_route(j.loop_in_route, &self.graph, occupied)
                                    .is_ok();
                            if can_main || can_loop {
                                let (can_hold_merge, ctx) = if can_main
                                    && self.active[idx].continuous_hold_s < 300.0
                                {
                                    if let Some(&(target_tc, app_tc)) =
                                        self.junction_merge_target.get(&j_idx)
                                    {
                                        if let Some(diff) =
                                            self.find_merge_opponent_prio_diff(idx, target_tc, app_tc)
                                        {
                                            if diff > 0.0 {
                                                (
                                                    true,
                                                    LocalDecisionContext::ConvergingMerge {
                                                        opp_prio_diff: diff,
                                                    },
                                                )
                                            } else {
                                                (false, LocalDecisionContext::DoubleTrackOvertake)
                                            }
                                        } else {
                                            (false, LocalDecisionContext::DoubleTrackOvertake)
                                        }
                                    } else {
                                        (false, LocalDecisionContext::DoubleTrackOvertake)
                                    }
                                } else {
                                    (false, LocalDecisionContext::DoubleTrackOvertake)
                                };
                                return Some(PendingDecision::LocalJunction {
                                    active_idx: idx,
                                    junction_idx: j_idx,
                                    local_mask: [can_main, can_loop, can_hold_merge, false, false],
                                    context: ctx,
                                });
                            }
                        }
                    }
                    break;
                }

                if let Some(&j_idx) = self.loop_sig_to_junction.get(&sig_id) {
                    if k == next_sig_idx && self.active[idx].train.speed() <= 0.5 {
                        let j = &self.junctions[j_idx];
                        let already_cleared = self
                            .ei
                            .active_routes
                            .get(&j.loop_out_route)
                            .is_some_and(|ar| !ar.signal_passed);
                        if !already_cleared && self.active[idx].hold_until_s <= self.t + 1e-6 {
                            let can_rel = !self.route_hits_outage(j.loop_out_route)
                                && self.receiving_station_has_free_berth(
                                    idx,
                                    j.loop_out_route,
                                    occupied,
                                )
                                && self
                                    .ei
                                    .can_set_route(j.loop_out_route, &self.graph, occupied)
                                    .is_ok();
                            if can_rel {
                                let (can_hold, ctx) = if j.is_single_line {
                                    if self.active[idx].continuous_hold_s < 480.0 {
                                        if let Some((sl_id, _)) =
                                            self.ei.routes[j.loop_out_route.index()].single_line_section
                                        {
                                            if let Some(diff) =
                                                self.find_sl_opponent_prio_diff(idx, sl_id)
                                            {
                                                if diff > 0.0 {
                                                    (
                                                        true,
                                                        LocalDecisionContext::SingleLineToken {
                                                            opp_prio_diff: diff,
                                                        },
                                                    )
                                                } else {
                                                    (false, LocalDecisionContext::DoubleTrackOvertake)
                                                }
                                            } else {
                                                (false, LocalDecisionContext::DoubleTrackOvertake)
                                            }
                                        } else {
                                            (false, LocalDecisionContext::DoubleTrackOvertake)
                                        }
                                    } else {
                                        (false, LocalDecisionContext::DoubleTrackOvertake)
                                    }
                                } else {
                                    (
                                        self.active[idx].continuous_hold_s < 900.0,
                                        LocalDecisionContext::DoubleTrackOvertake,
                                    )
                                };
                                return Some(PendingDecision::LocalJunction {
                                    active_idx: idx,
                                    junction_idx: j_idx,
                                    local_mask: [false, false, false, true, can_hold],
                                    context: ctx,
                                });
                            }
                        }
                    }
                    break;
                }

                // Converging-junction merge ordering (DDJ, BLN, SRC, KGP, BDC, DKAE, BWN, etc.)
                if let Some(&m_idx) = self.merge_sig_to_spec.get(&sig_id) {
                    if k == next_sig_idx && (sig_s - head_s) <= 2_500.0 {
                        let mspec = &self.merge_specs[m_idx];
                        let rid = mspec.route_id;
                        let already_cleared = self
                            .ei
                            .active_routes
                            .get(&rid)
                            .is_some_and(|ar| !ar.signal_passed);
                        if !already_cleared
                            && self.active[idx].hold_until_s <= self.t + 1e-6
                            && !self.route_hits_outage(rid)
                            && self.ei.can_set_route(rid, &self.graph, occupied).is_ok()
                        {
                            if self.active[idx].continuous_hold_s < 300.0 {
                                if let Some(diff) = self.find_merge_opponent_prio_diff(
                                    idx,
                                    mspec.target_tc,
                                    mspec.approach_circuit,
                                ) {
                                    if diff > 0.0 {
                                        return Some(PendingDecision::ConvergingMerge {
                                            active_idx: idx,
                                            merge_idx: m_idx,
                                            local_mask: [true, false, true, false, false],
                                            opp_prio_diff: diff,
                                        });
                                    }
                                }
                            }
                            let _ = self.ei.set_route(rid, &mut self.graph, occupied);
                            self.active[idx].continuous_hold_s = 0.0;
                        }
                    }
                    break;
                }

                // Auto-clear non-choice straight signals, or expose Single-Line Token Priority
                if let Some(cands) = self.signal_routes.get(&sig_id) {
                    let already_cleared = cands.iter().any(|&(rid, _, _)| {
                        self.ei
                            .active_routes
                            .get(&rid)
                            .is_some_and(|ar| !ar.signal_passed)
                    });
                    if !already_cleared {
                        if let Some(&(rid, _, _)) = cands.first() {
                            let sl_opt = self.ei.routes[rid.index()].single_line_section;
                            if let Some((sl_id, _)) = sl_opt {
                                if k == next_sig_idx
                                    && (sig_s - head_s) <= 2_500.0
                                    && self.active[idx].hold_until_s <= self.t + 1e-6
                                    && !self.route_hits_outage(rid)
                                    && self.receiving_station_has_free_berth(idx, rid, occupied)
                                    && self.ei.can_set_route(rid, &self.graph, occupied).is_ok()
                                {
                                    if self.active[idx].continuous_hold_s < 480.0 {
                                        if let Some(diff) =
                                            self.find_sl_opponent_prio_diff(idx, sl_id)
                                        {
                                            if diff > 0.0 {
                                                return Some(PendingDecision::SingleLineTokenEntry {
                                                    active_idx: idx,
                                                    sl_idx: sl_id.index(),
                                                    route_id: rid,
                                                    local_mask: [true, false, true, false, false],
                                                    opp_prio_diff: diff,
                                                });
                                            }
                                        }
                                    }
                                    let _ = self.ei.set_route(rid, &mut self.graph, occupied);
                                    self.active[idx].continuous_hold_s = 0.0;
                                }
                                break;
                            }
                            if !self.route_hits_outage(rid)
                                && self.receiving_station_has_free_berth(idx, rid, occupied)
                                && self.ei.can_set_route(rid, &self.graph, occupied).is_ok()
                            {
                                let _ = self.ei.set_route(rid, &mut self.graph, occupied);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn build_coord_feats(&self, service_idx: usize) -> [f32; F_COORD] {
        let svc = &self.services[service_idx];
        let dir = svc.direction;
        let mut feats = [0.0_f32; F_COORD];

        let chord_id = self.primary_chord_id().to_string();
        let main_id = self.primary_main_id().to_string();
        for (c_idx, corr) in [chord_id.as_str(), main_id.as_str()].iter().enumerate() {
            let base = c_idx * 8;
            let mut active_cnt = 0.0_f32;
            let mut slow_cnt = 0.0_f32;
            let mut spd_sum = 0.0_f32;
            let mut merge_q = 0.0_f32;

            for a in &self.active {
                if a.assigned_corridor == *corr {
                    let osvc = &self.services[a.service_idx];
                    if osvc.direction == dir {
                        active_cnt += 1.0;
                        if osvc.priority > svc.priority {
                            slow_cnt += 1.0;
                        }
                        spd_sum += (a.train.speed() / a.consist.max_speed_m_s.max(1.0)) as f32;
                        if a.train.speed() < 3.0 {
                            merge_q += 1.0;
                        }
                    }
                }
            }

            let mut outage_active = 0.0_f32;
            let mut hard_outage = 0.0_f32;
            let mut outage_rem = 0.0_f32;
            let mut severe_tsr_min_mps: f64 = 130.0 / 3.6;
            for d in &self.disruptions {
                if let DivisionDisruption::CorridorOutage {
                    corridor,
                    start_s,
                    end_s,
                    speed_cap_m_s,
                    ..
                } = d
                {
                    if corridor.split('@').next().unwrap_or(corridor) == *corr
                        && self.t >= *start_s - 900.0
                        && self.t <= *end_s
                    {
                        outage_active = 1.0;
                        if *speed_cap_m_s <= 0.1 {
                            hard_outage = 1.0;
                        } else {
                            severe_tsr_min_mps = severe_tsr_min_mps.min(*speed_cap_m_s);
                        }
                        outage_rem =
                            outage_rem.max(((*end_s - self.t) / 7_200.0).clamp(0.0, 2.0) as f32);
                    }
                }
            }

            let key = self.route_key_for(corr, dir, svc.priority);
            if let Some(r) = self.base_world.corridor_routes.get(&key) {
                for &c in r {
                    let mps = self.graph.mps[c.index()];
                    if mps < self.base_mps[c.index()] - 0.5 && mps > 0.1 {
                        severe_tsr_min_mps = severe_tsr_min_mps.min(mps);
                    }
                }
            }

            feats[base] = (active_cnt / 20.0).clamp(0.0, 2.0);
            feats[base + 1] = (slow_cnt / 12.0).clamp(0.0, 2.0);
            feats[base + 2] = if active_cnt > 0.0 {
                (spd_sum / active_cnt).clamp(0.0, 1.0)
            } else {
                1.0
            };
            feats[base + 3] = outage_active;
            feats[base + 4] = hard_outage;
            feats[base + 5] = outage_rem;
            feats[base + 6] = (severe_tsr_min_mps / (130.0 / 3.6)).clamp(0.0, 1.0) as f32;
            feats[base + 7] = (merge_q / 6.0).clamp(0.0, 2.0);
        }

        let regime_id = match self.active_regime {
            SeasonalRegime::Normal => 0.0,
            SeasonalRegime::Monsoon => 0.5,
            SeasonalRegime::WinterFog => 1.0,
        };
        feats[16] = priority_norm(svc.priority);
        feats[17] = ((self.t - svc.stops[0].sch_departure_s) / 1_800.0).clamp(-1.0, 5.0) as f32;
        feats[18] = if dir == CorridorDirection::Up { 1.0 } else { 0.0 };
        feats[19] = regime_id;
        feats
    }

    fn build_observation(&self) -> DivisionObservation {
        let Some(dec) = self.pending_decision else {
            return DivisionObservation::default();
        };

        match dec {
            PendingDecision::Coordinator {
                service_idx,
                coord_mask,
            } => DivisionObservation {
                decision_level: 1,
                coord_feats: self.build_coord_feats(service_idx),
                coord_mask,
                node_feats: [[0.0; F_NODE]; N_LOCAL],
                adj_mask: [[0.0; N_LOCAL]; N_LOCAL],
                focal_feats: [0.0; F_FOCAL],
                local_mask: [true, false, false, false, false],
            },
            PendingDecision::LocalJunction {
                active_idx,
                junction_idx,
                local_mask,
                context,
            } => {
                let (sub_circuits, adj_mask) = &self.junction_subgraphs[junction_idx];
                let loop_circuits = &self.junctions[junction_idx].loop_circuits;
                let (opp_prio_diff, ctx_type) = match context {
                    LocalDecisionContext::DoubleTrackOvertake => (0.0_f32, 0.0_f32),
                    LocalDecisionContext::ConvergingMerge { opp_prio_diff } => {
                        (opp_prio_diff, 0.5_f32)
                    }
                    LocalDecisionContext::SingleLineToken { opp_prio_diff } => {
                        (opp_prio_diff, 1.0_f32)
                    }
                };
                self.build_local_obs(
                    active_idx,
                    sub_circuits,
                    adj_mask,
                    Some(loop_circuits.as_slice()),
                    local_mask,
                    opp_prio_diff,
                    ctx_type,
                )
            }
            PendingDecision::SingleLineTokenEntry {
                active_idx,
                sl_idx,
                local_mask,
                opp_prio_diff,
                ..
            } => {
                let (sub_circuits, adj_mask) = &self.sl_subgraphs[sl_idx];
                self.build_local_obs(
                    active_idx,
                    sub_circuits,
                    adj_mask,
                    None,
                    local_mask,
                    opp_prio_diff,
                    1.0_f32,
                )
            }
            PendingDecision::ConvergingMerge {
                active_idx,
                merge_idx,
                local_mask,
                opp_prio_diff,
            } => {
                let (sub_circuits, adj_mask) = &self.merge_subgraphs[merge_idx];
                self.build_local_obs(
                    active_idx,
                    sub_circuits,
                    adj_mask,
                    None,
                    local_mask,
                    opp_prio_diff,
                    0.5_f32,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_local_obs(
        &self,
        active_idx: usize,
        sub_circuits: &[CircuitId],
        adj_mask: &[[f32; N_LOCAL]; N_LOCAL],
        loop_circuits: Option<&[CircuitId]>,
        local_mask: [bool; N_ACTIONS],
        opp_prio_diff: f32,
        ctx_type: f32,
    ) -> DivisionObservation {
        let mut node_feats = [[0.0_f32; F_NODE]; N_LOCAL];
        let focal = &self.active[active_idx];
        let focal_svc = &self.services[focal.service_idx];
        let focal_dir = focal_svc.direction;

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
            f[7] = if occ_by_cid.contains_key(&cid) { 1.0 } else { 0.0 };
            f[8] = if locked_cids.contains(&cid) { 1.0 } else { 0.0 };
            f[9] = if overlap_cids.contains(&cid) { 1.0 } else { 0.0 };

            if let Some(&t_idx) = occ_by_cid.get(&cid) {
                let a = &self.active[t_idx];
                let svc = &self.services[a.service_idx];
                f[10] = priority_norm(svc.priority);
                f[11] = (a.train.speed() / a.consist.max_speed_m_s.max(1.0)).clamp(0.0, 1.0)
                    as f32;
                f[12] = (a.last_delay_s / 1_800.0).clamp(-1.0, 5.0) as f32;
                f[13] = if matches!(a.dwell, DwellState::Dwelling { .. }) {
                    1.0
                } else {
                    0.0
                };
                f[14] = if a.last_kavach_braking { 1.0 } else { 0.0 };
                f[15] = if svc.direction == focal_dir { 1.0 } else { 0.0 };
            }
        }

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

        let mut best_gap_s = 900.0_f64;
        let mut faster_prio = 0.0_f32;
        let mut faster_delay_s = 0.0_f64;
        let mut ahead_gap_s = 900.0_f64;
        let mut platoon_w = 0.0_f64;
        let mut best_catchup_s = 1_800.0_f64;

        for (i, other) in self.active.iter().enumerate() {
            if i == active_idx || other.assigned_corridor != focal.assigned_corridor {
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

        let loop_occ = loop_circuits
            .is_some_and(|lcs| lcs.iter().any(|c| occ_by_cid.contains_key(c)));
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
            opp_prio_diff,
            ctx_type,
        ];

        DivisionObservation {
            decision_level: 2,
            coord_feats: [0.0; F_COORD],
            coord_mask: [true, false],
            node_feats,
            adj_mask: *adj_mask,
            focal_feats,
            local_mask,
        }
    }

    fn build_summary(&self) -> DivisionEpisodeSummary {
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
        let mut frt_delays: Vec<f64> = self
            .completed
            .iter()
            .filter(|r| r.priority == TrainPriority::Freight)
            .map(|r| r.final_delay_s)
            .collect();
        exp_delays.sort_by(|a, b| a.total_cmp(b));
        emu_delays.sort_by(|a, b| a.total_cmp(b));
        frt_delays.sort_by(|a, b| a.total_cmp(b));

        DivisionEpisodeSummary {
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
            freight_p50_delay_s: quantile(&frt_delays, 0.50),
            freight_scheduled: self.freight_scheduled,
            freight_completed,
            loop_overtakes: self.loop_overtakes,
            dynamic_reroutes: self.dynamic_reroutes,
            handoffs_logged: self.handoffs.len(),
            handoff_violations: self.handoff_violations,
            spads: self.spads,
            collisions: self.collisions,
            decision_steps: self.decision_steps,
            coord_decisions: self.coord_decisions,
            local_decisions: self.local_decisions,
            sl_token_decisions: self.sl_token_decisions,
            sl_yields: self.sl_yields,
            merge_decisions: self.merge_decisions,
            merge_yields: self.merge_yields,
            sim_train_hours: self.total_train_sim_s / 3600.0,
        }
    }

    fn refresh_mps_and_disruptions(&mut self) {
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

        self.blocked_circuits.clear();
        let base_hwh = self
            .base_world
            .terminal_platforms
            .get("HWH")
            .map_or(6, |v| v.len().max(2));
        let base_bwn = self
            .base_world
            .terminal_platforms
            .get("BWN")
            .map_or(4, |v| v.len().max(2));
        self.hwh_platform_cap = base_hwh;
        self.bwn_platform_cap = base_bwn;

        for d in &self.disruptions {
            match d {
                DivisionDisruption::CorridorOutage {
                    circuit_ids,
                    start_s,
                    end_s,
                    speed_cap_m_s,
                    ..
                } => {
                    if self.t >= *start_s && self.t < *end_s {
                        if *speed_cap_m_s <= 0.1 {
                            for &c in circuit_ids {
                                self.blocked_circuits.insert(c);
                            }
                        } else {
                            for &c in circuit_ids {
                                let idx = c.index();
                                if idx < self.graph.mps.len() {
                                    self.graph.mps[idx] = self.graph.mps[idx].min(*speed_cap_m_s);
                                }
                            }
                        }
                    }
                }
                DivisionDisruption::TerminalPlatformOutage {
                    terminal,
                    start_s,
                    end_s,
                    ..
                } => {
                    if self.t >= *start_s && self.t < *end_s {
                        if terminal == "HWH" {
                            self.hwh_platform_cap = base_hwh.saturating_sub(1).max(1);
                        } else if terminal == "BWN" {
                            self.bwn_platform_cap = base_bwn.saturating_sub(1).max(1);
                        }
                    }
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
        let mut occ = HashSet::with_capacity(self.active.len() * 2 + 16);
        for a in &self.active {
            for &cid in a.train.occupied_circuits() {
                occ.insert(cid);
            }
        }
        occ
    }

    fn route_supports_loop(&self, active_idx: usize, j: &JunctionSpec) -> bool {
        let in_def = &self.ei.routes[j.loop_in_route.index()];
        let out_def = &self.ei.routes[j.loop_out_route.index()];
        let Some(&in_first) = in_def.path_circuits.first() else {
            return false;
        };
        let Some(&out_first) = out_def.path_circuits.first() else {
            return false;
        };
        let cur_route = self.active[active_idx].train.route();
        let Some(start_pos) = cur_route.iter().position(|&c| c == in_first) else {
            return false;
        };
        let end_pos = start_pos + in_def.path_circuits.len();
        end_pos < cur_route.len() && cur_route[end_pos] == out_first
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
            let (stop_signals, speed_restrictions) = index_route_features(
                &updated,
                &self.graph,
                &self.ei,
                &self.signal_routes,
                &self.circuit_stop_signals,
            );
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
        adj[i][i] = 1.0;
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
    ei: &InterlockingState,
    signal_routes: &HashMap<SignalId, Vec<(RouteId, usize, bool)>>,
    circuit_stop_signals: &HashMap<CircuitId, Vec<(SignalId, f64, TraversalDir)>>,
) -> (Vec<(SignalId, f64)>, Vec<SpeedRestriction>) {
    let mut stop_signals = Vec::new();
    let mut restrictions = Vec::new();
    let mut cum_s = 0.0;
    let dir = train.traversal_dir();
    let route = train.route();

    for (r_idx, &cid) in route.iter().enumerate() {
        let len = graph.lengths[cid.index()];
        if let Some(sigs) = circuit_stop_signals.get(&cid) {
            for &(sid, offset_m, sdir) in sigs {
                if sdir == dir {
                    // O(1) topological approach & outgoing path match via signal_routes
                    let route_matches = signal_routes
                        .get(&sid)
                        .is_some_and(|cands| {
                            cands.iter().any(|&(rid, _, _)| {
                                let rdef = &ei.routes[rid.index()];
                                let app_ok = rdef.approach_circuit.is_none_or(|app_tc| {
                                    cid == app_tc || (r_idx > 0 && route[r_idx - 1] == app_tc)
                                });
                                let path_ok = rdef.path_circuits.first().is_none_or(|&p0| {
                                    cid == p0
                                        || (r_idx + 1 < route.len() && route[r_idx + 1] == p0)
                                });
                                app_ok && path_ok
                            })
                        });
                    if !route_matches {
                        continue;
                    }
                    let pos_in_tc = match dir {
                        TraversalDir::Forward => offset_m,
                        TraversalDir::Backward => (len - offset_m).clamp(0.0, len),
                    };
                    stop_signals.push((sid, cum_s + pos_in_tc));
                }
            }
        }
        restrictions.push(SpeedRestriction {
            start_s: cum_s,
            limit_m_s: graph.mps[cid.index()],
        });
        cum_s += len;
    }
    stop_signals.sort_by(|a, b| a.1.total_cmp(&b.1));
    (stop_signals, restrictions)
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

#[cfg(test)]
mod regression_gates {
    use super::*;
    use crate::disruptions::{ScenarioConfig, SeasonalRegime, StressPreset};
    use crate::snapshot::CorridorSnapshot;
    use std::path::PathBuf;

    fn mega_bin_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/corridors/greater_kolkata_mega.bin")
    }

    #[test]
    fn route_supports_loop_and_splice_guard_reject_disconnected_through_route() {
        let bin = mega_bin_path();
        if !bin.exists() {
            return;
        }
        let world = CorridorSnapshot::from_bincode_file(&bin)
            .expect("load mega")
            .build_sim_world()
            .expect("build world");
        let scenario = ScenarioConfig {
            seed: 6003,
            regime: SeasonalRegime::Normal,
            enable_delays: false,
            enable_freight: false,
            enable_tsrs: false,
            freight_trains_per_day: 0,
            fog_speed_cap_m_s: None,
            explicit_caution_orders: Vec::new(),
        };
        let mut env = DivisionRlEnv::new(world, None, scenario);

        // Locate the DKAE Chord Down loop junction (loop circuit TC 209..211 -> 212)
        let j_idx = env
            .junctions
            .iter()
            .position(|j| j.loop_circuits.contains(&CircuitId(209)))
            .expect("DKAE Chord Down loop junction (TC 209) must exist");
        let j = env.junctions[j_idx].clone();

        // 1. Cross-corridor through-route `sdah_dkae_bwn_thruDown` branches 208 -> 756 (never visits 212)
        let thru_svc_idx = env
            .services
            .iter()
            .position(|s| {
                s.corridor == "sdah_dkae_bwn_thru" && s.direction == CorridorDirection::Down
            })
            .expect("sdah_dkae_bwn_thru Down service must exist");
        let thru_key = env.route_key_for(
            "sdah_dkae_bwn_thru",
            CorridorDirection::Down,
            env.services[thru_svc_idx].priority,
        );
        let thru_route = env.base_world.corridor_routes[&thru_key].clone();
        let thru_consist = env.services[thru_svc_idx].consist_kind.to_consist();
        let thru_len = thru_consist.length_m;
        let thru_train = MultiBlockTrain::new_with_dir(
            thru_route.clone(),
            &env.graph,
            thru_len,
            thru_len + 50.0,
            0.0,
            TraversalDir::Forward,
        )
        .expect("build thru train");
        let (thru_sigs, thru_sr) = index_route_features(
            &thru_train,
            &env.graph,
            &env.ei,
            &env.signal_routes,
            &env.circuit_stop_signals,
        );
        env.active.clear();
        env.active.push(DivActiveTrain {
            service_idx: thru_svc_idx,
            assigned_corridor: "sdah_dkae_bwn_thru".to_string(),
            train: thru_train,
            consist: thru_consist,
            stop_signals: thru_sigs,
            speed_restrictions: thru_sr,
            next_signal_idx: 0,
            next_stop_idx: 1,
            dwell: DwellState::Running,
            last_eoa_dir_s: 0.0,
            last_kavach_braking: false,
            last_delay_s: 0.0,
            prev_reward_delay_s: 0.0,
            hold_until_s: 0.0,
            continuous_hold_s: 0.0,
            last_section: SectionId::ChordLine,
            expected_length_m: thru_len,
        });

        assert!(
            !env.route_supports_loop(0, &j),
            "sdah_dkae_bwn_thruDown must NOT be allowed to enter DKAE Chord loop"
        );
        // Defense-in-depth: even direct splice_route must refuse the disconnected splice
        env.splice_route(0, j.loop_in_route);
        assert_eq!(
            env.active[0].train.route(),
            thru_route.as_slice(),
            "splice_route must refuse disconnected loop splice"
        );

        // 2. Native `hwh_bwn_chordDown` continues 208 -> 212 and MUST be allowed to enter DKAE loop
        let chord_svc_idx = env
            .services
            .iter()
            .position(|s| s.corridor == "hwh_bwn_chord" && s.direction == CorridorDirection::Down)
            .expect("hwh_bwn_chord Down service must exist");
        let chord_key = env.route_key_for(
            "hwh_bwn_chord",
            CorridorDirection::Down,
            env.services[chord_svc_idx].priority,
        );
        let chord_route = env.base_world.corridor_routes[&chord_key].clone();
        let chord_consist = env.services[chord_svc_idx].consist_kind.to_consist();
        let chord_len = chord_consist.length_m;
        let chord_train = MultiBlockTrain::new_with_dir(
            chord_route,
            &env.graph,
            chord_len,
            chord_len + 50.0,
            0.0,
            TraversalDir::Forward,
        )
        .expect("build chord train");
        let (chord_sigs, chord_sr) = index_route_features(
            &chord_train,
            &env.graph,
            &env.ei,
            &env.signal_routes,
            &env.circuit_stop_signals,
        );
        env.active.push(DivActiveTrain {
            service_idx: chord_svc_idx,
            assigned_corridor: "hwh_bwn_chord".to_string(),
            train: chord_train,
            consist: chord_consist,
            stop_signals: chord_sigs,
            speed_restrictions: chord_sr,
            next_signal_idx: 0,
            next_stop_idx: 1,
            dwell: DwellState::Running,
            last_eoa_dir_s: 0.0,
            last_kavach_braking: false,
            last_delay_s: 0.0,
            prev_reward_delay_s: 0.0,
            hold_until_s: 0.0,
            continuous_hold_s: 0.0,
            last_section: SectionId::ChordLine,
            expected_length_m: chord_len,
        });
        assert!(
            env.route_supports_loop(1, &j),
            "hwh_bwn_chordDown must be allowed to enter DKAE Chord loop"
        );
        env.splice_route(1, j.loop_in_route);
        assert!(
            env.active[1]
                .train
                .route()
                .contains(&j.loop_circuits[0]),
            "splice_route must cleanly splice valid connected loop for hwh_bwn_chordDown"
        );
    }

    #[test]
    fn circuits_clear_for_spawn_rejects_blocked_and_locked_circuits() {
        let bin = mega_bin_path();
        if !bin.exists() {
            return;
        }
        let world = CorridorSnapshot::from_bincode_file(&bin)
            .expect("load mega")
            .build_sim_world()
            .expect("build world");
        let scenario = ScenarioConfig {
            seed: 6000,
            regime: SeasonalRegime::Normal,
            enable_delays: false,
            enable_freight: false,
            enable_tsrs: false,
            freight_trains_per_day: 0,
            fog_speed_cap_m_s: None,
            explicit_caution_orders: Vec::new(),
        };
        let mut env = DivisionRlEnv::new(world, None, scenario)
            .with_disruptions(false)
            .with_stress_preset(StressPreset::None);

        let occupied = HashSet::new();
        let target_cid = CircuitId(10);
        assert!(env.circuits_clear_for_spawn(&[target_cid], &occupied));

        // 1. Hard-outage blocked circuit must be rejected
        env.blocked_circuits.insert(target_cid);
        assert!(
            !env.circuits_clear_for_spawn(&[target_cid], &occupied),
            "circuits_clear_for_spawn must reject circuits in blocked_circuits"
        );
        env.blocked_circuits.clear();

        // 2. Active interlocking route path/overlap circuit must be rejected
        let rid = RouteId(0);
        let locked_cid = env.ei.routes[rid.index()].path_circuits[0];
        env.ei
            .set_route(rid, &mut env.graph, &occupied)
            .expect("set route 0");
        assert!(
            !env.circuits_clear_for_spawn(&[locked_cid], &occupied),
            "circuits_clear_for_spawn must reject circuits locked by an active EI route"
        );
    }
}
