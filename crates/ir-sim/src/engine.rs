use std::collections::{HashMap, HashSet};
use std::time::Instant;

use ir_core::{CircuitId, MultiBlockTrain, TrackGraph, TrackKind, TraversalDir};
use ir_interlocking::{
    kavach::count_spads_in_step, supervise_control, Aspect, InterlockingState, KavachConfig,
    PointPosition, RouteId, SignalId, SpeedRestriction,
};
use ir_physics::{step_train, TrainConsist, TrainControl};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::clock::{EventClock, SimEventKind};
use crate::dispatcher::{DispatchTrainView, DispatcherConfig, FcfsPriorityDispatcher};
use crate::disruptions::{
    generate_caution_orders, is_fog_window, CautionOrder, DelayProfile, ScenarioConfig,
};
use crate::freight::generate_freight_services;
use crate::snapshot::SimWorld;
use crate::timetable::{CorridorDirection, TrainPriority, TrainService};
use crate::trace::{FrameTrainSample, TraceRecorder};

/// Configuration for the corridor replay simulation engine.
#[derive(Debug, Clone, Copy)]
pub struct SimConfig {
    /// Coarse cruising physics step size in seconds (default `2.0`).
    pub dt_s: f64,
    /// Tightened adaptive step size in seconds near signals/switches/braking (default `0.5`).
    pub fine_dt_s: f64,
    /// Total schedule horizon in seconds (default `86_400.0` = 24 hours).
    pub horizon_s: f64,
    /// Post-horizon drain window so late-evening / delayed departures can finish (default `14_400.0` = 4 h).
    pub drain_s: f64,
    /// Fallback dispatcher interval in seconds when trains are waiting at Red signals (default `6.0`).
    pub dispatch_interval_s: f64,
    pub kavach: KavachConfig,
    pub dispatcher: DispatcherConfig,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt_s: 2.0,
            fine_dt_s: 0.5,
            horizon_s: 86_400.0,
            drain_s: 14_400.0,
            dispatch_interval_s: 6.0,
            kavach: KavachConfig::default(),
            dispatcher: DispatcherConfig::default(),
        }
    }
}

/// Per-train completion record (used for fidelity metrics and determinism verification).
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedTrainRecord {
    pub train_no: String,
    pub name: String,
    pub source: String,
    pub direction: CorridorDirection,
    pub num_stops: usize,
    pub spawn_delay_s: f64,
    pub early_departures: usize,
    pub scheduled_runtime_s: f64,
    pub actual_runtime_s: f64,
    pub runtime_ratio: f64,
    pub final_arrival_s: f64,
    pub final_delay_s: f64,
}

/// Aggregate simulation metrics for a corridor replay.
#[derive(Debug, Clone, PartialEq)]
pub struct SimMetrics {
    pub trains_scheduled: usize,
    pub trains_spawned: usize,
    pub trains_completed: usize,
    pub passenger_completed: usize,
    pub freight_scheduled: usize,
    pub freight_completed: usize,
    pub completion_rate: f64,
    pub loop_overtakes: usize,
    pub spad_count: usize,
    pub collision_count: usize,
    pub double_occupancy_count: usize,
    pub illegal_switch_throws: usize,
    pub runtime_ratio_p10: f64,
    pub runtime_ratio_p50: f64,
    pub runtime_ratio_p90: f64,
    pub arrival_delay_p50_s: f64,
    pub arrival_delay_p90_s: f64,
    pub arrival_delay_max_s: f64,
    pub total_delay_s: f64,
    pub freight_delay_p50_s: f64,
    pub sim_wall_ms: u128,
    pub train_hours_per_sec: f64,
    pub completed_records: Vec<CompletedTrainRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DwellState {
    Running,
    Dwelling { depart_at_s: f64 },
}

struct ActiveTrain {
    service_idx: usize,
    train: MultiBlockTrain,
    consist: TrainConsist,
    stop_signals: Vec<(SignalId, f64)>,
    speed_restrictions: Vec<SpeedRestriction>,
    next_signal_idx: usize,
    next_stop_idx: usize,
    dwell: DwellState,
    actual_origin_depart_s: f64,
    spawn_delay_s: f64,
    early_departures: usize,
    last_eoa_dir_s: f64,
    last_kavach_braking: bool,
    last_delay_s: f64,
}

/// Event-driven corridor replay engine combining `ir-physics`, `ir-interlocking`,
/// `FcfsPriorityDispatcher`, empirical delays, Caution Orders (TSRs), and stochastic freight.
pub struct SimEngine {
    pub config: SimConfig,
}

impl SimEngine {
    pub fn new(config: SimConfig) -> Self {
        Self { config }
    }

    /// Runs an undisrupted replay on `world`.
    pub fn run(&self, world: &SimWorld) -> Result<SimMetrics, String> {
        self.run_scenario(world, &ScenarioConfig::default(), None, None)
    }

    /// Runs an undisrupted replay with an optional opt-in `TraceRecorder`.
    pub fn run_with_trace(
        &self,
        world: &SimWorld,
        trace: Option<&mut TraceRecorder>,
    ) -> Result<SimMetrics, String> {
        self.run_scenario(world, &ScenarioConfig::default(), None, trace)
    }

    /// Runs a batch of scenarios in parallel via Rayon (or sequentially when `parallel` is disabled)
    /// with deterministic per-seed results.
    pub fn run_scenarios_parallel(
        &self,
        world: &SimWorld,
        scenarios: &[ScenarioConfig],
        delay_profile: Option<&DelayProfile>,
    ) -> Result<Vec<SimMetrics>, String> {
        #[cfg(feature = "parallel")]
        {
            scenarios
                .par_iter()
                .map(|sc| self.run_scenario(world, sc, delay_profile, None))
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            scenarios
                .iter()
                .map(|sc| self.run_scenario(world, sc, delay_profile, None))
                .collect()
        }
    }

    /// Runs a full scenario (undisrupted or disrupted + freight + TSRs + fog cap)
    /// using an event-driven clock and deterministic `ChaCha8Rng`.
    pub fn run_scenario(
        &self,
        world: &SimWorld,
        scenario: &ScenarioConfig,
        delay_profile: Option<&DelayProfile>,
        mut trace: Option<&mut TraceRecorder>,
    ) -> Result<SimMetrics, String> {
        let wall_start = Instant::now();
        let mut rng = ChaCha8Rng::seed_from_u64(scenario.seed);

        let mut graph = world.graph.clone();
        let base_mps = graph.mps.clone();
        let mut ei = world.ei.clone();
        let dispatcher = FcfsPriorityDispatcher::new(&ei, self.config.dispatcher);

        // 1. Assemble episode services: scheduled GTFS (+ optional empirical entry/dwell delays) + optional freight
        let mut services: Vec<TrainService> = world.timetable.clone();
        if scenario.enable_delays {
            if let Some(prof) = delay_profile {
                for svc in &mut services {
                    let entry_d =
                        prof.sample_entry_delay(scenario.regime, svc.direction, svc.priority, &mut rng);
                    svc.origin_spawn_s += entry_d.round();
                    for st in svc.stops.iter_mut().skip(1) {
                        let extra_dwell = prof.sample_dwell_overrun(scenario.regime, &mut rng);
                        st.dwell_s += extra_dwell.round();
                    }
                }
            }
        }

        let mut freight_scheduled = 0usize;
        if scenario.enable_freight && scenario.freight_trains_per_day > 0 {
            let freight = generate_freight_services(
                world.corridor_length_m,
                &world.stations,
                scenario.freight_trains_per_day,
                &mut rng,
            );
            freight_scheduled = freight.len();
            services.extend(freight);
        }

        // 2. Assemble Caution Orders (TSRs)
        let mut caution_orders: Vec<CautionOrder> = scenario.explicit_caution_orders.clone();
        if scenario.enable_tsrs {
            caution_orders.extend(generate_caution_orders(&graph, scenario.regime, &mut rng));
        }
        let mut active_tsrs = vec![false; caution_orders.len()];

        // Precompute circuit -> stop signals map
        let mut circuit_stop_signals: HashMap<CircuitId, Vec<(SignalId, f64, TraversalDir)>> =
            HashMap::new();
        for sig in &ei.signals {
            if sig.signal_type.is_stop_signal() {
                circuit_stop_signals.entry(sig.circuit_id).or_default().push((
                    sig.id,
                    sig.offset_m,
                    sig.dir,
                ));
            }
        }

        // Trace default straight UP and DOWN main routes
        graph.switch_positions.fill(PointPosition::Normal);
        let up_main_route = graph.trace_route(world.up_start);
        let down_main_route = graph.trace_route(world.down_start);

        // 3. Populate BinaryHeap EventClock with all deterministic episode events
        let mut clock = EventClock::new();
        let mut ordered_indices: Vec<usize> = (0..services.len()).collect();
        ordered_indices.sort_by(|&a, &b| {
            services[a]
                .origin_spawn_s
                .total_cmp(&services[b].origin_spawn_s)
                .then_with(|| services[a].train_no.cmp(&services[b].train_no))
        });
        for &idx in &ordered_indices {
            clock.push(services[idx].origin_spawn_s, SimEventKind::TrainSpawn(idx));
        }
        for (i, co) in caution_orders.iter().enumerate() {
            clock.push(co.start_s, SimEventKind::CautionOrderStart(i));
            clock.push(co.end_s, SimEventKind::CautionOrderEnd(i));
        }
        if scenario.fog_speed_cap_m_s.is_some() {
            clock.push(0.0, SimEventKind::FogCapChange(true));
            clock.push(28_800.0, SimEventKind::FogCapChange(false)); // 08:00 fog clears
            clock.push(75_600.0, SimEventKind::FogCapChange(true)); // 21:00 fog returns
        }

        let mut delayed_spawns: Vec<usize> = Vec::new();
        let mut active: Vec<ActiveTrain> = Vec::new();
        let mut completed_records: Vec<CompletedTrainRecord> = Vec::new();
        let mut fog_active = scenario.fog_speed_cap_m_s.is_some() && is_fog_window(0.0);

        let mut trains_spawned = 0usize;
        let mut loop_overtakes = 0usize;
        let mut spad_count = 0usize;
        let mut collision_count = 0usize;
        let mut double_occupancy_count = 0usize;
        let mut total_train_sim_s = 0.0_f64;

        let end_time = self.config.horizon_s + self.config.drain_s;
        let mut prev_occupied: HashSet<CircuitId> = HashSet::new();
        let mut last_dispatch_t = -1e9_f64;
        let mut t = 0.0_f64;

        // Apply initial fog/TSR speed limits at t=0
        refresh_effective_mps(
            &mut graph,
            &base_mps,
            &caution_orders,
            &active_tsrs,
            if fog_active { scenario.fog_speed_cap_m_s } else { None },
            &mut active,
        );

        while t <= end_time {
            // O(1) idle-gap fast-forward when no trains are active or waiting to spawn
            if active.is_empty() && delayed_spawns.is_empty() {
                match clock.next_time() {
                    Some(next_t) if next_t <= end_time => {
                        t = t.max(next_t);
                    }
                    _ => break,
                }
            }

            // 1. Pop and handle all discrete events due at `t`
            let mut mps_dirty = false;
            let mut event_triggered_dispatch = false;
            for ev in clock.pop_due(t) {
                match ev.kind {
                    SimEventKind::TrainSpawn(svc_idx) => {
                        delayed_spawns.push(svc_idx);
                        event_triggered_dispatch = true;
                    }
                    SimEventKind::DwellComplete(_) | SimEventKind::DispatchDecision => {
                        event_triggered_dispatch = true;
                    }
                    SimEventKind::CautionOrderStart(co_idx) => {
                        active_tsrs[co_idx] = true;
                        mps_dirty = true;
                    }
                    SimEventKind::CautionOrderEnd(co_idx) => {
                        active_tsrs[co_idx] = false;
                        mps_dirty = true;
                    }
                    SimEventKind::FogCapChange(is_on) => {
                        fog_active = is_on;
                        mps_dirty = true;
                    }
                }
            }

            if mps_dirty {
                refresh_effective_mps(
                    &mut graph,
                    &base_mps,
                    &caution_orders,
                    &active_tsrs,
                    if fog_active { scenario.fog_speed_cap_m_s } else { None },
                    &mut active,
                );
            }

            // 2. Build occupied set and attempt to spawn any waiting trains whose entry is clear
            let mut occupied = collect_occupied(&active);
            if !delayed_spawns.is_empty() {
                let mut still_waiting = Vec::new();
                for &svc_idx in &delayed_spawns {
                    let svc = &services[svc_idx];
                    let base_route = match svc.direction {
                        CorridorDirection::Up => &up_main_route,
                        CorridorDirection::Down => &down_main_route,
                    };
                    let consist = svc.consist_kind.to_consist();
                    let spawn_s = svc.stops[0].chainage_m.max(consist.length_m + 10.0);
                    let spawn_s = spawn_s.min(route_total_len(base_route, &graph) - 100.0);

                    if let Ok(candidate) = MultiBlockTrain::new(
                        base_route.clone(),
                        &graph,
                        consist.length_m,
                        spawn_s,
                        0.0,
                    ) {
                        let (stop_signals, speed_restrictions) =
                            index_route_features(&candidate, &graph, &circuit_stop_signals);
                        let next_signal_idx =
                            stop_signals.partition_point(|&(_, s)| s < candidate.head_s());
                        let next_sig_s = stop_signals
                            .get(next_signal_idx)
                            .map_or(candidate.route_length(), |&(_, s)| s);

                        // Never spawn onto an occupied/locked circuit OR into the same unsignalled
                        // yard throat behind another train that has not yet cleared the next stop signal.
                        let clear = candidate.occupied_circuits().iter().all(|c| {
                            if occupied.contains(c) {
                                return false;
                            }
                            !ei.active_routes.values().any(|ar| {
                                let rdef = &ei.routes[ar.route_id.index()];
                                rdef.path_circuits[ar.released_up_to..].contains(c)
                                    || (!ar.overlap_released
                                        && (rdef.signal_overlap_circuits.contains(c)
                                            || rdef.block_overlap_circuits.contains(c)))
                            })
                        }) && !active.iter().any(|a| {
                            services[a.service_idx].direction == svc.direction
                                && a.train.tail_s() < next_sig_s + 50.0
                                && a.train.head_s() > candidate.tail_s() - 50.0
                        });
                        if clear {
                            for &c in candidate.occupied_circuits() {
                                occupied.insert(c);
                            }
                            let first_depart = t.max(svc.stops[0].sch_departure_s);
                            let dwell = if first_depart > t {
                                clock.push(first_depart, SimEventKind::DwellComplete(svc_idx));
                                DwellState::Dwelling {
                                    depart_at_s: first_depart,
                                }
                            } else {
                                DwellState::Running
                            };
                            let spawn_delay_s = (t - svc.stops[0].sch_departure_s).max(0.0);
                            if let Some(rec) = trace.as_deref_mut() {
                                if svc_idx < world.timetable.len() {
                                    rec.record_stringline_event(
                                        t,
                                        svc_idx,
                                        svc.direction,
                                        candidate.head_s(),
                                        0.0,
                                        spawn_delay_s,
                                    );
                                }
                            }
                            active.push(ActiveTrain {
                                service_idx: svc_idx,
                                train: candidate,
                                consist,
                                stop_signals,
                                speed_restrictions,
                                next_signal_idx,
                                next_stop_idx: 1,
                                dwell,
                                actual_origin_depart_s: first_depart,
                                spawn_delay_s,
                                early_departures: 0,
                                last_eoa_dir_s: spawn_s,
                                last_kavach_braking: false,
                                last_delay_s: spawn_delay_s,
                            });
                            trains_spawned += 1;
                            event_triggered_dispatch = true;
                        } else {
                            still_waiting.push(svc_idx);
                        }
                    }
                }
                delayed_spawns = still_waiting;
            }

            if active.is_empty() && delayed_spawns.is_empty() && clock.is_empty() {
                break;
            }

            // 3. Event-driven EI update & dispatcher trigger
            let occ_changed = occupied != prev_occupied;
            let fallback_due = (t - last_dispatch_t) >= self.config.dispatch_interval_s - 1e-9;
            let need_dispatch = event_triggered_dispatch || occ_changed || fallback_due;

            if need_dispatch && !active.is_empty() {
                let train_refs: Vec<MultiBlockTrain> =
                    active.iter().map(|a| a.train.clone()).collect();
                ei.update_train_progress(&occupied, &train_refs);
                prev_occupied = occupied.clone();
                last_dispatch_t = t;

                let views: Vec<DispatchTrainView> = active
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let svc = &services[a.service_idx];
                        DispatchTrainView {
                            active_idx: i,
                            direction: svc.direction,
                            priority: svc.priority,
                            head_s: a.train.head_s(),
                            next_signal_idx: a.next_signal_idx,
                        }
                    })
                    .collect();
                let sig_lists: Vec<Vec<(SignalId, f64)>> =
                    active.iter().map(|a| a.stop_signals.clone()).collect();

                let decisions = dispatcher.dispatch_step(
                    &mut ei,
                    &mut graph,
                    &occupied,
                    &train_refs,
                    &views,
                    &sig_lists,
                )?;

                for dec in decisions {
                    if dec.is_diverging {
                        loop_overtakes += 1;
                        splice_route_into_train(
                            &mut active[dec.active_idx],
                            dec.route_id,
                            &ei,
                            &graph,
                            &circuit_stop_signals,
                        );
                    }
                }
            } else if occ_changed {
                ei.update_train_progress(&occupied, &[]);
                prev_occupied = occupied.clone();
            }

            // 4. Adaptive physics step size: tighten to fine_dt_s when any train is braking or on a point TC
            let need_fine = active.iter().any(|a| {
                a.last_kavach_braking
                    || a.train
                        .occupied_circuits()
                        .iter()
                        .any(|c| graph.kinds[c.index()] == TrackKind::SwitchZone)
            });
            let mut dt = if need_fine {
                self.config.fine_dt_s
            } else {
                self.config.dt_s
            };
            // Never overshoot the next discrete event on the EventClock
            if let Some(next_ev_t) = clock.next_time() {
                let gap = next_ev_t - t;
                if gap > 1e-6 && gap < dt {
                    dt = gap;
                }
            }

            // 5. Step each active train under Kavach ATP + scheduled dwell rules
            let mut finished_indices = Vec::new();
            for (idx, act) in active.iter_mut().enumerate() {
                total_train_sim_s += dt;
                let svc = &services[act.service_idx];

                while act.next_signal_idx < act.stop_signals.len()
                    && act.stop_signals[act.next_signal_idx].1 < act.train.head_s() - 1e-6
                {
                    act.next_signal_idx += 1;
                }

                if let DwellState::Dwelling { depart_at_s } = act.dwell {
                    if t >= depart_at_s - 1e-6 {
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
                let mut nearest_red: Option<(SignalId, f64)> = None;
                for &(sid, sig_s) in &act.stop_signals[act.next_signal_idx..] {
                    if sig_s >= prev_head - 1e-6 && ei.aspect(sid) == Aspect::Red {
                        red_eoa_raw = sig_s;
                        nearest_red = Some((sid, sig_s));
                        break;
                    }
                }

                let signal_eoa_s = (red_eoa_raw - self.config.kavach.safety_buffer_m).max(0.0);
                let effective_eoa_s = signal_eoa_s.min(stop_s);
                let worst_grade = worst_grade_ahead(&act.train, &graph, prev_head + 2_000.0);

                let sup = supervise_control(
                    &act.train,
                    &act.consist,
                    TrainControl::Throttle(1.0),
                    effective_eoa_s,
                    worst_grade,
                    &act.speed_restrictions,
                    self.config.kavach,
                );

                step_train(&mut act.train, &act.consist, &graph, sup.control, dt)?;
                act.last_eoa_dir_s = signal_eoa_s;
                act.last_kavach_braking = sup.override_active;

                let prev_st = &svc.stops[act.next_stop_idx - 1];
                let seg_span = (target_stop.chainage_m - prev_st.chainage_m).max(1.0);
                let frac = ((act.train.head_s() - prev_st.chainage_m) / seg_span).clamp(0.0, 1.0);
                let expected_t = prev_st.sch_departure_s
                    + frac * (target_stop.sch_arrival_s - prev_st.sch_departure_s);
                act.last_delay_s = t - expected_t;

                if let Some((sid, sig_s)) = nearest_red {
                    spad_count += count_spads_in_step(prev_head, act.train.head_s(), &[(sid, sig_s)]);
                }

                let at_stop = act.train.head_s() >= stop_s - 60.0 && act.train.speed() <= 0.15;
                let past_route_end = act.train.head_s() >= act.train.route_length() - 60.0
                    && act.train.speed() <= 0.15;
                if at_stop || past_route_end {
                    act.train.set_speed(0.0);
                    act.last_kavach_braking = false;
                    let arr_delay = t - target_stop.sch_arrival_s;
                    act.last_delay_s = arr_delay;
                    if let Some(rec) = trace.as_deref_mut() {
                        if act.service_idx < world.timetable.len() {
                            rec.record_stringline_event(
                                t,
                                act.service_idx,
                                svc.direction,
                                act.train.head_s(),
                                0.0,
                                arr_delay,
                            );
                        }
                    }
                    let is_terminal = act.next_stop_idx + 1 >= svc.stops.len();
                    if is_terminal {
                        let sch_rt = svc.scheduled_runtime_s();
                        let act_rt = (t - act.actual_origin_depart_s).max(1.0);
                        completed_records.push(CompletedTrainRecord {
                            train_no: svc.train_no.clone(),
                            name: svc.name.clone(),
                            source: svc.source.clone(),
                            direction: svc.direction,
                            num_stops: svc.stops.len(),
                            spawn_delay_s: act.spawn_delay_s,
                            early_departures: act.early_departures,
                            scheduled_runtime_s: sch_rt,
                            actual_runtime_s: act_rt,
                            runtime_ratio: act_rt / sch_rt,
                            final_arrival_s: t,
                            final_delay_s: arr_delay,
                        });
                        act.next_stop_idx += 1;
                        let despawn_at = t + target_stop.dwell_s.min(30.0);
                        clock.push(despawn_at, SimEventKind::DwellComplete(act.service_idx));
                        act.dwell = DwellState::Dwelling {
                            depart_at_s: despawn_at,
                        };
                    } else {
                        let depart_at = (t + target_stop.dwell_s).max(target_stop.sch_departure_s);
                        if depart_at < target_stop.sch_departure_s - 1e-6 {
                            act.early_departures += 1;
                        }
                        act.next_stop_idx += 1;
                        clock.push(depart_at, SimEventKind::DwellComplete(act.service_idx));
                        act.dwell = DwellState::Dwelling {
                            depart_at_s: depart_at,
                        };
                    }
                }
            }

            for &idx in finished_indices.iter().rev() {
                active.swap_remove(idx);
            }

            // Opt-in trace recording (zero cost when `trace` is `None`)
            if let Some(rec) = trace.as_deref_mut() {
                let occ_now = collect_occupied(&active);
                let samples: Vec<FrameTrainSample> = active
                    .iter()
                    .filter(|a| a.service_idx < world.timetable.len())
                    .map(|a| {
                        let svc = &services[a.service_idx];
                        let on_loop = a
                            .train
                            .occupied_circuits()
                            .iter()
                            .any(|c| graph.kinds[c.index()] == TrackKind::Loop);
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
                rec.maybe_record_step(t, &graph, &ei, &occ_now, &samples);
            }

            // 6. Safety check: zero double occupancy / zero collisions across all active trains
            let mut seen_circuits: HashSet<CircuitId> = HashSet::new();
            for a in &active {
                for &cid in a.train.occupied_circuits() {
                    if !seen_circuits.insert(cid) {
                        double_occupancy_count += 1;
                        collision_count += 1;
                    }
                }
            }

            t += dt;
        }

        let sim_wall_ms = wall_start.elapsed().as_millis();
        let trains_scheduled = services.len();
        let trains_completed = completed_records.len();
        let freight_completed = completed_records
            .iter()
            .filter(|r| r.source == "freight")
            .count();
        let passenger_completed = trains_completed - freight_completed;
        let completion_rate = if trains_scheduled > 0 {
            trains_completed as f64 / trains_scheduled as f64
        } else {
            1.0
        };

        let mut ratios: Vec<f64> = completed_records.iter().map(|r| r.runtime_ratio).collect();
        let mut delays: Vec<f64> = completed_records.iter().map(|r| r.final_delay_s).collect();
        let mut freight_delays: Vec<f64> = completed_records
            .iter()
            .filter(|r| r.source == "freight")
            .map(|r| r.final_delay_s)
            .collect();
        ratios.sort_by(|a, b| a.total_cmp(b));
        delays.sort_by(|a, b| a.total_cmp(b));
        freight_delays.sort_by(|a, b| a.total_cmp(b));

        let total_delay_s: f64 = delays.iter().map(|&d| d.max(0.0)).sum();
        let wall_s = (sim_wall_ms as f64 / 1000.0).max(1e-6);
        let train_hours_per_sec = (total_train_sim_s / 3600.0) / wall_s;

        Ok(SimMetrics {
            trains_scheduled,
            trains_spawned,
            trains_completed,
            passenger_completed,
            freight_scheduled,
            freight_completed,
            completion_rate,
            loop_overtakes,
            spad_count,
            collision_count,
            double_occupancy_count,
            illegal_switch_throws: 0,
            runtime_ratio_p10: quantile(&ratios, 0.10),
            runtime_ratio_p50: quantile(&ratios, 0.50),
            runtime_ratio_p90: quantile(&ratios, 0.90),
            arrival_delay_p50_s: quantile(&delays, 0.50),
            arrival_delay_p90_s: quantile(&delays, 0.90),
            arrival_delay_max_s: delays.last().copied().unwrap_or(0.0),
            total_delay_s,
            freight_delay_p50_s: quantile(&freight_delays, 0.50),
            sim_wall_ms,
            train_hours_per_sec,
            completed_records,
        })
    }
}

/// Recomputes effective `graph.mps` from `base_mps`, active `CautionOrder`s, and optional
/// Winter Fog speed cap, and refreshes `speed_restrictions` on all active trains.
fn refresh_effective_mps(
    graph: &mut TrackGraph,
    base_mps: &[f64],
    caution_orders: &[CautionOrder],
    active_tsrs: &[bool],
    fog_cap: Option<f64>,
    active: &mut [ActiveTrain],
) {
    for (i, &bm) in base_mps.iter().enumerate() {
        let mut eff = bm;
        if let Some(fc) = fog_cap {
            eff = eff.min(fc);
        }
        graph.mps[i] = eff;
    }
    for (co, &is_on) in caution_orders.iter().zip(active_tsrs.iter()) {
        if is_on {
            let idx = co.circuit_id.index();
            if idx < graph.mps.len() {
                graph.mps[idx] = graph.mps[idx].min(co.speed_limit_m_s);
            }
        }
    }
    // Refresh cached speed_restrictions on every active train so Kavach brakes ahead of TSRs
    for act in active.iter_mut() {
        let mut cum_s = 0.0;
        act.speed_restrictions.clear();
        for &cid in act.train.route() {
            act.speed_restrictions.push(SpeedRestriction {
                start_s: cum_s,
                limit_m_s: graph.mps[cid.index()],
            });
            cum_s += graph.lengths[cid.index()];
        }
    }
}

fn collect_occupied(active: &[ActiveTrain]) -> HashSet<CircuitId> {
    let mut occ = HashSet::new();
    for a in active {
        for &cid in a.train.occupied_circuits() {
            occ.insert(cid);
        }
    }
    occ
}

fn route_total_len(route: &[CircuitId], graph: &TrackGraph) -> f64 {
    route.iter().map(|c| graph.lengths[c.index()]).sum()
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

fn splice_route_into_train(
    act: &mut ActiveTrain,
    route_id: RouteId,
    ei: &InterlockingState,
    graph: &TrackGraph,
    circuit_stop_signals: &HashMap<CircuitId, Vec<(SignalId, f64, TraversalDir)>>,
) {
    let def = &ei.routes[route_id.index()];
    if def.path_circuits.is_empty() {
        return;
    }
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
                graph.next_normal[last_c.index()] == Some(next_c)
                    || graph.next_reverse[last_c.index()] == Some(next_c)
            }
            TraversalDir::Backward => {
                graph.prev_normal[last_c.index()] == Some(next_c)
                    || graph.prev_reverse[last_c.index()] == Some(next_c)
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
        graph,
        act.train.length(),
        act.train.head_s(),
        act.train.speed(),
        act.train.traversal_dir(),
    ) {
        let (stop_signals, speed_restrictions) =
            index_route_features(&updated, graph, circuit_stop_signals);
        let next_signal_idx = stop_signals.partition_point(|&(_, s)| s < updated.head_s());
        act.train = updated;
        act.stop_signals = stop_signals;
        act.speed_restrictions = speed_restrictions;
        act.next_signal_idx = next_signal_idx;
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

// Re-export TrainPriority usage check
#[allow(dead_code)]
fn _priority_ordering_check() {
    assert!(TrainPriority::Premium < TrainPriority::Express);
    assert!(TrainPriority::Express < TrainPriority::SuburbanEmu);
    assert!(TrainPriority::SuburbanEmu < TrainPriority::Freight);
}
