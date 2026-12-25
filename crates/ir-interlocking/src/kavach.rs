use ir_core::{MultiBlockTrain, TrackGraph};
use ir_physics::{TrainConsist, TrainControl, G0};

use crate::ei::InterlockingState;
use crate::signals::{Aspect, SignalId};

/// Configuration for the Kavach ATP braking envelope supervisor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KavachConfig {
    /// Safety buffer subtracted from raw Red signal / route end position (default 15.0 m).
    pub safety_buffer_m: f64,
    /// Conservative brake build-up / reaction delay (default 2.0 s).
    pub reaction_time_s: f64,
    /// Additional margin before EoA where service braking engages ahead of emergency (default 25.0 m).
    pub service_margin_m: f64,
}

impl Default for KavachConfig {
    fn default() -> Self {
        Self {
            safety_buffer_m: 15.0,
            reaction_time_s: 2.0,
            service_margin_m: 25.0,
        }
    }
}

/// An upcoming speed restriction (e.g. 30 km/h diverging turnout) along the train's route.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeedRestriction {
    pub start_s: f64,
    pub limit_m_s: f64,
}

/// Output of the Kavach ATP supervision step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupervisedControl {
    pub control: TrainControl,
    pub override_active: bool,
    /// Effective End of Authority (already reduced by `safety_buffer_m`).
    pub eoa_s: f64,
    /// Worst-case service stopping distance from current speed (m).
    pub stopping_distance_m: f64,
}

/// Computes worst-case continuous braking distance (m) from `v_m_s` down to `target_v_m_s`,
/// incorporating reaction/brake build-up delay and worst-case downhill gradient.
pub fn worst_case_braking_distance(
    consist: &TrainConsist,
    v_m_s: f64,
    target_v_m_s: f64,
    worst_downhill_grade: f64,
    reaction_time_s: f64,
    use_emergency: bool,
) -> f64 {
    let v = v_m_s.max(0.0);
    let vt = target_v_m_s.max(0.0);
    if v <= vt {
        return 0.0;
    }

    let a_brake = if use_emergency {
        consist.emergency_decel_m_s2
    } else {
        consist.service_decel_m_s2
    };

    // Worst-case downhill component (only negative grades reduce braking deceleration).
    let g_down = worst_downhill_grade.min(0.0);
    let a_grade_assist = (-g_down * G0) / consist.rotational_mass_factor;
    // Conservative net deceleration ignoring favorable rolling resistance
    let a_net = (a_brake - a_grade_assist).max(0.05);

    // Distance covered during brake build-up / reaction time while accelerating slightly downhill
    let v_peak = v + a_grade_assist * reaction_time_s;
    let d_react = v * reaction_time_s + 0.5 * a_grade_assist * reaction_time_s * reaction_time_s;
    let d_decel = ((v_peak * v_peak - vt * vt).max(0.0)) / (2.0 * a_net);

    d_react + d_decel
}

/// Returns `(signal_id, route_chainage_s)` for all stop signals located along `train.route()`
/// matching the train's `traversal_dir`, sorted by increasing `route_chainage_s`.
pub fn route_stop_signals(
    train: &MultiBlockTrain,
    graph: &TrackGraph,
    ei: &InterlockingState,
) -> Vec<(SignalId, f64)> {
    let mut out = Vec::new();
    let mut cum_s = 0.0;
    let dir = train.traversal_dir();

    for &cid in train.route() {
        for sig in &ei.signals {
            if sig.circuit_id == cid && sig.dir == dir && sig.signal_type.is_stop_signal() {
                out.push((sig.id, cum_s + sig.offset_m));
            }
        }
        cum_s += graph.lengths[cid.index()];
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out
}

/// Computes `(eoa_s, raw_stop_s, worst_downhill_grade)` for `train` based on the nearest
/// `Aspect::Red` stop signal ahead (or route end), minus `config.safety_buffer_m`.
pub fn compute_eoa_for_train(
    train: &MultiBlockTrain,
    graph: &TrackGraph,
    ei: &InterlockingState,
    config: KavachConfig,
) -> (f64, f64, f64) {
    let head_s = train.head_s();
    let mut raw_stop_s = train.route_length();

    for (sig_id, sig_s) in route_stop_signals(train, graph, ei) {
        if sig_s >= head_s - 1e-6 && ei.aspect(sig_id) == Aspect::Red {
            raw_stop_s = raw_stop_s.min(sig_s);
            break;
        }
    }

    // Scan worst-case downhill grade from train head to raw_stop_s
    let mut worst_grade = 0.0_f64;
    let mut cum_s = 0.0;
    let dir = train.traversal_dir();
    for &cid in train.route() {
        let len = graph.lengths[cid.index()];
        let seg_end = cum_s + len;
        if seg_end >= head_s && cum_s <= raw_stop_s {
            worst_grade = worst_grade.min(graph.grade_in_dir(cid, dir));
        }
        cum_s = seg_end;
    }

    let eoa_s = (raw_stop_s - config.safety_buffer_m).max(0.0);
    (eoa_s, raw_stop_s, worst_grade)
}

/// Collects upcoming speed restrictions along `train.route()` where circuit MPS is lower
/// than the train's current speed.
pub fn upcoming_speed_restrictions(
    train: &MultiBlockTrain,
    graph: &TrackGraph,
) -> Vec<SpeedRestriction> {
    let mut out = Vec::new();
    let mut cum_s = 0.0;
    let head_s = train.head_s();
    for &cid in train.route() {
        let mps = graph.mps[cid.index()];
        if cum_s > head_s {
            out.push(SpeedRestriction {
                start_s: cum_s,
                limit_m_s: mps,
            });
        }
        cum_s += graph.lengths[cid.index()];
    }
    out
}

/// Kavach ATP continuous braking envelope supervisor.
/// Overrides `requested_control` to service or emergency braking whenever maintaining
/// current speed/acceleration would breach `eoa_s` or any upcoming speed restriction.
pub fn supervise_control(
    train: &MultiBlockTrain,
    consist: &TrainConsist,
    requested_control: TrainControl,
    eoa_s: f64,
    worst_downhill_grade: f64,
    upcoming_speed_limits: &[SpeedRestriction],
    config: KavachConfig,
) -> SupervisedControl {
    let head_s = train.head_s();
    let v = train.speed();

    let d_emerg = worst_case_braking_distance(
        consist,
        v,
        0.0,
        worst_downhill_grade,
        config.reaction_time_s,
        true,
    );
    let d_serv = worst_case_braking_distance(
        consist,
        v,
        0.0,
        worst_downhill_grade,
        config.reaction_time_s,
        false,
    );

    // 1. Check EoA emergency & service braking envelopes
    if head_s >= eoa_s || head_s + d_emerg >= eoa_s {
        return SupervisedControl {
            control: TrainControl::EmergencyBrake,
            override_active: true,
            eoa_s,
            stopping_distance_m: d_serv,
        };
    }

    if head_s + d_serv + config.service_margin_m >= eoa_s {
        return SupervisedControl {
            control: TrainControl::ServiceBrake(1.0),
            override_active: true,
            eoa_s,
            stopping_distance_m: d_serv,
        };
    }

    // 2. Check upcoming lower speed restrictions (e.g. 30 km/h diverging turnout)
    let mut need_emergency = false;
    let mut need_service = false;
    let max_lookahead_s = head_s + d_serv + config.service_margin_m + 200.0;
    for sr in upcoming_speed_limits {
        if sr.start_s > max_lookahead_s {
            break;
        }
        if sr.start_s > head_s && v > sr.limit_m_s {
            let d_sr_emerg = worst_case_braking_distance(
                consist,
                v,
                sr.limit_m_s,
                worst_downhill_grade,
                config.reaction_time_s,
                true,
            );
            let d_sr_serv = worst_case_braking_distance(
                consist,
                v,
                sr.limit_m_s,
                worst_downhill_grade,
                config.reaction_time_s,
                false,
            );
            if head_s + d_sr_emerg + config.safety_buffer_m >= sr.start_s {
                need_emergency = true;
                break;
            }
            if head_s + d_sr_serv + config.service_margin_m >= sr.start_s {
                need_service = true;
            }
        }
    }

    if need_emergency {
        return SupervisedControl {
            control: TrainControl::EmergencyBrake,
            override_active: true,
            eoa_s,
            stopping_distance_m: d_serv,
        };
    }
    if need_service {
        return SupervisedControl {
            control: TrainControl::ServiceBrake(1.0),
            override_active: true,
            eoa_s,
            stopping_distance_m: d_serv,
        };
    }

    SupervisedControl {
        control: requested_control,
        override_active: false,
        eoa_s,
        stopping_distance_m: d_serv,
    }
}

/// Counts any SPADs (Signal Passed At Danger) where `prev_head_s < sig_s <= new_head_s`
/// for a stop signal whose aspect before the step was `Aspect::Red`.
pub fn count_spads_in_step(
    prev_head_s: f64,
    new_head_s: f64,
    red_signals_before_step: &[(SignalId, f64)],
) -> usize {
    red_signals_before_step
        .iter()
        .filter(|&&(_, sig_s)| prev_head_s < sig_s && new_head_s >= sig_s)
        .count()
}
