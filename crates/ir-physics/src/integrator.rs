use ir_core::{AdvanceReport, MultiBlockTrain, TrackGraph};

use crate::resistance::{
    curve_resistance_kg_per_t, effective_rolling_resistance_kg_per_t, grade_resistance_kg_per_t,
};
use crate::rolling_stock::TrainConsist;

/// Standard gravity (m/s²) used to convert kgf/t resistance to Newtons.
pub const G0: f64 = 9.80665;

/// Longitudinal control command for a train.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrainControl {
    /// Traction command in `[0.0, 1.0]`.
    Throttle(f64),
    /// Zero traction, zero braking (free coasting under resistance).
    Coast,
    /// Service braking command in `[0.0, 1.0]`.
    ServiceBrake(f64),
    /// Full emergency braking.
    EmergencyBrake,
}

/// Result of a single longitudinal physics integration step.
#[derive(Debug, Clone)]
pub struct StepResult {
    /// Total distance traveled during this step (meters).
    pub distance_m: f64,
    /// Final acceleration at end of step (m/s²).
    pub acceleration_m_s2: f64,
    /// Work done by resistive forces during this step (Joules, positive when resisting motion).
    pub resistance_work_j: f64,
    /// True if the train stalled (requested positive throttle while stationary, or decelerated
    /// to a halt under throttle because tractive effort was less than total resistance).
    pub stalled: bool,
    /// Aggregated track-circuit boundary events crossed during this step.
    pub advance: AdvanceReport,
}

/// Computes total resistance force in Newtons (effective rolling/starting + grade + curve)
/// at speed `v_m_s`. Positive opposes forward motion; negative means downhill grade exceeds drag.
pub fn total_resistance_n(
    consist: &TrainConsist,
    v_m_s: f64,
    grade_ratio: f64,
    curve_deg: f64,
) -> f64 {
    let r_loco = effective_rolling_resistance_kg_per_t(consist.loco_resistance, v_m_s);
    let r_trail = effective_rolling_resistance_kg_per_t(consist.trailing_resistance, v_m_s);
    let r_grade = grade_resistance_kg_per_t(grade_ratio);
    let r_curve = curve_resistance_kg_per_t(curve_deg);

    let total_kgf = consist.loco_mass_t * r_loco
        + consist.trailing_mass_t * r_trail
        + consist.total_mass_t() * (r_grade + r_curve);
    total_kgf * G0
}

/// Computes instantaneous longitudinal acceleration `(accel_m_s2, f_res_n, stalled)` for a given
/// state and control.
pub fn compute_acceleration(
    consist: &TrainConsist,
    v_m_s: f64,
    grade_ratio: f64,
    curve_deg: f64,
    control: TrainControl,
) -> (f64, f64, bool) {
    let m_eff = consist.effective_mass_kg();
    let f_res = total_resistance_n(consist, v_m_s, grade_ratio, curve_deg);

    let (raw_accel, positive_throttle) = match control {
        TrainControl::Throttle(u) => {
            let u = u.clamp(0.0, 1.0);
            let f_te = u * consist.traction.tractive_effort_n(v_m_s);
            let a = (f_te - f_res) / m_eff;
            let capped = match consist.traction.max_accel_m_s2 {
                Some(a_max) => a.min(a_max),
                None => a,
            };
            (capped, u > 0.0)
        }
        TrainControl::Coast => (-f_res / m_eff, false),
        TrainControl::ServiceBrake(b) => {
            let b = b.clamp(0.0, 1.0);
            let f_brake = b * consist.service_decel_m_s2 * m_eff;
            ((-f_brake - f_res) / m_eff, false)
        }
        TrainControl::EmergencyBrake => {
            let f_brake = consist.emergency_decel_m_s2 * m_eff;
            ((-f_brake - f_res) / m_eff, false)
        }
    };

    // Holding brake prevents rollback when stationary, but explicitly flags stall if
    // positive throttle could not overcome grade/starting resistance.
    if v_m_s <= 0.0 && raw_accel <= 0.0 {
        let stalled = positive_throttle && raw_accel < 0.0;
        (0.0, f_res, stalled)
    } else {
        (raw_accel, f_res, false)
    }
}

/// Integrates the train forward by `dt_s` seconds using adaptive sub-stepping so that:
/// 1. `head_s - tail_s == train.length()` is preserved exactly.
/// 2. `0.0 <= speed <= min(consist.max_speed_m_s, governing_mps)` is strictly enforced.
/// 3. No sub-step can ever teleport past a track-circuit boundary.
/// 4. Freight/passenger stalls on steep grades are explicitly reported via `StepResult.stalled`.
pub fn step_train(
    train: &mut MultiBlockTrain,
    consist: &TrainConsist,
    graph: &TrackGraph,
    control: TrainControl,
    dt_s: f64,
) -> Result<StepResult, String> {
    if !(dt_s >= 0.0 && dt_s.is_finite()) {
        return Err(format!("dt_s must be non-negative finite, got {dt_s}"));
    }
    if dt_s == 0.0 {
        return Ok(StepResult {
            distance_m: 0.0,
            acceleration_m_s2: 0.0,
            resistance_work_j: 0.0,
            stalled: false,
            advance: AdvanceReport::default(),
        });
    }

    // Clamp initial speed if train is already above governing MPS
    let init_mps = train.governing_mps(graph).min(consist.max_speed_m_s);
    if train.speed() > init_mps {
        train.set_speed(init_mps);
    }

    let max_sub_dt = 0.25_f64;
    let mut remaining = dt_s;
    let mut total_ds = 0.0;
    let mut total_res_work = 0.0;
    let mut last_accel = 0.0;
    let mut any_stalled = false;
    let mut combined_report = AdvanceReport::default();

    while remaining > 1e-12 {
        let mps = train.governing_mps(graph).min(consist.max_speed_m_s);
        let v0 = train.speed().clamp(0.0, mps);
        let (grade, curve) = train.effective_grade_and_curve(graph);
        let (mut accel, f_res, sub_stalled) =
            compute_acceleration(consist, v0, grade, curve, control);
        if sub_stalled {
            any_stalled = true;
        }

        // Enforce MPS cap: do not accelerate above governing MPS
        if v0 >= mps && accel > 0.0 {
            accel = 0.0;
        }

        // Choose sub-step dt ensuring we don't skip across a full track circuit
        let mut h = remaining.min(max_sub_dt);
        let dist_to_boundary = train.distance_to_next_boundary();
        let v_est = (v0 + accel.max(0.0) * h).max(v0).max(1e-3);
        if dist_to_boundary > 1e-6 && v_est * h > dist_to_boundary {
            let h_boundary = (dist_to_boundary / v_est) + 1e-6;
            h = h.min(h_boundary).max(1e-6).min(remaining);
        }

        // Exact stop-time clamping if decelerating to zero within this sub-step
        let (v1, ds, actual_h) = if accel < 0.0 && v0 + accel * h <= 0.0 {
            if matches!(control, TrainControl::Throttle(u) if u > 0.0) {
                any_stalled = true;
            }
            let t_stop = if v0 > 0.0 { (-v0 / accel).min(h) } else { 0.0 };
            let ds_stop = 0.5 * v0 * t_stop;
            (0.0, ds_stop, h)
        } else {
            let v_unclamped = v0 + accel * h;
            let v_clamped = v_unclamped.clamp(0.0, mps);
            let ds_step = 0.5 * (v0 + v_clamped) * h;
            (v_clamped, ds_step, h)
        };

        // Trapezoidal resistance work estimate
        let f_res_end = total_resistance_n(consist, v1, grade, curve);
        total_res_work += 0.5 * (f_res + f_res_end) * ds;

        let report = train.advance(ds)?;
        train.set_speed(v1);

        total_ds += ds;
        last_accel = accel;
        combined_report
            .entered_circuits
            .extend(report.entered_circuits);
        combined_report
            .cleared_circuits
            .extend(report.cleared_circuits);
        if report.reached_route_end {
            combined_report.reached_route_end = true;
            break;
        }

        remaining -= actual_h;
    }

    Ok(StepResult {
        distance_m: total_ds,
        acceleration_m_s2: last_accel,
        resistance_work_j: total_res_work,
        stalled: any_stalled,
        advance: combined_report,
    })
}
