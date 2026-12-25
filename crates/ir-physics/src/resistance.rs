/// Rolling resistance model returning specific resistance in kgf/tonne
/// as a function of speed `v_kmh` (km/h).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResistanceModel {
    /// RDSO TC-27 locomotive rolling resistance:
    /// `0.647 + 13.17 / A + 0.00933 * V + (0.057 / (A * N)) * V^2` kgf/t
    /// where `A` is axle load in tonnes and `N` is number of axles.
    /// Starting resistance at v = 0: `6.0 kgf/t` (TC-27).
    LocoTc27 { axle_load_t: f64, num_axles: u32 },
    /// RDSO TC-27 loaded BOXN wagon rolling resistance:
    /// `0.644 + 0.0105 * V + 0.000073 * V^2` kgf/t.
    /// Starting resistance at v = 0: `4.0 kgf/t` (TC-27).
    BoxnLoadedTc27,
    /// RDSO TC-27 empty BOXN wagon rolling resistance:
    /// `1.334 + 0.0220 * V + 0.000242 * V^2` kgf/t.
    /// Starting resistance at v = 0: `4.0 kgf/t` (TC-27).
    BoxnEmptyTc27,
    /// General Davis equation: `a + b * V + c * V^2` kgf/t.
    Davis { a: f64, b: f64, c: f64 },
}

/// Breakaway speed threshold (m/s) below which TC-27 starting resistance blends down
/// into running resistance. Above this speed (3.6 km/h), only running resistance applies.
pub const BREAKAWAY_SPEED_M_S: f64 = 1.0;

/// Computes pure running rolling resistance in kgf/tonne at speed `v_m_s` (m/s).
#[inline]
pub fn rolling_resistance_kg_per_t(model: ResistanceModel, v_m_s: f64) -> f64 {
    let v_kmh = v_m_s.max(0.0) * 3.6;
    match model {
        ResistanceModel::LocoTc27 {
            axle_load_t,
            num_axles,
        } => {
            let a = axle_load_t.max(1.0);
            let n = (num_axles.max(1)) as f64;
            0.647 + (13.17 / a) + 0.00933 * v_kmh + (0.057 / (a * n)) * v_kmh * v_kmh
        }
        ResistanceModel::BoxnLoadedTc27 => 0.644 + 0.0105 * v_kmh + 0.000073 * v_kmh * v_kmh,
        ResistanceModel::BoxnEmptyTc27 => 1.334 + 0.0220 * v_kmh + 0.000242 * v_kmh * v_kmh,
        ResistanceModel::Davis { a, b, c } => a + b * v_kmh + c * v_kmh * v_kmh,
    }
}

/// RDSO TC-27 breakaway starting resistance in kgf/tonne at `v = 0`.
#[inline]
pub fn starting_resistance_kg_per_t(model: ResistanceModel) -> f64 {
    match model {
        ResistanceModel::LocoTc27 { .. } => 6.0,
        ResistanceModel::BoxnLoadedTc27 | ResistanceModel::BoxnEmptyTc27 => 4.0,
        ResistanceModel::Davis { a, .. } => a,
    }
}

/// Effective rolling resistance in kgf/tonne: applies TC-27 starting resistance near `v ≈ 0`
/// and smoothly transitions to pure running resistance by `BREAKAWAY_SPEED_M_S` (never added
/// on top of running resistance at speed).
#[inline]
pub fn effective_rolling_resistance_kg_per_t(model: ResistanceModel, v_m_s: f64) -> f64 {
    let v = v_m_s.max(0.0);
    let r_run = rolling_resistance_kg_per_t(model, v);
    if v >= BREAKAWAY_SPEED_M_S {
        return r_run;
    }
    let r_start = starting_resistance_kg_per_t(model);
    if r_start <= r_run {
        return r_run;
    }
    // Linear blend from r_start at v=0 to r_run at v=BREAKAWAY_SPEED_M_S
    let alpha = v / BREAKAWAY_SPEED_M_S;
    r_start * (1.0 - alpha) + r_run * alpha
}

/// RDSO TC-27 grade resistance in kgf/tonne: `(1 / G) * 1000.0`.
/// Here `grade_ratio = 1 / G` (positive uphill, negative downhill).
#[inline]
pub fn grade_resistance_kg_per_t(grade_ratio: f64) -> f64 {
    grade_ratio * 1000.0
}

/// RDSO TC-27 curve resistance in kgf/tonne: `0.4 * S`, where `S` is degree of curve (>= 0).
#[inline]
pub fn curve_resistance_kg_per_t(curve_deg: f64) -> f64 {
    0.4 * curve_deg.max(0.0)
}
