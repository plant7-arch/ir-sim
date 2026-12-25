use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::snapshot::StationSpec;
use crate::timetable::{
    ConsistKind, CorridorDirection, ScheduledStop, TrainPriority, TrainService,
};

/// Non-homogeneous intensity weight for unscheduled freight spawns on HWH–BWN Chord.
/// Suppresses spawns during peak Kolkata suburban rush (08:00–10:30 and 17:30–20:30)
/// and concentrates them in overnight and midday off-peak slots.
#[inline]
fn freight_intensity(t_s: f64) -> f64 {
    let tod = t_s.rem_euclid(86_400.0);
    // Morning suburban peak 08:00–10:30
    if (28_800.0..37_800.0).contains(&tod) {
        return 0.0;
    }
    // Evening suburban peak 17:30–20:30
    if (63_000.0..73_800.0).contains(&tod) {
        return 0.0;
    }
    // Overnight heavy freight window 00:00–06:00 and 21:00–24:00
    if !(21_600.0..75_600.0).contains(&tod) {
        return 1.8;
    }
    // Off-peak daytime
    1.0
}

/// Generates `target_count` stochastic unscheduled WAG-9H + 58 BOXN freight services
/// (mix of ~70% loaded and ~30% empty rakes) across UP and DOWN via non-homogeneous
/// Poisson thinning.
pub fn generate_freight_services(
    corridor_length_m: f64,
    stations: &[StationSpec],
    target_count: usize,
    rng: &mut ChaCha8Rng,
) -> Vec<TrainService> {
    if target_count == 0 || stations.len() < 2 {
        return Vec::new();
    }

    let origin_up = &stations[0];
    let dest_up = stations.last().unwrap();

    // Sample spawn times via non-homogeneous Poisson thinning (rejection sampling against max_rate = 1.8)
    let mut spawn_times = Vec::with_capacity(target_count);
    let max_intensity = 1.8_f64;
    let mut attempts = 0usize;
    while spawn_times.len() < target_count && attempts < target_count * 50 {
        attempts += 1;
        let t_cand: f64 = rng.gen_range(300.0..84_000.0);
        let u: f64 = rng.gen();
        if u * max_intensity <= freight_intensity(t_cand) {
            spawn_times.push(t_cand);
        }
    }
    spawn_times.sort_by(|a, b| a.total_cmp(b));

    let mut services = Vec::with_capacity(spawn_times.len());
    for (idx, spawn_s) in spawn_times.into_iter().enumerate() {
        let is_up = idx % 2 == 0;
        let direction = if is_up {
            CorridorDirection::Up
        } else {
            CorridorDirection::Down
        };
        let is_loaded = rng.gen_bool(0.70);
        let consist_kind = if is_loaded {
            ConsistKind::Wag9hBoxn58
        } else {
            ConsistKind::Wag9hBoxn58Empty
        };

        // Freight target average speed ~60 km/h (loaded) / ~70 km/h (empty)
        let avg_speed_m_s = if is_loaded { 60.0 / 3.6 } else { 70.0 / 3.6 };
        let sch_runtime_s = (corridor_length_m / avg_speed_m_s).round();

        let (orig_st, dest_st) = if is_up {
            (origin_up, dest_up)
        } else {
            (dest_up, origin_up)
        };

        let train_no = format!("FRT{:03}", idx + 1);
        let name = format!(
            "WAG9H BOXN {} {}",
            if is_loaded { "LD" } else { "MT" },
            if is_up { "UP" } else { "DN" }
        );

        services.push(TrainService {
            train_no,
            name,
            source: "freight".to_string(),
            direction,
            consist_kind,
            priority: TrainPriority::Freight,
            origin_spawn_s: spawn_s.round(),
            stops: vec![
                ScheduledStop {
                    station_id: orig_st.id,
                    station_code: orig_st.code.clone(),
                    chainage_m: 0.0,
                    sch_arrival_s: spawn_s.round(),
                    sch_departure_s: spawn_s.round(),
                    dwell_s: 0.0,
                },
                ScheduledStop {
                    station_id: dest_st.id,
                    station_code: dest_st.code.clone(),
                    chainage_m: corridor_length_m,
                    sch_arrival_s: spawn_s.round() + sch_runtime_s,
                    sch_departure_s: spawn_s.round() + sch_runtime_s,
                    dwell_s: 30.0,
                },
            ],
            corridor: "Chord".to_string(),
            reroutable: true,
        });
    }

    services
}
