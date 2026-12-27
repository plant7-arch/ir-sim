use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use ir_core::{CircuitId, TrackGraph, TrackKind};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::timetable::{CorridorDirection, TrainPriority};

/// Seasonal operating regime calibrated from real Indian Railways delay archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SeasonalRegime {
    Normal,
    Monsoon,
    WinterFog,
}

impl SeasonalRegime {
    pub fn as_key(self) -> &'static str {
        match self {
            SeasonalRegime::Normal => "Normal",
            SeasonalRegime::Monsoon => "Monsoon",
            SeasonalRegime::WinterFog => "WinterFog",
        }
    }
}

/// Major division-level disruption injected during multi-corridor operation.
#[derive(Debug, Clone, PartialEq)]
pub enum DivisionDisruption {
    /// 30-minute mid-section severe TSR (25 km/h) or hard block failure on Chord or Main.
    CorridorOutage {
        corridor: String,
        circuit_ids: Vec<CircuitId>,
        start_s: f64,
        end_s: f64,
        /// Speed cap in m/s (`0.0` = hard block outage; `25.0 / 3.6` = severe 25 km/h TSR).
        speed_cap_m_s: f64,
    },
    /// 2-hour terminal platform outage at HWH or BWN.
    TerminalPlatformOutage {
        terminal: String,
        platform_circuit: CircuitId,
        start_s: f64,
        end_s: f64,
    },
}

/// Preset severe disruption scenarios for multi-corridor stress testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StressPreset {
    #[default]
    None,
    /// Normal delays + 3-hour hard Chord block outage (06:30–11:00 start) + 60 freight/day.
    ChordOutage3h,
    /// Monsoon delays + 4-hour 25 km/h severe Chord TSR (3 circuits) + 60 freight/day.
    ChordSevereTsr4h,
    /// WinterFog + 2-hour random Chord/Main outage + 3-hour HWH platform outage + 60 freight/day.
    FogCompoundStress,
    /// Mixed training mode: 25% baseline, 25% ChordOutage3h, 25% ChordSevereTsr4h, 25% FogCompoundStress.
    StressMix,
}

/// Generates realistic peak-hour multi-corridor disruptions (2-3 corridor outages/severe TSRs
/// on Chord or Main + 1 two-hour HWH/BWN platform outage) for a given episode seed.
pub fn generate_division_disruptions(
    corridor_routes: &HashMap<String, Vec<CircuitId>>,
    terminal_platforms: &HashMap<String, Vec<CircuitId>>,
    rng: &mut ChaCha8Rng,
) -> Vec<DivisionDisruption> {
    let is_full = corridor_routes.contains_key("hwh_bwn_chordUp");
    let mut out = Vec::new();
    // Inject 2 peak-hour 30-min severe TSRs / block failures (morning & evening)
    let windows = [(25_200.0, 39_600.0), (54_000.0, 72_000.0)];
    for (w_lo, w_hi) in windows {
        let on_chord = rng.gen_bool(0.55);
        let corridor = if on_chord {
            if is_full {
                "hwh_bwn_chord"
            } else {
                "Chord"
            }
        } else if is_full {
            "hwh_bdc_bwn_main"
        } else {
            "Main"
        };
        let (up_key, dn_key) = if on_chord {
            if is_full {
                ("hwh_bwn_chordUp", "hwh_bwn_chordDown")
            } else {
                ("ChordUp", "ChordDown")
            }
        } else if is_full {
            ("hwh_bdc_bwn_mainUp", "hwh_bdc_bwn_mainDown")
        } else {
            ("MainUp", "MainDown")
        };
        let mut cids = Vec::new();
        for key in [up_key, dn_key] {
            if let Some(route) = corridor_routes.get(key) {
                if route.len() > 20 {
                    let mid = rng.gen_range(route.len() / 3..(2 * route.len()) / 3);
                    for &c in &route[mid..(mid + 4).min(route.len())] {
                        cids.push(c);
                    }
                }
            }
        }
        if !cids.is_empty() {
            let start_s: f64 = rng.gen_range(w_lo..w_hi);
            let start_s = start_s.round();
            let end_s = start_s + 1_800.0; // 30 minutes
            // 50% hard block outage (0 m/s for 30 min -> massive incentive to reroute!), 50% severe 20 km/h TSR
            let speed_cap_m_s = if rng.gen_bool(0.5) {
                0.0
            } else {
                20.0 / 3.6
            };
            out.push(DivisionDisruption::CorridorOutage {
                corridor: corridor.to_string(),
                circuit_ids: cids,
                start_s,
                end_s,
                speed_cap_m_s,
            });
        }
    }

    // 1 two-hour terminal platform outage at HWH or BWN
    let term = if rng.gen_bool(0.6) { "HWH" } else { "BWN" };
    if let Some(plats) = terminal_platforms.get(term) {
        if !plats.is_empty() {
            let p_idx = rng.gen_range(0..plats.len());
            let start_s = rng.gen_range(28_800.0_f64..64_800.0_f64).round();
            out.push(DivisionDisruption::TerminalPlatformOutage {
                terminal: term.to_string(),
                platform_circuit: plats[p_idx],
                start_s,
                end_s: start_s + 7_200.0, // 2 hours
            });
        }
    }
    out
}

/// Generates severe disruption events for a specific `StressPreset` on the Howrah Division.
pub fn generate_stress_preset_disruptions(
    preset: StressPreset,
    corridor_routes: &HashMap<String, Vec<CircuitId>>,
    terminal_platforms: &HashMap<String, Vec<CircuitId>>,
    rng: &mut ChaCha8Rng,
) -> Vec<DivisionDisruption> {
    match preset {
        StressPreset::None | StressPreset::StressMix => {
            generate_division_disruptions(corridor_routes, terminal_platforms, rng)
        }
        StressPreset::ChordOutage3h => {
            let is_full = corridor_routes.contains_key("hwh_bwn_chordUp");
            let has_legacy = corridor_routes.contains_key("ChordUp");
            let (chord_name, keys): (&str, [&str; 2]) = if is_full {
                ("hwh_bwn_chord", ["hwh_bwn_chordUp", "hwh_bwn_chordDown"])
            } else if has_legacy {
                ("Chord", ["ChordUp", "ChordDown"])
            } else if corridor_routes.contains_key("sdah_rha_gedeUp") {
                ("sdah_rha_gede", ["sdah_rha_gedeUp", "sdah_rha_gedeDown"])
            } else if corridor_routes.contains_key("hwh_kgp_rhe_mainUp") {
                (
                    "hwh_kgp_rhe_main",
                    ["hwh_kgp_rhe_mainUp", "hwh_kgp_rhe_mainDown"],
                )
            } else {
                ("Chord", ["ChordUp", "ChordDown"])
            };
            let mut cids = Vec::new();
            for key in keys {
                if let Some(route) = corridor_routes.get(key) {
                    if route.len() > 20 {
                        // On full/mega network block near DKAE-KQU (~25% of Chord); on 3-corridor / other trunks block mid (~50%)
                        let idx = if is_full { route.len() / 4 } else { route.len() / 2 };
                        for &c in &route[idx..(idx + 3).min(route.len())] {
                            cids.push(c);
                        }
                    }
                }
            }
            let start_s: f64 = rng.gen_range(23_400.0_f64..39_600.0_f64); // 06:30..11:00
            let start_s = start_s.round();
            if cids.is_empty() {
                Vec::new()
            } else {
                vec![DivisionDisruption::CorridorOutage {
                    corridor: chord_name.to_string(),
                    circuit_ids: cids,
                    start_s,
                    end_s: start_s + 10_800.0, // 3 hours
                    speed_cap_m_s: 0.0,
                }]
            }
        }
        StressPreset::ChordSevereTsr4h => {
            let is_full = corridor_routes.contains_key("hwh_bwn_chordUp");
            let has_legacy = corridor_routes.contains_key("ChordUp");
            let (chord_name, keys): (&str, [&str; 2]) = if is_full {
                ("hwh_bwn_chord", ["hwh_bwn_chordUp", "hwh_bwn_chordDown"])
            } else if has_legacy {
                ("Chord", ["ChordUp", "ChordDown"])
            } else if corridor_routes.contains_key("sdah_rha_gedeUp") {
                ("sdah_rha_gede", ["sdah_rha_gedeUp", "sdah_rha_gedeDown"])
            } else if corridor_routes.contains_key("hwh_kgp_rhe_mainUp") {
                (
                    "hwh_kgp_rhe_main",
                    ["hwh_kgp_rhe_mainUp", "hwh_kgp_rhe_mainDown"],
                )
            } else {
                ("Chord", ["ChordUp", "ChordDown"])
            };
            let mut cids = Vec::new();
            for key in keys {
                if let Some(route) = corridor_routes.get(key) {
                    if route.len() > 20 {
                        let mid = rng.gen_range(route.len() / 3..(2 * route.len()) / 3);
                        for &c in &route[mid..(mid + 3).min(route.len())] {
                            cids.push(c);
                        }
                    }
                }
            }
            let start_s: f64 = rng.gen_range(21_600.0_f64..43_200.0_f64); // 06:00..12:00
            let start_s = start_s.round();
            if cids.is_empty() {
                Vec::new()
            } else {
                vec![DivisionDisruption::CorridorOutage {
                    corridor: chord_name.to_string(),
                    circuit_ids: cids,
                    start_s,
                    end_s: start_s + 14_400.0, // 4 hours
                    speed_cap_m_s: 25.0 / 3.6, // 25 km/h severe TSR
                }]
            }
        }
        StressPreset::FogCompoundStress => {
            let is_full = corridor_routes.contains_key("hwh_bwn_chordUp");
            let has_legacy = corridor_routes.contains_key("ChordUp");
            let mut out = Vec::new();
            let on_chord = rng.gen_bool(0.6);
            let (corridor, keys): (&str, [&str; 2]) = if is_full {
                if on_chord {
                    ("hwh_bwn_chord", ["hwh_bwn_chordUp", "hwh_bwn_chordDown"])
                } else {
                    (
                        "hwh_bdc_bwn_main",
                        ["hwh_bdc_bwn_mainUp", "hwh_bdc_bwn_mainDown"],
                    )
                }
            } else if has_legacy {
                if on_chord {
                    ("Chord", ["ChordUp", "ChordDown"])
                } else {
                    ("Main", ["MainUp", "MainDown"])
                }
            } else if corridor_routes.contains_key("sdah_rha_gedeUp") {
                ("sdah_rha_gede", ["sdah_rha_gedeUp", "sdah_rha_gedeDown"])
            } else if corridor_routes.contains_key("hwh_kgp_rhe_mainUp") {
                (
                    "hwh_kgp_rhe_main",
                    ["hwh_kgp_rhe_mainUp", "hwh_kgp_rhe_mainDown"],
                )
            } else if on_chord {
                ("Chord", ["ChordUp", "ChordDown"])
            } else {
                ("Main", ["MainUp", "MainDown"])
            };
            let mut cids = Vec::new();
            for key in keys {
                if let Some(route) = corridor_routes.get(key) {
                    if route.len() > 20 {
                        let mid = rng.gen_range(route.len() / 3..(2 * route.len()) / 3);
                        for &c in &route[mid..(mid + 3).min(route.len())] {
                            cids.push(c);
                        }
                    }
                }
            }
            if !cids.is_empty() {
                let start_s: f64 = rng.gen_range(23_400.0_f64..43_200.0_f64);
                let start_s = start_s.round();
                out.push(DivisionDisruption::CorridorOutage {
                    corridor: corridor.to_string(),
                    circuit_ids: cids,
                    start_s,
                    end_s: start_s + 7_200.0, // 2 hours
                    speed_cap_m_s: 0.0,
                });
            }
            if let Some(plats) = terminal_platforms.get("HWH") {
                if !plats.is_empty() {
                    let p_idx = rng.gen_range(0..plats.len());
                    let start_s: f64 = rng.gen_range(25_200.0_f64..54_000.0_f64);
                    let start_s = start_s.round();
                    out.push(DivisionDisruption::TerminalPlatformOutage {
                        terminal: "HWH".to_string(),
                        platform_circuit: plats[p_idx],
                        start_s,
                        end_s: start_s + 10_800.0, // 3 hours
                    });
                }
            }
            out
        }
    }
}

/// Temporary Speed Restriction (Caution Order) on a specific track circuit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CautionOrder {
    pub circuit_id: CircuitId,
    /// Restricted speed limit in m/s.
    pub speed_limit_m_s: f64,
    /// Activation time in seconds since midnight.
    pub start_s: f64,
    /// Expiry time in seconds since midnight.
    pub end_s: f64,
}

/// Scenario configuration for stochastic, disrupted, and freight-mixed episodes.
#[derive(Debug, Clone)]
pub struct ScenarioConfig {
    pub seed: u64,
    pub regime: SeasonalRegime,
    pub enable_delays: bool,
    pub enable_freight: bool,
    pub enable_tsrs: bool,
    pub freight_trains_per_day: usize,
    /// Optional Winter Fog maximum speed cap (m/s) applied during 00:00–08:00 and 21:00–24:00.
    pub fog_speed_cap_m_s: Option<f64>,
    /// Explicit Caution Orders injected by tests or custom scenarios.
    pub explicit_caution_orders: Vec<CautionOrder>,
}

impl Default for ScenarioConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            regime: SeasonalRegime::Normal,
            enable_delays: false,
            enable_freight: false,
            enable_tsrs: false,
            freight_trains_per_day: 20,
            fog_speed_cap_m_s: None,
            explicit_caution_orders: Vec::new(),
        }
    }
}

impl ScenarioConfig {
    pub fn disrupted(seed: u64, regime: SeasonalRegime) -> Self {
        let fog_cap = if regime == SeasonalRegime::WinterFog {
            Some(75.0 / 3.6)
        } else {
            None
        };
        Self {
            seed,
            regime,
            enable_delays: true,
            enable_freight: true,
            enable_tsrs: true,
            freight_trains_per_day: 20,
            fog_speed_cap_m_s: fog_cap,
            explicit_caution_orders: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DelayProvenance {
    pub source: String,
    pub url: String,
    pub date_span: String,
    pub matched_stop_rows: usize,
    pub matched_trains: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ValidationTarget {
    pub p50_arrival_delay_s: f64,
    pub p90_arrival_delay_s: f64,
    pub sample_rows: usize,
}

/// Empirical delay CDF profile loaded from `data/corridors/hwh_bwn_delay_profile.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DelayProfile {
    pub schema_version: u32,
    pub provenance: DelayProvenance,
    pub quantiles: Vec<f64>,
    /// regime -> direction ("Up"|"Down") -> priority ("Premium"|"Express"|"SuburbanEmu") -> quantile values (s)
    pub entry_delay_s: HashMap<String, HashMap<String, HashMap<String, Vec<f64>>>>,
    /// regime -> dwell overrun quantile values (s)
    pub dwell_overrun_s: HashMap<String, Vec<f64>>,
    pub validation_targets: HashMap<String, ValidationTarget>,
}

impl DelayProfile {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes)
            .map_err(|e| format!("failed to parse delay profile bytes: {e}"))
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        serde_json::from_reader(BufReader::new(f))
            .map_err(|e| format!("failed to parse delay profile {}: {e}", path.as_ref().display()))
    }

    /// Samples an entry delay (seconds) from the empirical piecewise-linear CDF.
    pub fn sample_entry_delay(
        &self,
        regime: SeasonalRegime,
        dir: CorridorDirection,
        priority: TrainPriority,
        rng: &mut ChaCha8Rng,
    ) -> f64 {
        let reg_key = regime.as_key();
        let dir_key = match dir {
            CorridorDirection::Up => "Up",
            CorridorDirection::Down => "Down",
        };
        let prio_key = match priority {
            TrainPriority::Premium => "Premium",
            TrainPriority::Express | TrainPriority::Freight => "Express",
            TrainPriority::SuburbanEmu => "SuburbanEmu",
        };

        let vals = self
            .entry_delay_s
            .get(reg_key)
            .and_then(|d| d.get(dir_key))
            .and_then(|p| p.get(prio_key));

        match vals {
            Some(q_vals) => sample_from_quantiles(&self.quantiles, q_vals, rng),
            None => 0.0,
        }
    }

    /// Samples an extra intermediate-stop dwell overrun (seconds) from the empirical CDF.
    pub fn sample_dwell_overrun(&self, regime: SeasonalRegime, rng: &mut ChaCha8Rng) -> f64 {
        match self.dwell_overrun_s.get(regime.as_key()) {
            Some(q_vals) => sample_from_quantiles(&self.quantiles, q_vals, rng),
            None => 0.0,
        }
    }
}

/// Piecewise-linear inverse CDF sampler over `(quantiles, values)`.
fn sample_from_quantiles(quantiles: &[f64], values: &[f64], rng: &mut ChaCha8Rng) -> f64 {
    if quantiles.is_empty() || quantiles.len() != values.len() {
        return 0.0;
    }
    let u: f64 = rng.gen();
    if u <= quantiles[0] {
        return values[0] * (u / quantiles[0].max(1e-6));
    }
    for i in 0..quantiles.len() - 1 {
        let q0 = quantiles[i];
        let q1 = quantiles[i + 1];
        if u <= q1 {
            let frac = (u - q0) / (q1 - q0).max(1e-6);
            return values[i] + frac * (values[i + 1] - values[i]);
        }
    }
    *values.last().unwrap()
}

/// Generates realistic stochastic Caution Orders (TSRs) on mid-section mainline circuits.
pub fn generate_caution_orders(
    graph: &TrackGraph,
    regime: SeasonalRegime,
    rng: &mut ChaCha8Rng,
) -> Vec<CautionOrder> {
    // Eligible mid-section Main circuits (not in station yards)
    let eligible: Vec<CircuitId> = (0..graph.num_circuits())
        .filter(|&i| graph.kinds[i] == TrackKind::Main && graph.station_ids[i].is_none())
        .map(|i| CircuitId(i as u32))
        .collect();
    if eligible.is_empty() {
        return Vec::new();
    }

    let (num_tsrs, min_kmh, max_kmh, min_dur_s, max_dur_s) = match regime {
        SeasonalRegime::Normal => (2usize, 50.0, 60.0, 5_400.0, 9_000.0),
        SeasonalRegime::Monsoon => (4usize, 45.0, 55.0, 7_200.0, 10_800.0),
        SeasonalRegime::WinterFog => (2usize, 45.0, 55.0, 7_200.0, 10_800.0),
    };

    let mut orders = Vec::new();
    for _ in 0..num_tsrs {
        let start_idx = rng.gen_range(0..eligible.len());
        let span = rng.gen_range(1..=2);
        let speed_kmh = rng.gen_range(min_kmh..=max_kmh);
        let start_s: f64 = rng.gen_range(14_400.0..72_000.0); // 04:00 to 20:00
        let dur_s: f64 = rng.gen_range(min_dur_s..=max_dur_s);
        let end_s = (start_s + dur_s).min(86_400.0);

        for offset in 0..span {
            if let Some(&cid) = eligible.get(start_idx + offset) {
                orders.push(CautionOrder {
                    circuit_id: cid,
                    speed_limit_m_s: speed_kmh / 3.6,
                    start_s,
                    end_s,
                });
            }
        }
    }
    orders
}

/// Returns true if `t_s` falls in the Indian Railways Winter Fog speed-cap window
/// (00:00–08:00 or 21:00–24:00).
#[inline]
pub fn is_fog_window(t_s: f64) -> bool {
    let tod = t_s.rem_euclid(86_400.0);
    tod < 28_800.0 || tod >= 75_600.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn full_division_stress_presets_emit_corridor_outages() {
        let mut routes: HashMap<String, Vec<CircuitId>> = HashMap::new();
        routes.insert(
            "hwh_bwn_chordUp".to_string(),
            (0..40).map(CircuitId).collect(),
        );
        routes.insert(
            "hwh_bwn_chordDown".to_string(),
            (40..80).map(CircuitId).collect(),
        );
        routes.insert(
            "hwh_bdc_bwn_mainUp".to_string(),
            (80..120).map(CircuitId).collect(),
        );
        routes.insert(
            "hwh_bdc_bwn_mainDown".to_string(),
            (120..160).map(CircuitId).collect(),
        );
        let mut plats: HashMap<String, Vec<CircuitId>> = HashMap::new();
        plats.insert("HWH".to_string(), vec![CircuitId(200), CircuitId(201)]);

        let mut rng_tsr = ChaCha8Rng::seed_from_u64(6000);
        let tsr_events = generate_stress_preset_disruptions(
            StressPreset::ChordSevereTsr4h,
            &routes,
            &plats,
            &mut rng_tsr,
        );
        assert!(
            tsr_events.iter().any(|e| matches!(
                e,
                DivisionDisruption::CorridorOutage {
                    corridor,
                    circuit_ids,
                    speed_cap_m_s,
                    ..
                } if corridor == "hwh_bwn_chord" && !circuit_ids.is_empty() && *speed_cap_m_s > 0.0
            )),
            "ChordSevereTsr4h must emit a non-empty hwh_bwn_chord CorridorOutage"
        );

        let mut rng_fog = ChaCha8Rng::seed_from_u64(6000);
        let fog_events = generate_stress_preset_disruptions(
            StressPreset::FogCompoundStress,
            &routes,
            &plats,
            &mut rng_fog,
        );
        assert!(
            fog_events.iter().any(|e| matches!(
                e,
                DivisionDisruption::CorridorOutage {
                    corridor,
                    circuit_ids,
                    speed_cap_m_s,
                    ..
                } if (corridor == "hwh_bwn_chord" || corridor == "hwh_bdc_bwn_main")
                    && !circuit_ids.is_empty()
                    && *speed_cap_m_s == 0.0
            )),
            "FogCompoundStress must emit a non-empty hard CorridorOutage on full/mega divisions"
        );
        assert!(
            fog_events
                .iter()
                .any(|e| matches!(e, DivisionDisruption::TerminalPlatformOutage { terminal, .. } if terminal == "HWH")),
            "FogCompoundStress must also emit HWH TerminalPlatformOutage"
        );

        let mut rng_base = ChaCha8Rng::seed_from_u64(6000);
        let base_events = generate_division_disruptions(&routes, &plats, &mut rng_base);
        assert!(
            base_events.iter().any(|e| matches!(
                e,
                DivisionDisruption::CorridorOutage {
                    corridor,
                    circuit_ids,
                    ..
                } if (corridor == "hwh_bwn_chord" || corridor == "hwh_bdc_bwn_main")
                    && !circuit_ids.is_empty()
            )),
            "generate_division_disruptions must emit non-empty CorridorOutage on full/mega divisions"
        );
    }
}
