use ir_physics::TrainConsist;
use serde::{Deserialize, Serialize};

/// Travel direction along the corridor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CorridorDirection {
    Up,
    Down,
}

/// Service priority tier used by baseline dispatching and overtaking decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TrainPriority {
    /// Vande Bharat, Rajdhani, Shatabdi.
    Premium = 0,
    /// Superfast, Mail, Express.
    Express = 1,
    /// Kolkata Suburban EMU / Local.
    SuburbanEmu = 2,
    /// Freight (WAG-9H + BOXN).
    Freight = 3,
}

/// Rolling stock consist identifier mapped to `ir-physics::TrainConsist`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConsistKind {
    VandeBharat16Car,
    Wap7Lhb24,
    Emu12Car,
    Wag9hBoxn58,
    Wag9hBoxn58Empty,
}

impl ConsistKind {
    pub fn to_consist(self) -> TrainConsist {
        match self {
            ConsistKind::VandeBharat16Car => TrainConsist::vande_bharat_16_car(),
            ConsistKind::Wap7Lhb24 => TrainConsist::wap7_24_lhb(),
            ConsistKind::Emu12Car => TrainConsist::emu_12_car(),
            ConsistKind::Wag9hBoxn58 => TrainConsist::wag9h_58_boxn_loaded(),
            ConsistKind::Wag9hBoxn58Empty => TrainConsist::wag9h_58_boxn_empty(),
        }
    }
}

/// A scheduled station call along a train's corridor journey.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduledStop {
    pub station_id: u32,
    pub station_code: String,
    /// Distance in meters along the train's travel direction (`0..corridor_length_m`).
    pub chainage_m: f64,
    /// Scheduled arrival time in seconds since midnight (0..86400+).
    pub sch_arrival_s: f64,
    /// Scheduled departure time in seconds since midnight.
    pub sch_departure_s: f64,
    /// Minimum station dwell duration in seconds.
    pub dwell_s: f64,
}

fn default_corridor() -> String {
    "Chord".to_string()
}

/// A scheduled passenger/suburban/freight train service on the corridor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainService {
    pub train_no: String,
    pub name: String,
    /// Data source tag (`"national"` or `"suburban"`).
    pub source: String,
    pub direction: CorridorDirection,
    pub consist_kind: ConsistKind,
    pub priority: TrainPriority,
    /// Scheduled spawn time at the first corridor station (seconds since midnight).
    pub origin_spawn_s: f64,
    /// Ordered scheduled stops along the corridor (`stops.len() >= 2`).
    pub stops: Vec<ScheduledStop>,
    /// Scheduled corridor name (`"Chord"`, `"Main"`, or `"Tarakeswar"`).
    #[serde(default = "default_corridor")]
    pub corridor: String,
    /// True for non-stop HWH<->BWN Express/Premium and Freight eligible for Main<->Chord rerouting.
    #[serde(default)]
    pub reroutable: bool,
}

impl TrainService {
    /// Scheduled end-to-end corridor runtime in seconds.
    pub fn scheduled_runtime_s(&self) -> f64 {
        if self.stops.len() < 2 {
            return 0.0;
        }
        let first = &self.stops[0];
        let last = self.stops.last().unwrap();
        (last.sch_arrival_s - first.sch_departure_s).max(1.0)
    }
}
