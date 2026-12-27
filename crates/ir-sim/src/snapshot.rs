use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use ir_core::{CircuitId, Direction, StationId, SwitchId, TrackGraph, TrackKind, TraversalDir};
use ir_interlocking::{
    BlockSystem, InterlockingState, PointPosition, RouteDefinition, RouteId, Signal, SignalId,
    SignalType, SingleLineLockState, SingleLineSection, SingleLineSectionId,
};
use serde::{Deserialize, Serialize};

use crate::timetable::TrainService;

/// Current binary/JSON corridor snapshot schema version.
pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerDirection {
    Up,
    Down,
    Bidirectional,
}

impl From<SerDirection> for Direction {
    fn from(d: SerDirection) -> Self {
        match d {
            SerDirection::Up => Direction::Up,
            SerDirection::Down => Direction::Down,
            SerDirection::Bidirectional => Direction::Bidirectional,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerTraversalDir {
    Forward,
    Backward,
}

impl From<SerTraversalDir> for TraversalDir {
    fn from(d: SerTraversalDir) -> Self {
        match d {
            SerTraversalDir::Forward => TraversalDir::Forward,
            SerTraversalDir::Backward => TraversalDir::Backward,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerTrackKind {
    Main,
    Loop,
    SwitchZone,
    OverlapZone,
}

impl From<SerTrackKind> for TrackKind {
    fn from(k: SerTrackKind) -> Self {
        match k {
            SerTrackKind::Main => TrackKind::Main,
            SerTrackKind::Loop => TrackKind::Loop,
            SerTrackKind::SwitchZone => TrackKind::SwitchZone,
            SerTrackKind::OverlapZone => TrackKind::OverlapZone,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerPointPosition {
    Normal,
    Reverse,
}

impl From<SerPointPosition> for PointPosition {
    fn from(p: SerPointPosition) -> Self {
        match p {
            SerPointPosition::Normal => PointPosition::Normal,
            SerPointPosition::Reverse => PointPosition::Reverse,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerSignalType {
    Distant,
    InnerDistant,
    Home,
    Starter,
    AdvancedStarter,
    AutomaticStop,
}

impl From<SerSignalType> for SignalType {
    fn from(t: SerSignalType) -> Self {
        match t {
            SerSignalType::Distant => SignalType::Distant,
            SerSignalType::InnerDistant => SignalType::InnerDistant,
            SerSignalType::Home => SignalType::Home,
            SerSignalType::Starter => SignalType::Starter,
            SerSignalType::AdvancedStarter => SignalType::AdvancedStarter,
            SerSignalType::AutomaticStop => SignalType::AutomaticStop,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerBlockSystem {
    AbsoluteBlockMacls,
    AutomaticBlock,
}

impl From<SerBlockSystem> for BlockSystem {
    fn from(b: SerBlockSystem) -> Self {
        match b {
            SerBlockSystem::AbsoluteBlockMacls => BlockSystem::AbsoluteBlockMacls,
            SerBlockSystem::AutomaticBlock => BlockSystem::AutomaticBlock,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StationSpec {
    pub id: u32,
    pub code: String,
    pub name: String,
    pub chainage_m: f64,
    pub lat: f64,
    pub lon: f64,
    pub has_overtaking_loop: bool,
}

/// Division section identifier assigned to every track circuit for boundary-handoff auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SectionId {
    HwhTerminal,
    #[default]
    ChordLine,
    MainLine,
    TarakeswarBranch,
    BwnTerminal,
    SahibganjLoop,
    BandelKatwaAzimganj,
    BranchLink,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitSpec {
    pub length_m: f64,
    pub grade: f64,
    pub curve_deg: f64,
    pub mps_m_s: f64,
    pub kind: SerTrackKind,
    pub chainage_start_m: f64,
    pub direction: SerDirection,
    pub station_id: Option<u32>,
    #[serde(default)]
    pub section_id: SectionId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacingSwitchSpec {
    pub from: u32,
    pub normal_to: u32,
    pub reverse_to: u32,
    pub point_tc: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrailingSwitchSpec {
    pub normal_from: u32,
    pub reverse_from: u32,
    pub to: u32,
    pub point_tc: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalSpec {
    pub id: u32,
    pub name: String,
    pub signal_type: SerSignalType,
    pub block_system: SerBlockSystem,
    pub circuit_id: u32,
    pub offset_m: f64,
    pub dir: SerTraversalDir,
    pub is_diverging_capable: bool,
    pub next_signal_straight: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteSpec {
    pub id: u32,
    pub name: String,
    pub entry_signal: u32,
    pub exit_signal: Option<u32>,
    pub approach_circuit: Option<u32>,
    pub approach_locking_circuits: Vec<u32>,
    pub path_circuits: Vec<u32>,
    pub signal_overlap_circuits: Vec<u32>,
    pub block_overlap_circuits: Vec<u32>,
    pub required_points: Vec<(u32, SerPointPosition)>,
    pub flank_points: Vec<(u32, SerPointPosition)>,
    pub is_diverging: bool,
    pub single_line_section: Option<(u32, SerTraversalDir)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SingleLineSectionSpec {
    pub id: u32,
    pub name: String,
    pub circuits: Vec<u32>,
    pub forward_block_overlap: Vec<u32>,
    pub backward_block_overlap: Vec<u32>,
}

/// Versioned corridor snapshot exported by `etl/build_corridor.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorridorSnapshot {
    pub schema_version: u32,
    pub name: String,
    pub corridor_length_m: f64,
    #[serde(default)]
    pub centerline: Vec<[f64; 3]>,
    #[serde(default)]
    pub corridor_centerlines: HashMap<String, Vec<[f64; 3]>>,
    #[serde(default)]
    pub corridor_lengths_m: HashMap<String, f64>,
    #[serde(default)]
    pub corridor_routes: HashMap<String, Vec<u32>>,
    #[serde(default)]
    pub terminal_platforms: HashMap<String, Vec<u32>>,
    pub stations: Vec<StationSpec>,
    pub circuits: Vec<CircuitSpec>,
    pub links: Vec<(u32, u32)>,
    pub facing_switches: Vec<FacingSwitchSpec>,
    pub trailing_switches: Vec<TrailingSwitchSpec>,
    pub up_start_circuit: u32,
    pub down_start_circuit: u32,
    pub signals: Vec<SignalSpec>,
    pub routes: Vec<RouteSpec>,
    pub single_line_sections: Vec<SingleLineSectionSpec>,
    pub timetable: Vec<TrainService>,
}

/// Validated runtime simulation world built from a `CorridorSnapshot`.
#[derive(Debug, Clone)]
pub struct SimWorld {
    pub name: String,
    pub corridor_length_m: f64,
    pub centerline: Vec<[f64; 3]>,
    pub corridor_centerlines: HashMap<String, Vec<[f64; 3]>>,
    pub corridor_lengths_m: HashMap<String, f64>,
    pub corridor_routes: HashMap<String, Vec<CircuitId>>,
    pub terminal_platforms: HashMap<String, Vec<CircuitId>>,
    pub circuit_sections: Vec<SectionId>,
    pub stations: Vec<StationSpec>,
    pub graph: TrackGraph,
    pub ei: InterlockingState,
    pub up_start: CircuitId,
    pub down_start: CircuitId,
    pub timetable: Vec<TrainService>,
}

impl CorridorSnapshot {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let snap: Self = serde_json::from_slice(bytes)
            .map_err(|e| format!("failed to parse JSON bytes: {e}"))?;
        if snap.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                snap.schema_version
            ));
        }
        Ok(snap)
    }

    pub fn from_bincode_bytes(bytes: &[u8]) -> Result<Self, String> {
        let snap: Self = bincode::deserialize(bytes)
            .map_err(|e| format!("failed to deserialize bincode bytes: {e}"))?;
        if snap.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                snap.schema_version
            ));
        }
        Ok(snap)
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let reader = BufReader::new(f);
        let snap: Self = serde_json::from_reader(reader)
            .map_err(|e| format!("failed to parse JSON {}: {e}", path.as_ref().display()))?;
        if snap.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                snap.schema_version
            ));
        }
        Ok(snap)
    }

    pub fn from_bincode_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let reader = BufReader::new(f);
        let snap: Self = bincode::deserialize_from(reader)
            .map_err(|e| format!("failed to deserialize bincode {}: {e}", path.as_ref().display()))?;
        if snap.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                snap.schema_version
            ));
        }
        Ok(snap)
    }

    pub fn to_bincode_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let f = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let writer = BufWriter::new(f);
        bincode::serialize_into(writer, self)
            .map_err(|e| format!("failed to serialize bincode {}: {e}", path.as_ref().display()))
    }

    /// Constructs and strictly validates `TrackGraph` and `InterlockingState` from this snapshot.
    pub fn build_sim_world(&self) -> Result<SimWorld, String> {
        let mut graph = TrackGraph::new();
        for st in &self.stations {
            let sid = graph.add_station(&st.name);
            if sid.0 != st.id {
                return Err(format!(
                    "station id mismatch: expected {}, got {}",
                    st.id, sid.0
                ));
            }
        }

        for c in &self.circuits {
            graph.add_circuit(
                c.length_m,
                c.grade,
                c.curve_deg,
                c.mps_m_s,
                c.kind.into(),
                c.chainage_start_m,
                c.direction.into(),
                c.station_id.map(StationId),
            );
        }

        for &(from, to) in &self.links {
            graph.connect_normal(CircuitId(from), CircuitId(to));
        }

        let mut switch_circuits = Vec::with_capacity(
            self.facing_switches.len() + self.trailing_switches.len(),
        );
        for fs in &self.facing_switches {
            graph.add_facing_switch(
                CircuitId(fs.from),
                CircuitId(fs.normal_to),
                CircuitId(fs.reverse_to),
            );
            switch_circuits.push(CircuitId(fs.point_tc));
        }
        for ts in &self.trailing_switches {
            graph.add_trailing_switch(
                CircuitId(ts.normal_from),
                CircuitId(ts.reverse_from),
                CircuitId(ts.to),
            );
            switch_circuits.push(CircuitId(ts.point_tc));
        }

        graph.validate()?;

        let signals: Vec<Signal> = self
            .signals
            .iter()
            .map(|s| Signal {
                id: SignalId(s.id),
                name: s.name.clone(),
                signal_type: s.signal_type.into(),
                block_system: s.block_system.into(),
                circuit_id: CircuitId(s.circuit_id),
                offset_m: s.offset_m,
                dir: s.dir.into(),
                is_diverging_capable: s.is_diverging_capable,
                next_signal_straight: s.next_signal_straight.map(SignalId),
            })
            .collect();

        let routes: Vec<RouteDefinition> = self
            .routes
            .iter()
            .map(|r| RouteDefinition {
                id: RouteId(r.id),
                name: r.name.clone(),
                entry_signal: SignalId(r.entry_signal),
                exit_signal: r.exit_signal.map(SignalId),
                approach_circuit: r.approach_circuit.map(CircuitId),
                approach_locking_circuits: r
                    .approach_locking_circuits
                    .iter()
                    .copied()
                    .map(CircuitId)
                    .collect(),
                path_circuits: r.path_circuits.iter().copied().map(CircuitId).collect(),
                signal_overlap_circuits: r
                    .signal_overlap_circuits
                    .iter()
                    .copied()
                    .map(CircuitId)
                    .collect(),
                block_overlap_circuits: r
                    .block_overlap_circuits
                    .iter()
                    .copied()
                    .map(CircuitId)
                    .collect(),
                required_points: r
                    .required_points
                    .iter()
                    .map(|&(sw, pos)| (SwitchId(sw), pos.into()))
                    .collect(),
                flank_points: r
                    .flank_points
                    .iter()
                    .map(|&(sw, pos)| (SwitchId(sw), pos.into()))
                    .collect(),
                is_diverging: r.is_diverging,
                single_line_section: r
                    .single_line_section
                    .map(|(sid, dir)| (SingleLineSectionId(sid), dir.into())),
            })
            .collect();

        let sl_sections: Vec<SingleLineSection> = self
            .single_line_sections
            .iter()
            .map(|s| SingleLineSection {
                id: SingleLineSectionId(s.id),
                name: s.name.clone(),
                circuits: s.circuits.iter().copied().map(CircuitId).collect(),
                forward_block_overlap: s
                    .forward_block_overlap
                    .iter()
                    .copied()
                    .map(CircuitId)
                    .collect(),
                backward_block_overlap: s
                    .backward_block_overlap
                    .iter()
                    .copied()
                    .map(CircuitId)
                    .collect(),
                lock_state: SingleLineLockState::Unlocked,
            })
            .collect();

        let ei = InterlockingState::new(signals, routes, switch_circuits, sl_sections, &graph)?;

        let circuit_sections: Vec<SectionId> = self.circuits.iter().map(|c| c.section_id).collect();
        let corridor_routes: HashMap<String, Vec<CircuitId>> = self
            .corridor_routes
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().copied().map(CircuitId).collect()))
            .collect();
        let terminal_platforms: HashMap<String, Vec<CircuitId>> = self
            .terminal_platforms
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().copied().map(CircuitId).collect()))
            .collect();

        Ok(SimWorld {
            name: self.name.clone(),
            corridor_length_m: self.corridor_length_m,
            centerline: self.centerline.clone(),
            corridor_centerlines: self.corridor_centerlines.clone(),
            corridor_lengths_m: self.corridor_lengths_m.clone(),
            corridor_routes,
            terminal_platforms,
            circuit_sections,
            stations: self.stations.clone(),
            graph,
            ei,
            up_start: CircuitId(self.up_start_circuit),
            down_start: CircuitId(self.down_start_circuit),
            timetable: self.timetable.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot() -> CorridorSnapshot {
        CorridorSnapshot {
            schema_version: SCHEMA_VERSION,
            name: "test_corridor".to_string(),
            corridor_length_m: 1_000.0,
            centerline: vec![[0.0, 22.5, 88.3], [1_000.0, 22.51, 88.31]],
            corridor_centerlines: HashMap::new(),
            corridor_lengths_m: HashMap::from([("test".to_string(), 1_000.0)]),
            corridor_routes: HashMap::from([("testUp".to_string(), vec![0])]),
            terminal_platforms: HashMap::new(),
            stations: vec![StationSpec {
                id: 0,
                code: "TST".to_string(),
                name: "Test Station".to_string(),
                chainage_m: 0.0,
                lat: 22.5,
                lon: 88.3,
                has_overtaking_loop: false,
            }],
            circuits: vec![CircuitSpec {
                length_m: 1_000.0,
                grade: 0.0,
                curve_deg: 0.0,
                mps_m_s: 30.0,
                kind: SerTrackKind::Main,
                chainage_start_m: 0.0,
                direction: SerDirection::Up,
                station_id: Some(0),
                section_id: SectionId::ChordLine,
            }],
            links: Vec::new(),
            facing_switches: Vec::new(),
            trailing_switches: Vec::new(),
            up_start_circuit: 0,
            down_start_circuit: 0,
            signals: Vec::new(),
            routes: Vec::new(),
            single_line_sections: Vec::new(),
            timetable: Vec::new(),
        }
    }

    #[test]
    fn bincode_and_json_byte_loaders_round_trip() {
        let snap = sample_snapshot();
        let bin = bincode::serialize(&snap).expect("serialize bincode");
        let decoded = CorridorSnapshot::from_bincode_bytes(&bin).expect("from_bincode_bytes");
        assert_eq!(decoded, snap);

        let js = serde_json::to_vec(&snap).expect("serialize json");
        let decoded_js = CorridorSnapshot::from_json_bytes(&js).expect("from_json_bytes");
        assert_eq!(decoded_js, snap);

        // Wrong schema version must be rejected cleanly
        let mut bad = snap;
        bad.schema_version = SCHEMA_VERSION + 99;
        let bad_bin = bincode::serialize(&bad).expect("serialize bad");
        assert!(CorridorSnapshot::from_bincode_bytes(&bad_bin).is_err());
        let bad_js = serde_json::to_vec(&bad).expect("serialize bad json");
        assert!(CorridorSnapshot::from_json_bytes(&bad_js).is_err());
    }
}
