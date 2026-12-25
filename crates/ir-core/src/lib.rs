pub mod graph;
pub mod synthetic;
pub mod train;

pub use graph::{
    CircuitId, Direction, StationId, SwitchId, SwitchPosition, TrackGraph, TrackKind, TraversalDir,
};
pub use synthetic::{build_three_station_corridor, SyntheticCorridor};
pub use train::{AdvanceReport, MultiBlockTrain};
