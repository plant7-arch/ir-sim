pub mod clock;
pub mod dispatcher;
pub mod disruptions;
pub mod division_rl;
pub mod engine;
pub mod freight;
pub mod gnn_infer;
pub mod rl_env;
pub mod snapshot;
pub mod timetable;
pub mod trace;

pub use clock::{EventClock, SimEvent, SimEventKind};
pub use dispatcher::{DispatcherConfig, FcfsPriorityDispatcher};
pub use disruptions::{
    generate_caution_orders, generate_division_disruptions, generate_stress_preset_disruptions,
    is_fog_window, CautionOrder, DelayProfile, DivisionDisruption, ScenarioConfig, SeasonalRegime,
    StressPreset,
};
pub use division_rl::{
    DivisionEpisodeSummary, DivisionObservation, DivisionRlEnv, DivisionStepOutcome,
    LiveKpiSnapshot, SectionHandoff, F_COORD, N_COORD_ACTIONS,
};
pub use engine::{CompletedTrainRecord, SimConfig, SimEngine, SimMetrics};
pub use freight::generate_freight_services;
pub use gnn_infer::{DistilledGnnPolicy, GnnDims};
pub use rl_env::{
    CorridorRlEnv, EpisodeSummary, RlObservation, StepOutcome, F_FOCAL, F_NODE, N_ACTIONS, N_LOCAL,
};
pub use snapshot::{CorridorSnapshot, SectionId, SimWorld, SCHEMA_VERSION};
pub use timetable::{ConsistKind, CorridorDirection, ScheduledStop, TrainPriority, TrainService};
pub use trace::{ReplayTrace, TraceFrame, TraceGeometry, TraceMeta, TraceRecorder, TraceTrainMeta};
