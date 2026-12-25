pub mod integrator;
pub mod resistance;
pub mod rolling_stock;

pub use integrator::{step_train, StepResult, TrainControl, G0};
pub use resistance::{
    curve_resistance_kg_per_t, effective_rolling_resistance_kg_per_t, grade_resistance_kg_per_t,
    rolling_resistance_kg_per_t, starting_resistance_kg_per_t, ResistanceModel,
    BREAKAWAY_SPEED_M_S,
};
pub use rolling_stock::{TrainConsist, TractiveEffortCurve};
