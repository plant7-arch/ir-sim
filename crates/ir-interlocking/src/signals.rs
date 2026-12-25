use ir_core::{CircuitId, TraversalDir};

/// Compact index for a signal in the interlocking table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SignalId(pub u32);

impl SignalId {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Indian Railways signal classification (IRSEM / G&SR).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignalType {
    Distant,
    InnerDistant,
    Home,
    Starter,
    AdvancedStarter,
    AutomaticStop,
}

impl SignalType {
    /// Returns true if this signal can display `Aspect::Red` (Stop aspect).
    /// Distant and InnerDistant are permissive signals and never display `Red`.
    #[inline]
    pub fn is_stop_signal(self) -> bool {
        !matches!(self, SignalType::Distant | SignalType::InnerDistant)
    }
}

/// 4-Aspect Multiple Aspect Colour Light Signalling (MACLS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Aspect {
    /// Danger / Stop (ON).
    Red,
    /// Caution: proceed, prepared to stop at next signal (or entering diverging turnout).
    Yellow,
    /// Attention: proceed, prepared to pass next signal at restricted speed.
    DoubleYellow,
    /// Proceed: clear at Maximum Permissible Speed.
    Green,
}

/// Block working system governing overlap distances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockSystem {
    /// Absolute Block 4-aspect MACLS: >= 120 m signal overlap, >= 180 m block overlap.
    AbsoluteBlockMacls,
    /// Automatic Block Signalling: >= 120 m adequate distance beyond next stop signal.
    AutomaticBlock,
}

impl BlockSystem {
    #[inline]
    pub fn required_signal_overlap_m(self) -> f64 {
        match self {
            BlockSystem::AbsoluteBlockMacls | BlockSystem::AutomaticBlock => 120.0,
        }
    }

    #[inline]
    pub fn required_block_overlap_m(self) -> f64 {
        match self {
            BlockSystem::AbsoluteBlockMacls => 180.0,
            BlockSystem::AutomaticBlock => 120.0,
        }
    }
}

/// A trackside signal anchored to a specific circuit, offset, and traversal direction.
#[derive(Debug, Clone, PartialEq)]
pub struct Signal {
    pub id: SignalId,
    pub name: String,
    pub signal_type: SignalType,
    pub block_system: BlockSystem,
    pub circuit_id: CircuitId,
    /// Offset in meters from the entry of `circuit_id` when traversing in `dir`.
    pub offset_m: f64,
    pub dir: TraversalDir,
    /// True if routes from this signal can enter a diverging turnout (route indicator).
    pub is_diverging_capable: bool,
    /// Default next stop signal ahead on the straight path (used by Distant / InnerDistant).
    pub next_signal_straight: Option<SignalId>,
}

/// Computes the deterministic 4-aspect MACLS aspect for a permissive Distant/InnerDistant signal
/// based on the aspect of the stop signal ahead.
#[inline]
pub fn cascade_permissive_aspect(next_aspect: Option<Aspect>) -> Aspect {
    match next_aspect {
        Some(Aspect::Red) => Aspect::Yellow,
        Some(Aspect::Yellow) => Aspect::DoubleYellow,
        Some(Aspect::DoubleYellow | Aspect::Green) | None => Aspect::Green,
    }
}

/// Computes the deterministic 4-aspect MACLS aspect for a stop signal whose route + 120 m
/// signal overlap are locked and clear.
#[inline]
pub fn cascade_stop_aspect(is_diverging: bool, next_aspect: Option<Aspect>) -> Aspect {
    if is_diverging {
        // Indian Railways MACLS: diverging turnout (e.g. loop entry) displays Yellow (Caution),
        // never Green or DoubleYellow.
        return Aspect::Yellow;
    }
    match next_aspect {
        Some(Aspect::Red) => Aspect::Yellow,
        Some(Aspect::Yellow) => Aspect::DoubleYellow,
        Some(Aspect::DoubleYellow | Aspect::Green) | None => Aspect::Green,
    }
}
