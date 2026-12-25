use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Discrete simulation events managed by the `BinaryHeap` event-driven clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimEventKind {
    TrainSpawn(usize),
    DwellComplete(usize),
    CautionOrderStart(usize),
    CautionOrderEnd(usize),
    FogCapChange(bool),
    DispatchDecision,
}

#[derive(Debug, Clone, Copy)]
pub struct SimEvent {
    pub time_s: f64,
    pub seq: u64,
    pub kind: SimEventKind,
}

impl PartialEq for SimEvent {
    fn eq(&self, other: &Self) -> bool {
        self.time_s.to_bits() == other.time_s.to_bits() && self.seq == other.seq
    }
}

impl Eq for SimEvent {}

impl PartialOrd for SimEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SimEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed ordering so BinaryHeap acts as a min-heap (earliest time_s first, then lowest seq)
        other
            .time_s
            .total_cmp(&self.time_s)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Deterministic `BinaryHeap`-backed discrete event clock enabling O(1) idle-gap fast-forward
/// and event-driven dispatch triggering.
#[derive(Debug, Default, Clone)]
pub struct EventClock {
    heap: BinaryHeap<SimEvent>,
    next_seq: u64,
}

impl EventClock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, time_s: f64, kind: SimEventKind) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(SimEvent { time_s, seq, kind });
    }

    #[inline]
    pub fn next_time(&self) -> Option<f64> {
        self.heap.peek().map(|e| e.time_s)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Pops all events with `time_s <= now_s` in deterministic chronological order.
    pub fn pop_due(&mut self, now_s: f64) -> Vec<SimEvent> {
        let mut out = Vec::new();
        while let Some(top) = self.heap.peek() {
            if top.time_s <= now_s + 1e-9 {
                out.push(self.heap.pop().unwrap());
            } else {
                break;
            }
        }
        out
    }
}
