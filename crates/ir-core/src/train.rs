use crate::graph::{CircuitId, TrackGraph, TraversalDir};

/// Boundary events emitted when a train advances along its route.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdvanceReport {
    /// Track circuits newly entered by the train head during this step.
    pub entered_circuits: Vec<CircuitId>,
    /// Track circuits newly cleared by the train tail during this step.
    pub cleared_circuits: Vec<CircuitId>,
    /// True if the train head reached the end of its allocated route.
    pub reached_route_end: bool,
}

/// Multi-block train representation tracking both `head_s` and `tail_s`
/// across consecutive track circuits (e.g. a 597 m WAP-7 + 24 LHB rake
/// spanning 2–3 track circuits simultaneously).
#[derive(Debug, Clone)]
pub struct MultiBlockTrain {
    /// Ordered sequence of track circuits along the train's route.
    route: Vec<CircuitId>,
    /// Cumulative distance boundaries along `route` (`len == route.len() + 1`, starts at 0.0).
    cum_dist: Vec<f64>,
    /// Train length in meters (> 0.0).
    length: f64,
    /// Position of the train head along `route` in meters.
    head_s: f64,
    /// Position of the train tail along `route` in meters (`head_s - length`).
    tail_s: f64,
    /// Current speed in m/s (>= 0.0).
    speed: f64,
    /// Traversal orientation along the circuits in `route` (flips grade sign when `Backward`).
    traversal_dir: TraversalDir,
    /// Index in `route` currently containing `head_s`.
    head_circuit_idx: usize,
    /// Index in `route` currently containing `tail_s` (clamped to 0 if tail_s < 0).
    tail_circuit_idx: usize,
}

impl MultiBlockTrain {
    /// Creates a new multi-block train positioned at `initial_head_s` along `route`
    /// traversing in `TraversalDir::Forward`.
    pub fn new(
        route: Vec<CircuitId>,
        graph: &TrackGraph,
        length_m: f64,
        initial_head_s: f64,
        initial_speed_m_s: f64,
    ) -> Result<Self, String> {
        Self::new_with_dir(
            route,
            graph,
            length_m,
            initial_head_s,
            initial_speed_m_s,
            TraversalDir::Forward,
        )
    }

    /// Creates a new multi-block train with an explicit `TraversalDir` (`Forward` or `Backward`).
    pub fn new_with_dir(
        route: Vec<CircuitId>,
        graph: &TrackGraph,
        length_m: f64,
        initial_head_s: f64,
        initial_speed_m_s: f64,
        traversal_dir: TraversalDir,
    ) -> Result<Self, String> {
        if route.is_empty() {
            return Err("train route cannot be empty".to_string());
        }
        if !(length_m > 0.0 && length_m.is_finite()) {
            return Err("train length must be positive and finite".to_string());
        }
        if !(initial_speed_m_s >= 0.0 && initial_speed_m_s.is_finite()) {
            return Err("initial speed must be non-negative and finite".to_string());
        }

        let mut cum_dist = Vec::with_capacity(route.len() + 1);
        cum_dist.push(0.0);
        let mut acc = 0.0;
        for &cid in &route {
            acc += graph.lengths[cid.index()];
            cum_dist.push(acc);
        }

        if initial_head_s < 0.0 || initial_head_s > acc {
            return Err(format!(
                "initial_head_s ({initial_head_s}) outside route [0, {acc}]"
            ));
        }

        let tail_s = initial_head_s - length_m;
        let head_circuit_idx = Self::locate_circuit(&cum_dist, initial_head_s);
        let tail_circuit_idx = if tail_s <= 0.0 {
            0
        } else {
            Self::locate_circuit(&cum_dist, tail_s)
        };

        Ok(Self {
            route,
            cum_dist,
            length: length_m,
            head_s: initial_head_s,
            tail_s,
            speed: initial_speed_m_s,
            traversal_dir,
            head_circuit_idx,
            tail_circuit_idx,
        })
    }

    fn locate_circuit(cum_dist: &[f64], s: f64) -> usize {
        let num_circuits = cum_dist.len() - 1;
        if s <= 0.0 {
            return 0;
        }
        if s >= cum_dist[num_circuits] {
            return num_circuits - 1;
        }
        // Binary search for largest i such that cum_dist[i] <= s
        let idx = cum_dist.partition_point(|&d| d <= s);
        idx.saturating_sub(1).min(num_circuits - 1)
    }

    #[inline]
    pub fn head_s(&self) -> f64 {
        self.head_s
    }

    #[inline]
    pub fn tail_s(&self) -> f64 {
        self.tail_s
    }

    #[inline]
    pub fn length(&self) -> f64 {
        self.length
    }

    #[inline]
    pub fn speed(&self) -> f64 {
        self.speed
    }

    #[inline]
    pub fn traversal_dir(&self) -> TraversalDir {
        self.traversal_dir
    }

    #[inline]
    pub fn set_speed(&mut self, speed_m_s: f64) {
        self.speed = speed_m_s.max(0.0);
    }

    #[inline]
    pub fn route_length(&self) -> f64 {
        *self.cum_dist.last().unwrap()
    }

    #[inline]
    pub fn route(&self) -> &[CircuitId] {
        &self.route
    }

    #[inline]
    pub fn head_circuit_idx(&self) -> usize {
        self.head_circuit_idx
    }

    #[inline]
    pub fn head_circuit(&self) -> CircuitId {
        self.route[self.head_circuit_idx]
    }

    /// O(k) worst downhill grade scan starting directly at `head_circuit_idx` up to `lookahead_end_s`.
    #[inline]
    pub fn worst_grade_ahead(&self, graph: &TrackGraph, lookahead_end_s: f64) -> f64 {
        let mut worst = 0.0_f64;
        let dir = self.traversal_dir;
        for i in self.head_circuit_idx..self.route.len() {
            if self.cum_dist[i] > lookahead_end_s {
                break;
            }
            worst = worst.min(graph.grade_in_dir(self.route[i], dir));
        }
        worst
    }

    #[inline]
    pub fn tail_circuit(&self) -> CircuitId {
        self.route[self.tail_circuit_idx]
    }

    /// Returns all consecutive track circuits currently occupied by the train
    /// between `tail_s` and `head_s`.
    #[inline]
    pub fn occupied_circuits(&self) -> &[CircuitId] {
        &self.route[self.tail_circuit_idx..=self.head_circuit_idx]
    }

    /// Distance remaining until either the train head or tail reaches its next
    /// track-circuit boundary.
    pub fn distance_to_next_boundary(&self) -> f64 {
        let head_rem = (self.cum_dist[self.head_circuit_idx + 1] - self.head_s).max(0.0);
        let tail_rem = if self.tail_s < 0.0 {
            -self.tail_s
        } else {
            (self.cum_dist[self.tail_circuit_idx + 1] - self.tail_s).max(0.0)
        };
        head_rem.min(tail_rem)
    }

    /// Advances the train forward by `ds >= 0.0` meters.
    ///
    /// Guarantees:
    /// - `head_s - tail_s == length`
    /// - Every track circuit boundary crossed by head or tail is recorded in order.
    /// - Rejects any single-step jump that would skip completely across an intermediate
    ///   track circuit without touching it (anti-teleportation guard).
    pub fn advance(&mut self, ds: f64) -> Result<AdvanceReport, String> {
        if !(ds >= 0.0 && ds.is_finite()) {
            return Err(format!("advance distance must be non-negative finite, got {ds}"));
        }
        let mut report = AdvanceReport::default();
        if ds == 0.0 {
            return Ok(report);
        }

        let route_end = self.route_length();
        let new_head = (self.head_s + ds).min(route_end);
        if new_head >= route_end {
            report.reached_route_end = true;
        }
        let new_tail = new_head - self.length;

        let new_head_idx = Self::locate_circuit(&self.cum_dist, new_head);
        let new_tail_idx = if new_tail <= 0.0 {
            0
        } else {
            Self::locate_circuit(&self.cum_dist, new_tail)
        };

        // Anti-teleportation check: a single atomic advance must not skip over
        // an entire track circuit in one jump (at most 1 circuit boundary per atomic step).
        if new_head_idx > self.head_circuit_idx + 1 {
            return Err(format!(
                "train head teleported across track circuit(s): {} -> {}",
                self.head_circuit_idx, new_head_idx
            ));
        }
        if new_tail_idx > self.tail_circuit_idx + 1 {
            return Err(format!(
                "train tail teleported across track circuit(s): {} -> {}",
                self.tail_circuit_idx, new_tail_idx
            ));
        }

        if new_head_idx > self.head_circuit_idx {
            report.entered_circuits.push(self.route[new_head_idx]);
        }
        if new_tail_idx > self.tail_circuit_idx {
            report.cleared_circuits.push(self.route[self.tail_circuit_idx]);
        }

        self.head_s = new_head;
        self.tail_s = new_tail;
        self.head_circuit_idx = new_head_idx;
        self.tail_circuit_idx = new_tail_idx;

        Ok(report)
    }

    /// Computes length-weighted average `(grade, curve_deg)` across the portion of the
    /// train currently resting on the route (`[max(0, tail_s), head_s]`).
    pub fn effective_grade_and_curve(&self, graph: &TrackGraph) -> (f64, f64) {
        let start = self.tail_s.max(0.0);
        let end = self.head_s;
        let span = end - start;
        if span <= 1e-12 {
            let cid = self.head_circuit();
            return (
                graph.grade_in_dir(cid, self.traversal_dir),
                graph.curves[cid.index()],
            );
        }

        let mut grade_acc = 0.0;
        let mut curve_acc = 0.0;
        for idx in self.tail_circuit_idx..=self.head_circuit_idx {
            let seg_start = self.cum_dist[idx].max(start);
            let seg_end = self.cum_dist[idx + 1].min(end);
            let overlap = (seg_end - seg_start).max(0.0);
            if overlap > 0.0 {
                let cid = self.route[idx];
                grade_acc += graph.grade_in_dir(cid, self.traversal_dir) * overlap;
                curve_acc += graph.curves[cid.index()] * overlap;
            }
        }
        (grade_acc / span, curve_acc / span)
    }

    /// Returns the governing Maximum Permissible Speed (m/s) across all currently
    /// occupied circuits (minimum MPS of occupied circuits).
    pub fn governing_mps(&self, graph: &TrackGraph) -> f64 {
        self.occupied_circuits()
            .iter()
            .map(|c| graph.mps[c.index()])
            .fold(f64::INFINITY, f64::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::build_three_station_corridor;

    #[test]
    fn lhb_rake_spans_multiple_track_circuits() {
        let corr = build_three_station_corridor();
        let route = corr.graph.trace_route(corr.up_start);
        // WAP-7 (20.56 m) + 24 LHB coaches (24 * 24.0 m = 576 m) = 596.56 m
        let length = 596.56;
        // Place head at 700 m (inside circuit 2: 500..750 m; tail at 103.44 m inside circuit 0: 0..250 m)
        let train = MultiBlockTrain::new(route, &corr.graph, length, 700.0, 0.0).unwrap();
        assert!((train.head_s() - train.tail_s() - length).abs() < 1e-9);
        assert_eq!(train.occupied_circuits().len(), 3);
    }

    #[test]
    fn rejects_teleportation_past_circuit_boundary() {
        let corr = build_three_station_corridor();
        let route = corr.graph.trace_route(corr.up_start);
        let mut train = MultiBlockTrain::new(route, &corr.graph, 596.56, 100.0, 0.0).unwrap();
        // Station A circuits are 250 m each; jumping 600 m skips circuit 1 entirely.
        let err = train.advance(600.0).unwrap_err();
        assert!(err.contains("teleported"));
    }
}
