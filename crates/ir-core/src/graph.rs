/// Compact index into the Structure-of-Arrays track circuit tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CircuitId(pub u32);

impl CircuitId {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact index for a switch (facing or trailing) in the track graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwitchId(pub u32);

impl SwitchId {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact index for a station along the corridor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StationId(pub u32);

/// Corridor traffic direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    Up,
    Down,
    /// Bidirectional single-line track circuit (used in Phase 1 single-line crossing stations).
    Bidirectional,
}

/// Traversal orientation along a track circuit's nominal definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraversalDir {
    /// Traverse from circuit start toward `next_normal` / `next_reverse`.
    Forward,
    /// Traverse from circuit end toward `prev_normal` / `prev_reverse` (grade sign flips).
    Backward,
}

/// Classification of a track circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrackKind {
    Main,
    Loop,
    /// Dedicated short point track circuit (~30–60 m) covering switch blades through fouling mark.
    SwitchZone,
    /// Dedicated signal/block overlap track circuit (e.g. 120 m / 180 m MACLS overlap).
    OverlapZone,
}

/// Point/switch setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwitchPosition {
    Normal,
    Reverse,
}

/// Directed / bidirectional track-circuit graph stored in Structure-of-Arrays (SoA)
/// layout using flat `Vec` indices for cache locality.
#[derive(Debug, Clone)]
pub struct TrackGraph {
    /// Length of each track circuit in meters (> 0.0).
    pub lengths: Vec<f64>,
    /// Signed longitudinal gradient ratio (rise / run = 1 / G) in `TraversalDir::Forward`.
    /// Positive = uphill when traversing Forward; negated automatically when traversing Backward.
    pub grades: Vec<f64>,
    /// Degree of curvature S (degrees, >= 0.0) for RDSO curve resistance `0.4 * S` kg/t.
    pub curves: Vec<f64>,
    /// Maximum Permissible Speed (MPS) in m/s (> 0.0).
    pub mps: Vec<f64>,
    /// Track circuit classification.
    pub kinds: Vec<TrackKind>,
    /// Nominal start chainage along the corridor in meters.
    pub chainage_start: Vec<f64>,
    /// Corridor direction / bidirectional capability of this circuit.
    pub directions: Vec<Direction>,
    /// Optional station association.
    pub station_ids: Vec<Option<StationId>>,
    /// Normal outgoing circuit (Forward).
    pub next_normal: Vec<Option<CircuitId>>,
    /// Reverse (diverging) outgoing circuit (Forward), present when a facing switch sits at exit.
    pub next_reverse: Vec<Option<CircuitId>>,
    /// Normal incoming circuit (Backward).
    pub prev_normal: Vec<Option<CircuitId>>,
    /// Reverse (converging) incoming circuit (Backward), present when a trailing switch sits at entry.
    pub prev_reverse: Vec<Option<CircuitId>>,
    /// Optional switch at the Forward exit of this circuit (facing for Forward, trailing for Backward).
    pub facing_switch: Vec<Option<SwitchId>>,
    /// Optional switch at the Forward entry of this circuit (trailing for Forward, facing for Backward).
    pub trailing_switch: Vec<Option<SwitchId>>,
    /// Current position of each switch, indexed by `SwitchId`.
    pub switch_positions: Vec<SwitchPosition>,
    /// Station names, indexed by `StationId`.
    pub station_names: Vec<String>,
}

impl Default for TrackGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl TrackGraph {
    pub fn new() -> Self {
        Self {
            lengths: Vec::new(),
            grades: Vec::new(),
            curves: Vec::new(),
            mps: Vec::new(),
            kinds: Vec::new(),
            chainage_start: Vec::new(),
            directions: Vec::new(),
            station_ids: Vec::new(),
            next_normal: Vec::new(),
            next_reverse: Vec::new(),
            prev_normal: Vec::new(),
            prev_reverse: Vec::new(),
            facing_switch: Vec::new(),
            trailing_switch: Vec::new(),
            switch_positions: Vec::new(),
            station_names: Vec::new(),
        }
    }

    pub fn add_station(&mut self, name: impl Into<String>) -> StationId {
        let id = StationId(self.station_names.len() as u32);
        self.station_names.push(name.into());
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_circuit(
        &mut self,
        length_m: f64,
        grade: f64,
        curve_deg: f64,
        mps_m_s: f64,
        kind: TrackKind,
        chainage_start_m: f64,
        direction: Direction,
        station_id: Option<StationId>,
    ) -> CircuitId {
        assert!(length_m > 0.0, "track circuit length must be positive");
        assert!(mps_m_s > 0.0, "track circuit MPS must be positive");
        assert!(curve_deg >= 0.0, "curve degree must be non-negative");

        let id = CircuitId(self.lengths.len() as u32);
        self.lengths.push(length_m);
        self.grades.push(grade);
        self.curves.push(curve_deg);
        self.mps.push(mps_m_s);
        self.kinds.push(kind);
        self.chainage_start.push(chainage_start_m);
        self.directions.push(direction);
        self.station_ids.push(station_id);
        self.next_normal.push(None);
        self.next_reverse.push(None);
        self.prev_normal.push(None);
        self.prev_reverse.push(None);
        self.facing_switch.push(None);
        self.trailing_switch.push(None);
        id
    }

    /// Connect `from -> to` as a normal (straight) link.
    pub fn connect_normal(&mut self, from: CircuitId, to: CircuitId) {
        self.next_normal[from.index()] = Some(to);
        self.prev_normal[to.index()] = Some(from);
    }

    /// Connect a facing switch at the Forward exit of `from`, diverging to `normal_to` and `reverse_to`.
    pub fn add_facing_switch(
        &mut self,
        from: CircuitId,
        normal_to: CircuitId,
        reverse_to: CircuitId,
    ) -> SwitchId {
        let sw = SwitchId(self.switch_positions.len() as u32);
        self.switch_positions.push(SwitchPosition::Normal);
        self.facing_switch[from.index()] = Some(sw);
        self.next_normal[from.index()] = Some(normal_to);
        self.next_reverse[from.index()] = Some(reverse_to);

        self.prev_normal[normal_to.index()] = Some(from);
        self.prev_normal[reverse_to.index()] = Some(from);
        sw
    }

    /// Connect a trailing switch at the Forward entry of `to`, converging from `normal_from` and `reverse_from`.
    /// When traversed in `TraversalDir::Backward`, this switch acts as a facing switch from `to`.
    pub fn add_trailing_switch(
        &mut self,
        normal_from: CircuitId,
        reverse_from: CircuitId,
        to: CircuitId,
    ) -> SwitchId {
        let sw = SwitchId(self.switch_positions.len() as u32);
        self.switch_positions.push(SwitchPosition::Normal);
        self.trailing_switch[to.index()] = Some(sw);
        self.prev_normal[to.index()] = Some(normal_from);
        self.prev_reverse[to.index()] = Some(reverse_from);

        self.next_normal[normal_from.index()] = Some(to);
        self.next_normal[reverse_from.index()] = Some(to);
        sw
    }

    #[inline]
    pub fn num_circuits(&self) -> usize {
        self.lengths.len()
    }

    #[inline]
    pub fn set_switch(&mut self, sw: SwitchId, pos: SwitchPosition) {
        self.switch_positions[sw.index()] = pos;
    }

    #[inline]
    pub fn switch_position(&self, sw: SwitchId) -> SwitchPosition {
        self.switch_positions[sw.index()]
    }

    /// Returns the signed grade for `id` in traversal direction `dir`.
    #[inline]
    pub fn grade_in_dir(&self, id: CircuitId, dir: TraversalDir) -> f64 {
        match dir {
            TraversalDir::Forward => self.grades[id.index()],
            TraversalDir::Backward => -self.grades[id.index()],
        }
    }

    /// Returns the active outgoing circuit from `id` in `TraversalDir::Forward`.
    #[inline]
    pub fn next_circuit(&self, id: CircuitId) -> Option<CircuitId> {
        self.next_circuit_in_dir(id, TraversalDir::Forward)
    }

    /// Returns the active next circuit from `id` in either `Forward` or `Backward` traversal.
    #[inline]
    pub fn next_circuit_in_dir(&self, id: CircuitId, dir: TraversalDir) -> Option<CircuitId> {
        let idx = id.index();
        match dir {
            TraversalDir::Forward => match self.facing_switch[idx] {
                Some(sw) => match self.switch_positions[sw.index()] {
                    SwitchPosition::Normal => self.next_normal[idx],
                    SwitchPosition::Reverse => self.next_reverse[idx],
                },
                None => self.next_normal[idx],
            },
            TraversalDir::Backward => match self.trailing_switch[idx] {
                Some(sw) => match self.switch_positions[sw.index()] {
                    SwitchPosition::Normal => self.prev_normal[idx],
                    SwitchPosition::Reverse => self.prev_reverse[idx],
                },
                None => self.prev_normal[idx],
            },
        }
    }

    /// Traces a route forward from `start` following current switch positions.
    pub fn trace_route(&self, start: CircuitId) -> Vec<CircuitId> {
        self.trace_route_in_dir(start, TraversalDir::Forward)
    }

    /// Traces a route in `dir` (`Forward` or `Backward`) following current switch positions.
    pub fn trace_route_in_dir(&self, start: CircuitId, dir: TraversalDir) -> Vec<CircuitId> {
        let mut route = Vec::new();
        let mut cur = Some(start);
        let max_steps = self.num_circuits() + 1;
        while let Some(cid) = cur {
            route.push(cid);
            if route.len() >= max_steps {
                break;
            }
            cur = self.next_circuit_in_dir(cid, dir);
        }
        route
    }

    /// Validates SoA consistency and graph integrity.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.lengths.len();
        let aligned = self.grades.len() == n
            && self.curves.len() == n
            && self.mps.len() == n
            && self.kinds.len() == n
            && self.chainage_start.len() == n
            && self.directions.len() == n
            && self.station_ids.len() == n
            && self.next_normal.len() == n
            && self.next_reverse.len() == n
            && self.prev_normal.len() == n
            && self.prev_reverse.len() == n
            && self.facing_switch.len() == n
            && self.trailing_switch.len() == n;
        if !aligned {
            return Err("SoA column lengths are out of sync".to_string());
        }

        for i in 0..n {
            if !(self.lengths[i] > 0.0 && self.lengths[i].is_finite()) {
                return Err(format!("invalid length at circuit {i}"));
            }
            if !(self.mps[i] > 0.0 && self.mps[i].is_finite()) {
                return Err(format!("invalid MPS at circuit {i}"));
            }
            for &opt in &[
                self.next_normal[i],
                self.next_reverse[i],
                self.prev_normal[i],
                self.prev_reverse[i],
            ] {
                if let Some(target) = opt {
                    if target.index() >= n {
                        return Err(format!("dangling circuit reference at circuit {i}"));
                    }
                }
            }
            if let Some(sw) = self.facing_switch[i] {
                if sw.index() >= self.switch_positions.len() {
                    return Err(format!("dangling facing switch id at circuit {i}"));
                }
                if self.next_normal[i].is_none() || self.next_reverse[i].is_none() {
                    return Err(format!(
                        "facing switch at circuit {i} missing normal or reverse branch"
                    ));
                }
            }
            if let Some(sw) = self.trailing_switch[i] {
                if sw.index() >= self.switch_positions.len() {
                    return Err(format!("dangling trailing switch id at circuit {i}"));
                }
                if self.prev_normal[i].is_none() || self.prev_reverse[i].is_none() {
                    return Err(format!(
                        "trailing switch at circuit {i} missing normal or reverse branch"
                    ));
                }
            }
        }
        Ok(())
    }
}
