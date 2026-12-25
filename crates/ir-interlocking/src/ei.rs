use std::collections::{BTreeMap, HashSet};

use ir_core::{CircuitId, MultiBlockTrain, SwitchId, SwitchPosition, TrackGraph, TraversalDir};

use crate::signals::{cascade_permissive_aspect, cascade_stop_aspect, Aspect, Signal, SignalId};

/// Point/switch position (alias to `ir_core::SwitchPosition` for zero-copy graph sync).
pub type PointPosition = SwitchPosition;

/// Compact index for a defined interlocking route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RouteId(pub u32);

impl RouteId {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact index for a single-line block section between two stations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SingleLineSectionId(pub u32);

impl SingleLineSectionId {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Lock state of a bidirectional single-line block section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SingleLineLockState {
    Unlocked,
    Locked(TraversalDir),
}

/// Bidirectional single-line section between two stations.
#[derive(Debug, Clone, PartialEq)]
pub struct SingleLineSection {
    pub id: SingleLineSectionId,
    pub name: String,
    pub circuits: Vec<CircuitId>,
    /// 180 m block overlap at the exit end when traversing `Forward`.
    pub forward_block_overlap: Vec<CircuitId>,
    /// 180 m block overlap at the exit end when traversing `Backward`.
    pub backward_block_overlap: Vec<CircuitId>,
    pub lock_state: SingleLineLockState,
}

/// Static interlocking route table entry.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteDefinition {
    pub id: RouteId,
    pub name: String,
    pub entry_signal: SignalId,
    pub exit_signal: Option<SignalId>,
    /// Circuit immediately in rear of `entry_signal` used for approach locking on cancellation.
    pub approach_circuit: Option<CircuitId>,
    /// Extended approach-locking berth circuits (e.g. Distant-to-Home braking distance, ~1,000 m)
    /// that prevent cancelling the route while a moving train is committed inside braking distance.
    pub approach_locking_circuits: Vec<CircuitId>,
    /// Ordered track circuits from `entry_signal` to `exit_signal`.
    pub path_circuits: Vec<CircuitId>,
    /// Track circuits forming the signal overlap beyond `exit_signal` (>= 120 m for MACLS).
    pub signal_overlap_circuits: Vec<CircuitId>,
    /// Track circuits forming the block overlap for Line Clear (>= 180 m for MACLS).
    pub block_overlap_circuits: Vec<CircuitId>,
    /// Facing/trailing points along the route and their required positions.
    pub required_points: Vec<(SwitchId, PointPosition)>,
    /// Flank-protection points on adjacent/converging tracks locked away from this route.
    pub flank_points: Vec<(SwitchId, PointPosition)>,
    /// True if the route diverges through a turnout (restricts entry aspect to Yellow).
    pub is_diverging: bool,
    /// Optional single-line block section and direction claimed by this route.
    pub single_line_section: Option<(SingleLineSectionId, TraversalDir)>,
}

/// Dynamic runtime state of an active locked route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveRouteState {
    pub route_id: RouteId,
    /// Set to true the instant a train's head passes `entry_signal`, reverting it to `Red`.
    pub signal_passed: bool,
    /// Number of leading circuits in `path_circuits` already released by sequential rear clearance.
    pub released_up_to: usize,
    /// Furthest index in `path_circuits` that a train has reached so far.
    pub highest_occupied_idx: Option<usize>,
    /// True once the signal/block overlap lock has been released (e.g. train at stand at exit).
    pub overlap_released: bool,
}

/// Errors returned by Electronic Interlocking safety checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterlockingError {
    InvalidRoute(RouteId),
    InvalidAction(usize),
    InvalidSwitch(SwitchId),
    RouteAlreadyActive(RouteId),
    RouteNotActive(RouteId),
    RouteConflict {
        requested: RouteId,
        conflicting: RouteId,
    },
    CircuitOccupied(CircuitId),
    PointOccupied(SwitchId),
    PointLocked(SwitchId),
    SingleLineConflict(SingleLineSectionId),
    ApproachLocked(RouteId),
}

/// Deterministic Electronic Interlocking (EI) state machine.
#[derive(Debug, Clone, PartialEq)]
pub struct InterlockingState {
    pub signals: Vec<Signal>,
    pub aspects: Vec<Aspect>,
    pub routes: Vec<RouteDefinition>,
    /// Mapping from `SwitchId` index to its dedicated point track circuit.
    pub switch_circuits: Vec<CircuitId>,
    pub single_line_sections: Vec<SingleLineSection>,
    /// Active locked routes keyed deterministically by `RouteId`.
    pub active_routes: BTreeMap<RouteId, ActiveRouteState>,
    /// Precomputed index: circuit -> routes referencing it (path or overlap).
    pub circuit_to_routes: Vec<Vec<RouteId>>,
    /// Precomputed index: entry signal -> routes starting at that signal.
    pub signal_to_routes: Vec<Vec<RouteId>>,
    /// Precomputed index: route -> potentially conflicting neighbor routes (sharing circuit, switch, or entry signal).
    route_neighbors: Vec<Vec<RouteId>>,
    /// Precomputed indices of permissive (Distant / InnerDistant) signals.
    permissive_signals: Vec<usize>,
}

impl InterlockingState {
    pub fn new(
        signals: Vec<Signal>,
        routes: Vec<RouteDefinition>,
        switch_circuits: Vec<CircuitId>,
        single_line_sections: Vec<SingleLineSection>,
        graph: &TrackGraph,
    ) -> Result<Self, String> {
        // Validate signal (120 m) & block (180 m) overlap lengths against IRSEM / MACLS rules
        for route in &routes {
            let sig = signals
                .get(route.entry_signal.index())
                .ok_or_else(|| format!("route {} references invalid entry_signal", route.name))?;
            if route.exit_signal.is_some() {
                let ov_len: f64 = route
                    .signal_overlap_circuits
                    .iter()
                    .map(|c| graph.lengths[c.index()])
                    .sum();
                let req = sig.block_system.required_signal_overlap_m();
                if ov_len + 1e-6 < req {
                    return Err(format!(
                        "route {} signal overlap {:.1} m < required {:.1} m",
                        route.name, ov_len, req
                    ));
                }
            }
            let requires_block_overlap = !route.block_overlap_circuits.is_empty()
                || route.single_line_section.is_some()
                || matches!(sig.signal_type, crate::signals::SignalType::AdvancedStarter);
            if requires_block_overlap {
                let blk_len: f64 = route
                    .block_overlap_circuits
                    .iter()
                    .map(|c| graph.lengths[c.index()])
                    .sum();
                let req = sig.block_system.required_block_overlap_m();
                if blk_len + 1e-6 < req {
                    return Err(format!(
                        "route {} block overlap {:.1} m < required {:.1} m",
                        route.name, blk_len, req
                    ));
                }
            }
        }

        let aspects = signals
            .iter()
            .map(|s| {
                if s.signal_type.is_stop_signal() {
                    Aspect::Red
                } else {
                    Aspect::Yellow
                }
            })
            .collect();

        let mut circuit_to_routes = vec![Vec::new(); graph.num_circuits()];
        let mut signal_to_routes = vec![Vec::new(); signals.len()];
        for r in &routes {
            signal_to_routes[r.entry_signal.index()].push(r.id);
            for &c in r
                .path_circuits
                .iter()
                .chain(r.signal_overlap_circuits.iter())
                .chain(r.block_overlap_circuits.iter())
            {
                if c.index() < circuit_to_routes.len()
                    && !circuit_to_routes[c.index()].contains(&r.id)
                {
                    circuit_to_routes[c.index()].push(r.id);
                }
            }
        }
        let mut switch_to_routes = vec![Vec::new(); switch_circuits.len()];
        for r in &routes {
            for &(sw, _) in r.required_points.iter().chain(r.flank_points.iter()) {
                if sw.index() < switch_to_routes.len()
                    && !switch_to_routes[sw.index()].contains(&r.id)
                {
                    switch_to_routes[sw.index()].push(r.id);
                }
            }
        }
        let mut route_neighbors = vec![Vec::new(); routes.len()];
        for r in &routes {
            let nb = &mut route_neighbors[r.id.index()];
            for &orid in &signal_to_routes[r.entry_signal.index()] {
                if orid != r.id && !nb.contains(&orid) {
                    nb.push(orid);
                }
            }
            for &c in r
                .path_circuits
                .iter()
                .chain(r.signal_overlap_circuits.iter())
                .chain(r.block_overlap_circuits.iter())
            {
                if c.index() < circuit_to_routes.len() {
                    for &orid in &circuit_to_routes[c.index()] {
                        if orid != r.id && !nb.contains(&orid) {
                            nb.push(orid);
                        }
                    }
                }
            }
            for &(sw, _) in r.required_points.iter().chain(r.flank_points.iter()) {
                if sw.index() < switch_to_routes.len() {
                    for &orid in &switch_to_routes[sw.index()] {
                        if orid != r.id && !nb.contains(&orid) {
                            nb.push(orid);
                        }
                    }
                }
            }
        }

        let permissive_signals: Vec<usize> = signals
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.signal_type.is_stop_signal())
            .map(|(i, _)| i)
            .collect();

        let mut state = Self {
            signals,
            aspects,
            routes,
            switch_circuits,
            single_line_sections,
            active_routes: BTreeMap::new(),
            circuit_to_routes,
            signal_to_routes,
            route_neighbors,
            permissive_signals,
        };
        state.recompute_aspects(&HashSet::new());
        Ok(state)
    }

    #[inline]
    pub fn aspect(&self, id: SignalId) -> Aspect {
        self.aspects[id.index()]
    }

    #[inline]
    pub fn is_route_active(&self, id: RouteId) -> bool {
        self.active_routes.contains_key(&id)
    }

    /// Returns true if `active` currently holds a lock (required, flank, or overlap) on `sw`.
    pub fn is_switch_locked_by_route(&self, active: &ActiveRouteState, sw: SwitchId) -> bool {
        let def = &self.routes[active.route_id.index()];
        let point_tc = self.switch_circuits.get(sw.index()).copied();

        if def.required_points.iter().any(|&(s, _)| s == sw) {
            let released = match point_tc {
                Some(ptc) => def.path_circuits[..active.released_up_to].contains(&ptc),
                None => false,
            };
            if !released {
                return true;
            }
        }

        if !active.overlap_released {
            if def.flank_points.iter().any(|&(s, _)| s == sw) {
                return true;
            }
            if let Some(ptc) = point_tc {
                if def.signal_overlap_circuits.contains(&ptc)
                    || def.block_overlap_circuits.contains(&ptc)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Returns true if `sw` is currently locked (required, flank, or overlap) by any active route.
    pub fn is_switch_locked(&self, sw: SwitchId) -> bool {
        self.active_routes
            .values()
            .any(|active| self.is_switch_locked_by_route(active, sw))
    }

    /// Returns slices `(unreleased_path, signal_overlap, block_overlap)` for `active` with zero allocations.
    #[inline]
    fn locked_slices<'a>(
        &'a self,
        active: &ActiveRouteState,
    ) -> (&'a [CircuitId], &'a [CircuitId], &'a [CircuitId]) {
        let def = &self.routes[active.route_id.index()];
        let path = if active.released_up_to < def.path_circuits.len() {
            &def.path_circuits[active.released_up_to..]
        } else {
            &[]
        };
        if active.overlap_released {
            (path, &[], &[])
        } else {
            (path, &def.signal_overlap_circuits, &def.block_overlap_circuits)
        }
    }

    /// Pure check: can `sw` be thrown to `pos` right now?
    pub fn can_set_point(
        &self,
        sw: SwitchId,
        pos: PointPosition,
        graph: &TrackGraph,
        occupied: &HashSet<CircuitId>,
    ) -> Result<(), InterlockingError> {
        if sw.index() >= graph.switch_positions.len() || sw.index() >= self.switch_circuits.len() {
            return Err(InterlockingError::InvalidSwitch(sw));
        }
        let point_tc = self.switch_circuits[sw.index()];
        if occupied.contains(&point_tc) {
            return Err(InterlockingError::PointOccupied(sw));
        }
        if self.is_switch_locked(sw) {
            // Even if already in `pos`, explicitly reject throwing a locked switch
            let _ = pos;
            return Err(InterlockingError::PointLocked(sw));
        }
        Ok(())
    }

    /// Safely throws a switch if and only if its point track circuit is unoccupied and unlocked.
    pub fn set_point(
        &mut self,
        sw: SwitchId,
        pos: PointPosition,
        graph: &mut TrackGraph,
        occupied: &HashSet<CircuitId>,
    ) -> Result<(), InterlockingError> {
        self.can_set_point(sw, pos, graph, occupied)?;
        graph.set_switch(sw, pos);
        Ok(())
    }

    /// Pure check: can `route_id` be set right now? Shared 1-to-1 with `get_action_mask()`.
    pub fn can_set_route(
        &self,
        route_id: RouteId,
        graph: &TrackGraph,
        occupied: &HashSet<CircuitId>,
    ) -> Result<(), InterlockingError> {
        let def = self
            .routes
            .get(route_id.index())
            .ok_or(InterlockingError::InvalidRoute(route_id))?;

        if self.active_routes.contains_key(&route_id) {
            return Err(InterlockingError::RouteAlreadyActive(route_id));
        }

        // 1. Single-line block interlocking check (reject opposing Line Clear immediately)
        if let Some((sec_id, dir)) = def.single_line_section {
            let sec = &self.single_line_sections[sec_id.index()];
            match sec.lock_state {
                SingleLineLockState::Locked(locked_dir) if locked_dir != dir => {
                    return Err(InterlockingError::SingleLineConflict(sec_id));
                }
                SingleLineLockState::Unlocked => {
                    let ov = match dir {
                        TraversalDir::Forward => &sec.forward_block_overlap,
                        TraversalDir::Backward => &sec.backward_block_overlap,
                    };
                    for &cid in sec.circuits.iter().chain(ov.iter()) {
                        if occupied.contains(&cid) {
                            return Err(InterlockingError::SingleLineConflict(sec_id));
                        }
                    }
                }
                SingleLineLockState::Locked(_) => {}
            }
        }

        // 2. Check all path, signal overlap, and block overlap circuits are unoccupied
        for &cid in def
            .path_circuits
            .iter()
            .chain(def.signal_overlap_circuits.iter())
            .chain(def.block_overlap_circuits.iter())
        {
            if occupied.contains(&cid) {
                return Err(InterlockingError::CircuitOccupied(cid));
            }
        }

        // 3. Check no conflict with any active locked route (zero-allocation slice scans).
        //    End-to-end chained same-direction routes (A.exit_signal == Some(B.entry_signal))
        //    are permitted to share A's overlap beyond the boundary signal with B's path.
        let def_path = &def.path_circuits;
        let def_sig_ov = &def.signal_overlap_circuits;
        let def_blk_ov = &def.block_overlap_circuits;

        for &other_rid in &self.route_neighbors[route_id.index()] {
            let Some(active) = self.active_routes.get(&other_rid) else {
                continue;
            };
            let other = &self.routes[active.route_id.index()];
            // Two routes cannot simultaneously hold the same entry signal before the first
            // train has passed it and cleared its entry circuit.
            if other.entry_signal == def.entry_signal
                && (!active.signal_passed || active.released_up_to == 0)
            {
                return Err(InterlockingError::RouteConflict {
                    requested: route_id,
                    conflicting: active.route_id,
                });
            }

            let (other_path, other_sig_ov, other_blk_ov) = self.locked_slices(active);
            let def_feeds_other = def.exit_signal == Some(other.entry_signal);
            let other_feeds_def = other.exit_signal == Some(def.entry_signal);

            // Path-to-path is always a conflict
            if other_path.iter().any(|c| def_path.contains(c)) {
                return Err(InterlockingError::RouteConflict {
                    requested: route_id,
                    conflicting: active.route_id,
                });
            }
            // Overlap-to-overlap is always a conflict
            if other_sig_ov
                .iter()
                .chain(other_blk_ov.iter())
                .any(|c| def_sig_ov.contains(c) || def_blk_ov.contains(c))
            {
                return Err(InterlockingError::RouteConflict {
                    requested: route_id,
                    conflicting: active.route_id,
                });
            }
            // def's overlap vs other's path (allowed only if def feeds into other)
            if !def_feeds_other
                && other_path
                    .iter()
                    .any(|c| def_sig_ov.contains(c) || def_blk_ov.contains(c))
            {
                return Err(InterlockingError::RouteConflict {
                    requested: route_id,
                    conflicting: active.route_id,
                });
            }
            // other's overlap vs def's path (allowed only if other feeds into def)
            if !other_feeds_def
                && other_sig_ov
                    .iter()
                    .chain(other_blk_ov.iter())
                    .any(|c| def_path.contains(c))
            {
                return Err(InterlockingError::RouteConflict {
                    requested: route_id,
                    conflicting: active.route_id,
                });
            }

            // Incompatible required or flank point positions (only against switches still locked by `active`)
            for &(sw, req_pos) in def.required_points.iter().chain(def.flank_points.iter()) {
                for &(osw, opos) in other.required_points.iter().chain(other.flank_points.iter()) {
                    if sw == osw && req_pos != opos && self.is_switch_locked_by_route(active, sw) {
                        return Err(InterlockingError::RouteConflict {
                            requested: route_id,
                            conflicting: active.route_id,
                        });
                    }
                }
            }
        }

        // 4. Check every required_point and flank_point is either already in required position
        //    or unoccupied and unlocked so it can be thrown safely.
        for &(sw, req_pos) in def.required_points.iter().chain(def.flank_points.iter()) {
            if sw.index() >= graph.switch_positions.len()
                || sw.index() >= self.switch_circuits.len()
            {
                return Err(InterlockingError::InvalidSwitch(sw));
            }
            let cur_pos = graph.switch_position(sw);
            if cur_pos != req_pos {
                let point_tc = self.switch_circuits[sw.index()];
                if occupied.contains(&point_tc) {
                    return Err(InterlockingError::PointOccupied(sw));
                }
                if self.is_switch_locked(sw) {
                    return Err(InterlockingError::PointLocked(sw));
                }
            }
        }

        Ok(())
    }

    /// Sets and locks `route_id`, throwing required and flank points as needed,
    /// locking single-line sections, and recomputing MACLS signal aspects.
    pub fn set_route(
        &mut self,
        route_id: RouteId,
        graph: &mut TrackGraph,
        occupied: &HashSet<CircuitId>,
    ) -> Result<(), InterlockingError> {
        self.can_set_route(route_id, graph, occupied)?;

        let def = self.routes[route_id.index()].clone();

        // Throw required and flank points
        for &(sw, req_pos) in def.required_points.iter().chain(def.flank_points.iter()) {
            graph.set_switch(sw, req_pos);
        }

        // Lock single-line section if applicable
        if let Some((sec_id, dir)) = def.single_line_section {
            self.single_line_sections[sec_id.index()].lock_state =
                SingleLineLockState::Locked(dir);
        }

        self.active_routes.insert(
            route_id,
            ActiveRouteState {
                route_id,
                signal_passed: false,
                released_up_to: 0,
                highest_occupied_idx: None,
                overlap_released: false,
            },
        );

        self.recompute_aspects(occupied);
        Ok(())
    }

    /// Pure check: can `route_id` be cancelled right now (enforcing approach locking)?
    pub fn can_cancel_route(
        &self,
        route_id: RouteId,
        occupied: &HashSet<CircuitId>,
        trains: &[MultiBlockTrain],
    ) -> Result<(), InterlockingError> {
        let active = self
            .active_routes
            .get(&route_id)
            .ok_or(InterlockingError::RouteNotActive(route_id))?;

        if active.signal_passed {
            return Err(InterlockingError::ApproachLocked(route_id));
        }

        let def = &self.routes[route_id.index()];
        for app_tc in def
            .approach_circuit
            .into_iter()
            .chain(def.approach_locking_circuits.iter().copied())
        {
            if occupied.contains(&app_tc) {
                let moving_on_approach = trains
                    .iter()
                    .any(|t| t.speed() > 0.0 && t.occupied_circuits().contains(&app_tc));
                if moving_on_approach {
                    return Err(InterlockingError::ApproachLocked(route_id));
                }
            }
        }
        Ok(())
    }

    /// Cancels an active route if permitted by approach locking.
    pub fn cancel_route(
        &mut self,
        route_id: RouteId,
        occupied: &HashSet<CircuitId>,
        trains: &[MultiBlockTrain],
    ) -> Result<(), InterlockingError> {
        self.can_cancel_route(route_id, occupied, trains)?;
        self.active_routes.remove(&route_id);
        self.refresh_single_line_locks(occupied);
        self.recompute_aspects(occupied);
        Ok(())
    }

    /// Updates sequential sub-route release, signal auto-reversion, overlap release,
    /// single-line unlocking, and MACLS signal aspects after trains move.
    pub fn update_train_progress(
        &mut self,
        occupied: &HashSet<CircuitId>,
        trains: &[MultiBlockTrain],
    ) {
        let refs: Vec<&MultiBlockTrain> = trains.iter().collect();
        self.update_train_progress_refs(occupied, &refs);
    }

    /// Zero-clone variant of `update_train_progress` accepting borrowed train references.
    pub fn update_train_progress_refs(
        &mut self,
        occupied: &HashSet<CircuitId>,
        trains: &[&MultiBlockTrain],
    ) {
        let mut completed_routes = Vec::new();

        for (&route_id, active) in &mut self.active_routes {
            let def = &self.routes[route_id.index()];
            let n = def.path_circuits.len();
            if n == 0 {
                completed_routes.push(route_id);
                continue;
            }

            if occupied.contains(&def.path_circuits[0]) {
                active.signal_passed = true;
            }

            for (idx, &cid) in def.path_circuits.iter().enumerate() {
                if occupied.contains(&cid) {
                    active.signal_passed = true;
                    active.highest_occupied_idx = Some(match active.highest_occupied_idx {
                        Some(prev) => prev.max(idx),
                        None => idx,
                    });
                }
            }

            while active.released_up_to + 1 < n {
                let k = active.released_up_to;
                let reached_next = active.highest_occupied_idx.is_some_and(|hi| hi > k);
                if reached_next && !occupied.contains(&def.path_circuits[k]) {
                    active.released_up_to += 1;
                } else {
                    break;
                }
            }

            let last_cid = def.path_circuits[n - 1];
            let reached_last = active.highest_occupied_idx == Some(n - 1);
            let all_path_clear = def.path_circuits.iter().all(|c| !occupied.contains(c));
            if active.signal_passed && all_path_clear {
                active.released_up_to = n;
                active.overlap_released = true;
                completed_routes.push(route_id);
            } else if !active.overlap_released
                && (occupied.contains(&last_cid)
                    || (def.is_diverging && active.released_up_to >= 2 && !all_path_clear))
            {
                let standing_inside = trains
                    .iter()
                    .filter(|t| {
                        t.occupied_circuits()
                            .iter()
                            .any(|c| def.path_circuits[active.released_up_to..].contains(c))
                    })
                    .all(|t| t.speed() == 0.0);
                if standing_inside && (reached_last || def.is_diverging) {
                    active.overlap_released = true;
                }
            }
        }

        for rid in completed_routes {
            self.active_routes.remove(&rid);
        }

        self.refresh_single_line_locks(occupied);
        self.recompute_aspects(occupied);
    }

    /// Unlocks any single-line section that has no active routes and zero occupied circuits.
    fn refresh_single_line_locks(&mut self, occupied: &HashSet<CircuitId>) {
        for sec in &mut self.single_line_sections {
            if sec.lock_state == SingleLineLockState::Unlocked {
                continue;
            }
            let any_active_route = self.active_routes.keys().any(|rid| {
                self.routes[rid.index()]
                    .single_line_section
                    .is_some_and(|(sid, _)| sid == sec.id)
            });
            let any_occupied = sec.circuits.iter().any(|c| occupied.contains(c));
            if !any_active_route && !any_occupied {
                sec.lock_state = SingleLineLockState::Unlocked;
            }
        }
    }

    /// Deterministically recomputes all 4-aspect MACLS signal aspects to fixed point
    /// using only active unpassed routes + permissive signals (`O(|active_routes|)`).
    pub fn recompute_aspects(&mut self, occupied: &HashSet<CircuitId>) {
        self.aspects.fill(Aspect::Red);
        for &pi in &self.permissive_signals {
            self.aspects[pi] = Aspect::Yellow;
        }

        // Collect only unpassed active routes whose path + signal overlap are clear
        let mut clear_active: Vec<(usize, bool, Option<usize>)> =
            Vec::with_capacity(self.active_routes.len());
        for ar in self.active_routes.values() {
            if ar.signal_passed {
                continue;
            }
            let def = &self.routes[ar.route_id.index()];
            let path_or_ov_occupied = def
                .path_circuits
                .iter()
                .chain(def.signal_overlap_circuits.iter())
                .any(|c| occupied.contains(c));
            if !path_or_ov_occupied {
                clear_active.push((
                    def.entry_signal.index(),
                    def.is_diverging,
                    def.exit_signal.map(|e| e.index()),
                ));
            }
        }

        // Fixed-point cascade over only the clear active stop signals (typically 1-3 iterations)
        let max_iters = clear_active.len() + 1;
        for _ in 0..max_iters {
            let mut changed = false;
            for &(sig_idx, is_div, exit_idx) in &clear_active {
                let next_asp = exit_idx.map(|ei| self.aspects[ei]);
                let new_asp = cascade_stop_aspect(is_div, next_asp);
                if self.aspects[sig_idx] != new_asp {
                    self.aspects[sig_idx] = new_asp;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Cascade permissive (Distant / InnerDistant) signals
        for _ in 0..=self.permissive_signals.len() {
            let mut changed = false;
            for &pi in &self.permissive_signals {
                let next_asp = self.signals[pi]
                    .next_signal_straight
                    .map(|nid| self.aspects[nid.index()]);
                let new_asp = cascade_permissive_aspect(next_asp);
                if self.aspects[pi] != new_asp {
                    self.aspects[pi] = new_asp;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
}
