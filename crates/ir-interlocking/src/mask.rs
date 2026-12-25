use std::collections::HashSet;

use ir_core::{CircuitId, MultiBlockTrain, TrackGraph};

use crate::ei::{InterlockingError, InterlockingState, RouteId};

/// Discrete RL dispatcher action over the Electronic Interlocking state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DispatchAction {
    NoOp,
    SetRoute(RouteId),
    CancelRoute(RouteId),
}

impl InterlockingState {
    /// Returns the deterministic action table aligned 1-to-1 with `get_action_mask()`:
    /// - index 0: `NoOp`
    /// - for each route `r` in `0..routes.len()`:
    ///   - `1 + 2*r`: `SetRoute(RouteId(r))`
    ///   - `2 + 2*r`: `CancelRoute(RouteId(r))`
    pub fn action_table(&self) -> Vec<DispatchAction> {
        let mut actions = Vec::with_capacity(1 + 2 * self.routes.len());
        actions.push(DispatchAction::NoOp);
        for r in &self.routes {
            actions.push(DispatchAction::SetRoute(r.id));
            actions.push(DispatchAction::CancelRoute(r.id));
        }
        actions
    }

    /// Resolves `action_idx` into a `DispatchAction`.
    pub fn action_at(&self, action_idx: usize) -> Option<DispatchAction> {
        if action_idx == 0 {
            return Some(DispatchAction::NoOp);
        }
        let offset = action_idx - 1;
        let route_idx = offset / 2;
        if route_idx >= self.routes.len() {
            return None;
        }
        let rid = self.routes[route_idx].id;
        if offset.is_multiple_of(2) {
            Some(DispatchAction::SetRoute(rid))
        } else {
            Some(DispatchAction::CancelRoute(rid))
        }
    }

    /// Computes the exact boolean action mask aligned 1-to-1 with `action_table()`.
    /// Guarantees: `mask[i] == true` iff `apply_action(i, ...)` will return `Ok(())`.
    pub fn get_action_mask(
        &self,
        graph: &TrackGraph,
        occupied: &HashSet<CircuitId>,
        trains: &[MultiBlockTrain],
    ) -> Vec<bool> {
        let mut mask = Vec::with_capacity(1 + 2 * self.routes.len());
        mask.push(true); // NoOp is always legal
        for r in &self.routes {
            mask.push(self.can_set_route(r.id, graph, occupied).is_ok());
            mask.push(self.can_cancel_route(r.id, occupied, trains).is_ok());
        }
        mask
    }

    /// Applies `action_idx` with strict mask enforcement.
    /// Rejects any unmasked (`false`) or out-of-bounds action with `Err` and zero state mutation.
    pub fn apply_action(
        &mut self,
        action_idx: usize,
        graph: &mut TrackGraph,
        occupied: &HashSet<CircuitId>,
        trains: &[MultiBlockTrain],
    ) -> Result<(), InterlockingError> {
        let action = self
            .action_at(action_idx)
            .ok_or(InterlockingError::InvalidAction(action_idx))?;

        match action {
            DispatchAction::NoOp => Ok(()),
            DispatchAction::SetRoute(rid) => self.set_route(rid, graph, occupied),
            DispatchAction::CancelRoute(rid) => self.cancel_route(rid, occupied, trains),
        }
    }
}
