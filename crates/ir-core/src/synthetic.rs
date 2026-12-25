use crate::graph::{CircuitId, Direction, StationId, SwitchId, TrackGraph, TrackKind};

/// Handles for the Phase 0 hardcoded 20 km, 3-station synthetic double-line corridor,
/// with Phase-1-ready point track circuits (50 m) and MACLS overlap boundaries (120 m / 180 m).
#[derive(Debug, Clone)]
pub struct SyntheticCorridor {
    pub graph: TrackGraph,
    pub station_a: StationId,
    pub station_b: StationId,
    pub station_c: StationId,
    /// First circuit of the UP line (Station A -> Station B -> Station C).
    pub up_start: CircuitId,
    /// First circuit of the DOWN line (Station C -> Station B -> Station A).
    pub down_start: CircuitId,
    /// 180 m Home-to-facing-point approach circuit at Station B UP entry.
    pub station_b_up_home_approach: CircuitId,
    /// Dedicated 50 m facing-point track circuit (includes entry fouling mark) at Station B UP.
    pub station_b_up_entry_point_tc: CircuitId,
    /// Facing switch at Station B UP entry to divert into the overtaking loop.
    pub station_b_up_loop_switch: SwitchId,
    /// Track circuits forming Station B's UP overtaking loop Clear Standing Room (750 m,
    /// strictly excluding fouling marks at both entry and exit turnouts).
    pub station_b_up_loop_circuits: Vec<CircuitId>,
    /// Dedicated 50 m trailing-point track circuit (includes exit fouling mark) at Station B UP.
    pub station_b_up_exit_point_tc: CircuitId,
    /// Trailing switch at Station B UP exit merging loop back into main line.
    pub station_b_up_exit_switch: SwitchId,
    /// Dedicated 120 m MACLS signal overlap circuit beyond Station B UP exit points.
    pub station_b_up_signal_overlap_tc: CircuitId,
    /// Dedicated 60 m extension completing the 180 m MACLS block overlap beyond Station B UP exit.
    pub station_b_up_block_overlap_tc: CircuitId,
}

/// Builds the hardcoded Phase 0 synthetic corridor:
/// - 20 km double-line corridor (UP: 0 -> 20 km, DOWN: 20 -> 0 km)
/// - 3 stations:
///   - Station A: 0.0 km – 1.0 km
///   - Station B: 9.5 km – 10.53 km (with 1 overtaking loop on UP line):
///     - Home approach circuit: 180 m (IRSEM Home >= 180 m in rear of facing points)
///     - Facing point track circuit: 50 m (switch blades through entry fouling mark)
///     - UP Main & UP Loop Clear Standing Room (CSR): 750 m (3 x 250 m), strictly excluding
///       fouling marks at both turnouts (fits 597 m 24-LHB & 642 m 58-BOXN with >100 m margin)
///     - Trailing point track circuit: 50 m (exit fouling mark through trailing merge)
///     - MACLS signal overlap circuit: 120 m + block overlap extension: 60 m (= 180 m total)
///   - Station C: 19.0 km – 20.0 km
/// - Main line MPS: 160 km/h (44.444 m/s); Loop & turnout MPS: 30 km/h (8.333 m/s, 1-in-12 turnout).
pub fn build_three_station_corridor() -> SyntheticCorridor {
    let mut g = TrackGraph::new();
    let station_a = g.add_station("Station A");
    let station_b = g.add_station("Station B");
    let station_c = g.add_station("Station C");

    let main_mps = 160.0 / 3.6; // 160 km/h
    let loop_mps = 30.0 / 3.6; // 30 km/h (1-in-12 turnout)

    // --- UP LINE (0 m -> 20,000 m) ---
    // Station A: 0..1000 m (4 x 250 m)
    let mut up_circuits = Vec::new();
    for i in 0..4 {
        let c = g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            i as f64 * 250.0,
            Direction::Up,
            Some(station_a),
        );
        up_circuits.push(c);
    }

    // Block A -> B: 1000..9000 m (16 x 500 m = 8000 m) + 320 m + 180 m Home approach = 8500 m
    for i in 0..16 {
        let ch = 1000.0 + i as f64 * 500.0;
        let c = g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Up,
            None,
        );
        up_circuits.push(c);
    }
    let pre_home = g.add_circuit(
        320.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::Main,
        9000.0,
        Direction::Up,
        None,
    );
    up_circuits.push(pre_home);

    // 180 m Home-to-facing-point circuit (9320..9500 m)
    let station_b_up_home_approach = g.add_circuit(
        180.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        9320.0,
        Direction::Up,
        Some(station_b),
    );
    up_circuits.push(station_b_up_home_approach);

    // Dedicated 50 m facing-point track circuit (9500..9550 m, switch blades through fouling mark)
    let station_b_up_entry_point_tc = g.add_circuit(
        50.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::SwitchZone,
        9500.0,
        Direction::Up,
        Some(station_b),
    );
    up_circuits.push(station_b_up_entry_point_tc);

    for w in up_circuits.windows(2) {
        g.connect_normal(w[0], w[1]);
    }
    let up_start = up_circuits[0];

    // Station B UP Main: 9550..10300 m (3 x 250 m = 750 m CSR)
    let mut b_main = Vec::new();
    for i in 0..3 {
        let c = g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            9550.0 + i as f64 * 250.0,
            Direction::Up,
            Some(station_b),
        );
        b_main.push(c);
    }
    for w in b_main.windows(2) {
        g.connect_normal(w[0], w[1]);
    }

    // Station B UP Overtaking Loop CSR: 9550..10300 m (3 x 250 m = 750 m, strictly clear of
    // fouling marks which lie inside the 50 m entry/exit point track circuits).
    let mut b_loop = Vec::new();
    for i in 0..3 {
        let curve = if i == 0 || i == 2 { 2.0 } else { 0.0 };
        let c = g.add_circuit(
            250.0,
            0.0,
            curve,
            loop_mps,
            TrackKind::Loop,
            9550.0 + i as f64 * 250.0,
            Direction::Up,
            Some(station_b),
        );
        b_loop.push(c);
    }
    for w in b_loop.windows(2) {
        g.connect_normal(w[0], w[1]);
    }

    // Facing switch at Station B entry point track circuit
    let station_b_up_loop_switch =
        g.add_facing_switch(station_b_up_entry_point_tc, b_main[0], b_loop[0]);

    // Dedicated 50 m trailing-point track circuit (10300..10350 m, exit fouling mark + merge)
    let station_b_up_exit_point_tc = g.add_circuit(
        50.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::SwitchZone,
        10300.0,
        Direction::Up,
        Some(station_b),
    );
    let station_b_up_exit_switch = g.add_trailing_switch(
        *b_main.last().unwrap(),
        *b_loop.last().unwrap(),
        station_b_up_exit_point_tc,
    );

    // 120 m MACLS signal overlap circuit (10350..10470 m)
    let station_b_up_signal_overlap_tc = g.add_circuit(
        120.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        10350.0,
        Direction::Up,
        Some(station_b),
    );
    // 60 m block overlap extension (10470..10530 m -> 120 + 60 = 180 m MACLS block overlap)
    let station_b_up_block_overlap_tc = g.add_circuit(
        60.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        10470.0,
        Direction::Up,
        Some(station_b),
    );

    // Block B -> C: 470 m (10530..11000 m) + 16 x 500 m (11000..19000 m)
    let mut up_after_b = vec![
        station_b_up_exit_point_tc,
        station_b_up_signal_overlap_tc,
        station_b_up_block_overlap_tc,
    ];
    up_after_b.push(g.add_circuit(
        470.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::Main,
        10530.0,
        Direction::Up,
        None,
    ));
    for i in 0..16 {
        let ch = 11000.0 + i as f64 * 500.0;
        let c = g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Up,
            None,
        );
        up_after_b.push(c);
    }

    // Station C: 19000..20000 m (4 x 250 m)
    for i in 0..4 {
        let ch = 19000.0 + i as f64 * 250.0;
        let c = g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Up,
            Some(station_c),
        );
        up_after_b.push(c);
    }
    for w in up_after_b.windows(2) {
        g.connect_normal(w[0], w[1]);
    }

    // --- DOWN LINE (20,000 m -> 0 m) ---
    let mut down_circuits = Vec::new();
    // Station C: 20000..19000 m (4 x 250 m)
    for i in 0..4 {
        let ch = 20000.0 - i as f64 * 250.0;
        let c = g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Down,
            Some(station_c),
        );
        down_circuits.push(c);
    }
    // Block C -> B: 19000..10500 m (17 x 500 m)
    for i in 0..17 {
        let ch = 19000.0 - i as f64 * 500.0;
        let c = g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Down,
            None,
        );
        down_circuits.push(c);
    }
    // Station B DOWN Main: 10500..9500 m (4 x 250 m)
    for i in 0..4 {
        let ch = 10500.0 - i as f64 * 250.0;
        let c = g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Down,
            Some(station_b),
        );
        down_circuits.push(c);
    }
    // Block B -> A: 9500..1000 m (17 x 500 m)
    for i in 0..17 {
        let ch = 9500.0 - i as f64 * 500.0;
        let c = g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Down,
            None,
        );
        down_circuits.push(c);
    }
    // Station A DOWN Main: 1000..0 m (4 x 250 m)
    for i in 0..4 {
        let ch = 1000.0 - i as f64 * 250.0;
        let c = g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            ch,
            Direction::Down,
            Some(station_a),
        );
        down_circuits.push(c);
    }
    for w in down_circuits.windows(2) {
        g.connect_normal(w[0], w[1]);
    }
    let down_start = down_circuits[0];

    g.validate().expect("synthetic corridor must be valid");

    SyntheticCorridor {
        graph: g,
        station_a,
        station_b,
        station_c,
        up_start,
        down_start,
        station_b_up_home_approach,
        station_b_up_entry_point_tc,
        station_b_up_loop_switch,
        station_b_up_loop_circuits: b_loop,
        station_b_up_exit_point_tc,
        station_b_up_exit_switch,
        station_b_up_signal_overlap_tc,
        station_b_up_block_overlap_tc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{SwitchPosition, TraversalDir};

    #[test]
    fn corridor_lengths_and_station_b_granularity() {
        let mut corr = build_three_station_corridor();
        let up_main = corr.graph.trace_route(corr.up_start);
        let up_main_len: f64 = up_main.iter().map(|c| corr.graph.lengths[c.index()]).sum();
        assert!((up_main_len - 20_000.0).abs() < 1e-9);

        let down_main = corr.graph.trace_route(corr.down_start);
        let down_main_len: f64 = down_main
            .iter()
            .map(|c| corr.graph.lengths[c.index()])
            .sum();
        assert!((down_main_len - 20_000.0).abs() < 1e-9);

        // Verify Station B point track circuits (50 m) and MACLS overlaps (120 m / 180 m)
        assert!((corr.graph.lengths[corr.station_b_up_home_approach.index()] - 180.0).abs() < 1e-9);
        assert!(
            (corr.graph.lengths[corr.station_b_up_entry_point_tc.index()] - 50.0).abs() < 1e-9
        );
        assert!(
            (corr.graph.lengths[corr.station_b_up_exit_point_tc.index()] - 50.0).abs() < 1e-9
        );
        let sig_ov = corr.graph.lengths[corr.station_b_up_signal_overlap_tc.index()];
        let blk_ov = sig_ov + corr.graph.lengths[corr.station_b_up_block_overlap_tc.index()];
        assert!((sig_ov - 120.0).abs() < 1e-9);
        assert!((blk_ov - 180.0).abs() < 1e-9);

        // Verify Loop Clear Standing Room (750 m, strictly excluding entry & exit point/fouling TCs)
        let loop_csr: f64 = corr
            .station_b_up_loop_circuits
            .iter()
            .map(|c| corr.graph.lengths[c.index()])
            .sum();
        assert!((loop_csr - 750.0).abs() < 1e-9);

        // Divert into Station B overtaking loop (Forward) and trace Backward via trailing switch
        corr.graph
            .set_switch(corr.station_b_up_loop_switch, SwitchPosition::Reverse);
        corr.graph
            .set_switch(corr.station_b_up_exit_switch, SwitchPosition::Reverse);
        let up_loop = corr.graph.trace_route(corr.up_start);
        let up_loop_len: f64 = up_loop.iter().map(|c| corr.graph.lengths[c.index()]).sum();
        assert!((up_loop_len - 20_000.0).abs() < 1e-9);
        assert!(up_loop.contains(&corr.station_b_up_loop_circuits[1]));

        // Backward traversal from exit point TC follows trailing switch Reverse into loop!
        let backward_from_exit = corr
            .graph
            .trace_route_in_dir(corr.station_b_up_exit_point_tc, TraversalDir::Backward);
        assert!(backward_from_exit.contains(&corr.station_b_up_loop_circuits[2]));
        assert!(backward_from_exit.contains(&corr.station_b_up_entry_point_tc));
    }
}
