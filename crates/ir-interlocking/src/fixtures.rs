use ir_core::{
    build_three_station_corridor, CircuitId, Direction, SwitchId, SyntheticCorridor, TrackGraph,
    TrackKind, TraversalDir,
};

use crate::ei::{
    InterlockingState, PointPosition, RouteDefinition, RouteId, SingleLineLockState,
    SingleLineSection, SingleLineSectionId,
};
use crate::signals::{BlockSystem, Signal, SignalId, SignalType};

/// Fixture 1: Existing 20 km double-line corridor + Station B UP overtaking loop with full MACLS.
#[derive(Debug, Clone)]
pub struct SignalledCorridorFixture {
    pub corridor: SyntheticCorridor,
    pub ei: InterlockingState,
    pub sig_a_starter: SignalId,
    pub sig_b_distant: SignalId,
    pub sig_b_home: SignalId,
    pub sig_b_main_starter: SignalId,
    pub sig_b_loop_starter: SignalId,
    pub sig_b_adv_starter: SignalId,
    pub sig_c_home: SignalId,
    pub route_a_to_b_home: RouteId,
    pub route_b_main_in: RouteId,
    pub route_b_loop_in: RouteId,
    pub route_b_main_out: RouteId,
    pub route_b_loop_out: RouteId,
    pub route_b_adv_to_c: RouteId,
    pub route_c_main_in: RouteId,
}

/// Builds Fixture 1 on top of Phase 0's `build_three_station_corridor()`.
pub fn build_signalled_corridor() -> SignalledCorridorFixture {
    let corridor = build_three_station_corridor();
    let up_main = corridor.graph.trace_route(corridor.up_start);

    // Locate key circuits on UP Main
    let home_app_idx = up_main
        .iter()
        .position(|&c| c == corridor.station_b_up_home_approach)
        .unwrap();
    let entry_pt_idx = up_main
        .iter()
        .position(|&c| c == corridor.station_b_up_entry_point_tc)
        .unwrap();
    let exit_pt_idx = up_main
        .iter()
        .position(|&c| c == corridor.station_b_up_exit_point_tc)
        .unwrap();
    let blk_ov_idx = up_main
        .iter()
        .position(|&c| c == corridor.station_b_up_block_overlap_tc)
        .unwrap();
    let c_home_idx = up_main.len() - 4; // Station C starts at last 4 x 250 m circuits

    let b_main_circuits = up_main[entry_pt_idx + 1..exit_pt_idx].to_vec();
    let b_loop_circuits = corridor.station_b_up_loop_circuits.clone();

    let sig_a_starter = SignalId(0);
    let sig_b_distant = SignalId(1);
    let sig_b_home = SignalId(2);
    let sig_b_main_starter = SignalId(3);
    let sig_b_loop_starter = SignalId(4);
    let sig_b_adv_starter = SignalId(5);
    let sig_c_home = SignalId(6);

    let signals = vec![
        Signal {
            id: sig_a_starter,
            name: "Station A UP Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: up_main[4], // 1000 m
            offset_m: 0.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: Some(sig_b_home),
        },
        Signal {
            id: sig_b_distant,
            name: "Station B UP Distant".to_string(),
            signal_type: SignalType::Distant,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: up_main[home_app_idx - 3], // 8000..8500 m -> +320 m = 8320 m (1000 m before 9320 m Home)
            offset_m: 320.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: Some(sig_b_home),
        },
        Signal {
            id: sig_b_home,
            name: "Station B UP Home".to_string(),
            signal_type: SignalType::Home,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: corridor.station_b_up_home_approach, // 9320 m
            offset_m: 0.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: true,
            next_signal_straight: Some(sig_b_main_starter),
        },
        Signal {
            id: sig_b_main_starter,
            name: "Station B UP Main Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: *b_main_circuits.last().unwrap(), // end of main CSR (10300 m)
            offset_m: 250.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: Some(sig_b_adv_starter),
        },
        Signal {
            id: sig_b_loop_starter,
            name: "Station B UP Loop Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: *b_loop_circuits.last().unwrap(), // end of loop CSR (10300 m)
            offset_m: 250.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: true,
            next_signal_straight: Some(sig_b_adv_starter),
        },
        Signal {
            id: sig_b_adv_starter,
            name: "Station B UP Advanced Starter".to_string(),
            signal_type: SignalType::AdvancedStarter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: up_main[blk_ov_idx + 1], // 10530 m
            offset_m: 0.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: Some(sig_c_home),
        },
        Signal {
            id: sig_c_home,
            name: "Station C UP Home".to_string(),
            signal_type: SignalType::Home,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: up_main[c_home_idx], // 19000 m
            offset_m: 0.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: None,
        },
    ];

    let route_a_to_b_home = RouteId(0);
    let route_b_main_in = RouteId(1);
    let route_b_loop_in = RouteId(2);
    let route_b_main_out = RouteId(3);
    let route_b_loop_out = RouteId(4);
    let route_b_adv_to_c = RouteId(5);
    let route_c_main_in = RouteId(6);

    let mut b_main_in_path = vec![
        corridor.station_b_up_home_approach,
        corridor.station_b_up_entry_point_tc,
    ];
    b_main_in_path.extend_from_slice(&b_main_circuits);

    let mut b_loop_in_path = vec![
        corridor.station_b_up_home_approach,
        corridor.station_b_up_entry_point_tc,
    ];
    b_loop_in_path.extend_from_slice(&b_loop_circuits);

    let routes = vec![
        RouteDefinition {
            id: route_a_to_b_home,
            name: "UP A-Starter -> B-Home".to_string(),
            entry_signal: sig_a_starter,
            exit_signal: Some(sig_b_home),
            approach_circuit: Some(up_main[3]),
            approach_locking_circuits: up_main[0..=3].to_vec(),
            path_circuits: up_main[4..home_app_idx].to_vec(),
            signal_overlap_circuits: vec![corridor.station_b_up_home_approach], // 180 m >= 120 m
            block_overlap_circuits: vec![corridor.station_b_up_home_approach],  // 180 m >= 180 m
            required_points: vec![],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_b_main_in,
            name: "UP B-Home -> B-Main-Starter".to_string(),
            entry_signal: sig_b_home,
            exit_signal: Some(sig_b_main_starter),
            approach_circuit: Some(up_main[home_app_idx - 1]),
            approach_locking_circuits: up_main[home_app_idx - 3..home_app_idx].to_vec(), // 1,320 m Distant-to-Home berth
            path_circuits: b_main_in_path,
            signal_overlap_circuits: vec![
                corridor.station_b_up_exit_point_tc,
                corridor.station_b_up_signal_overlap_tc,
            ], // 50 + 120 = 170 m >= 120 m
            block_overlap_circuits: vec![],
            required_points: vec![(corridor.station_b_up_loop_switch, PointPosition::Normal)],
            // Lock exit point Normal while Main entry signal overlap (exit_point_tc + 120 m) is active
            flank_points: vec![(corridor.station_b_up_exit_switch, PointPosition::Normal)],
            is_diverging: false,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_b_loop_in,
            name: "UP B-Home -> B-Loop-Starter".to_string(),
            entry_signal: sig_b_home,
            exit_signal: Some(sig_b_loop_starter),
            approach_circuit: Some(up_main[home_app_idx - 1]),
            approach_locking_circuits: up_main[home_app_idx - 3..home_app_idx].to_vec(), // 1,320 m Distant-to-Home berth
            path_circuits: b_loop_in_path,
            signal_overlap_circuits: vec![
                corridor.station_b_up_exit_point_tc,
                corridor.station_b_up_signal_overlap_tc,
            ], // 170 m >= 120 m
            block_overlap_circuits: vec![],
            required_points: vec![(corridor.station_b_up_loop_switch, PointPosition::Reverse)],
            // Lock exit point Reverse while Loop entry signal overlap is active (released at standstill)
            flank_points: vec![(corridor.station_b_up_exit_switch, PointPosition::Reverse)],
            is_diverging: true,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_b_main_out,
            name: "UP B-Main-Starter -> B-Adv-Starter".to_string(),
            entry_signal: sig_b_main_starter,
            exit_signal: Some(sig_b_adv_starter),
            approach_circuit: Some(*b_main_circuits.last().unwrap()),
            approach_locking_circuits: {
                let mut v = vec![
                    corridor.station_b_up_home_approach,
                    corridor.station_b_up_entry_point_tc,
                ];
                v.extend_from_slice(&b_main_circuits);
                v
            },
            path_circuits: vec![
                corridor.station_b_up_exit_point_tc,
                corridor.station_b_up_signal_overlap_tc,
                corridor.station_b_up_block_overlap_tc,
            ],
            signal_overlap_circuits: vec![up_main[blk_ov_idx + 1]], // 470 m >= 120 m
            block_overlap_circuits: vec![up_main[blk_ov_idx + 1]],  // 470 m >= 180 m
            required_points: vec![(corridor.station_b_up_exit_switch, PointPosition::Normal)],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_b_loop_out,
            name: "UP B-Loop-Starter -> B-Adv-Starter".to_string(),
            entry_signal: sig_b_loop_starter,
            exit_signal: Some(sig_b_adv_starter),
            approach_circuit: Some(*b_loop_circuits.last().unwrap()),
            approach_locking_circuits: b_loop_circuits.clone(),
            path_circuits: vec![
                corridor.station_b_up_exit_point_tc,
                corridor.station_b_up_signal_overlap_tc,
                corridor.station_b_up_block_overlap_tc,
            ],
            signal_overlap_circuits: vec![up_main[blk_ov_idx + 1]],
            block_overlap_circuits: vec![up_main[blk_ov_idx + 1]],
            required_points: vec![(corridor.station_b_up_exit_switch, PointPosition::Reverse)],
            flank_points: vec![],
            is_diverging: true,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_b_adv_to_c,
            name: "UP B-Adv-Starter -> C-Home".to_string(),
            entry_signal: sig_b_adv_starter,
            exit_signal: Some(sig_c_home),
            approach_circuit: Some(corridor.station_b_up_block_overlap_tc),
            approach_locking_circuits: {
                let mut v = b_main_circuits.clone();
                v.extend_from_slice(&b_loop_circuits);
                v.extend([
                    corridor.station_b_up_exit_point_tc,
                    corridor.station_b_up_signal_overlap_tc,
                    corridor.station_b_up_block_overlap_tc,
                ]);
                v
            },
            path_circuits: up_main[blk_ov_idx + 1..c_home_idx].to_vec(),
            signal_overlap_circuits: vec![up_main[c_home_idx]], // 250 m >= 120 m
            block_overlap_circuits: vec![up_main[c_home_idx]],  // 250 m >= 180 m
            required_points: vec![],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_c_main_in,
            name: "UP C-Home -> Station C".to_string(),
            entry_signal: sig_c_home,
            exit_signal: None,
            approach_circuit: Some(up_main[c_home_idx - 1]),
            approach_locking_circuits: up_main[c_home_idx - 3..c_home_idx].to_vec(),
            path_circuits: up_main[c_home_idx..].to_vec(),
            signal_overlap_circuits: vec![],
            block_overlap_circuits: vec![],
            required_points: vec![],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: None,
        },
    ];

    // SwitchId 0 -> entry point TC, SwitchId 1 -> exit point TC
    let switch_circuits = vec![
        corridor.station_b_up_entry_point_tc,
        corridor.station_b_up_exit_point_tc,
    ];

    let ei = InterlockingState::new(signals, routes, switch_circuits, vec![], &corridor.graph)
        .expect("corridor interlocking must be valid");

    SignalledCorridorFixture {
        corridor,
        ei,
        sig_a_starter,
        sig_b_distant,
        sig_b_home,
        sig_b_main_starter,
        sig_b_loop_starter,
        sig_b_adv_starter,
        sig_c_home,
        route_a_to_b_home,
        route_b_main_in,
        route_b_loop_in,
        route_b_main_out,
        route_b_loop_out,
        route_b_adv_to_c,
        route_c_main_in,
    }
}

/// Fixture 2: Bidirectional single-line crossing station (`single_line_crossing`).
#[derive(Debug, Clone)]
pub struct SingleLineCrossingFixture {
    pub graph: TrackGraph,
    pub ei: InterlockingState,
    pub west_start: CircuitId,
    pub east_start: CircuitId,
    pub sw_west: SwitchId,
    pub sw_east: SwitchId,
    pub west_point_tc: CircuitId,
    pub east_point_tc: CircuitId,
    pub main_circuits: Vec<CircuitId>,
    pub loop_circuits: Vec<CircuitId>,
    pub west_section: SingleLineSectionId,
    pub east_section: SingleLineSectionId,
    // UP (Forward: West -> East) routes
    pub route_up_west_block: RouteId,
    pub route_up_x_main_in: RouteId,
    pub route_up_x_loop_in: RouteId,
    pub route_up_x_main_out: RouteId,
    pub route_up_x_loop_out: RouteId,
    // DOWN (Backward: East -> West) routes
    pub route_dn_east_block: RouteId,
    pub route_dn_x_main_in: RouteId,
    pub route_dn_x_loop_in: RouteId,
    pub route_dn_x_main_out: RouteId,
    pub route_dn_x_loop_out: RouteId,
}

/// Builds Fixture 2:
/// West Staging (1 km) -> West Single Line (5 km) -> Crossing Station X (50 m point TCs,
/// 750 m Main + 750 m Loop CSR, 120 m + 60 m overlaps both ends) -> East Single Line (5 km) -> East Staging (1 km).
pub fn build_single_line_crossing() -> SingleLineCrossingFixture {
    let mut g = TrackGraph::new();
    let st_w = g.add_station("West Portal");
    let st_x = g.add_station("Crossing Station X");
    let st_e = g.add_station("East Portal");

    let main_mps = 130.0 / 3.6;
    let loop_mps = 30.0 / 3.6;

    // West staging (2 x 500 m = 1000 m)
    let mut west_chain = Vec::new();
    for i in 0..2 {
        west_chain.push(g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            i as f64 * 500.0,
            Direction::Bidirectional,
            Some(st_w),
        ));
    }

    // West Single-Line Section: 10 x 500 m = 5000 m (1000..6000 m)
    let mut west_sl_circuits = Vec::new();
    for i in 0..10 {
        let c = g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            1000.0 + i as f64 * 500.0,
            Direction::Bidirectional,
            None,
        );
        west_sl_circuits.push(c);
        west_chain.push(c);
    }

    // Station X West overlap: 60 m + 120 m (= 180 m)
    let x_w_blk_ov = g.add_circuit(
        60.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        6000.0,
        Direction::Bidirectional,
        Some(st_x),
    );
    let x_w_sig_ov = g.add_circuit(
        120.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        6060.0,
        Direction::Bidirectional,
        Some(st_x),
    );
    let west_point_tc = g.add_circuit(
        50.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::SwitchZone,
        6180.0,
        Direction::Bidirectional,
        Some(st_x),
    );
    west_chain.extend([x_w_blk_ov, x_w_sig_ov, west_point_tc]);
    for w in west_chain.windows(2) {
        g.connect_normal(w[0], w[1]);
    }
    let west_start = west_chain[0];

    // Station X Main (3 x 250 m = 750 m CSR)
    let mut main_circuits = Vec::new();
    for i in 0..3 {
        main_circuits.push(g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            6230.0 + i as f64 * 250.0,
            Direction::Bidirectional,
            Some(st_x),
        ));
    }
    for w in main_circuits.windows(2) {
        g.connect_normal(w[0], w[1]);
    }

    // Station X Loop (3 x 250 m = 750 m CSR)
    let mut loop_circuits = Vec::new();
    for i in 0..3 {
        let curve = if i == 0 || i == 2 { 2.0 } else { 0.0 };
        loop_circuits.push(g.add_circuit(
            250.0,
            0.0,
            curve,
            loop_mps,
            TrackKind::Loop,
            6230.0 + i as f64 * 250.0,
            Direction::Bidirectional,
            Some(st_x),
        ));
    }
    for w in loop_circuits.windows(2) {
        g.connect_normal(w[0], w[1]);
    }

    let sw_west = g.add_facing_switch(west_point_tc, main_circuits[0], loop_circuits[0]);

    // Station X East point TC (50 m) + East overlap (120 m + 60 m = 180 m)
    let east_point_tc = g.add_circuit(
        50.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::SwitchZone,
        6980.0,
        Direction::Bidirectional,
        Some(st_x),
    );
    let sw_east = g.add_trailing_switch(
        *main_circuits.last().unwrap(),
        *loop_circuits.last().unwrap(),
        east_point_tc,
    );

    let x_e_sig_ov = g.add_circuit(
        120.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        7030.0,
        Direction::Bidirectional,
        Some(st_x),
    );
    let x_e_blk_ov = g.add_circuit(
        60.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        7150.0,
        Direction::Bidirectional,
        Some(st_x),
    );

    // East Single-Line Section: 10 x 500 m = 5000 m
    let mut east_chain = vec![east_point_tc, x_e_sig_ov, x_e_blk_ov];
    let mut east_sl_circuits = Vec::new();
    for i in 0..10 {
        let c = g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            7210.0 + i as f64 * 500.0,
            Direction::Bidirectional,
            None,
        );
        east_sl_circuits.push(c);
        east_chain.push(c);
    }

    // East staging (2 x 500 m = 1000 m)
    for i in 0..2 {
        east_chain.push(g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            12210.0 + i as f64 * 500.0,
            Direction::Bidirectional,
            Some(st_e),
        ));
    }
    for w in east_chain.windows(2) {
        g.connect_normal(w[0], w[1]);
    }
    let east_start = *east_chain.last().unwrap();

    g.validate().expect("single line crossing graph valid");

    // Signals
    let sig_up_w_adv = SignalId(0);
    let sig_up_x_home = SignalId(1);
    let sig_up_x_main_st = SignalId(2);
    let sig_up_x_loop_st = SignalId(3);

    let sig_dn_e_adv = SignalId(4);
    let sig_dn_x_home = SignalId(5);
    let sig_dn_x_main_st = SignalId(6);
    let sig_dn_x_loop_st = SignalId(7);

    let signals = vec![
        // UP (Forward)
        Signal {
            id: sig_up_w_adv,
            name: "UP West Adv Starter".to_string(),
            signal_type: SignalType::AdvancedStarter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: west_sl_circuits[0],
            offset_m: 0.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: Some(sig_up_x_home),
        },
        Signal {
            id: sig_up_x_home,
            name: "UP X Home".to_string(),
            signal_type: SignalType::Home,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: x_w_blk_ov,
            offset_m: 0.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: true,
            next_signal_straight: Some(sig_up_x_main_st),
        },
        Signal {
            id: sig_up_x_main_st,
            name: "UP X Main Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: *main_circuits.last().unwrap(),
            offset_m: 250.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: None,
        },
        Signal {
            id: sig_up_x_loop_st,
            name: "UP X Loop Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: *loop_circuits.last().unwrap(),
            offset_m: 250.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: true,
            next_signal_straight: None,
        },
        // DOWN (Backward)
        Signal {
            id: sig_dn_e_adv,
            name: "DN East Adv Starter".to_string(),
            signal_type: SignalType::AdvancedStarter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: *east_sl_circuits.last().unwrap(),
            offset_m: 0.0,
            dir: TraversalDir::Backward,
            is_diverging_capable: false,
            next_signal_straight: Some(sig_dn_x_home),
        },
        Signal {
            id: sig_dn_x_home,
            name: "DN X Home".to_string(),
            signal_type: SignalType::Home,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: x_e_blk_ov,
            offset_m: 0.0,
            dir: TraversalDir::Backward,
            is_diverging_capable: true,
            next_signal_straight: Some(sig_dn_x_main_st),
        },
        Signal {
            id: sig_dn_x_main_st,
            name: "DN X Main Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: main_circuits[0],
            offset_m: 250.0,
            dir: TraversalDir::Backward,
            is_diverging_capable: false,
            next_signal_straight: None,
        },
        Signal {
            id: sig_dn_x_loop_st,
            name: "DN X Loop Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: loop_circuits[0],
            offset_m: 250.0,
            dir: TraversalDir::Backward,
            is_diverging_capable: true,
            next_signal_straight: None,
        },
    ];

    let west_section = SingleLineSectionId(0);
    let east_section = SingleLineSectionId(1);

    let single_line_sections = vec![
        SingleLineSection {
            id: west_section,
            name: "West Single Line".to_string(),
            circuits: west_sl_circuits.clone(),
            forward_block_overlap: vec![x_w_blk_ov, x_w_sig_ov],
            backward_block_overlap: vec![west_chain[1]],
            lock_state: SingleLineLockState::Unlocked,
        },
        SingleLineSection {
            id: east_section,
            name: "East Single Line".to_string(),
            circuits: east_sl_circuits.clone(),
            forward_block_overlap: vec![east_chain[east_chain.len() - 2]],
            backward_block_overlap: vec![x_e_blk_ov, x_e_sig_ov],
            lock_state: SingleLineLockState::Unlocked,
        },
    ];

    // Helper path vectors
    let mut up_main_in_path = vec![x_w_blk_ov, x_w_sig_ov, west_point_tc];
    up_main_in_path.extend_from_slice(&main_circuits);

    let mut up_loop_in_path = vec![x_w_blk_ov, x_w_sig_ov, west_point_tc];
    up_loop_in_path.extend_from_slice(&loop_circuits);

    let mut up_out_path = vec![east_point_tc, x_e_sig_ov, x_e_blk_ov];
    up_out_path.extend_from_slice(&east_sl_circuits);

    let mut dn_east_block_path = east_sl_circuits.clone();
    dn_east_block_path.reverse();

    let mut dn_main_in_path = vec![x_e_blk_ov, x_e_sig_ov, east_point_tc];
    let mut main_rev = main_circuits.clone();
    main_rev.reverse();
    dn_main_in_path.extend_from_slice(&main_rev);

    let mut dn_loop_in_path = vec![x_e_blk_ov, x_e_sig_ov, east_point_tc];
    let mut loop_rev = loop_circuits.clone();
    loop_rev.reverse();
    dn_loop_in_path.extend_from_slice(&loop_rev);

    let mut dn_out_path = vec![west_point_tc, x_w_sig_ov, x_w_blk_ov];
    let mut west_sl_rev = west_sl_circuits.clone();
    west_sl_rev.reverse();
    dn_out_path.extend_from_slice(&west_sl_rev);

    let route_up_west_block = RouteId(0);
    let route_up_x_main_in = RouteId(1);
    let route_up_x_loop_in = RouteId(2);
    let route_up_x_main_out = RouteId(3);
    let route_up_x_loop_out = RouteId(4);
    let route_dn_east_block = RouteId(5);
    let route_dn_x_main_in = RouteId(6);
    let route_dn_x_loop_in = RouteId(7);
    let route_dn_x_main_out = RouteId(8);
    let route_dn_x_loop_out = RouteId(9);

    let routes = vec![
        RouteDefinition {
            id: route_up_west_block,
            name: "UP West-SL -> X-Home".to_string(),
            entry_signal: sig_up_w_adv,
            exit_signal: Some(sig_up_x_home),
            approach_circuit: Some(west_chain[1]),
            approach_locking_circuits: west_chain[0..=1].to_vec(),
            path_circuits: west_sl_circuits.clone(),
            signal_overlap_circuits: vec![x_w_blk_ov, x_w_sig_ov],
            block_overlap_circuits: vec![x_w_blk_ov, x_w_sig_ov],
            required_points: vec![],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: Some((west_section, TraversalDir::Forward)),
        },
        RouteDefinition {
            id: route_up_x_main_in,
            name: "UP X-Home -> X-Main".to_string(),
            entry_signal: sig_up_x_home,
            exit_signal: Some(sig_up_x_main_st),
            approach_circuit: Some(*west_sl_circuits.last().unwrap()),
            approach_locking_circuits: west_sl_circuits[west_sl_circuits.len() - 3..].to_vec(), // 1,500 m approach berth
            path_circuits: up_main_in_path,
            signal_overlap_circuits: vec![east_point_tc, x_e_sig_ov],
            block_overlap_circuits: vec![],
            required_points: vec![(sw_west, PointPosition::Normal)],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_up_x_loop_in,
            name: "UP X-Home -> X-Loop".to_string(),
            entry_signal: sig_up_x_home,
            exit_signal: Some(sig_up_x_loop_st),
            approach_circuit: Some(*west_sl_circuits.last().unwrap()),
            approach_locking_circuits: west_sl_circuits[west_sl_circuits.len() - 3..].to_vec(), // 1,500 m approach berth
            path_circuits: up_loop_in_path,
            signal_overlap_circuits: vec![east_point_tc, x_e_sig_ov],
            block_overlap_circuits: vec![],
            required_points: vec![(sw_west, PointPosition::Reverse)],
            flank_points: vec![],
            is_diverging: true,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_up_x_main_out,
            name: "UP X-Main -> East-SL".to_string(),
            entry_signal: sig_up_x_main_st,
            exit_signal: None,
            approach_circuit: Some(*main_circuits.last().unwrap()),
            approach_locking_circuits: main_circuits.clone(),
            path_circuits: up_out_path.clone(),
            signal_overlap_circuits: vec![east_chain[east_chain.len() - 2]],
            block_overlap_circuits: vec![east_chain[east_chain.len() - 2]],
            required_points: vec![(sw_east, PointPosition::Normal)],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: Some((east_section, TraversalDir::Forward)),
        },
        RouteDefinition {
            id: route_up_x_loop_out,
            name: "UP X-Loop -> East-SL".to_string(),
            entry_signal: sig_up_x_loop_st,
            exit_signal: None,
            approach_circuit: Some(*loop_circuits.last().unwrap()),
            approach_locking_circuits: loop_circuits.clone(),
            path_circuits: up_out_path,
            signal_overlap_circuits: vec![east_chain[east_chain.len() - 2]],
            block_overlap_circuits: vec![east_chain[east_chain.len() - 2]],
            required_points: vec![(sw_east, PointPosition::Reverse)],
            flank_points: vec![],
            is_diverging: true,
            single_line_section: Some((east_section, TraversalDir::Forward)),
        },
        // DOWN (Backward)
        RouteDefinition {
            id: route_dn_east_block,
            name: "DN East-SL -> X-Home".to_string(),
            entry_signal: sig_dn_e_adv,
            exit_signal: Some(sig_dn_x_home),
            approach_circuit: Some(east_chain[east_chain.len() - 2]),
            approach_locking_circuits: east_chain[east_chain.len() - 2..].to_vec(),
            path_circuits: dn_east_block_path,
            signal_overlap_circuits: vec![x_e_blk_ov, x_e_sig_ov],
            block_overlap_circuits: vec![x_e_blk_ov, x_e_sig_ov],
            required_points: vec![],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: Some((east_section, TraversalDir::Backward)),
        },
        RouteDefinition {
            id: route_dn_x_main_in,
            name: "DN X-Home -> X-Main".to_string(),
            entry_signal: sig_dn_x_home,
            exit_signal: Some(sig_dn_x_main_st),
            approach_circuit: Some(east_sl_circuits[0]),
            approach_locking_circuits: east_sl_circuits[0..3].to_vec(), // 1,500 m approach berth
            path_circuits: dn_main_in_path,
            signal_overlap_circuits: vec![west_point_tc, x_w_sig_ov],
            block_overlap_circuits: vec![],
            required_points: vec![(sw_east, PointPosition::Normal)],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_dn_x_loop_in,
            name: "DN X-Home -> X-Loop".to_string(),
            entry_signal: sig_dn_x_home,
            exit_signal: Some(sig_dn_x_loop_st),
            approach_circuit: Some(east_sl_circuits[0]),
            approach_locking_circuits: east_sl_circuits[0..3].to_vec(), // 1,500 m approach berth
            path_circuits: dn_loop_in_path,
            signal_overlap_circuits: vec![west_point_tc, x_w_sig_ov],
            block_overlap_circuits: vec![],
            required_points: vec![(sw_east, PointPosition::Reverse)],
            flank_points: vec![],
            is_diverging: true,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_dn_x_main_out,
            name: "DN X-Main -> West-SL".to_string(),
            entry_signal: sig_dn_x_main_st,
            exit_signal: None,
            approach_circuit: Some(main_circuits[0]),
            approach_locking_circuits: main_circuits.clone(),
            path_circuits: dn_out_path.clone(),
            signal_overlap_circuits: vec![west_chain[1]],
            block_overlap_circuits: vec![west_chain[1]],
            required_points: vec![(sw_west, PointPosition::Normal)],
            flank_points: vec![],
            is_diverging: false,
            single_line_section: Some((west_section, TraversalDir::Backward)),
        },
        RouteDefinition {
            id: route_dn_x_loop_out,
            name: "DN X-Loop -> West-SL".to_string(),
            entry_signal: sig_dn_x_loop_st,
            exit_signal: None,
            approach_circuit: Some(loop_circuits[0]),
            approach_locking_circuits: loop_circuits.clone(),
            path_circuits: dn_out_path,
            signal_overlap_circuits: vec![west_chain[1]],
            block_overlap_circuits: vec![west_chain[1]],
            required_points: vec![(sw_west, PointPosition::Reverse)],
            flank_points: vec![],
            is_diverging: true,
            single_line_section: Some((west_section, TraversalDir::Backward)),
        },
    ];

    let switch_circuits = vec![west_point_tc, east_point_tc];
    let ei = InterlockingState::new(
        signals,
        routes,
        switch_circuits,
        single_line_sections,
        &g,
    )
    .expect("single line crossing interlocking valid");

    SingleLineCrossingFixture {
        graph: g,
        ei,
        west_start,
        east_start,
        sw_west,
        sw_east,
        west_point_tc,
        east_point_tc,
        main_circuits,
        loop_circuits,
        west_section,
        east_section,
        route_up_west_block,
        route_up_x_main_in,
        route_up_x_loop_in,
        route_up_x_main_out,
        route_up_x_loop_out,
        route_dn_east_block,
        route_dn_x_main_in,
        route_dn_x_loop_in,
        route_dn_x_main_out,
        route_dn_x_loop_out,
    }
}

/// Fixture 3: Diverging double-line junction with flank-protection trap/crossover switch.
#[derive(Debug, Clone)]
pub struct DivergingJunctionFixture {
    pub graph: TrackGraph,
    pub ei: InterlockingState,
    pub trunk_start: CircuitId,
    pub approach_tc: CircuitId,
    pub junction_point_tc: CircuitId,
    pub flank_point_tc: CircuitId,
    pub sw_junction: SwitchId,
    pub sw_flank: SwitchId,
    pub main_sig_overlap_tc: CircuitId,
    pub sig_jct_home: SignalId,
    pub route_jct_main: RouteId,
    pub route_jct_branch: RouteId,
}

/// Builds Fixture 3: Double-line trunk splitting into mainline (160 km/h) and diverging branch
/// (30 km/h), with an adjacent siding trap switch (`sw_flank`) locked for flank protection.
pub fn build_diverging_junction() -> DivergingJunctionFixture {
    let mut g = TrackGraph::new();
    let st_jct = g.add_station("Junction J");

    let main_mps = 160.0 / 3.6;
    let branch_mps = 30.0 / 3.6;

    // Trunk approach: 4 x 250 m + 180 m Home approach + 50 m junction point TC
    let mut trunk = Vec::new();
    for i in 0..4 {
        trunk.push(g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            i as f64 * 250.0,
            Direction::Up,
            None,
        ));
    }
    let approach_tc = *trunk.last().unwrap();
    let home_app = g.add_circuit(
        180.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        1000.0,
        Direction::Up,
        Some(st_jct),
    );
    let junction_point_tc = g.add_circuit(
        50.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::SwitchZone,
        1180.0,
        Direction::Up,
        Some(st_jct),
    );
    trunk.extend([home_app, junction_point_tc]);
    for w in trunk.windows(2) {
        g.connect_normal(w[0], w[1]);
    }
    let trunk_start = trunk[0];

    // Mainline continuation: 3 x 250 m + 120 m signal overlap + 60 m block overlap
    let mut main_out = Vec::new();
    for i in 0..3 {
        main_out.push(g.add_circuit(
            250.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            1230.0 + i as f64 * 250.0,
            Direction::Up,
            Some(st_jct),
        ));
    }
    let main_sig_overlap_tc = g.add_circuit(
        120.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        1980.0,
        Direction::Up,
        Some(st_jct),
    );
    let main_blk_ov = g.add_circuit(
        60.0,
        0.0,
        0.0,
        main_mps,
        TrackKind::OverlapZone,
        2100.0,
        Direction::Up,
        Some(st_jct),
    );
    main_out.extend([main_sig_overlap_tc, main_blk_ov]);
    for w in main_out.windows(2) {
        g.connect_normal(w[0], w[1]);
    }

    // Diverging branch: 3 x 250 m (30 km/h) + 120 m signal overlap + 60 m block overlap
    let mut branch_out = Vec::new();
    for i in 0..3 {
        branch_out.push(g.add_circuit(
            250.0,
            0.0,
            2.5,
            branch_mps,
            TrackKind::Loop,
            1230.0 + i as f64 * 250.0,
            Direction::Up,
            Some(st_jct),
        ));
    }
    let branch_sig_ov = g.add_circuit(
        120.0,
        0.0,
        0.0,
        branch_mps,
        TrackKind::OverlapZone,
        1980.0,
        Direction::Up,
        Some(st_jct),
    );
    let branch_blk_ov = g.add_circuit(
        60.0,
        0.0,
        0.0,
        branch_mps,
        TrackKind::OverlapZone,
        2100.0,
        Direction::Up,
        Some(st_jct),
    );
    branch_out.extend([branch_sig_ov, branch_blk_ov]);
    for w in branch_out.windows(2) {
        g.connect_normal(w[0], w[1]);
    }

    let sw_junction = g.add_facing_switch(junction_point_tc, main_out[0], branch_out[0]);

    // Adjacent siding with flank-protection trap switch (`Normal` = safe trap dead-end,
    // `Reverse` = crossover toward mainline)
    let flank_point_tc = g.add_circuit(
        50.0,
        0.0,
        0.0,
        branch_mps,
        TrackKind::SwitchZone,
        1180.0,
        Direction::Up,
        Some(st_jct),
    );
    let flank_trap_dead_end = g.add_circuit(
        100.0,
        0.0,
        0.0,
        branch_mps,
        TrackKind::Loop,
        1230.0,
        Direction::Up,
        Some(st_jct),
    );
    let flank_fouling_spur = g.add_circuit(
        100.0,
        0.0,
        0.0,
        branch_mps,
        TrackKind::Loop,
        1230.0,
        Direction::Up,
        Some(st_jct),
    );
    let sw_flank = g.add_facing_switch(flank_point_tc, flank_trap_dead_end, flank_fouling_spur);

    g.validate().expect("diverging junction graph valid");

    let sig_jct_home = SignalId(0);
    let sig_main_starter = SignalId(1);
    let sig_branch_starter = SignalId(2);

    let signals = vec![
        Signal {
            id: sig_jct_home,
            name: "Junction J Home".to_string(),
            signal_type: SignalType::Home,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: home_app,
            offset_m: 0.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: true,
            next_signal_straight: Some(sig_main_starter),
        },
        Signal {
            id: sig_main_starter,
            name: "Junction J Main Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: main_out[2],
            offset_m: 250.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: None,
        },
        Signal {
            id: sig_branch_starter,
            name: "Junction J Branch Starter".to_string(),
            signal_type: SignalType::Starter,
            block_system: BlockSystem::AbsoluteBlockMacls,
            circuit_id: branch_out[2],
            offset_m: 250.0,
            dir: TraversalDir::Forward,
            is_diverging_capable: false,
            next_signal_straight: None,
        },
    ];

    let route_jct_main = RouteId(0);
    let route_jct_branch = RouteId(1);

    let routes = vec![
        RouteDefinition {
            id: route_jct_main,
            name: "Jct Home -> Mainline".to_string(),
            entry_signal: sig_jct_home,
            exit_signal: Some(sig_main_starter),
            approach_circuit: Some(approach_tc),
            approach_locking_circuits: trunk[0..4].to_vec(), // 1,000 m trunk approach berth
            path_circuits: vec![
                home_app,
                junction_point_tc,
                main_out[0],
                main_out[1],
                main_out[2],
            ],
            signal_overlap_circuits: vec![main_sig_overlap_tc], // 120 m
            block_overlap_circuits: vec![main_sig_overlap_tc, main_blk_ov], // 180 m
            required_points: vec![(sw_junction, PointPosition::Normal)],
            flank_points: vec![(sw_flank, PointPosition::Normal)],
            is_diverging: false,
            single_line_section: None,
        },
        RouteDefinition {
            id: route_jct_branch,
            name: "Jct Home -> Branch (30 km/h)".to_string(),
            entry_signal: sig_jct_home,
            exit_signal: Some(sig_branch_starter),
            approach_circuit: Some(approach_tc),
            approach_locking_circuits: trunk[0..4].to_vec(), // 1,000 m trunk approach berth
            path_circuits: vec![
                home_app,
                junction_point_tc,
                branch_out[0],
                branch_out[1],
                branch_out[2],
            ],
            signal_overlap_circuits: vec![branch_sig_ov], // 120 m
            block_overlap_circuits: vec![branch_sig_ov, branch_blk_ov], // 180 m
            required_points: vec![(sw_junction, PointPosition::Reverse)],
            flank_points: vec![(sw_flank, PointPosition::Normal)],
            is_diverging: true,
            single_line_section: None,
        },
    ];

    let switch_circuits = vec![junction_point_tc, flank_point_tc];
    let ei = InterlockingState::new(signals, routes, switch_circuits, vec![], &g)
        .expect("diverging junction interlocking valid");

    DivergingJunctionFixture {
        graph: g,
        ei,
        trunk_start,
        approach_tc,
        junction_point_tc,
        flank_point_tc,
        sw_junction,
        sw_flank,
        main_sig_overlap_tc,
        sig_jct_home,
        route_jct_main,
        route_jct_branch,
    }
}
