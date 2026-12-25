use std::collections::HashSet;

use ir_core::{
    CircuitId, Direction, MultiBlockTrain, SwitchId, TrackGraph, TrackKind, TraversalDir,
};
use ir_interlocking::{
    build_diverging_junction, build_signalled_corridor, build_single_line_crossing,
    compute_eoa_for_train,
    kavach::{count_spads_in_step, route_stop_signals, upcoming_speed_restrictions},
    supervise_control, worst_case_braking_distance, Aspect, BlockSystem, DispatchAction,
    InterlockingError, InterlockingState, KavachConfig, PointPosition, RouteDefinition, RouteId,
    Signal, SignalId, SignalType,
};
use ir_physics::{step_train, TrainConsist, TrainControl};
use proptest::prelude::*;

fn occupied_set(trains: &[MultiBlockTrain]) -> HashSet<CircuitId> {
    let mut occ = HashSet::new();
    for t in trains {
        for &cid in t.occupied_circuits() {
            occ.insert(cid);
        }
    }
    occ
}

fn assert_no_shared_occupancy(trains: &[MultiBlockTrain]) {
    let mut seen = HashSet::new();
    for (i, t) in trains.iter().enumerate() {
        for &cid in t.occupied_circuits() {
            assert!(
                seen.insert(cid),
                "collision/overlap: train {i} shares occupied circuit {cid:?}"
            );
        }
    }
}

/// Helper to step a train under Kavach ATP supervision and return `(spads, override_active)`.
fn step_train_with_kavach_stats(
    train: &mut MultiBlockTrain,
    consist: &TrainConsist,
    graph: &TrackGraph,
    ei: &InterlockingState,
    requested: TrainControl,
    dt_s: f64,
    config: KavachConfig,
) -> (usize, bool) {
    let prev_head = train.head_s();
    let red_signals: Vec<(SignalId, f64)> = route_stop_signals(train, graph, ei)
        .into_iter()
        .filter(|&(sid, _)| ei.aspect(sid) == Aspect::Red)
        .collect();

    let (eoa_s, _raw_stop, worst_grade) = compute_eoa_for_train(train, graph, ei, config);
    let restrictions = upcoming_speed_restrictions(train, graph);
    let sup = supervise_control(
        train,
        consist,
        requested,
        eoa_s,
        worst_grade,
        &restrictions,
        config,
    );

    step_train(train, consist, graph, sup.control, dt_s).expect("physics step valid");
    let spads = count_spads_in_step(prev_head, train.head_s(), &red_signals);
    (spads, sup.override_active)
}

fn step_train_with_kavach(
    train: &mut MultiBlockTrain,
    consist: &TrainConsist,
    graph: &TrackGraph,
    ei: &InterlockingState,
    requested: TrainControl,
    dt_s: f64,
    config: KavachConfig,
) -> usize {
    step_train_with_kavach_stats(train, consist, graph, ei, requested, dt_s, config).0
}

#[test]
fn macls_four_aspect_cascading_and_diverging_yellow() {
    let mut fx = build_signalled_corridor();
    let empty = HashSet::new();

    // Set straight chain: A-Starter -> B-Home -> B-Main-Starter -> B-Adv-Starter (Adv Starter Red)
    fx.ei
        .set_route(fx.route_a_to_b_home, &mut fx.corridor.graph, &empty)
        .unwrap();
    fx.ei
        .set_route(fx.route_b_main_in, &mut fx.corridor.graph, &empty)
        .unwrap();
    fx.ei
        .set_route(fx.route_b_main_out, &mut fx.corridor.graph, &empty)
        .unwrap();

    // Verify 4-aspect MACLS cascade: Green -> DoubleYellow -> Yellow -> Red
    assert_eq!(fx.ei.aspect(fx.sig_b_adv_starter), Aspect::Red);
    assert_eq!(fx.ei.aspect(fx.sig_b_main_starter), Aspect::Yellow);
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::DoubleYellow);
    assert_eq!(fx.ei.aspect(fx.sig_a_starter), Aspect::Green);
    assert_eq!(fx.ei.aspect(fx.sig_b_distant), Aspect::Green);

    // Switch to diverging UP Loop route at Station B: Home MUST show Yellow (never Green)
    fx.ei.cancel_route(fx.route_b_main_in, &empty, &[]).unwrap();
    fx.ei
        .cancel_route(fx.route_b_main_out, &empty, &[])
        .unwrap();
    fx.ei
        .set_route(fx.route_b_loop_in, &mut fx.corridor.graph, &empty)
        .unwrap();
    fx.ei
        .set_route(fx.route_b_adv_to_c, &mut fx.corridor.graph, &empty)
        .unwrap();
    // Even with loop exit & adv starter set, diverging entry signal must show Yellow
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::Yellow);

    // Run a 596.56 m WAP-7 + 24 LHB train into Station B UP loop and verify:
    // 1. Signal reverts to Red immediately on entry
    // 2. Speed stays capped <= 30 km/h until tail clears loop
    fx.corridor.graph.set_switch(
        fx.corridor.station_b_up_loop_switch,
        PointPosition::Reverse,
    );
    fx.corridor.graph.set_switch(
        fx.corridor.station_b_up_exit_switch,
        PointPosition::Reverse,
    );
    let route = fx.corridor.graph.trace_route(fx.corridor.up_start);
    let consist = TrainConsist::wap7_24_lhb();
    let mut train =
        MultiBlockTrain::new(route, &fx.corridor.graph, consist.length_m, 9_200.0, 8.0).unwrap();

    let loop_mps = 30.0 / 3.6;
    let mut home_reverted = false;
    let mut cleared_loop = false;
    let cfg = KavachConfig::default();

    for _ in 0..400 {
        let occ = occupied_set(std::slice::from_ref(&train));
        fx.ei
            .update_train_progress(&occ, std::slice::from_ref(&train));

        if train.head_s() >= 9_320.0 && fx.ei.aspect(fx.sig_b_home) == Aspect::Red {
            home_reverted = true;
        }
        // Once train stops at Loop Starter, grant Loop Out route
        if train.speed() == 0.0
            && !fx.ei.is_route_active(fx.route_b_loop_out)
            && fx
                .ei
                .can_set_route(fx.route_b_loop_out, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_b_loop_out, &mut fx.corridor.graph, &occ)
                .unwrap();
        }

        // While any part of train is in loop circuits, speed <= 30 km/h
        let in_loop = train
            .occupied_circuits()
            .iter()
            .any(|c| fx.corridor.station_b_up_loop_circuits.contains(c));
        if in_loop {
            assert!(
                train.speed() <= loop_mps + 1e-6,
                "speed {:.2} exceeded loop 30 km/h cap while in loop",
                train.speed() * 3.6
            );
        }

        let spads = step_train_with_kavach(
            &mut train,
            &consist,
            &fx.corridor.graph,
            &fx.ei,
            TrainControl::Throttle(1.0),
            1.0,
            cfg,
        );
        assert_eq!(spads, 0);

        if train.tail_s() > 10_350.0 {
            cleared_loop = true;
            break;
        }
    }

    assert!(home_reverted, "Home signal must auto-revert to Red on entry");
    assert!(cleared_loop, "Train should cleanly clear Station B loop");
}

#[test]
fn overlap_point_and_flank_locking_enforcement() {
    let mut fx = build_diverging_junction();

    // 1. Occupying ONLY the 120 m signal overlap circuit must block set_route
    let mut occ = HashSet::new();
    occ.insert(fx.main_sig_overlap_tc);
    assert_eq!(
        fx.ei.set_route(fx.route_jct_main, &mut fx.graph, &occ),
        Err(InterlockingError::CircuitOccupied(fx.main_sig_overlap_tc))
    );

    // 2. Clear overlap and set mainline route -> locks junction AND flank switch
    occ.clear();
    fx.ei
        .set_route(fx.route_jct_main, &mut fx.graph, &occ)
        .unwrap();
    assert_eq!(
        fx.graph.switch_position(fx.sw_flank),
        PointPosition::Normal
    );

    // Attempting to throw flank-locked switch must fail with zero mutation
    assert_eq!(
        fx.ei
            .set_point(fx.sw_flank, PointPosition::Reverse, &mut fx.graph, &occ),
        Err(InterlockingError::PointLocked(fx.sw_flank))
    );
    assert_eq!(
        fx.graph.switch_position(fx.sw_flank),
        PointPosition::Normal
    );

    // Attempting to throw route-locked junction switch must fail with zero mutation
    assert_eq!(
        fx.ei.set_point(
            fx.sw_junction,
            PointPosition::Reverse,
            &mut fx.graph,
            &occ
        ),
        Err(InterlockingError::PointLocked(fx.sw_junction))
    );
    assert_eq!(
        fx.graph.switch_position(fx.sw_junction),
        PointPosition::Normal
    );

    // 3. Approach locking on cancellation: moving train on approach_tc blocks cancel_route
    let route = fx.graph.trace_route(fx.trunk_start);
    let mut approaching_train =
        MultiBlockTrain::new(route, &fx.graph, 200.0, 900.0, 20.0).unwrap();
    let occ_train = occupied_set(std::slice::from_ref(&approaching_train));
    assert!(occ_train.contains(&fx.approach_tc));

    assert_eq!(
        fx.ei
            .cancel_route(fx.route_jct_main, &occ_train, std::slice::from_ref(&approaching_train)),
        Err(InterlockingError::ApproachLocked(fx.route_jct_main))
    );
    assert!(fx.ei.is_route_active(fx.route_jct_main));

    // Once approaching train comes to a stand (v == 0.0), cancellation is allowed
    approaching_train.set_speed(0.0);
    fx.ei
        .cancel_route(
            fx.route_jct_main,
            &occ_train,
            std::slice::from_ref(&approaching_train),
        )
        .unwrap();
    assert!(!fx.ei.is_route_active(fx.route_jct_main));

    // 4. Occupied point track circuit blocks set_point even when unlocked
    let mut occ_pt = HashSet::new();
    occ_pt.insert(fx.junction_point_tc);
    assert_eq!(
        fx.ei.set_point(
            fx.sw_junction,
            PointPosition::Reverse,
            &mut fx.graph,
            &occ_pt
        ),
        Err(InterlockingError::PointOccupied(fx.sw_junction))
    );
    assert_eq!(
        fx.graph.switch_position(fx.sw_junction),
        PointPosition::Normal
    );
}

#[test]
fn single_line_crossing_opposing_trains_no_deadlock() {
    let mut fx = build_single_line_crossing();

    // UP Express (WAP-7 + 24 LHB) traverses West -> Station X Main -> East
    fx.graph.set_switch(fx.sw_west, PointPosition::Normal);
    fx.graph.set_switch(fx.sw_east, PointPosition::Normal);
    let up_route = fx
        .graph
        .trace_route_in_dir(fx.west_start, TraversalDir::Forward);

    // DOWN Freight (WAG-9H + 58 BOXN) traverses East -> Station X Loop -> West
    fx.graph.set_switch(fx.sw_east, PointPosition::Reverse);
    fx.graph.set_switch(fx.sw_west, PointPosition::Reverse);
    let dn_route = fx
        .graph
        .trace_route_in_dir(fx.east_start, TraversalDir::Backward);

    let up_consist = TrainConsist::wap7_24_lhb();
    let dn_consist = TrainConsist::wag9h_58_boxn_loaded();

    let mut trains = vec![
        MultiBlockTrain::new_with_dir(
            up_route,
            &fx.graph,
            up_consist.length_m,
            800.0,
            0.0,
            TraversalDir::Forward,
        )
        .unwrap(),
        MultiBlockTrain::new_with_dir(
            dn_route,
            &fx.graph,
            dn_consist.length_m,
            800.0,
            0.0,
            TraversalDir::Backward,
        )
        .unwrap(),
    ];

    let occ0 = occupied_set(&trains);
    // Grant UP West single-line block & DOWN East single-line block
    fx.ei
        .set_route(fx.route_up_west_block, &mut fx.graph, &occ0)
        .unwrap();
    fx.ei
        .set_route(fx.route_dn_east_block, &mut fx.graph, &occ0)
        .unwrap();

    // Opposing Line Clear MUST be rejected while single-line sections are locked!
    assert_eq!(
        fx.ei
            .set_route(fx.route_dn_x_loop_out, &mut fx.graph, &occ0),
        Err(InterlockingError::SingleLineConflict(fx.west_section))
    );
    assert_eq!(
        fx.ei
            .set_route(fx.route_up_x_main_out, &mut fx.graph, &occ0),
        Err(InterlockingError::SingleLineConflict(fx.east_section))
    );

    let cfg = KavachConfig::default();
    let mut dn_in_loop_set = false;
    let mut up_in_main_set = false;
    let mut up_out_set = false;
    let mut dn_out_set = false;

    for _step in 0..2500 {
        let occ = occupied_set(&trains);
        assert_no_shared_occupancy(&trains);
        fx.ei.update_train_progress(&occ, &trains);

        // Dispatch sequence for crossing at Station X:
        // 1. Admit DOWN Freight into Station X Loop first
        if !dn_in_loop_set
            && fx
                .ei
                .can_set_route(fx.route_dn_x_loop_in, &fx.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_dn_x_loop_in, &mut fx.graph, &occ)
                .unwrap();
            dn_in_loop_set = true;
        }
        // 2. Once DOWN Freight clears west overlap / is standing in loop, admit UP Express on Main
        if dn_in_loop_set
            && !up_in_main_set
            && fx
                .ei
                .can_set_route(fx.route_up_x_main_in, &fx.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_up_x_main_in, &mut fx.graph, &occ)
                .unwrap();
            up_in_main_set = true;
        }
        // 3. Once DOWN Freight clears east single-line section, grant UP Express exit to East SL
        if up_in_main_set
            && !up_out_set
            && fx
                .ei
                .can_set_route(fx.route_up_x_main_out, &fx.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_up_x_main_out, &mut fx.graph, &occ)
                .unwrap();
            up_out_set = true;
        }
        // 4. Once UP Express clears west single-line section & west point TC, grant DOWN Freight exit
        if up_out_set
            && !dn_out_set
            && fx
                .ei
                .can_set_route(fx.route_dn_x_loop_out, &fx.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_dn_x_loop_out, &mut fx.graph, &occ)
                .unwrap();
            dn_out_set = true;
        }

        let spads_up = step_train_with_kavach(
            &mut trains[0],
            &up_consist,
            &fx.graph,
            &fx.ei,
            TrainControl::Throttle(1.0),
            1.0,
            cfg,
        );
        let spads_dn = step_train_with_kavach(
            &mut trains[1],
            &dn_consist,
            &fx.graph,
            &fx.ei,
            TrainControl::Throttle(1.0),
            1.0,
            cfg,
        );
        assert_eq!(spads_up + spads_dn, 0, "zero SPADs permitted");

        let up_done = trains[0].head_s() >= trains[0].route_length() - 50.0;
        let dn_done = trains[1].head_s() >= trains[1].route_length() - 50.0;
        if up_done && dn_done {
            break;
        }
    }

    assert!(
        trains[0].head_s() >= trains[0].route_length() - 50.0,
        "UP Express failed to complete crossing: head_s={:.1} / {:.1}",
        trains[0].head_s(),
        trains[0].route_length()
    );
    assert!(
        trains[1].head_s() >= trains[1].route_length() - 50.0,
        "DOWN Freight failed to complete crossing: head_s={:.1} / {:.1}",
        trains[1].head_s(),
        trains[1].route_length()
    );
}

#[test]
fn station_b_loop_overtaking_end_to_end() {
    let mut fx = build_signalled_corridor();

    // Build UP Loop route for slow freight and UP Main route for fast express
    fx.corridor.graph.set_switch(
        fx.corridor.station_b_up_loop_switch,
        PointPosition::Reverse,
    );
    fx.corridor.graph.set_switch(
        fx.corridor.station_b_up_exit_switch,
        PointPosition::Reverse,
    );
    let freight_route = fx.corridor.graph.trace_route(fx.corridor.up_start);

    fx.corridor.graph.set_switch(
        fx.corridor.station_b_up_loop_switch,
        PointPosition::Normal,
    );
    fx.corridor.graph.set_switch(
        fx.corridor.station_b_up_exit_switch,
        PointPosition::Normal,
    );
    let express_route = fx.corridor.graph.trace_route(fx.corridor.up_start);

    let freight_consist = TrainConsist::wag9h_58_boxn_loaded(); // 641.74 m
    let express_consist = TrainConsist::wap7_24_lhb(); // 596.56 m

    // Freight is already approaching Station B (head at 8,000 m); Express starts at Station A (900 m)
    let mut trains = vec![
        MultiBlockTrain::new(
            freight_route,
            &fx.corridor.graph,
            freight_consist.length_m,
            8_000.0,
            18.0,
        )
        .unwrap(),
        MultiBlockTrain::new(
            express_route,
            &fx.corridor.graph,
            express_consist.length_m,
            900.0,
            0.0,
        )
        .unwrap(),
    ];

    let cfg = KavachConfig::default();
    let mut freight_in_loop_set = false;
    let mut express_a_to_b_set = false;
    let mut express_b_main_in_set = false;
    let mut express_b_main_out_set = false;
    let mut express_b_to_c_set = false;
    let mut express_c_in_set = false;
    let mut freight_loop_out_set = false;
    let mut freight_b_to_c_set = false;
    let mut express_finish_step: Option<usize> = None;
    let mut freight_finish_step: Option<usize> = None;

    for step in 0..2500 {
        let occ = occupied_set(&trains);
        assert_no_shared_occupancy(&trains);
        fx.ei.update_train_progress(&occ, &trains);

        // 1. Divert slow Freight into Station B UP Loop
        if !freight_in_loop_set
            && fx
                .ei
                .can_set_route(fx.route_b_loop_in, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_b_loop_in, &mut fx.corridor.graph, &occ)
                .unwrap();
            freight_in_loop_set = true;
        }

        // 2. Once Freight clears A->B block (and is inside Station B loop), dispatch Express A->B
        if freight_in_loop_set
            && !express_a_to_b_set
            && fx
                .ei
                .can_set_route(fx.route_a_to_b_home, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_a_to_b_home, &mut fx.corridor.graph, &occ)
                .unwrap();
            express_a_to_b_set = true;
        }

        // 3. Once Freight stands inside 750 m CSR (clearing entry & exit point TCs), set Express straight through Main
        if express_a_to_b_set
            && !express_b_main_in_set
            && fx
                .ei
                .can_set_route(fx.route_b_main_in, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_b_main_in, &mut fx.corridor.graph, &occ)
                .unwrap();
            express_b_main_in_set = true;
        }
        if express_b_main_in_set
            && !express_b_main_out_set
            && fx
                .ei
                .can_set_route(fx.route_b_main_out, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_b_main_out, &mut fx.corridor.graph, &occ)
                .unwrap();
            express_b_main_out_set = true;
        }
        if express_b_main_out_set
            && !express_b_to_c_set
            && fx
                .ei
                .can_set_route(fx.route_b_adv_to_c, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_b_adv_to_c, &mut fx.corridor.graph, &occ)
                .unwrap();
            express_b_to_c_set = true;
        }
        // Admit Express into Station C so it clears the B->C Absolute Block section
        if express_b_to_c_set
            && !express_c_in_set
            && fx
                .ei
                .can_set_route(fx.route_c_main_in, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_c_main_in, &mut fx.corridor.graph, &occ)
                .unwrap();
            express_c_in_set = true;
        }

        // 4. After Express overtakes & clears Station B exit + overlap, release Freight from Loop
        if express_b_to_c_set
            && trains[1].tail_s() > 11_000.0
            && !freight_loop_out_set
            && fx
                .ei
                .can_set_route(fx.route_b_loop_out, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_b_loop_out, &mut fx.corridor.graph, &occ)
                .unwrap();
            freight_loop_out_set = true;
        }
        if freight_loop_out_set
            && !freight_b_to_c_set
            && fx
                .ei
                .can_set_route(fx.route_b_adv_to_c, &fx.corridor.graph, &occ)
                .is_ok()
        {
            fx.ei
                .set_route(fx.route_b_adv_to_c, &mut fx.corridor.graph, &occ)
                .unwrap();
            freight_b_to_c_set = true;
        }

        let sp0 = step_train_with_kavach(
            &mut trains[0],
            &freight_consist,
            &fx.corridor.graph,
            &fx.ei,
            TrainControl::Throttle(1.0),
            1.0,
            cfg,
        );
        let sp1 = step_train_with_kavach(
            &mut trains[1],
            &express_consist,
            &fx.corridor.graph,
            &fx.ei,
            TrainControl::Throttle(1.0),
            1.0,
            cfg,
        );
        assert_eq!(sp0 + sp1, 0);

        if express_finish_step.is_none() && trains[1].head_s() >= 18_950.0 {
            express_finish_step = Some(step);
        }
        if freight_finish_step.is_none() && trains[0].head_s() >= 18_950.0 {
            freight_finish_step = Some(step);
        }
        if express_finish_step.is_some() && freight_finish_step.is_some() {
            break;
        }
    }

    let exp_step = express_finish_step.expect("Express must reach Station C");
    let frt_step = freight_finish_step.expect("Freight must reach Station C after overtaking");
    assert!(
        exp_step < frt_step,
        "Fast Express (step {exp_step}) must overtake and finish ahead of Slow Freight (step {frt_step})"
    );
}

#[test]
fn kavach_prevents_spad_on_downhill_grade_under_full_throttle() {
    // 25 x 250 m = 6,250 m track on a -1 in 150 downhill gradient
    let mut g = TrackGraph::new();
    let mut prev = None;
    for i in 0..25 {
        let c = g.add_circuit(
            250.0,
            -1.0 / 150.0,
            0.0,
            160.0 / 3.6,
            TrackKind::Main,
            i as f64 * 250.0,
            Direction::Up,
            None,
        );
        if let Some(p) = prev {
            g.connect_normal(p, c);
        }
        prev = Some(c);
    }

    // Place a Red Home signal at 4,000 m (start of circuit 16)
    let signal_s = 4_000.0;
    let signals = vec![Signal {
        id: SignalId(0),
        name: "Downhill Red Home".to_string(),
        signal_type: SignalType::Home,
        block_system: BlockSystem::AbsoluteBlockMacls,
        circuit_id: CircuitId(16),
        offset_m: 0.0,
        dir: TraversalDir::Forward,
        is_diverging_capable: false,
        next_signal_straight: None,
    }];
    let ei = InterlockingState::new(signals, vec![], vec![], vec![], &g).unwrap();
    assert_eq!(ei.aspect(SignalId(0)), Aspect::Red);

    let route = g.trace_route(CircuitId(0));
    let cfg = KavachConfig::default();

    // Case 1: WAP-7 + 24 LHB at 140 km/h under adversarial 100% throttle
    let mut wap7 = TrainConsist::wap7_24_lhb();
    wap7.max_speed_m_s = 140.0 / 3.6;

    // Case 2: WAG-9H + 58 BOXN loaded at 100 km/h under adversarial 100% throttle
    let wag9h = TrainConsist::wag9h_58_boxn_loaded();
    let freight_downhill_stop_m = worst_case_braking_distance(
        &wag9h,
        100.0 / 3.6,
        0.0,
        -1.0 / 150.0,
        cfg.reaction_time_s,
        false,
    );
    assert!(
        freight_downhill_stop_m > 1_000.0,
        "4,846 t WAG-9H + 58 BOXN downhill service stop from 100 km/h must exceed 1,000 m, got {freight_downhill_stop_m:.1} m"
    );

    for (consist, init_v_kmh) in [(wap7, 140.0), (wag9h, 100.0)] {
        let mut train = MultiBlockTrain::new(
            route.clone(),
            &g,
            consist.length_m,
            800.0,
            init_v_kmh / 3.6,
        )
        .unwrap();

        let mut total_spads = 0;
        let mut override_seen = false;
        for _ in 0..600 {
            let prev_head = train.head_s();
            let (eoa_s, _raw, worst_grade) = compute_eoa_for_train(&train, &g, &ei, cfg);
            let sup = supervise_control(
                &train,
                &consist,
                TrainControl::Throttle(1.0), // adversarial full throttle every step!
                eoa_s,
                worst_grade,
                &[],
                cfg,
            );
            if sup.override_active {
                override_seen = true;
            }
            step_train(&mut train, &consist, &g, sup.control, 0.5).unwrap();
            total_spads += count_spads_in_step(prev_head, train.head_s(), &[(SignalId(0), signal_s)]);

            if train.speed() == 0.0 && override_seen {
                break;
            }
        }

        assert!(override_seen, "{} must trigger Kavach override", consist.name);
        assert_eq!(total_spads, 0, "{} suffered a SPAD!", consist.name);
        assert_eq!(train.speed(), 0.0, "{} must come to a full stop", consist.name);
        assert!(
            train.head_s() < signal_s,
            "{} halted past Red signal: head_s={:.2} >= {signal_s}",
            consist.name,
            train.head_s()
        );
    }
}

#[test]
fn dual_active_routes_sharing_home_signal_invariants() {
    let mut fx = build_signalled_corridor();
    fx.corridor.graph.set_switch(
        fx.corridor.station_b_up_loop_switch,
        PointPosition::Reverse,
    );
    let loop_route = fx.corridor.graph.trace_route(fx.corridor.up_start);
    let freight_consist = TrainConsist::wag9h_58_boxn_loaded(); // 641.74 m

    let empty = HashSet::new();
    // Set Route 1: Station B UP Loop entry
    fx.ei
        .set_route(fx.route_b_loop_in, &mut fx.corridor.graph, &empty)
        .unwrap();

    // 1. Place Freight with tail STILL on station_b_up_entry_point_tc (9500..9550 m),
    //    having cleared home_approach (9320..9500 m) -> head at 10160 m, tail at 9518.26 m.
    let mut freight = MultiBlockTrain::new(
        loop_route,
        &fx.corridor.graph,
        freight_consist.length_m,
        10_160.0,
        5.0,
    )
    .unwrap();
    let occ_foul = occupied_set(std::slice::from_ref(&freight));
    assert!(occ_foul.contains(&fx.corridor.station_b_up_entry_point_tc));
    fx.ei
        .update_train_progress(&occ_foul, std::slice::from_ref(&freight));
    // Home approach released (released_up_to == 1), but entry_point_tc is STILL occupied/locked!
    assert!(
        fx.ei
            .set_route(fx.route_b_main_in, &mut fx.corridor.graph, &occ_foul)
            .is_err(),
        "Route 2 must NOT be set while entry_point_tc is still occupied/unreleased"
    );

    // 2. Advance Freight 120 m so tail clears entry_point_tc (tail = 9638.26 m) and stops at Loop Starter
    freight.advance(120.0).unwrap();
    freight.set_speed(0.0);
    let occ_clear = occupied_set(std::slice::from_ref(&freight));
    assert!(!occ_clear.contains(&fx.corridor.station_b_up_entry_point_tc));
    fx.ei
        .update_train_progress(&occ_clear, std::slice::from_ref(&freight));
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::Red);

    // Now set Route 2 (UP Main entry) while Route 1 (UP Loop) is still active in active_routes
    fx.ei
        .set_route(fx.route_b_main_in, &mut fx.corridor.graph, &occ_clear)
        .unwrap();
    assert!(fx.ei.is_route_active(fx.route_b_loop_in));
    assert!(fx.ei.is_route_active(fx.route_b_main_in));

    // Home aspect MUST evaluate strictly from unpassed Route 2 (Yellow -> next Main Starter is Red;
    // or DoubleYellow once Main Out is also set)
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::Yellow);
    fx.ei
        .set_route(fx.route_b_main_out, &mut fx.corridor.graph, &occ_clear)
        .unwrap();
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::DoubleYellow);

    // 3. Cancelling Route 2 while Route 1 is still active never drops Route 1's active state/locks
    fx.ei
        .cancel_route(
            fx.route_b_main_in,
            &occ_clear,
            std::slice::from_ref(&freight),
        )
        .unwrap();
    assert!(!fx.ei.is_route_active(fx.route_b_main_in));
    assert!(fx.ei.is_route_active(fx.route_b_loop_in));
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::Red);
}

#[test]
fn chained_route_cancellation_retains_overlap_and_point_locks() {
    let mut fx = build_signalled_corridor();
    let empty = HashSet::new();

    // Chain Route A (B-Main-In, overlap = exit_point_tc + sig_overlap_tc, locks exit_sw Normal)
    // with Route B (B-Main-Out, path starts at exit_point_tc, requires exit_sw Normal).
    fx.ei
        .set_route(fx.route_b_main_in, &mut fx.corridor.graph, &empty)
        .unwrap();
    // Conflicting chained route (Loop Out requires exit_sw Reverse) MUST be rejected!
    assert!(
        fx.ei
            .set_route(fx.route_b_loop_out, &mut fx.corridor.graph, &empty)
            .is_err(),
        "conflicting point position on shared overlap switch must be rejected"
    );

    fx.ei
        .set_route(fx.route_b_main_out, &mut fx.corridor.graph, &empty)
        .unwrap();
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::DoubleYellow);

    // Cancel Route B while Route A is still active:
    fx.ei
        .cancel_route(fx.route_b_main_out, &empty, &[])
        .unwrap();

    // Route A's overlap circuits AND exit_sw point lock MUST remain locked!
    assert!(fx.ei.is_route_active(fx.route_b_main_in));
    assert!(
        fx.ei.is_switch_locked(fx.corridor.station_b_up_exit_switch),
        "exit_sw in Route A's signal overlap must remain locked after cancelling Route B"
    );
    assert_eq!(
        fx.ei.set_point(
            fx.corridor.station_b_up_exit_switch,
            PointPosition::Reverse,
            &mut fx.corridor.graph,
            &empty,
        ),
        Err(InterlockingError::PointLocked(
            fx.corridor.station_b_up_exit_switch
        ))
    );
    // Home aspect cascades back to Yellow (Main Starter is now Red)
    assert_eq!(fx.ei.aspect(fx.sig_b_home), Aspect::Yellow);
}

#[test]
fn macls_120m_signal_vs_180m_block_overlap_distinction() {
    let fx = build_signalled_corridor();
    let g = &fx.corridor.graph;

    // 1. A block-entering AdvancedStarter route with only 120 m block overlap (< 180 m) MUST be rejected
    let bad_block_route = RouteDefinition {
        id: RouteId(0),
        name: "Under-length 120 m block overlap".to_string(),
        entry_signal: fx.sig_b_adv_starter,
        exit_signal: Some(fx.sig_c_home),
        approach_circuit: None,
        approach_locking_circuits: vec![],
        path_circuits: vec![fx.corridor.station_b_up_home_approach],
        signal_overlap_circuits: vec![fx.corridor.station_b_up_signal_overlap_tc], // 120 m (OK)
        block_overlap_circuits: vec![fx.corridor.station_b_up_signal_overlap_tc],  // 120 m (< 180 m!)
        required_points: vec![],
        flank_points: vec![],
        is_diverging: false,
        single_line_section: None,
    };
    let err = InterlockingState::new(
        fx.ei.signals.clone(),
        vec![bad_block_route],
        fx.ei.switch_circuits.clone(),
        vec![],
        g,
    )
    .unwrap_err();
    assert!(
        err.contains("block overlap") && err.contains("180.0"),
        "expected 180 m block overlap error, got: {err}"
    );

    // 2. Runtime check: occupying ONLY the outer 60 m (120..180 m) circuit blocks a 180 m
    //    block-overlap route (route_b_main_in does NOT lock it, whereas a 180 m block route does).
    let mut fx_jct = build_diverging_junction();
    let main_blk_ov = CircuitId(10); // 60 m extension beyond 120 m main_sig_overlap_tc
    assert!((fx_jct.graph.lengths[main_blk_ov.index()] - 60.0).abs() < 1e-9);
    let mut occ_outer_60 = HashSet::new();
    occ_outer_60.insert(main_blk_ov);
    assert_eq!(
        fx_jct
            .ei
            .set_route(fx_jct.route_jct_main, &mut fx_jct.graph, &occ_outer_60),
        Err(InterlockingError::CircuitOccupied(main_blk_ov)),
        "occupying outer 60 m of 180 m MACLS block overlap must block route"
    );
}

#[derive(Debug, Default, Clone)]
struct FuzzStats {
    steps: usize,
    set_route_ok: usize,
    cancel_route_ok: usize,
    switch_throws: usize,
    kavach_overrides: usize,
    parallel_overtakes: usize,
    min_same_track_sep_m: f64,
}

/// Runs a high-conflict randomized multi-train fuzzing episode on one of the 3 fixtures,
/// spawning trains directly approaching Station B / Station X / Junction J so conflicts,
/// switch throws, route cancellations, and Kavach interventions happen densely.
fn run_fuzz_episode(
    fixture_kind: u8,
    actions: &[u8],
    point_targets: &[u8],
    stats: &mut FuzzStats,
) {
    let cfg = KavachConfig::default();

    let (mut graph, mut ei, mut trains, consists): (
        TrackGraph,
        InterlockingState,
        Vec<MultiBlockTrain>,
        Vec<TrainConsist>,
    ) = match fixture_kind % 3 {
        0 => {
            let mut fx = build_signalled_corridor();
            fx.corridor.graph.set_switch(
                fx.corridor.station_b_up_loop_switch,
                PointPosition::Reverse,
            );
            fx.corridor.graph.set_switch(
                fx.corridor.station_b_up_exit_switch,
                PointPosition::Reverse,
            );
            let r_loop = fx.corridor.graph.trace_route(fx.corridor.up_start);
            fx.corridor.graph.set_switch(
                fx.corridor.station_b_up_loop_switch,
                PointPosition::Normal,
            );
            fx.corridor.graph.set_switch(
                fx.corridor.station_b_up_exit_switch,
                PointPosition::Normal,
            );
            let r_main = fx.corridor.graph.trace_route(fx.corridor.up_start);

            let c1 = TrainConsist::wap7_24_lhb();
            let c2 = TrainConsist::wag9h_58_boxn_loaded();
            // Spawn Express approaching Station B Home (8,700 m @ 25 m/s) and Freight standing in Loop (10,250 m)
            let t1 = MultiBlockTrain::new(r_main, &fx.corridor.graph, c1.length_m, 8_700.0, 25.0)
                .unwrap();
            let t2 = MultiBlockTrain::new(r_loop, &fx.corridor.graph, c2.length_m, 10_250.0, 0.0)
                .unwrap();
            (fx.corridor.graph, fx.ei, vec![t1, t2], vec![c1, c2])
        }
        1 => {
            let mut fx = build_single_line_crossing();
            fx.graph.set_switch(fx.sw_west, PointPosition::Normal);
            fx.graph.set_switch(fx.sw_east, PointPosition::Normal);
            let up_r = fx
                .graph
                .trace_route_in_dir(fx.west_start, TraversalDir::Forward);
            fx.graph.set_switch(fx.sw_west, PointPosition::Reverse);
            fx.graph.set_switch(fx.sw_east, PointPosition::Reverse);
            let dn_r = fx
                .graph
                .trace_route_in_dir(fx.east_start, TraversalDir::Backward);
            let c1 = TrainConsist::wap7_24_lhb();
            let c2 = TrainConsist::wag9h_58_boxn_loaded();
            // Spawn UP Express & DOWN Freight approaching Station X Home signals (5,300 m @ 20 m/s)
            let t1 = MultiBlockTrain::new_with_dir(
                up_r,
                &fx.graph,
                c1.length_m,
                5_300.0,
                20.0,
                TraversalDir::Forward,
            )
            .unwrap();
            let t2 = MultiBlockTrain::new_with_dir(
                dn_r,
                &fx.graph,
                c2.length_m,
                5_300.0,
                16.0,
                TraversalDir::Backward,
            )
            .unwrap();
            (fx.graph, fx.ei, vec![t1, t2], vec![c1, c2])
        }
        _ => {
            let fx = build_diverging_junction();
            let r_main = fx.graph.trace_route(fx.trunk_start);
            let c1 = TrainConsist::vande_bharat_16_car();
            // Spawn Vande Bharat approaching Junction J Home (500 m before 1,000 m signal @ 25 m/s)
            let t1 = MultiBlockTrain::new(r_main, &fx.graph, c1.length_m, 500.0, 25.0).unwrap();
            (fx.graph, fx.ei, vec![t1], vec![c1])
        }
    };

    let num_actions = ei.action_table().len();
    let num_switches = graph.switch_positions.len();

    for (&act_byte, &pt_byte) in actions.iter().zip(point_targets.iter()) {
        stats.steps += 1;
        let occ = occupied_set(&trains);
        ei.update_train_progress(&occ, &trains);

        // 1. Exact mask-execution equivalence + zero state mutation on Err
        let mask = ei.get_action_mask(&graph, &occ, &trains);
        let action_idx = (act_byte as usize) % (num_actions + 2);
        let ei_snap = ei.clone();
        let switches_snap = graph.switch_positions.clone();

        let res = ei.apply_action(action_idx, &mut graph, &occ, &trains);
        if action_idx < num_actions {
            assert_eq!(
                res.is_ok(),
                mask[action_idx],
                "mask mismatch at action {action_idx}: mask={}, res={res:?}",
                mask[action_idx]
            );
            if res.is_ok() {
                match ei.action_at(action_idx).unwrap() {
                    DispatchAction::SetRoute(_) => stats.set_route_ok += 1,
                    DispatchAction::CancelRoute(_) => stats.cancel_route_ok += 1,
                    DispatchAction::NoOp => {}
                }
            }
        } else {
            assert!(res.is_err(), "out-of-bounds action must fail");
        }
        if res.is_err() {
            assert_eq!(ei, ei_snap, "EI mutated on Err!");
            assert_eq!(
                graph.switch_positions, switches_snap,
                "switches mutated on Err!"
            );
        }

        // 2. Adversarial direct set_point test: never throw an occupied or locked switch
        if num_switches > 0 {
            let sw = SwitchId((pt_byte as u32) % (num_switches as u32));
            let target_pos = if pt_byte % 2 == 0 {
                PointPosition::Normal
            } else {
                PointPosition::Reverse
            };
            let pt_tc = ei.switch_circuits[sw.index()];
            let was_occ = occ.contains(&pt_tc);
            let was_locked = ei.is_switch_locked(sw);
            let prev_pos = graph.switch_position(sw);

            let pt_res = ei.set_point(sw, target_pos, &mut graph, &occ);
            if was_occ || was_locked {
                assert!(pt_res.is_err(), "threw occupied/locked switch {sw:?}!");
                assert_eq!(graph.switch_position(sw), prev_pos, "switch moved on Err!");
            } else if pt_res.is_ok() && prev_pos != target_pos {
                stats.switch_throws += 1;
            }
        }

        // 3. Step all trains under Kavach supervision with adversarial full throttle
        for (idx, train) in trains.iter_mut().enumerate() {
            let (spads, ov) = step_train_with_kavach_stats(
                train,
                &consists[idx],
                &graph,
                &ei,
                TrainControl::Throttle(1.0),
                1.0,
                cfg,
            );
            assert_eq!(spads, 0, "SPAD detected during fuzzing!");
            if ov {
                stats.kavach_overrides += 1;
            }
        }

        // 4. Track closest same-track train separation & parallel overtakes
        if trains.len() == 2 && trains[0].traversal_dir() == trains[1].traversal_dir() {
            let parallel = trains[0].head_s() > trains[1].tail_s()
                && trains[1].head_s() > trains[0].tail_s();
            if parallel {
                // Trains are side-by-side on parallel Main vs Loop tracks (zero shared CircuitIds!)
                stats.parallel_overtakes += 1;
            } else {
                let gap = (trains[1].tail_s() - trains[0].head_s())
                    .max(trains[0].tail_s() - trains[1].head_s());
                stats.min_same_track_sep_m = stats.min_same_track_sep_m.min(gap);
            }
        }

        assert_no_shared_occupancy(&trains);
        for sec in &ei.single_line_sections {
            let mut has_fwd = false;
            let mut has_bwd = false;
            for t in &trains {
                if t.occupied_circuits().iter().any(|c| sec.circuits.contains(c)) {
                    match t.traversal_dir() {
                        TraversalDir::Forward => has_fwd = true,
                        TraversalDir::Backward => has_bwd = true,
                    }
                }
            }
            assert!(
                !(has_fwd && has_bwd),
                "opposing trains simultaneously in single-line section {}!",
                sec.name
            );
        }
    }
}

#[test]
fn fuzz_contact_telemetry_and_invariants_12k_steps() {
    let mut stats = FuzzStats {
        min_same_track_sep_m: f64::INFINITY,
        ..Default::default()
    };

    // Deterministic xorshift64 over 100 high-conflict episodes x 120 steps = 12,000 steps
    let mut seed: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_u8 = || -> u8 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed & 0xFF) as u8
    };

    for ep in 0..100_u8 {
        let actions: Vec<u8> = (0..120).map(|_| next_u8()).collect();
        let pt_targets: Vec<u8> = (0..120).map(|_| next_u8()).collect();
        run_fuzz_episode(ep % 3, &actions, &pt_targets, &mut stats);
    }

    println!(
        "Fuzz contact stats ({} steps): SetRoute_ok={}, CancelRoute_ok={}, switch_throws={}, kavach_overrides={}, parallel_overtakes={}, min_same_track_sep={:.1} m",
        stats.steps,
        stats.set_route_ok,
        stats.cancel_route_ok,
        stats.switch_throws,
        stats.kavach_overrides,
        stats.parallel_overtakes,
        stats.min_same_track_sep_m
    );

    assert_eq!(stats.steps, 12_000);
    assert!(stats.set_route_ok >= 300, "too few SetRoute successes: {}", stats.set_route_ok);
    assert!(stats.cancel_route_ok >= 100, "too few CancelRoute calls: {}", stats.cancel_route_ok);
    assert!(stats.switch_throws >= 150, "too few switch throws: {}", stats.switch_throws);
    assert!(
        stats.kavach_overrides >= 2_000,
        "too few Kavach interventions: {}",
        stats.kavach_overrides
    );
    assert!(
        stats.parallel_overtakes > 0,
        "expected trains to actually reach Station B and overtake on parallel tracks"
    );
    assert!(
        stats.min_same_track_sep_m < 1_000.0 && stats.min_same_track_sep_m > 0.0,
        "expected close same-track proximity without collision, got {:.1} m",
        stats.min_same_track_sep_m
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    #[test]
    fn proptest_10k_step_safety_invariant_fuzzing(
        fixture_kind in 0_u8..3_u8,
        actions in prop::collection::vec(any::<u8>(), 110),
        point_targets in prop::collection::vec(any::<u8>(), 110),
    ) {
        let mut stats = FuzzStats {
            min_same_track_sep_m: f64::INFINITY,
            ..Default::default()
        };
        // 100 cases x 110 randomized high-conflict steps = 11,000 total randomized action steps
        run_fuzz_episode(fixture_kind, &actions, &point_targets, &mut stats);
    }
}
