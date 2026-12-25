use ir_core::{
    build_three_station_corridor, Direction, MultiBlockTrain, SwitchPosition, TrackGraph, TrackKind,
};
use ir_physics::{
    curve_resistance_kg_per_t, effective_rolling_resistance_kg_per_t, grade_resistance_kg_per_t,
    rolling_resistance_kg_per_t, starting_resistance_kg_per_t, step_train, ResistanceModel,
    TrainConsist, TrainControl, TractiveEffortCurve, BREAKAWAY_SPEED_M_S,
};
use proptest::prelude::*;

fn build_flat_test_track(num_circuits: usize, circuit_len: f64, grade: f64, curve: f64, mps: f64) -> TrackGraph {
    let mut g = TrackGraph::new();
    let mut prev = None;
    for i in 0..num_circuits {
        let c = g.add_circuit(
            circuit_len,
            grade,
            curve,
            mps,
            TrackKind::Main,
            i as f64 * circuit_len,
            Direction::Up,
            None,
        );
        if let Some(p) = prev {
            g.connect_normal(p, c);
        }
        prev = Some(c);
    }
    g
}

#[test]
fn analytical_stopping_distance_matches_v2_over_2a() {
    let mps = 50.0;
    let g = build_flat_test_track(40, 250.0, 0.0, 0.0, mps);
    let route = g.trace_route(ir_core::CircuitId(0));

    // Zero rolling resistance, rotational_mass_factor = 1.0, constant braking decel = 0.8 m/s²
    let a_brake = 0.8;
    let consist = TrainConsist {
        name: "Analytical Point Mass".to_string(),
        length_m: 200.0,
        loco_mass_t: 500.0,
        trailing_mass_t: 0.0,
        rotational_mass_factor: 1.0,
        max_speed_m_s: mps,
        traction: TractiveEffortCurve {
            max_te_n: 0.0,
            continuous_power_w: 0.0,
            max_accel_m_s2: None,
        },
        loco_resistance: ResistanceModel::Davis {
            a: 0.0,
            b: 0.0,
            c: 0.0,
        },
        trailing_resistance: ResistanceModel::Davis {
            a: 0.0,
            b: 0.0,
            c: 0.0,
        },
        service_decel_m_s2: a_brake,
        emergency_decel_m_s2: 1.2,
        jerk_limit_m_s3: None,
    };

    let v0 = 30.0; // 108 km/h
    let mut train = MultiBlockTrain::new(route, &g, consist.length_m, 250.0, v0).unwrap();
    let start_s = train.head_s();

    let mut t = 0.0;
    while train.speed() > 0.0 && t < 120.0 {
        step_train(&mut train, &consist, &g, TrainControl::ServiceBrake(1.0), 0.1).unwrap();
        t += 0.1;
    }

    let simulated_dist = train.head_s() - start_s;
    let analytical_dist = (v0 * v0) / (2.0 * a_brake); // 900 / 1.6 = 562.5 m
    let rel_err = (simulated_dist - analytical_dist).abs() / analytical_dist;
    assert!(
        rel_err < 1e-3,
        "stopping distance mismatch: simulated={simulated_dist:.4} m, analytical={analytical_dist:.4} m (rel_err={rel_err:.6})"
    );
}

#[test]
fn analytical_energy_balance_on_zero_grade_coasting() {
    let corr = build_three_station_corridor();
    let route = corr.graph.trace_route(corr.up_start);
    let consist = TrainConsist::wap7_24_lhb();

    let v0 = 30.0; // 108 km/h
    let mut train = MultiBlockTrain::new(route, &corr.graph, consist.length_m, 700.0, v0).unwrap();

    let mut total_res_work_j = 0.0;
    for _ in 0..600 {
        // 60 seconds of coasting
        let res = step_train(&mut train, &consist, &corr.graph, TrainControl::Coast, 0.1).unwrap();
        total_res_work_j += res.resistance_work_j;
    }

    let v1 = train.speed();
    assert!(v1 < v0 && v1 > 0.0, "train should decelerate while coasting: v0={v0}, v1={v1}");

    let m_eff = consist.effective_mass_kg();
    let delta_ke = 0.5 * m_eff * (v0 * v0 - v1 * v1);
    let rel_err = (delta_ke - total_res_work_j).abs() / delta_ke;
    assert!(
        rel_err < 1e-3,
        "energy balance mismatch: delta_KE={delta_ke:.2} J, work={total_res_work_j:.2} J (rel_err={rel_err:.6})"
    );
}

#[test]
fn vande_bharat_16_car_acceleration_benchmarks() {
    let corr = build_three_station_corridor();
    let route = corr.graph.trace_route(corr.up_start);
    let consist = TrainConsist::vande_bharat_16_car();

    let mut train = MultiBlockTrain::new(route, &corr.graph, consist.length_m, 400.0, 0.0).unwrap();

    let dt = 0.1;
    let mut t = 0.0;
    let mut t_100_kmh: Option<f64> = None;
    let mut t_130_kmh: Option<f64> = None;

    while t < 200.0 {
        step_train(&mut train, &consist, &corr.graph, TrainControl::Throttle(1.0), dt).unwrap();
        t += dt;
        let v_kmh = train.speed() * 3.6;
        if t_100_kmh.is_none() && v_kmh >= 100.0 {
            t_100_kmh = Some(t);
        }
        if t_130_kmh.is_none() && v_kmh >= 130.0 {
            t_130_kmh = Some(t);
            break;
        }
    }

    let t100 = t_100_kmh.expect("Vande Bharat must reach 100 km/h");
    let t130 = t_130_kmh.expect("Vande Bharat must reach 130 km/h");

    assert!(
        (47.0..=53.0).contains(&t100),
        "Vande Bharat 0-100 km/h expected ~50 s, got {t100:.2} s"
    );
    assert!(
        (80.0..=90.0).contains(&t130),
        "Vande Bharat 0-130 km/h expected ~85 s, got {t130:.2} s"
    );
}

#[test]
fn rdso_tc27_resistance_formulas_match_spec() {
    // Loaded BOXN at 60 km/h: 0.644 + 0.0105*60 + 0.000073*3600 = 1.5368 kg/t
    let r_boxn = rolling_resistance_kg_per_t(ResistanceModel::BoxnLoadedTc27, 60.0 / 3.6);
    assert!((r_boxn - 1.5368).abs() < 1e-4, "got {r_boxn}");

    // Grade 1 in 200 (0.005): (1/200)*1000 = 5.0 kg/t
    assert!((grade_resistance_kg_per_t(1.0 / 200.0) - 5.0).abs() < 1e-9);

    // Curve 2.5 degrees: 0.4 * 2.5 = 1.0 kg/t
    assert!((curve_resistance_kg_per_t(2.5) - 1.0).abs() < 1e-9);

    // Check 1: Loco TC-27 quadratic V^2 term at 120 km/h (WAP-7: A=20.5 t, N=6)
    let loco = ResistanceModel::LocoTc27 {
        axle_load_t: 20.5,
        num_axles: 6,
    };
    let r_loco_120 = rolling_resistance_kg_per_t(loco, 120.0 / 3.6);
    let expected_120 =
        0.647 + (13.17 / 20.5) + 0.00933 * 120.0 + (0.057 / (20.5 * 6.0)) * 120.0 * 120.0;
    assert!((r_loco_120 - expected_120).abs() < 1e-6);
    // Without V^2 the value would be ~2.46 kg/t instead of ~9.08 kg/t
    assert!(r_loco_120 > 8.5, "quadratic V^2 drag term missing: {r_loco_120}");

    // Check 3b: Starting resistance (6.0 loco, 4.0 BOXN) applies only near v=0, not at speed
    assert!((starting_resistance_kg_per_t(loco) - 6.0).abs() < 1e-9);
    assert!((starting_resistance_kg_per_t(ResistanceModel::BoxnLoadedTc27) - 4.0).abs() < 1e-9);
    assert!((effective_rolling_resistance_kg_per_t(loco, 0.0) - 6.0).abs() < 1e-9);
    assert!(
        (effective_rolling_resistance_kg_per_t(ResistanceModel::BoxnLoadedTc27, 0.0) - 4.0).abs()
            < 1e-9
    );
    // Above breakaway speed, effective resistance equals pure running resistance
    let v_run = BREAKAWAY_SPEED_M_S + 5.0;
    assert!(
        (effective_rolling_resistance_kg_per_t(loco, v_run)
            - rolling_resistance_kg_per_t(loco, v_run))
        .abs()
            < 1e-12
    );
    assert!(
        (effective_rolling_resistance_kg_per_t(ResistanceModel::BoxnLoadedTc27, v_run)
            - rolling_resistance_kg_per_t(ResistanceModel::BoxnLoadedTc27, v_run))
        .abs()
            < 1e-12
    );
}

#[test]
fn tail_to_head_governing_mps_holds_loop_limit_until_last_coach_clears() {
    let mut corr = build_three_station_corridor();
    corr.graph
        .set_switch(corr.station_b_up_loop_switch, SwitchPosition::Reverse);
    corr.graph
        .set_switch(corr.station_b_up_exit_switch, SwitchPosition::Reverse);
    let route = corr.graph.trace_route(corr.up_start);

    let consist = TrainConsist::wap7_24_lhb(); // 596.56 m
    // Station B loop spans 9550..10300 m (30 km/h); exit point TC is 10300..10350 m (160 km/h).
    // Place head at 10400 m (already on 160 km/h main line), tail at 9803.44 m (still inside loop!).
    let mut train =
        MultiBlockTrain::new(route, &corr.graph, consist.length_m, 10_400.0, 8.0).unwrap();
    let loop_mps = 30.0 / 3.6;
    let main_mps = 160.0 / 3.6;

    assert!(
        (train.governing_mps(&corr.graph) - loop_mps).abs() < 1e-6,
        "governing_mps must stay at loop 30 km/h while tail is inside loop"
    );

    // Advance until tail clears 10300 m (head at 10900 m -> tail at 10303.44 m)
    while train.head_s() < 10_900.0 {
        step_train(&mut train, &consist, &corr.graph, TrainControl::Throttle(1.0), 1.0).unwrap();
    }
    assert!(
        (train.governing_mps(&corr.graph) - main_mps).abs() < 1e-6,
        "governing_mps must lift to 160 km/h once last coach clears loop"
    );
}

#[test]
fn freight_grade_start_and_stall_detection() {
    let mps = 100.0 / 3.6;

    // 1. WAG-9H (510 kN) + 58 loaded BOXN (~4,846 t) starts cleanly on 1-in-150 ruling grade
    let g_150 = build_flat_test_track(40, 250.0, 1.0 / 150.0, 0.0, mps);
    let route_150 = g_150.trace_route(ir_core::CircuitId(0));
    let wag9h = TrainConsist::wag9h_58_boxn_loaded();
    let mut t_ok = MultiBlockTrain::new(route_150, &g_150, wag9h.length_m, 700.0, 0.0).unwrap();
    let res_ok = step_train(&mut t_ok, &wag9h, &g_150, TrainControl::Throttle(1.0), 10.0).unwrap();
    assert!(!res_ok.stalled, "WAG-9H + 58 BOXN should start cleanly on 1-in-150");
    assert!(t_ok.speed() > 0.0, "train must accelerate on 1-in-150");

    // 2. Standard WAG-9 (475 kN) + 58 loaded BOXN stalls on steep 1-in-100 grade -> must flag stalled
    let g_100 = build_flat_test_track(40, 250.0, 1.0 / 100.0, 0.0, mps);
    let route_100 = g_100.trace_route(ir_core::CircuitId(0));
    let wag9 = TrainConsist::wag9_58_boxn_loaded();
    let mut t_stall = MultiBlockTrain::new(route_100, &g_100, wag9.length_m, 700.0, 0.0).unwrap();
    let res_stall =
        step_train(&mut t_stall, &wag9, &g_100, TrainControl::Throttle(1.0), 5.0).unwrap();
    assert!(
        res_stall.stalled,
        "WAG-9 (475 kN) + 58 BOXN on 1-in-100 must explicitly flag stall"
    );
    assert_eq!(t_stall.speed(), 0.0);
}

#[test]
fn station_b_loop_clear_standing_room_excludes_fouling_marks() {
    let mut corr = build_three_station_corridor();
    corr.graph
        .set_switch(corr.station_b_up_loop_switch, SwitchPosition::Reverse);
    corr.graph
        .set_switch(corr.station_b_up_exit_switch, SwitchPosition::Reverse);
    let route = corr.graph.trace_route(corr.up_start);

    // Loop CSR is 9550..10300 m (750 m), strictly between entry point TC (9500..9550 m)
    // and exit point TC (10300..10350 m).
    for consist in [TrainConsist::wap7_24_lhb(), TrainConsist::wag9_58_boxn_loaded()] {
        // Park train with head at 10290 m (10 m short of exit fouling/point TC)
        let train =
            MultiBlockTrain::new(route.clone(), &corr.graph, consist.length_m, 10_290.0, 0.0)
                .unwrap();
        let occ = train.occupied_circuits();
        assert!(
            !occ.contains(&corr.station_b_up_entry_point_tc),
            "{} tail fouled entry point TC",
            consist.name
        );
        assert!(
            !occ.contains(&corr.station_b_up_exit_point_tc),
            "{} head fouled exit point TC",
            consist.name
        );
        for cid in occ {
            assert!(
                corr.station_b_up_loop_circuits.contains(cid),
                "{} must stand strictly inside loop CSR circuits",
                consist.name
            );
        }
    }
}

proptest! {
    #[test]
    fn prop_length_speed_and_no_teleportation(
        init_speed_m_s in 0.0_f64..44.0_f64,
        grade in -0.015_f64..0.015_f64,
        curve in 0.0_f64..4.0_f64,
        dt in 0.05_f64..5.0_f64,
        control_mode in 0_u8..4_u8,
        consist_idx in 0_u8..3_u8,
    ) {
        let mps = 160.0 / 3.6;
        // 80 circuits x 150 m = 12 km (shorter circuits stress boundary crossing)
        let g = build_flat_test_track(80, 150.0, grade, curve, mps);
        let route = g.trace_route(ir_core::CircuitId(0));

        let consist = match consist_idx {
            0 => TrainConsist::wap7_24_lhb(),
            1 => TrainConsist::wag9_58_boxn_loaded(),
            _ => TrainConsist::vande_bharat_16_car(),
        };

        let control = match control_mode {
            0 => TrainControl::Throttle(1.0),
            1 => TrainControl::Coast,
            2 => TrainControl::ServiceBrake(0.8),
            _ => TrainControl::EmergencyBrake,
        };

        let mut train = MultiBlockTrain::new(
            route.clone(),
            &g,
            consist.length_m,
            700.0,
            init_speed_m_s,
        ).unwrap();

        let prev_head_idx = route.iter().position(|&c| c == train.head_circuit()).unwrap();
        let res = step_train(&mut train, &consist, &g, control, dt).unwrap();

        // 1. Invariant: head_s - tail_s == train_length
        prop_assert!(
            ((train.head_s() - train.tail_s()) - consist.length_m).abs() < 1e-6,
            "length invariant violated: head={}, tail={}, len={}",
            train.head_s(), train.tail_s(), consist.length_m
        );

        // 2. Invariant: 0 <= speed <= MPS
        let effective_mps = train.governing_mps(&g).min(consist.max_speed_m_s);
        prop_assert!(
            train.speed() >= 0.0 && train.speed() <= effective_mps + 1e-9,
            "speed out of bounds: speed={}, mps={}",
            train.speed(), effective_mps
        );

        // 3. Invariant: no teleportation past track-circuit boundaries
        let new_head_idx = route.iter().position(|&c| c == train.head_circuit()).unwrap();
        prop_assert_eq!(
            res.advance.entered_circuits.len(),
            new_head_idx - prev_head_idx,
            "entered_circuits must list every single circuit crossed without skipping"
        );
        for (offset, &cid) in res.advance.entered_circuits.iter().enumerate() {
            prop_assert_eq!(cid, route[prev_head_idx + 1 + offset]);
        }
    }
}
