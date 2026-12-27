use std::path::PathBuf;
#[cfg(feature = "parallel")]
use std::time::Instant;

use ir_core::{CircuitId, Direction, MultiBlockTrain, TrackGraph, TrackKind};
use ir_interlocking::{
    supervise_control, KavachConfig, SpeedRestriction,
};
use ir_physics::{step_train, TrainConsist, TrainControl};
use ir_sim::{
    CautionOrder, CorridorSnapshot, DelayProfile, ScenarioConfig, SeasonalRegime, SimConfig,
    SimEngine,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

fn root_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_world_and_profile() -> Option<(ir_sim::SimWorld, DelayProfile)> {
    let root = root_dir();
    let bin_path = root.join("data/corridors/hwh_bwn_chord.bin");
    let prof_path = root.join("data/corridors/hwh_bwn_delay_profile.json");
    if !bin_path.exists() || !prof_path.exists() {
        eprintln!("Skipping: missing external corridor data {}", bin_path.display());
        return None;
    }
    let snap = CorridorSnapshot::from_bincode_file(bin_path).expect("load corridor bin");
    let world = snap.build_sim_world().expect("build sim world");
    let profile = DelayProfile::from_json_file(prof_path).expect("load delay profile");
    Some((world, profile))
}

#[test]
fn caution_order_tsr_enforced_by_kavach() {
    // 10 km flat mainline (20 x 500 m circuits @ 130 km/h), with a 45 km/h Caution Order
    // on circuit 8 (4,000..4,500 m).
    let main_mps = 130.0 / 3.6;
    let tsr_mps = 45.0 / 3.6;
    let mut g = TrackGraph::new();
    let mut prev = None;
    for i in 0..20 {
        let c = g.add_circuit(
            500.0,
            0.0,
            0.0,
            main_mps,
            TrackKind::Main,
            i as f64 * 500.0,
            Direction::Up,
            None,
        );
        if let Some(p) = prev {
            g.connect_normal(p, c);
        }
        prev = Some(c);
    }

    let tsr = CautionOrder {
        circuit_id: CircuitId(8),
        speed_limit_m_s: tsr_mps,
        start_s: 0.0,
        end_s: 3_600.0,
    };
    g.mps[tsr.circuit_id.index()] = tsr.speed_limit_m_s;

    let route = g.trace_route(CircuitId(0));
    let consist = TrainConsist::wap7_24_lhb(); // 596.56 m, 130 km/h
    let mut train = MultiBlockTrain::new(route, &g, consist.length_m, 700.0, main_mps).unwrap();

    let restrictions = vec![SpeedRestriction {
        start_s: 4_000.0,
        limit_m_s: tsr_mps,
    }];
    let cfg = KavachConfig::default();

    let mut entered_tsr = false;
    let mut cleared_tsr = false;
    let mut max_speed_inside_tsr_kmh = 0.0_f64;
    let mut max_speed_after_tsr_kmh = 0.0_f64;

    for _ in 0..1_200 {
        let sup = supervise_control(
            &train,
            &consist,
            TrainControl::Throttle(1.0),
            train.route_length(),
            0.0,
            &restrictions,
            cfg,
        );
        step_train(&mut train, &consist, &g, sup.control, 0.5).unwrap();

        let on_tsr = train.occupied_circuits().contains(&tsr.circuit_id);
        let v_kmh = train.speed() * 3.6;
        if on_tsr {
            entered_tsr = true;
            max_speed_inside_tsr_kmh = max_speed_inside_tsr_kmh.max(v_kmh);
            assert!(
                v_kmh <= 45.5,
                "train breached 45 km/h TSR while occupying circuit 8: v={v_kmh:.2} km/h (head={:.1}, tail={:.1})",
                train.head_s(),
                train.tail_s()
            );
        } else if entered_tsr && train.tail_s() > 4_500.0 {
            cleared_tsr = true;
            max_speed_after_tsr_kmh = max_speed_after_tsr_kmh.max(v_kmh);
        }
        if train.head_s() >= 9_000.0 {
            break;
        }
    }

    assert!(entered_tsr, "train must enter TSR circuit");
    assert!(cleared_tsr, "train must clear TSR circuit");
    assert!(
        max_speed_inside_tsr_kmh <= 45.5,
        "max speed inside TSR was {max_speed_inside_tsr_kmh:.2} km/h"
    );
    assert!(
        max_speed_after_tsr_kmh > 80.0,
        "train must resume mainline speed after tail clears TSR (got {max_speed_after_tsr_kmh:.1} km/h)"
    );
}

#[test]
fn disrupted_freight_24h_all_regimes_zero_safety_violations() {
    let Some((world, profile)) = load_world_and_profile() else {
        return;
    };
    let engine = SimEngine::new(SimConfig::default());

    println!("\n=== Disrupted + Stochastic Freight 24h Replay Summary ===");
    println!(
        "{:<10} | {:>10} | {:>9} | {:>9} | {:>9} | {:>8} | {:>8} | {:>5}",
        "Regime", "Completed", "PassDone", "FrtDone", "Overtakes", "p50 Dly", "p90 Dly", "SPADs"
    );

    for regime in [
        SeasonalRegime::Normal,
        SeasonalRegime::Monsoon,
        SeasonalRegime::WinterFog,
    ] {
        let scenario = ScenarioConfig::disrupted(42, regime);
        let m = engine
            .run_scenario(&world, &scenario, Some(&profile), None)
            .unwrap();

        println!(
            "{:<10} | {:>3}/{:<3} ({:>3.0}%) | {:>9} | {:>4}/{:<4} | {:>9} | {:>7.0}s | {:>7.0}s | {:>5}",
            regime.as_key(),
            m.trains_completed,
            m.trains_scheduled,
            m.completion_rate * 100.0,
            m.passenger_completed,
            m.freight_completed,
            m.freight_scheduled,
            m.loop_overtakes,
            m.arrival_delay_p50_s,
            m.arrival_delay_p90_s,
            m.spad_count
        );

        assert_eq!(m.spad_count, 0, "{regime:?}: zero SPADs required");
        assert_eq!(m.collision_count, 0, "{regime:?}: zero collisions required");
        assert_eq!(
            m.double_occupancy_count, 0,
            "{regime:?}: zero double occupancies required"
        );
        assert_eq!(
            m.illegal_switch_throws, 0,
            "{regime:?}: zero illegal switch throws required"
        );
        assert!(
            m.freight_completed > 0,
            "{regime:?}: expected freight trains to complete"
        );

        if matches!(regime, SeasonalRegime::Normal | SeasonalRegime::Monsoon) {
            assert!(
                m.completion_rate >= 0.90,
                "{regime:?}: completion_rate {:.3} < 0.90 ({}/{})",
                m.completion_rate,
                m.trains_completed,
                m.trains_scheduled
            );
        }
    }
}

#[test]
fn statistical_delay_calibration_check() {
    let Some((world, profile)) = load_world_and_profile() else {
        return;
    };
    let engine = SimEngine::new(SimConfig::default());

    #[cfg(feature = "parallel")]
    let results: Vec<_> = (100_u64..110_u64)
        .into_par_iter()
        .map(|seed| {
            let sc = ScenarioConfig::disrupted(seed, SeasonalRegime::Normal);
            engine
                .run_scenario(&world, &sc, Some(&profile), None)
                .unwrap()
        })
        .collect();
    #[cfg(not(feature = "parallel"))]
    let results: Vec<_> = (100_u64..110_u64)
        .map(|seed| {
            let sc = ScenarioConfig::disrupted(seed, SeasonalRegime::Normal);
            engine
                .run_scenario(&world, &sc, Some(&profile), None)
                .unwrap()
        })
        .collect();

    let mean_p50: f64 = results.iter().map(|m| m.arrival_delay_p50_s).sum::<f64>() / results.len() as f64;
    let mean_p90: f64 = results.iter().map(|m| m.arrival_delay_p90_s).sum::<f64>() / results.len() as f64;
    let mean_comp: f64 = results.iter().map(|m| m.completion_rate).sum::<f64>() / results.len() as f64;
    let emp = &profile.validation_targets["Normal"];

    println!(
        "\n=== Statistical Delay Calibration (10 Normal Seeds vs. Empirical HF Archive) ===\n\
         Empirical (HWH/BWN obs, n={}): p50={:.0}s, p90={:.0}s\n\
         Simulated (10 seeds mean)    : p50={:.0}s, p90={:.0}s, completion={:.1}%",
        emp.sample_rows,
        emp.p50_arrival_delay_s,
        emp.p90_arrival_delay_s,
        mean_p50,
        mean_p90,
        mean_comp * 100.0
    );

    assert!(
        mean_comp >= 0.90,
        "10-seed Normal completion rate {:.3} < 0.90",
        mean_comp
    );
    assert!(
        mean_p90 > 300.0 && mean_p90 < 10_800.0,
        "simulated p90 delay ({mean_p90:.0}s) outside realistic congestion band [300s, 10800s]"
    );
    for m in &results {
        assert_eq!(m.spad_count, 0);
        assert_eq!(m.collision_count, 0);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn rayon_parallel_determinism_and_throughput() {
    let Some((world, profile)) = load_world_and_profile() else {
        return;
    };
    let engine = SimEngine::new(SimConfig::default());
    let seeds: Vec<u64> = (1..=16).collect();

    // Sequential run (first 4 seeds to keep test crisp, then all 16 in parallel and compare!)
    // Actually run all 16 sequentially vs all 16 in parallel so every seed is verified bit-for-bit.
    let seq_start = Instant::now();
    let seq_metrics: Vec<_> = seeds
        .iter()
        .map(|&seed| {
            let sc = ScenarioConfig::disrupted(seed, SeasonalRegime::Normal);
            engine
                .run_scenario(&world, &sc, Some(&profile), None)
                .unwrap()
        })
        .collect();
    let seq_s = seq_start.elapsed().as_secs_f64();

    let par_start = Instant::now();
    let par_metrics: Vec<_> = seeds
        .par_iter()
        .map(|&seed| {
            let sc = ScenarioConfig::disrupted(seed, SeasonalRegime::Normal);
            engine
                .run_scenario(&world, &sc, Some(&profile), None)
                .unwrap()
        })
        .collect();
    let par_s = par_start.elapsed().as_secs_f64();

    let mut total_sim_train_hours = 0.0;
    for (s, p) in seq_metrics.iter().zip(par_metrics.iter()) {
        assert_eq!(s.trains_completed, p.trains_completed);
        assert_eq!(s.arrival_delay_p50_s.to_bits(), p.arrival_delay_p50_s.to_bits());
        assert_eq!(s.arrival_delay_p90_s.to_bits(), p.arrival_delay_p90_s.to_bits());
        assert_eq!(s.total_delay_s.to_bits(), p.total_delay_s.to_bits());
        assert_eq!(s.spad_count, 0);
        assert_eq!(s.collision_count, 0);
        // Each episode simulates ~131 trains x ~1.1 h average runtime
        total_sim_train_hours += (s.train_hours_per_sec) * (s.sim_wall_ms as f64 / 1000.0);
    }

    let par_throughput = total_sim_train_hours / par_s.max(1e-6);
    println!(
        "\n=== Rayon Parallel Determinism & Throughput (16 Seeds) ===\n\
         Sequential: {:.2}s | Parallel (Rayon): {:.2}s (speedup {:.2}x)\n\
         Multi-core throughput: {:.1} simulated train-hours/sec",
        seq_s,
        par_s,
        seq_s / par_s.max(1e-6),
        par_throughput
    );
}
