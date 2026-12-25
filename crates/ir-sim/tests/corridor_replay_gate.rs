use std::fs;
use std::path::PathBuf;

use ir_sim::{CorridorSnapshot, ReplayTrace, SimConfig, SimEngine, TraceRecorder};

fn corridor_bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data/corridors/hwh_bwn_chord.bin")
}

#[test]
fn corridor_snapshot_loads_and_passes_ei_validation() {
    let path = corridor_bin_path();
    if !path.exists() {
        eprintln!("Skipping: missing external corridor snapshot {}", path.display());
        return;
    }
    let snap = CorridorSnapshot::from_bincode_file(&path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    assert_eq!(snap.schema_version, 1);
    assert!(
        (90_000.0..=105_000.0).contains(&snap.corridor_length_m),
        "expected HWH-BWN Chord length in 90..105 km, got {:.1} m",
        snap.corridor_length_m
    );

    let world = snap
        .build_sim_world()
        .expect("corridor snapshot must pass TrackGraph + EI validation");
    assert!(world.graph.num_circuits() > 50);
    assert!(world.ei.signals.len() > 20);
    assert!(world.ei.routes.len() > 20);
    assert!(
        !world.timetable.is_empty(),
        "filtered GTFS timetable must contain corridor trains"
    );
}

#[test]
fn golden_24h_hwh_bwn_replay() {
    let path = corridor_bin_path();
    if !path.exists() {
        eprintln!("Skipping: missing external corridor snapshot {}", path.display());
        return;
    }
    let snap = CorridorSnapshot::from_bincode_file(path).unwrap();
    let world = snap.build_sim_world().unwrap();

    let engine = SimEngine::new(SimConfig::default());
    let metrics = engine.run(&world).expect("24h replay must succeed");

    println!(
        "=== 24h Golden Replay ({}) ===\n\
         Scheduled: {} | Spawned: {} | Completed: {} ({:.2}%)\n\
         Safety: SPADs={} | Collisions={} | DoubleOcc={} | IllegalSwitches={}\n\
         Runtime ratio (actual/scheduled): p10={:.3}, p50={:.3}, p90={:.3}\n\
         Arrival delay (s): p50={:.1}, p90={:.1}, max={:.1}\n\
         Wall time: {:.2} s | Throughput: {:.1} train-hours/sec",
        world.name,
        metrics.trains_scheduled,
        metrics.trains_spawned,
        metrics.trains_completed,
        metrics.completion_rate * 100.0,
        metrics.spad_count,
        metrics.collision_count,
        metrics.double_occupancy_count,
        metrics.illegal_switch_throws,
        metrics.runtime_ratio_p10,
        metrics.runtime_ratio_p50,
        metrics.runtime_ratio_p90,
        metrics.arrival_delay_p50_s,
        metrics.arrival_delay_p90_s,
        metrics.arrival_delay_max_s,
        metrics.sim_wall_ms as f64 / 1000.0,
        metrics.train_hours_per_sec,
    );

    let mut by_delay = metrics.completed_records.clone();
    by_delay.sort_by(|a, b| b.final_delay_s.total_cmp(&a.final_delay_s));
    println!("--- Top 5 Most Delayed Trains ---");
    for r in by_delay.iter().take(5) {
        println!(
            "  {} ({:24}) [{} {:?}, {} stops]: delay={:+.0}s (spawn_delay={:.0}s) | sch={:.0}s act={:.0}s ratio={:.3}",
            r.train_no, r.name, r.source, r.direction, r.num_stops,
            r.final_delay_s, r.spawn_delay_s, r.scheduled_runtime_s, r.actual_runtime_s, r.runtime_ratio
        );
    }

    let mut by_ratio = metrics.completed_records.clone();
    by_ratio.sort_by(|a, b| a.runtime_ratio.total_cmp(&b.runtime_ratio));
    println!("--- Bottom 5 Fastest Runtime Ratios (p10 inspection) ---");
    for r in by_ratio.iter().take(5) {
        println!(
            "  {} ({:24}) [{} {:?}, {} stops]: ratio={:.3} | sch={:.0}s act={:.0}s | delay={:+.0}s early_deps={}",
            r.train_no, r.name, r.source, r.direction, r.num_stops,
            r.runtime_ratio, r.scheduled_runtime_s, r.actual_runtime_s, r.final_delay_s, r.early_departures
        );
    }

    assert!(
        metrics.completed_records.iter().all(|r| r.early_departures == 0),
        "no train may depart an intermediate stop before sch_departure_s"
    );

    assert_eq!(metrics.spad_count, 0, "zero SPADs required");
    assert_eq!(metrics.collision_count, 0, "zero collisions required");
    assert_eq!(
        metrics.double_occupancy_count, 0,
        "zero double occupancies required"
    );
    assert_eq!(
        metrics.illegal_switch_throws, 0,
        "zero illegal switch throws required"
    );
    assert!(
        metrics.completion_rate >= 0.95,
        "completion_rate {:.3} < 0.95 ({}/{})",
        metrics.completion_rate,
        metrics.trains_completed,
        metrics.trains_scheduled
    );
    assert!(
        (0.85..=1.15).contains(&metrics.runtime_ratio_p50),
        "median runtime ratio {:.3} outside [0.85, 1.15]",
        metrics.runtime_ratio_p50
    );
}

#[test]
fn deterministic_replay_identical_metrics() {
    let path = corridor_bin_path();
    if !path.exists() {
        eprintln!("Skipping: missing external corridor snapshot {}", path.display());
        return;
    }
    let snap = CorridorSnapshot::from_bincode_file(path).unwrap();
    let world = snap.build_sim_world().unwrap();

    let engine = SimEngine::new(SimConfig::default());
    let m1 = engine.run(&world).unwrap();
    let m2 = engine.run(&world).unwrap();

    assert_eq!(m1.trains_completed, m2.trains_completed);
    assert_eq!(m1.spad_count, m2.spad_count);
    assert_eq!(m1.runtime_ratio_p50, m2.runtime_ratio_p50);
    assert_eq!(m1.arrival_delay_p50_s, m2.arrival_delay_p50_s);
    assert_eq!(m1.arrival_delay_p90_s, m2.arrival_delay_p90_s);
    assert_eq!(m1.arrival_delay_max_s, m2.arrival_delay_max_s);
    assert_eq!(m1.completed_records, m2.completed_records);
}

#[test]
fn record_replay_trace_integrity() {
    let path = corridor_bin_path();
    if !path.exists() {
        eprintln!("Skipping: missing external corridor snapshot {}", path.display());
        return;
    }
    let snap = CorridorSnapshot::from_bincode_file(path).unwrap();
    let world = snap.build_sim_world().unwrap();
    let cfg = SimConfig::default();
    let engine = SimEngine::new(cfg);
    let mut recorder = TraceRecorder::new(&world, 5.0, "FCFS-Priority");
    let metrics = engine
        .run_with_trace(&world, Some(&mut recorder))
        .expect("traced replay must succeed");
    let exported = recorder.finish(&metrics, cfg.horizon_s + cfg.drain_s);

    let trace_path = std::env::temp_dir().join("ir_sim_test_hwh_bwn_trace.json");
    exported
        .to_json_file(&trace_path)
        .expect("write temp trace JSON");

    let size_bytes = fs::metadata(&trace_path)
        .unwrap_or_else(|e| panic!("missing trace {}: {e}", trace_path.display()))
        .len();
    assert!(
        size_bytes <= 25 * 1024 * 1024,
        "trace file {:.2} MiB exceeds 25 MiB cap",
        size_bytes as f64 / (1024.0 * 1024.0)
    );

    let trace = ReplayTrace::from_json_file(&trace_path).expect("trace JSON must deserialize");
    let _ = fs::remove_file(&trace_path);
    assert_eq!(trace.meta.scheduled, 111);
    assert_eq!(trace.meta.completed, 111);
    assert_eq!(trace.meta.spads, 0);
    assert_eq!(trace.meta.collisions, 0);
    assert_eq!(trace.trains_meta.len(), 111);
    assert_eq!(trace.stringlines.len(), 111);
    assert!(!trace.frames.is_empty());

    // Strictly monotonic frame timestamps
    let mut prev_t = -1.0;
    let mut non_red_aspect_frames = 0usize;
    let mut loop_circuit_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for c in &trace.geometry.circuits {
        if c.track_role == "LoopUp" || c.track_role == "LoopDown" {
            loop_circuit_ids.insert(c.id);
        }
    }
    let mut loop_occupancy_frames = 0usize;

    for f in &trace.frames {
        assert!(
            f.t_s > prev_t,
            "non-monotonic frame timestamp: {} -> {}",
            prev_t,
            f.t_s
        );
        prev_t = f.t_s;
        if !f.signal_aspects.is_empty() {
            non_red_aspect_frames += 1;
        }
        if f.occupied_circuits.iter().any(|c| loop_circuit_ids.contains(c)) {
            loop_occupancy_frames += 1;
        }
    }
    assert!(
        non_red_aspect_frames > 100,
        "expected non-zero signal aspect transitions, got {non_red_aspect_frames}"
    );
    assert!(
        loop_occupancy_frames > 0,
        "expected non-zero overtaking loop occupancies in 24h replay"
    );

    // Every train has valid stringline chainages in [0.0, 95_200.0]
    for (idx, pts) in trace.stringlines.iter().enumerate() {
        assert!(
            pts.len() >= 2,
            "train {} missing stringline points",
            trace.trains_meta[idx].train_no
        );
        for &[ts, head_m, _spd, _dly] in pts {
            assert!(ts >= 0.0);
            assert!(
                (0.0..=95_200.0).contains(&head_m),
                "train {} invalid chainage {head_m}",
                trace.trains_meta[idx].train_no
            );
        }
    }
}
