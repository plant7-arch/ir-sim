use std::path::PathBuf;
use std::time::Instant;

use ir_sim::{
    CorridorSnapshot, DelayProfile, DivisionRlEnv, ScenarioConfig, SeasonalRegime,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_full_division() -> Option<(ir_sim::SimWorld, DelayProfile)> {
    let root = workspace_root();
    let bin_path = root.join("data/corridors/howrah_division_full.bin");
    let prof_path = root.join("data/corridors/hwh_bwn_delay_profile.json");
    if !bin_path.exists() || !prof_path.exists() {
        eprintln!("Skipping: missing external corridor data {}", bin_path.display());
        return None;
    }
    let snap = CorridorSnapshot::from_bincode_file(&bin_path)
        .expect("howrah_division_full.bin must exist and deserialize cleanly");
    let world = snap
        .build_sim_world()
        .expect("Full Howrah Division snapshot must pass full EI validation");
    let profile = DelayProfile::from_json_file(prof_path).expect("delay profile must load");
    Some((world, profile))
}

#[test]
fn full_howrah_division_passes_ei_validation() {
    let Some((world, _prof)) = load_full_division() else {
        return;
    };
    let total_km: f64 = world.corridor_lengths_m.values().sum::<f64>() / 1000.0;
    assert!(
        (950.0..=1150.0).contains(&total_km),
        "unexpected full division route-km: {total_km:.2}"
    );
    assert!(world.corridor_lengths_m.len() == 12);
    assert!(world.stations.len() >= 210);
    assert!(world.graph.num_circuits() >= 1500);
    assert!(world.ei.single_line_sections.len() >= 12);
    assert!(world.timetable.len() >= 500);
    println!(
        "[Full Division EI] Validated {:.2} km | {} stations | {} circuits | {} signals | {} routes | {} SL sections | {} GTFS trains",
        total_km,
        world.stations.len(),
        world.graph.num_circuits(),
        world.ei.signals.len(),
        world.ei.routes.len(),
        world.ei.single_line_sections.len(),
        world.timetable.len(),
    );
}

#[test]
fn full_howrah_division_24h_replay() {
    let Some((world, prof)) = load_full_division() else {
        return;
    };
    let mut sc = ScenarioConfig::disrupted(6000, SeasonalRegime::Normal);
    sc.freight_trains_per_day = 80;
    let mut env = DivisionRlEnv::new(world, Some(prof), sc).with_disruptions(false);

    let t0 = Instant::now();
    let mut obs = env.reset(6000, false);
    let summary = loop {
        let action = if obs.decision_level == 1 {
            if obs.coord_mask[0] { 0 } else { 1 }
        } else {
            // Heuristic-Priority local junction control
            let m = obs.local_mask;
            let ff = obs.focal_feats;
            let prio = ff[0];
            let gap = ff[3];
            let fprio = ff[4];
            let hold = ff[6];
            let faster_close = fprio > prio + 0.05 && gap < 0.45;
            if m[0] || m[1] {
                if faster_close && m[1] {
                    1
                } else if m[0] {
                    0
                } else {
                    1
                }
            } else if fprio > prio + 0.05 && gap < 0.25 && hold < 0.6 && m[4] {
                4
            } else if m[3] {
                3
            } else {
                4
            }
        };
        let out = env.step(action).expect("legal action must succeed");
        if out.terminated {
            break out.terminal_info.expect("terminal summary must exist");
        }
        obs = out.obs;
    };
    let wall_s = t0.elapsed().as_secs_f64();
    let th_per_sec = summary.sim_train_hours / wall_s.max(1e-6);

    println!(
        "[Full Division 24h Replay] {}/{} trains ({:.1}%) | {} freight | PWD={:.0}s | Exp p50/p90={:.0}s/{:.0}s | wall={:.2}s ({:.1} train-hr/s) | handoffs={} viol={} | SPAD={} Coll={}",
        summary.trains_completed,
        summary.trains_scheduled,
        summary.completion_rate * 100.0,
        summary.freight_completed,
        summary.priority_weighted_delay_s,
        summary.express_p50_delay_s,
        summary.express_p90_delay_s,
        wall_s,
        th_per_sec,
        summary.handoffs_logged,
        summary.handoff_violations,
        summary.spads,
        summary.collisions,
    );

    if summary.trains_completed < summary.trains_scheduled {
        let (act, del) = env.debug_unfinished();
        eprintln!("[debug unfinished howrah] active={act:?} delayed={del:?}");
    }
    assert_eq!(summary.spads, 0, "SPADs must be 0");
    assert_eq!(summary.collisions, 0, "collisions must be 0");
    assert_eq!(summary.handoff_violations, 0, "handoff violations must be 0");
    assert!(
        summary.completion_rate >= 0.98,
        "completion rate {:.3} < 0.98",
        summary.completion_rate
    );
    assert!(
        wall_s < 15.0,
        "24h full-division single-threaded replay took {wall_s:.2}s (must be < 15.0s)"
    );
}
