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

#[test]
fn greater_kolkata_mega_24h_replay_gate() {
    let root = workspace_root();
    let bin_path = root.join("data/corridors/greater_kolkata_mega.bin");
    let prof_path = root.join("data/corridors/hwh_bwn_delay_profile.json");
    if !bin_path.exists() || !prof_path.exists() {
        eprintln!("Skipping: missing external corridor data {}", bin_path.display());
        return;
    }
    let snap = CorridorSnapshot::from_bincode_file(bin_path)
        .expect("greater_kolkata_mega.bin must deserialize cleanly");
    let world = snap
        .build_sim_world()
        .expect("Greater Kolkata Mega-Network must pass full EI validation");

    let total_km: f64 = world.corridor_lengths_m.values().sum::<f64>() / 1000.0;
    assert!(
        total_km >= 2350.0,
        "Mega-network route-km {total_km:.2} < 2350.0"
    );
    assert_eq!(world.corridor_lengths_m.len(), 34);
    assert!(world.stations.len() >= 550);
    assert!(world.ei.single_line_sections.len() >= 100);

    let profile = DelayProfile::from_json_file(
        root.join("data/corridors/hwh_bwn_delay_profile.json"),
    )
    .expect("delay profile must load");

    let mut sc = ScenarioConfig::disrupted(6000, SeasonalRegime::Normal);
    sc.freight_trains_per_day = 200;
    let mut env = DivisionRlEnv::new(world, Some(profile), sc).with_disruptions(false);

    let t0 = Instant::now();
    let mut obs = env.reset(6000, false);
    let summary = loop {
        let action = if obs.decision_level == 1 {
            if obs.coord_mask[0] { 0 } else { 1 }
        } else {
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

    if summary.trains_completed < summary.trains_scheduled {
        let (act, del) = env.debug_unfinished();
        eprintln!("[debug unfinished mega] active={act:?} delayed={del:?}");
    }

    println!(
        "[Phase 8 Mega-Network] {:.2} km | {}/{} trains ({:.1}%) | {} freight | PWD={:.0}s | wall={:.2}s ({:.1} train-hr/s) | handoffs={} viol={} | SPAD={} Coll={}",
        total_km,
        summary.trains_completed,
        summary.trains_scheduled,
        summary.completion_rate * 100.0,
        summary.freight_completed,
        summary.priority_weighted_delay_s,
        wall_s,
        th_per_sec,
        summary.handoffs_logged,
        summary.handoff_violations,
        summary.spads,
        summary.collisions,
    );

    assert_eq!(summary.spads, 0, "Mega-network SPADs must be 0");
    assert_eq!(summary.collisions, 0, "Mega-network collisions must be 0");
    assert_eq!(
        summary.handoff_violations, 0,
        "Mega-network handoff violations must be 0"
    );
    assert!(
        summary.handoffs_logged > 0,
        "Mega-network must log cross-division/section handoffs"
    );
    assert_eq!(
        summary.trains_completed, summary.trains_scheduled,
        "Mega-network completion must be 100.0%"
    );
    assert!(
        wall_s < 35.0,
        "Mega-network 24h single-threaded replay took {wall_s:.2}s (must be < 35.0s)"
    );
}
