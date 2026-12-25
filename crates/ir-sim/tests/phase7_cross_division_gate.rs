use std::path::PathBuf;
use std::time::Instant;

use ir_sim::{
    CorridorSnapshot, DelayProfile, DivisionEpisodeSummary, DivisionRlEnv, ScenarioConfig,
    SeasonalRegime,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_24h_heuristic_replay(
    bin_rel_path: &str,
    freight_per_day: usize,
    seed: u64,
) -> Option<(DivisionEpisodeSummary, f64, f64)> {
    let root = workspace_root();
    let bin_path = root.join(bin_rel_path);
    let prof_path = root.join("data/corridors/hwh_bwn_delay_profile.json");
    if !bin_path.exists() || !prof_path.exists() {
        eprintln!("Skipping: missing external corridor data {}", bin_path.display());
        return None;
    }
    let snap = CorridorSnapshot::from_bincode_file(bin_path)
        .expect("division snapshot must deserialize");
    let world = snap
        .build_sim_world()
        .expect("division snapshot must pass full EI validation");
    let total_km: f64 = world.corridor_lengths_m.values().sum::<f64>() / 1000.0;
    let profile = DelayProfile::from_json_file(prof_path).expect("delay profile must load");

    let mut sc = ScenarioConfig::disrupted(seed, SeasonalRegime::Normal);
    sc.freight_trains_per_day = freight_per_day;
    let mut env = DivisionRlEnv::new(world, Some(profile), sc).with_disruptions(false);

    let t0 = Instant::now();
    let mut obs = env.reset(seed, false);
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
    if summary.trains_completed < summary.trains_scheduled {
        let (act, del) = env.debug_unfinished();
        eprintln!("[debug unfinished {bin_rel_path}] active={act:?} delayed={del:?}");
    }
    Some((summary, wall_s, total_km))
}

#[test]
fn sealdah_division_24h_replay_gate() {
    let Some((summary, wall_s, total_km)) =
        run_24h_heuristic_replay("data/corridors/sealdah_division.bin", 30, 7000)
    else {
        return;
    };
    let th_per_sec = summary.sim_train_hours / wall_s.max(1e-6);
    println!(
        "[Phase 7 Sealdah] {:.2} km | {}/{} trains ({:.1}%) | {} freight | PWD={:.0}s | wall={:.2}s ({:.1} train-hr/s) | handoffs={} viol={} | SPAD={} Coll={}",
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
    assert_eq!(summary.spads, 0, "Sealdah SPADs must be 0");
    assert_eq!(summary.collisions, 0, "Sealdah collisions must be 0");
    assert_eq!(summary.handoff_violations, 0, "Sealdah handoff violations must be 0");
    assert_eq!(
        summary.trains_completed, summary.trains_scheduled,
        "Sealdah completion must be 100.0%"
    );
    assert!(
        wall_s < 15.0,
        "Sealdah 24h single-threaded replay took {wall_s:.2}s (must be < 15.0s)"
    );
}

#[test]
fn kharagpur_division_24h_replay_gate() {
    let Some((summary, wall_s, total_km)) =
        run_24h_heuristic_replay("data/corridors/kharagpur_division.bin", 90, 7001)
    else {
        return;
    };
    let th_per_sec = summary.sim_train_hours / wall_s.max(1e-6);
    println!(
        "[Phase 7 Kharagpur] {:.2} km | {}/{} trains ({:.1}%) | {} freight | PWD={:.0}s | wall={:.2}s ({:.1} train-hr/s) | handoffs={} viol={} | SPAD={} Coll={}",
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
    assert_eq!(summary.spads, 0, "Kharagpur SPADs must be 0");
    assert_eq!(summary.collisions, 0, "Kharagpur collisions must be 0");
    assert_eq!(summary.handoff_violations, 0, "Kharagpur handoff violations must be 0");
    assert_eq!(
        summary.trains_completed, summary.trains_scheduled,
        "Kharagpur completion must be 100.0%"
    );
    assert!(
        wall_s < 15.0,
        "Kharagpur 24h single-threaded replay took {wall_s:.2}s (must be < 15.0s)"
    );
}

#[test]
#[ignore]
fn audit_seed_5000_unfinished() {
    println!("\n=== AUDIT seeds 5000..5009 ER Howrah (Heuristic-Priority, Normal + TSRs, +80 Freight) ===");
    for seed in 5000..5010 {
        let Some((h_sum, h_wall, _)) =
            run_24h_heuristic_replay("data/corridors/howrah_division_full.bin", 80, seed)
        else {
            return;
        };
        println!(
            "  Howrah seed={seed}: {}/{} ({:.2}%) wall={:.2}s SPAD={} Coll={}",
            h_sum.trains_completed,
            h_sum.trains_scheduled,
            h_sum.completion_rate * 100.0,
            h_wall,
            h_sum.spads,
            h_sum.collisions,
        );
        if h_sum.trains_completed < h_sum.trains_scheduled {
            break;
        }
    }

    println!("\n=== AUDIT seeds 5000..5009 SER Kharagpur (Heuristic-Priority, Normal + TSRs, +90 Freight) ===");
    for seed in 5000..5010 {
        let Some((k_sum, k_wall, _)) =
            run_24h_heuristic_replay("data/corridors/kharagpur_division.bin", 90, seed)
        else {
            return;
        };
        println!(
            "  Kharagpur seed={seed}: {}/{} ({:.2}%) wall={:.2}s SPAD={} Coll={}",
            k_sum.trains_completed,
            k_sum.trains_scheduled,
            k_sum.completion_rate * 100.0,
            k_wall,
            k_sum.spads,
            k_sum.collisions,
        );
        if k_sum.trains_completed < k_sum.trains_scheduled {
            break;
        }
    }
}
