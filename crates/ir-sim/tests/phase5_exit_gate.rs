use std::path::PathBuf;

use ir_sim::{
    CorridorSnapshot, DelayProfile, DivisionDisruption, DivisionRlEnv, ScenarioConfig,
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

fn load_division_world() -> Option<(ir_sim::SimWorld, DelayProfile)> {
    let root = workspace_root();
    let bin_path = root.join("data/corridors/howrah_division.bin");
    let prof_path = root.join("data/corridors/hwh_bwn_delay_profile.json");
    if !bin_path.exists() || !prof_path.exists() {
        eprintln!("Skipping: missing external corridor data {}", bin_path.display());
        return None;
    }
    let snap = CorridorSnapshot::from_bincode_file(&bin_path)
        .expect("howrah_division.bin must exist and deserialize cleanly");
    let world = snap
        .build_sim_world()
        .expect("Howrah Division snapshot must pass full EI validation");
    let profile = DelayProfile::from_json_file(prof_path).expect("delay profile must load");
    Some((world, profile))
}

fn run_fcfs_episode(env: &mut DivisionRlEnv, seed: u64) -> ir_sim::DivisionEpisodeSummary {
    let mut obs = env.reset(seed, false);
    loop {
        let action = if obs.decision_level == 1 {
            if obs.coord_mask[0] {
                0
            } else {
                1
            }
        } else if obs.local_mask[0] {
            0
        } else if obs.local_mask[3] {
            3
        } else if obs.local_mask[1] {
            1
        } else {
            4
        };
        let out = env.step(action).expect("legal action must succeed");
        if out.terminated {
            return out.terminal_info.expect("terminal summary must be present");
        }
        obs = out.obs;
    }
}

#[test]
fn division_snapshot_passes_full_ei_validation() {
    let Some((world, _prof)) = load_division_world() else {
        return;
    };
    assert!(world.graph.num_circuits() >= 500);
    assert!(world.ei.signals.len() >= 180);
    assert!(world.ei.routes.len() >= 200);
    assert!(world.ei.single_line_sections.len() >= 3);
    assert!(world.terminal_platforms.get("HWH").unwrap().len() >= 6);
    assert!(world.terminal_platforms.get("BWN").unwrap().len() >= 4);
    assert!(world.timetable.len() >= 250);
}

#[test]
fn division_section_boundary_conservation() {
    let Some((world, prof)) = load_division_world() else {
        return;
    };
    let mut sc = ScenarioConfig::disrupted(5001, SeasonalRegime::Normal);
    sc.freight_trains_per_day = 40;
    let mut env = DivisionRlEnv::new(world, Some(prof), sc).with_disruptions(false);

    let summary = run_fcfs_episode(&mut env, 5001);
    assert!(
        summary.handoffs_logged >= 300,
        "expected >= 300 section boundary handoffs, got {}",
        summary.handoffs_logged
    );
    assert_eq!(
        summary.handoff_violations, 0,
        "zero speed/length/duplicate conservation violations allowed"
    );
    assert_eq!(summary.spads, 0);
    assert_eq!(summary.collisions, 0);
    assert!(
        summary.completion_rate >= 0.98,
        "completion rate {:.3} < 0.98",
        summary.completion_rate
    );
}

#[test]
fn division_24h_platform_and_block_outage_stress() {
    let Some((world, prof)) = load_division_world() else {
        return;
    };
    let chord_up = world.corridor_routes["ChordUp"].clone();
    let chord_dn = world.corridor_routes["ChordDown"].clone();
    let hwh_p0 = world.terminal_platforms["HWH"][0];

    let mut outage_cids = Vec::new();
    outage_cids.extend_from_slice(&chord_up[chord_up.len() / 2..chord_up.len() / 2 + 3]);
    outage_cids.extend_from_slice(&chord_dn[chord_dn.len() / 2..chord_dn.len() / 2 + 3]);

    // Explicit 2-hour HWH platform outage (08:00-10:00) + 30-min Chord hard block failure (09:00-09:30)
    let explicit = vec![
        DivisionDisruption::TerminalPlatformOutage {
            terminal: "HWH".to_string(),
            platform_circuit: hwh_p0,
            start_s: 28_800.0,
            end_s: 36_000.0,
        },
        DivisionDisruption::CorridorOutage {
            corridor: "Chord".to_string(),
            circuit_ids: outage_cids,
            start_s: 32_400.0,
            end_s: 34_200.0,
            speed_cap_m_s: 0.0,
        },
    ];

    let mut sc = ScenarioConfig::disrupted(5002, SeasonalRegime::Normal);
    sc.freight_trains_per_day = 40;
    let mut env = DivisionRlEnv::new(world, Some(prof), sc)
        .with_disruptions(false)
        .with_explicit_disruptions(explicit);

    let summary = run_fcfs_episode(&mut env, 5002);
    assert_eq!(summary.spads, 0, "SPADs must be 0 under stress");
    assert_eq!(summary.collisions, 0, "collisions must be 0 under stress");
    assert_eq!(summary.handoff_violations, 0);
    assert!(
        summary.completion_rate >= 0.98,
        "completion rate {:.3} < 0.98 under 2h platform + 30m Chord outage stress",
        summary.completion_rate
    );
}
