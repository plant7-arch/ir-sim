use std::path::PathBuf;

use ir_wasm::SimSessionCore;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn sim_session_core_gnn_fast_full_episode_and_live_disruption() {
    let root = workspace_root();
    let weights_path = root.join("viewer/assets/best_multidiv_gnn.bin");
    let weights_bytes = std::fs::read(&weights_path)
        .unwrap_or_else(|e| panic!("missing exported weights {}: {e}", weights_path.display()));

    // Prefer compact 3-corridor Howrah division snapshot for fast full-24h smoke test;
    // skip cleanly on a fresh clone without compiled corridor snapshots.
    let snap_path = root.join("data/corridors/howrah_division.bin");
    let prof_path = root.join("data/corridors/hwh_bwn_delay_profile.json");
    if !snap_path.exists() || !prof_path.exists() {
        eprintln!(
            "Skipping full-episode smoke test: missing {}",
            snap_path.display()
        );
        return;
    }
    let snap_bytes = std::fs::read(&snap_path).expect("read snapshot bytes");
    let prof_bytes = std::fs::read(&prof_path).expect("read delay profile bytes");

    let mut session = SimSessionCore::new(
        &snap_bytes,
        &prof_bytes,
        &weights_bytes,
        "gnn_fast",
        "normal",
        30,
        5000,
    )
    .expect("construct SimSessionCore");

    let header = session.get_header().expect("get_header");
    assert!(!header.geometry.circuits.is_empty());
    assert!(!header.trains_meta.is_empty());
    assert_eq!(header.meta.scheduled, header.trains_meta.len());

    // Advance to 08:00 (28,800 s) and inject a live Chord hard outage for 1 hour
    let batch1 = session.step_to(28_800.0, 20_000).expect("step_to 08:00");
    assert!(
        !batch1.frames.is_empty(),
        "must stream incremental TraceFrames"
    );
    let msg = session
        .inject_disruption("chord_outage", "", 3_600.0)
        .expect("inject live chord_outage");
    assert!(msg.contains("outage"), "unexpected message: {msg}");

    let kpis_after_inject = session.live_kpis();
    assert!(
        kpis_after_inject
            .active_disruptions
            .iter()
            .any(|s| s.contains("hard outage")),
        "injected chord_outage must appear in active_disruptions: {:?}",
        kpis_after_inject.active_disruptions
    );

    // Switch policy live mid-run and finish full 24h + drain cleanly
    session.set_policy("gnn_fast").expect("set_policy");
    let mut total_frames = batch1.frames.len();
    let mut guard = 0usize;
    while !session.is_done() && guard < 200 {
        let next_t = session.live_kpis().t_s + 3_600.0;
        let b = session.step_to(next_t, 50_000).expect("step_to");
        total_frames += b.frames.len();
        guard += 1;
    }

    assert!(session.is_done(), "episode must reach completion");
    let final_kpis = session.live_kpis();
    assert_eq!(
        final_kpis.completed_trains, final_kpis.scheduled_trains,
        "expected 100% completion ({}/{})",
        final_kpis.completed_trains, final_kpis.scheduled_trains
    );
    assert_eq!(final_kpis.spads, 0, "zero SPADs required");
    assert_eq!(final_kpis.collisions, 0, "zero collisions required");
    assert_eq!(
        final_kpis.handoff_violations, 0,
        "zero handoff violations required"
    );
    assert!(
        total_frames > 1_000,
        "expected rich 5s frame stream, got {total_frames}"
    );

    // Verify reset() cleanly restarts with a different policy & scenario
    let header2 = session
        .reset("static_reroute", "winter_fog", 5001)
        .expect("reset");
    assert_eq!(header2.meta.dispatcher_name, "Heuristic-StaticReroute");
    assert!(!session.is_done());
}
