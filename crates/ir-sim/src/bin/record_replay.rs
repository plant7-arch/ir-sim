use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use ir_sim::{
    CorridorSnapshot, DelayProfile, ScenarioConfig, SeasonalRegime, SimConfig, SimEngine,
    TraceRecorder,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut corridor_path = String::from("data/corridors/hwh_bwn_chord.bin");
    let mut delay_profile_path = String::from("data/corridors/hwh_bwn_delay_profile.json");
    let mut out_path = String::from("viewer/data/hwh_bwn_24h_fcfs.json");
    let mut sample_interval_s = 5.0_f64;
    let mut regime: Option<SeasonalRegime> = None;
    let mut enable_freight = false;
    let mut seed = 42_u64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--corridor" if i + 1 < args.len() => {
                corridor_path = args[i + 1].clone();
                i += 2;
            }
            "--delay-profile" if i + 1 < args.len() => {
                delay_profile_path = args[i + 1].clone();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = args[i + 1].clone();
                i += 2;
            }
            "--sample-interval" if i + 1 < args.len() => {
                sample_interval_s = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --sample-interval: {}", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--regime" if i + 1 < args.len() => {
                regime = Some(match args[i + 1].to_lowercase().as_str() {
                    "normal" => SeasonalRegime::Normal,
                    "monsoon" => SeasonalRegime::Monsoon,
                    "fog" | "winterfog" => SeasonalRegime::WinterFog,
                    other => {
                        eprintln!("Invalid --regime '{other}' (expected normal|monsoon|fog)");
                        process::exit(2);
                    }
                });
                i += 2;
            }
            "--freight" => {
                enable_freight = true;
                i += 1;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --seed: {}", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            other => {
                eprintln!(
                    "Unknown arg: {other}\nUsage: {} [--corridor <bin>] [--out <json>] [--sample-interval <s>] [--regime normal|monsoon|fog] [--freight] [--seed <u64>]",
                    args[0]
                );
                process::exit(2);
            }
        }
    }

    let t0 = Instant::now();
    let snap = CorridorSnapshot::from_bincode_file(&corridor_path).unwrap_or_else(|e| {
        eprintln!("Failed to load corridor {corridor_path}: {e}");
        process::exit(1);
    });
    let world = snap.build_sim_world().unwrap_or_else(|e| {
        eprintln!("Corridor validation failed: {e}");
        process::exit(1);
    });

    let (scenario, profile, label) = match regime {
        Some(reg) => {
            let mut sc = ScenarioConfig::disrupted(seed, reg);
            sc.enable_freight = enable_freight;
            let prof = DelayProfile::from_json_file(&delay_profile_path).unwrap_or_else(|e| {
                eprintln!("Failed to load delay profile {delay_profile_path}: {e}");
                process::exit(1);
            });
            (sc, Some(prof), format!("FCFS-Priority ({reg:?}, seed={seed})"))
        }
        None => {
            let sc = ScenarioConfig {
                seed,
                enable_freight,
                ..Default::default()
            };
            (sc, None, "FCFS-Priority".to_string())
        }
    };

    let cfg = SimConfig::default();
    let engine = SimEngine::new(cfg);
    let mut recorder = TraceRecorder::new(&world, sample_interval_s, label);
    let metrics = engine
        .run_scenario(&world, &scenario, profile.as_ref(), Some(&mut recorder))
        .unwrap_or_else(|e| {
            eprintln!("Simulation failed: {e}");
            process::exit(1);
        });

    let trace = recorder.finish(&metrics, cfg.horizon_s + cfg.drain_s);
    trace.to_json_file(&out_path).unwrap_or_else(|e| {
        eprintln!("Failed to write trace {out_path}: {e}");
        process::exit(1);
    });

    let size_bytes = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "Recorded 24h replay -> {out_path}\n\
         Size: {:.2} MiB | Frames: {} (interval {:.1}s) | Trains: {}/{}\n\
         Safety: SPADs={}, Collisions={} | Export wall time: {:.2} s",
        size_bytes as f64 / (1024.0 * 1024.0),
        trace.frames.len(),
        sample_interval_s,
        metrics.trains_completed,
        metrics.trains_scheduled,
        metrics.spad_count,
        metrics.collision_count,
        t0.elapsed().as_secs_f64()
    );
}
