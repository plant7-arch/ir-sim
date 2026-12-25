use std::env;
use std::process;

use ir_sim::CorridorSnapshot;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: {} <input.json> <output.bin>", args[0]);
        process::exit(2);
    }

    let snap = match CorridorSnapshot::from_json_file(&args[1]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error reading JSON snapshot: {e}");
            process::exit(1);
        }
    };

    // Validate graph + EI construction before writing binary artifact
    let world = match snap.build_sim_world() {
        Ok(w) => w,
        Err(e) => {
            eprintln!("Corridor EI/graph validation failed: {e}");
            process::exit(1);
        }
    };

    if let Err(e) = snap.to_bincode_file(&args[2]) {
        eprintln!("Error writing bincode snapshot: {e}");
        process::exit(1);
    }

    println!(
        "Compiled & validated {} -> {} ({} circuits, {} signals, {} routes, {} trains)",
        args[1],
        args[2],
        world.graph.num_circuits(),
        world.ei.signals.len(),
        world.ei.routes.len(),
        world.timetable.len()
    );
}
