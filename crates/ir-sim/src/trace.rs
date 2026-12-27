use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use ir_core::{CircuitId, Direction, TrackGraph, TrackKind};
use ir_interlocking::{Aspect, InterlockingState, PointPosition, SignalType};
use serde::{Deserialize, Serialize};

use crate::engine::SimMetrics;
use crate::snapshot::SimWorld;
use crate::timetable::{CorridorDirection, TrainService};

/// Top-level JSON trace consumed by the browser EI VDU + COA Stringline Viewer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayTrace {
    pub meta: TraceMeta,
    pub geometry: TraceGeometry,
    pub trains_meta: Vec<TraceTrainMeta>,
    /// Per-train trajectory `[[t_s, head_m_corridor, speed_kmh, delay_s], ...]`
    /// sampled every ~60 s + at every station arrival/departure.
    pub stringlines: Vec<Vec<[f64; 4]>>,
    pub frames: Vec<TraceFrame>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceMeta {
    pub corridor_name: String,
    pub corridor_length_m: f64,
    pub total_duration_s: f64,
    pub sample_interval_s: f64,
    pub dispatcher_name: String,
    pub scheduled: usize,
    pub completed: usize,
    pub spads: usize,
    pub collisions: usize,
    pub p50_delay_s: f64,
    pub p90_delay_s: f64,
    pub max_delay_s: f64,
    pub p50_runtime_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceGeometry {
    /// Downsampled real OSM centerline `[[lat, lon, chainage_m], ...]`.
    pub centerline: Vec<[f64; 3]>,
    #[serde(default)]
    pub corridor_centerlines: HashMap<String, Vec<[f64; 3]>>,
    #[serde(default)]
    pub corridor_lengths_m: HashMap<String, f64>,
    pub stations: Vec<TraceStation>,
    pub circuits: Vec<TraceCircuit>,
    pub signals: Vec<TraceSignal>,
    pub switches: Vec<TraceSwitch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceStation {
    pub id: u32,
    pub code: String,
    pub name: String,
    pub chainage_m: f64,
    pub lat: f64,
    pub lon: f64,
    pub has_loop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceCircuit {
    pub id: u32,
    pub name: String,
    /// Corridor chainage in HWH->BWN coordinates (`0..corridor_length_m`).
    pub start_m: f64,
    pub end_m: f64,
    /// `"MainUp" | "MainDown" | "LoopUp" | "LoopDown" | "PointTc" | "Overlap"`
    pub track_role: String,
    pub dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceSignal {
    pub id: u32,
    pub name: String,
    /// Corridor chainage in HWH->BWN coordinates (`0..corridor_length_m`).
    pub chainage_m: f64,
    pub dir: String,
    pub signal_type: String,
    pub track_role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceSwitch {
    pub id: u32,
    pub name: String,
    pub chainage_m: f64,
    pub track_role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceScheduledStop {
    pub station_code: String,
    /// Corridor chainage in HWH->BWN coordinates (`0..corridor_length_m`).
    pub chainage_m: f64,
    pub sch_arr_s: f64,
    pub sch_dep_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceTrainMeta {
    pub id: u32,
    pub train_no: String,
    pub name: String,
    pub source: String,
    #[serde(default)]
    pub corridor: String,
    pub consist: String,
    pub priority: String,
    pub dir: String,
    pub length_m: f64,
    pub final_delay_s: f64,
    pub scheduled_stops: Vec<TraceScheduledStop>,
}

/// Compact per-timestamp frame for 60 FPS VDU playback.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceFrame {
    pub t_s: f64,
    /// Active trains: `[id, head_m_corridor, tail_m_corridor, speed_kmh, delay_s, eoa_m_corridor, kavach_braking, dwelling]`
    /// Note: all positions are in HWH(0)->BWN(95.1km) corridor coordinates; for DOWN trains `head_m < tail_m`.
    pub trains: Vec<[f64; 8]>,
    pub occupied_circuits: Vec<u32>,
    /// Route-locked, unoccupied circuits.
    pub locked_circuits: Vec<u32>,
    /// Unreleased signal/block overlap circuits.
    pub overlap_circuits: Vec<u32>,
    /// Non-Red signals: `[[signal_id, aspect_code], ...]` (`1=Yellow, 2=DoubleYellow, 3=Green`).
    pub signal_aspects: Vec<[u32; 2]>,
    /// Switches currently in `Reverse` position.
    pub reversed_switches: Vec<u32>,
}

/// Per-active-train snapshot passed into `TraceRecorder::record_frame`.
#[derive(Debug, Clone, Copy)]
pub struct FrameTrainSample {
    pub service_idx: usize,
    pub direction: CorridorDirection,
    pub head_dir_s: f64,
    pub tail_dir_s: f64,
    pub speed_m_s: f64,
    pub delay_s: f64,
    pub eoa_dir_s: f64,
    pub kavach_braking: bool,
    pub dwelling: bool,
    pub on_loop: bool,
}

/// Opt-in trace recorder passed as `Option<&mut TraceRecorder>` into `SimEngine`.
/// When `None`, the headless simulation incurs zero trace allocations.
pub struct TraceRecorder {
    corridor_len: f64,
    train_corridor_lens: Vec<f64>,
    sample_interval_s: f64,
    dispatcher_name: String,
    next_frame_t: f64,
    last_stringline_t: Vec<f64>,
    stringlines: Vec<Vec<[f64; 4]>>,
    frames: Vec<TraceFrame>,
    pending_corridor_updates: Vec<(u32, String)>,
    geometry: TraceGeometry,
    trains_meta: Vec<TraceTrainMeta>,
}

impl TraceRecorder {
    pub fn new(world: &SimWorld, sample_interval_s: f64, dispatcher_name: impl Into<String>) -> Self {
        Self::new_with_services(world, &world.timetable, sample_interval_s, dispatcher_name)
    }

    /// Creates a trace recorder tracking an explicit service list (e.g. 307 passenger + 60 freight).
    pub fn new_with_services(
        world: &SimWorld,
        services: &[TrainService],
        sample_interval_s: f64,
        dispatcher_name: impl Into<String>,
    ) -> Self {
        let len = world.corridor_length_m;
        let geometry = build_trace_geometry(world);
        let trains_meta: Vec<TraceTrainMeta> = services
            .iter()
            .enumerate()
            .map(|(idx, svc)| {
                let is_up = svc.direction == CorridorDirection::Up;
                let consist = svc.consist_kind.to_consist();
                let corr_len = world
                    .corridor_lengths_m
                    .get(&svc.corridor)
                    .copied()
                    .unwrap_or(len);
                let scheduled_stops = svc
                    .stops
                    .iter()
                    .map(|st| TraceScheduledStop {
                        station_code: st.station_code.clone(),
                        chainage_m: round1(if is_up {
                            st.chainage_m
                        } else {
                            (corr_len - st.chainage_m).max(0.0)
                        }),
                        sch_arr_s: st.sch_arrival_s,
                        sch_dep_s: st.sch_departure_s,
                    })
                    .collect();
                TraceTrainMeta {
                    id: idx as u32,
                    train_no: svc.train_no.clone(),
                    name: svc.name.clone(),
                    source: svc.source.clone(),
                    corridor: if svc.corridor.is_empty() {
                        "Chord".to_string()
                    } else {
                        svc.corridor.clone()
                    },
                    consist: consist.name,
                    priority: format!("{:?}", svc.priority),
                    dir: if is_up { "UP".to_string() } else { "DOWN".to_string() },
                    length_m: round1(consist.length_m),
                    final_delay_s: 0.0,
                    scheduled_stops,
                }
            })
            .collect();

        let train_corridor_lens: Vec<f64> = services
            .iter()
            .map(|svc| {
                world
                    .corridor_lengths_m
                    .get(&svc.corridor)
                    .copied()
                    .unwrap_or(len)
            })
            .collect();
        let n_trains = services.len();
        Self {
            corridor_len: len,
            train_corridor_lens,
            sample_interval_s: sample_interval_s.max(1.0),
            dispatcher_name: dispatcher_name.into(),
            next_frame_t: 0.0,
            last_stringline_t: vec![-1e9; n_trains],
            stringlines: vec![Vec::new(); n_trains],
            frames: Vec::new(),
            pending_corridor_updates: Vec::new(),
            geometry,
            trains_meta,
        }
    }

    /// Updates a train's corridor tag (e.g. after dynamic Main<->Chord rerouting).
    pub fn set_train_corridor(&mut self, service_idx: usize, corridor: &str) {
        if let Some(m) = self.trains_meta.get_mut(service_idx) {
            m.corridor = corridor.to_string();
        }
        if let Some(slot) = self.train_corridor_lens.get_mut(service_idx) {
            if let Some(&clen) = self.geometry.corridor_lengths_m.get(corridor) {
                *slot = clen;
            }
        }
        self.pending_corridor_updates
            .push((service_idx as u32, corridor.to_string()));
    }

    /// Drains any dynamic corridor reassignments since the previous call.
    pub fn drain_corridor_updates(&mut self) -> Vec<(u32, String)> {
        std::mem::take(&mut self.pending_corridor_updates)
    }

    #[inline]
    fn to_corridor_m(&self, service_idx: usize, dir: CorridorDirection, s: f64) -> f64 {
        let clen = self
            .train_corridor_lens
            .get(service_idx)
            .copied()
            .unwrap_or(self.corridor_len);
        let raw = match dir {
            CorridorDirection::Up => s,
            CorridorDirection::Down => clen - s,
        };
        round1(raw.clamp(0.0, clen))
    }

    /// Records a stringline event point (e.g. station arrival, departure, or spawn).
    pub fn record_stringline_event(
        &mut self,
        t_s: f64,
        service_idx: usize,
        dir: CorridorDirection,
        head_dir_s: f64,
        speed_m_s: f64,
        delay_s: f64,
    ) {
        let head_m = self.to_corridor_m(service_idx, dir, head_dir_s);
        self.stringlines[service_idx].push([
            round1(t_s),
            head_m,
            round1(speed_m_s * 3.6),
            round1(delay_s),
        ]);
        self.last_stringline_t[service_idx] = t_s;
    }

    /// Periodically records VDU frames (every `sample_interval_s`) and 60 s stringline points.
    pub fn maybe_record_step(
        &mut self,
        t_s: f64,
        graph: &TrackGraph,
        ei: &InterlockingState,
        occupied: &HashSet<CircuitId>,
        samples: &[FrameTrainSample],
    ) {
        // Periodic 60 s stringline sampling
        for s in samples {
            if t_s - self.last_stringline_t[s.service_idx] >= 60.0 {
                self.record_stringline_event(
                    t_s,
                    s.service_idx,
                    s.direction,
                    s.head_dir_s,
                    s.speed_m_s,
                    s.delay_s,
                );
            }
        }

        if t_s + 1e-9 < self.next_frame_t {
            return;
        }
        while self.next_frame_t <= t_s + 1e-9 {
            self.next_frame_t += self.sample_interval_s;
        }

        let mut trains_vec = Vec::with_capacity(samples.len());
        for s in samples {
            let head_m = self.to_corridor_m(s.service_idx, s.direction, s.head_dir_s);
            let tail_m = self.to_corridor_m(s.service_idx, s.direction, s.tail_dir_s);
            let eoa_m = self.to_corridor_m(s.service_idx, s.direction, s.eoa_dir_s);
            // Encode dwelling + on_loop flags in last slot: 0=running main, 1=dwelling, 2=running loop, 3=dwelling loop
            let state_bits = (if s.dwelling { 1 } else { 0 }) + (if s.on_loop { 2 } else { 0 });
            trains_vec.push([
                s.service_idx as f64,
                head_m,
                tail_m,
                round1(s.speed_m_s * 3.6),
                round1(s.delay_s),
                eoa_m,
                if s.kavach_braking { 1.0 } else { 0.0 },
                state_bits as f64,
            ]);
        }

        let mut occupied_circuits: Vec<u32> = occupied.iter().map(|c| c.0).collect();
        occupied_circuits.sort_unstable();

        let mut locked_set: HashSet<u32> = HashSet::new();
        let mut overlap_set: HashSet<u32> = HashSet::new();
        for ar in ei.active_routes.values() {
            let def = &ei.routes[ar.route_id.index()];
            for &c in &def.path_circuits[ar.released_up_to..] {
                if !occupied.contains(&c) {
                    locked_set.insert(c.0);
                }
            }
            if !ar.overlap_released {
                for &c in def
                    .signal_overlap_circuits
                    .iter()
                    .chain(def.block_overlap_circuits.iter())
                {
                    if !occupied.contains(&c) && !locked_set.contains(&c.0) {
                        overlap_set.insert(c.0);
                    }
                }
            }
        }
        let mut locked_circuits: Vec<u32> = locked_set.into_iter().collect();
        locked_circuits.sort_unstable();
        let mut overlap_circuits: Vec<u32> = overlap_set.into_iter().collect();
        overlap_circuits.sort_unstable();

        let mut signal_aspects = Vec::new();
        for (i, &asp) in ei.aspects.iter().enumerate() {
            let code = match asp {
                Aspect::Red => 0,
                Aspect::Yellow => 1,
                Aspect::DoubleYellow => 2,
                Aspect::Green => 3,
            };
            if code != 0 {
                signal_aspects.push([i as u32, code]);
            }
        }

        let reversed_switches: Vec<u32> = graph
            .switch_positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == PointPosition::Reverse).then_some(i as u32))
            .collect();

        self.frames.push(TraceFrame {
            t_s: round1(t_s),
            trains: trains_vec,
            occupied_circuits,
            locked_circuits,
            overlap_circuits,
            signal_aspects,
            reversed_switches,
        });
    }

    /// Returns `{ meta, geometry, trains_meta }` matching `ReplayTrace` for live streaming viewers.
    pub fn header_parts(
        &self,
        corridor_name: &str,
        total_duration_s: f64,
        scheduled: usize,
        dispatcher_name: &str,
    ) -> (TraceMeta, TraceGeometry, Vec<TraceTrainMeta>) {
        let meta = TraceMeta {
            corridor_name: corridor_name.to_string(),
            corridor_length_m: round1(self.corridor_len),
            total_duration_s: round1(total_duration_s),
            sample_interval_s: self.sample_interval_s,
            dispatcher_name: dispatcher_name.to_string(),
            scheduled,
            completed: 0,
            spads: 0,
            collisions: 0,
            p50_delay_s: 0.0,
            p90_delay_s: 0.0,
            max_delay_s: 0.0,
            p50_runtime_ratio: 1.0,
        };
        (meta, self.geometry.clone(), self.trains_meta.clone())
    }

    /// Drains all buffered `TraceFrame`s accumulated since the previous call without clearing geometry.
    pub fn drain_frames(&mut self) -> Vec<TraceFrame> {
        std::mem::take(&mut self.frames)
    }

    /// Consumes the recorder and produces the final `ReplayTrace`.
    pub fn finish(mut self, metrics: &SimMetrics, total_duration_s: f64) -> ReplayTrace {
        // Populate final_delay_s on trains_meta from completed_records
        for rec in &metrics.completed_records {
            if let Some(tm) = self
                .trains_meta
                .iter_mut()
                .find(|m| m.train_no == rec.train_no)
            {
                tm.final_delay_s = round1(rec.final_delay_s);
            }
        }

        ReplayTrace {
            meta: TraceMeta {
                corridor_name: self.geometry.stations.first().map_or_else(
                    || "Corridor".to_string(),
                    |_| "Howrah–Barddhaman Chord (Eastern Railway)".to_string(),
                ),
                corridor_length_m: round1(self.corridor_len),
                total_duration_s: round1(total_duration_s),
                sample_interval_s: self.sample_interval_s,
                dispatcher_name: self.dispatcher_name,
                scheduled: metrics.trains_scheduled,
                completed: metrics.trains_completed,
                spads: metrics.spad_count,
                collisions: metrics.collision_count,
                p50_delay_s: round1(metrics.arrival_delay_p50_s),
                p90_delay_s: round1(metrics.arrival_delay_p90_s),
                max_delay_s: round1(metrics.arrival_delay_max_s),
                p50_runtime_ratio: (metrics.runtime_ratio_p50 * 1000.0).round() / 1000.0,
            },
            geometry: self.geometry,
            trains_meta: self.trains_meta,
            stringlines: self.stringlines,
            frames: self.frames,
        }
    }
}

impl ReplayTrace {
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
        let f = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let writer = BufWriter::new(f);
        serde_json::to_writer(writer, self)
            .map_err(|e| format!("failed to serialize ReplayTrace JSON: {e}"))
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let reader = BufReader::new(f);
        serde_json::from_reader(reader)
            .map_err(|e| format!("failed to parse ReplayTrace JSON: {e}"))
    }
}

fn build_trace_geometry(world: &SimWorld) -> TraceGeometry {
    let len = world.corridor_length_m;
    let g = &world.graph;

    let stations: Vec<TraceStation> = world
        .stations
        .iter()
        .map(|s| TraceStation {
            id: s.id,
            code: s.code.clone(),
            name: s.name.clone(),
            chainage_m: round1(s.chainage_m),
            lat: s.lat,
            lon: s.lon,
            has_loop: s.has_overtaking_loop,
        })
        .collect();

    let mut circuits = Vec::with_capacity(g.num_circuits());
    for i in 0..g.num_circuits() {
        let is_up = g.directions[i] != Direction::Down;
        let dir_s0 = g.chainage_start[i];
        let dir_s1 = dir_s0 + g.lengths[i];
        let (start_m, end_m) = if is_up {
            (dir_s0, dir_s1)
        } else {
            (len - dir_s1, len - dir_s0)
        };
        let track_role = match (g.kinds[i], is_up) {
            (TrackKind::Main, true) => "MainUp",
            (TrackKind::Main, false) => "MainDown",
            (TrackKind::Loop, true) => "LoopUp",
            (TrackKind::Loop, false) => "LoopDown",
            (TrackKind::SwitchZone, _) => "PointTc",
            (TrackKind::OverlapZone, _) => "Overlap",
        };
        circuits.push(TraceCircuit {
            id: i as u32,
            name: format!("TC-{i}"),
            start_m: round1(start_m.clamp(0.0, len)),
            end_m: round1(end_m.clamp(0.0, len)),
            track_role: track_role.to_string(),
            dir: if is_up { "UP".to_string() } else { "DOWN".to_string() },
        });
    }

    let signals: Vec<TraceSignal> = world
        .ei
        .signals
        .iter()
        .map(|s| {
            let cid = s.circuit_id.index();
            let is_up = g.directions[cid] != Direction::Down;
            let dir_s = g.chainage_start[cid] + s.offset_m;
            let chainage_m = if is_up { dir_s } else { len - dir_s };
            let track_role = match (g.kinds[cid], is_up) {
                (TrackKind::Loop, true) => "LoopUp",
                (TrackKind::Loop, false) => "LoopDown",
                (_, true) => "MainUp",
                (_, false) => "MainDown",
            };
            let sig_type = match s.signal_type {
                SignalType::Distant => "Distant",
                SignalType::InnerDistant => "InnerDistant",
                SignalType::Home => "Home",
                SignalType::Starter => "Starter",
                SignalType::AdvancedStarter => "AdvancedStarter",
                SignalType::AutomaticStop => "AutomaticStop",
            };
            TraceSignal {
                id: s.id.0,
                name: s.name.clone(),
                chainage_m: round1(chainage_m.clamp(0.0, len)),
                dir: if is_up { "UP".to_string() } else { "DOWN".to_string() },
                signal_type: sig_type.to_string(),
                track_role: track_role.to_string(),
            }
        })
        .collect();

    let switches: Vec<TraceSwitch> = world
        .ei
        .switch_circuits
        .iter()
        .enumerate()
        .map(|(i, cid)| {
            let idx = cid.index();
            let is_up = g.directions[idx] != Direction::Down;
            let dir_mid = g.chainage_start[idx] + 0.5 * g.lengths[idx];
            let chainage_m = if is_up { dir_mid } else { len - dir_mid };
            TraceSwitch {
                id: i as u32,
                name: format!("SW-{i}"),
                chainage_m: round1(chainage_m.clamp(0.0, len)),
                track_role: if is_up { "MainUp".to_string() } else { "MainDown".to_string() },
            }
        })
        .collect();

    let centerline = if !world.centerline.is_empty() {
        world.centerline.clone()
    } else {
        stations
            .iter()
            .map(|s| [s.lat, s.lon, s.chainage_m])
            .collect()
    };

    TraceGeometry {
        centerline,
        corridor_centerlines: world.corridor_centerlines.clone(),
        corridor_lengths_m: world.corridor_lengths_m.clone(),
        stations,
        circuits,
        signals,
        switches,
    }
}

#[inline]
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
