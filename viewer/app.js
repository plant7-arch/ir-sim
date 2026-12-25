// IR-Sim Electronic Interlocking (EI) VDU & COA Stringline Viewer
// Pure HTML5 Canvas + vanilla ES module (zero build tools required)

const DEFAULT_TRACE_URL = "./data/howrah_division_24h_rl.json";
const FCFS_BASELINE_URL = "./data/hwh_bwn_24h_fcfs_seed2000.json";
const CORRIDOR_COLORS = {
  Chord: "#38bdf8",
  Main: "#a78bfa",
  Tarakeswar: "#f59e0b",
  // ER Howrah Division (blues/teals)
  hwh_bwn_chord: "#38bdf8",
  hwh_bdc_bwn_main: "#0284c7",
  llh_brmh_branch: "#7dd3fc",
  she_tak_gogt: "#0ea5e9",
  bwn_bhw_sahibganj: "#14b8a6",
  rph_dumk_branch: "#2dd4bf",
  bdc_kwae_az_bhw: "#06b6d4",
  az_nht_link: "#67e8f9",
  bwn_kwae_branch: "#0d9488",
  amp_kwae_branch: "#5eead4",
  // ER Sealdah Division (ambers/oranges)
  sdah_rha_gede: "#f59e0b",
  rha_knj_lgl: "#f97316",
  klnp_stb_knj: "#fbbf24",
  ddj_bt_bnj: "#fb923c",
  bt_hnb_branch: "#fdba74",
  rha_bnj_branch: "#fcd34d",
  kyi_klym_spur: "#fde047",
  sdah_bln_dh: "#ea580c",
  bln_mjt_bgb: "#facc15",
  spr_cg_branch: "#d97706",
  brp_lkpr_nmka: "#eab308",
  kolkata_circular: "#fef08a",
  // SER Kharagpur Division (purples/magentas)
  hwh_kgp_rhe_main: "#a855f7",
  src_shm_branch: "#e879f9",
  src_amz_branch: "#c084fc",
  pku_tmz_hlz: "#ec4899",
  tmz_dgha_branch: "#f472b6",
  kgp_bls_bhc_main: "#9333ea",
  rop_bgy_branch: "#d946ef",
  kgp_mdn_branch: "#8b5cf6",
  bls_gnpr_spur: "#db2777",
  // Cross-Division & Cross-Zone Interchanges / Through-Routes (bright cyan)
  dkae_cc_link: "#00f5ff",
  bdc_nh_branch: "#22d3ee",
  adl_dkae_accl: "#00e5ff",
  sdah_dkae_bwn_thru: "#00f5ff",
  sdah_nh_bdc_bwn_thru: "#22d3ee",
  kgp_adl_dkae_bwn_thru: "#00e5ff",
  kgp_adl_dkae_rha_thru: "#00f5ff",
};

const COLORS = {
  bg: "#0b1017",
  grid: "#1b2533",
  tcFree: "#3b4656",
  tcLocked: "#e8edf5",
  tcOccupied: "#ff3b3b",
  tcOverlap: "#f5a623",
  sigRed: "#ff2e2e",
  sigYellow: "#ffd000",
  sigGreen: "#00e676",
  Premium: "#00d4ff",
  Express: "#ff6b9d",
  SuburbanEmu: "#38e54d",
  Freight: "#ffb703",
};

const state = {
  trace: null,
  fcfsTrace: null,
  traceCache: new Map(),
  t: 18000, // start at 05:00:00 morning rush
  playing: false,
  speed: 15,
  viewMode: "schematic", // "schematic" | "map"
  showEoa: true,
  showGtfs: false,
  compareVsFcfs: false,
  selectedCorridor: "All",
  followTrain: false,
  selectedTrainId: null,
  hoveredTrainId: null,

  // Schematic camera (chainage meters)
  camStartM: 0,
  camSpanM: 95100,

  // Geographic map camera
  mapZoom: 1.0,
  mapPanX: 0,
  mapPanY: 0,

  // Dragging state
  draggingVdu: false,
  dragLastX: 0,
  dragLastY: 0,
  draggingCoa: false,
  lastTimestamp: 0,

  // Lookup maps
  trainMetaById: new Map(),
  stationByCode: new Map(),
  renderedTrains: [], // [{id, x1, x2, y, h, row}] for hit-testing
};

// DOM references
const vduCanvas = document.getElementById("vdu-canvas");
const vduCtx = vduCanvas.getContext("2d");
const coaCanvas = document.getElementById("coa-canvas");
const coaCtx = coaCanvas.getContext("2d");
const tooltipEl = document.getElementById("vdu-tooltip");

const replaySelect = document.getElementById("replay-select");
const btnPlay = document.getElementById("btn-play");
const btnStepBack = document.getElementById("btn-step-back");
const btnStepFwd = document.getElementById("btn-step-fwd");
const speedSelect = document.getElementById("speed-select");
const clockDisplay = document.getElementById("clock-display");
const timeScrubber = document.getElementById("time-scrubber");
const btnViewMode = document.getElementById("btn-view-mode");
const chkEoa = document.getElementById("chk-eoa");
const chkGtfs = document.getElementById("chk-gtfs");
const chkCompareFcfs = document.getElementById("chk-compare-fcfs");
const corridorSelect = document.getElementById("corridor-select");
const chkFollow = document.getElementById("chk-follow");
const inspectorBody = document.getElementById("inspector-body");
const topDelayedList = document.getElementById("top-delayed-list");

function formatClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  const hh = Math.floor(s / 3600) % 24;
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

function formatDelay(sec) {
  const sign = sec >= 0 ? "+" : "-";
  const abs = Math.abs(Math.round(sec));
  if (abs >= 60) {
    return `${sign}${Math.floor(abs / 60)}m${String(abs % 60).padStart(2, "0")}s`;
  }
  return `${sign}${abs}s`;
}

function trainColor(meta) {
  return COLORS[meta.priority] || "#94a3b8";
}

function resizeCanvases() {
  for (const canvas of [vduCanvas, coaCanvas]) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    canvas.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  }
}

// Binary search for frame index at time t
function findFrameIndex(frames, t) {
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t_s <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Interpolate active trains between frame[idx] and frame[idx+1] for smooth 60 FPS motion
function getInterpolatedState(t) {
  const frames = state.trace.frames;
  if (!frames.length) return null;
  const idx = findFrameIndex(frames, t);
  const f0 = frames[idx];
  const f1 = frames[Math.min(idx + 1, frames.length - 1)];
  const dt = f1.t_s - f0.t_s;
  const alpha = dt > 1e-6 ? Math.max(0, Math.min(1, (t - f0.t_s) / dt)) : 0;

  const f1Map = new Map();
  for (const tr of f1.trains) f1Map.set(tr[0], tr);

  const trains = f0.trains.map((tr0) => {
    const tr1 = f1Map.get(tr0[0]);
    if (!tr1) return tr0;
    return [
      tr0[0],
      tr0[1] + (tr1[1] - tr0[1]) * alpha, // head_m
      tr0[2] + (tr1[2] - tr0[2]) * alpha, // tail_m
      tr0[3] + (tr1[3] - tr0[3]) * alpha, // speed_kmh
      tr0[4] + (tr1[4] - tr0[4]) * alpha, // delay_s
      tr0[5] + (tr1[5] - tr0[5]) * alpha, // eoa_m
      tr0[6], // kavach_braking
      tr0[7], // state_bits (bit0=dwelling, bit1=on_loop)
    ];
  });

  return {
    frame: f0,
    trains,
    occupiedSet: new Set(f0.occupied_circuits),
    lockedSet: new Set(f0.locked_circuits),
    overlapSet: new Set(f0.overlap_circuits),
    aspectMap: new Map(f0.signal_aspects),
    reversedSet: new Set(f0.reversed_switches),
  };
}

// Interpolate (lat, lon) along OSM centerline for a given chainage_m and corridor
function chainageToLatLon(chainageM, corridorName = "Chord") {
  const corrCls = state.trace.geometry.corridor_centerlines;
  const cl = (corrCls && corrCls[corridorName] && corrCls[corridorName].length)
    ? corrCls[corridorName]
    : state.trace.geometry.centerline;
  let lo = 0;
  let hi = cl.length - 1;
  while (lo < hi - 1) {
    const mid = (lo + hi) >> 1;
    if (cl[mid][2] <= chainageM) lo = mid;
    else hi = mid;
  }
  const p0 = cl[lo];
  const p1 = cl[hi];
  const span = p1[2] - p0[2];
  const f = span > 1e-6 ? Math.max(0, Math.min(1, (chainageM - p0[2]) / span)) : 0;
  return [p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f];
}

// --- EI Schematic View Renderer ---
function drawSchematic(ctx, w, h, snap) {
  ctx.fillStyle = COLORS.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 44;
  const padR = 24;
  const plotW = Math.max(10, w - padL - padR);
  const xOf = (m) => padL + ((m - state.camStartM) / state.camSpanM) * plotW;

  // Track Y lanes: UP Loop (top), UP Main, DOWN Main, DOWN Loop (bottom)
  const yUpLoop = h * 0.24;
  const yUpMain = h * 0.40;
  const yDnMain = h * 0.62;
  const yDnLoop = h * 0.78;

  const laneY = (role, dir) => {
    if (role === "LoopUp") return yUpLoop;
    if (role === "LoopDown") return yDnLoop;
    return dir === "UP" ? yUpMain : yDnMain;
  };

  // Subtle km grid
  const kmStep = state.camSpanM > 40000 ? 10000 : state.camSpanM > 12000 ? 2000 : 500;
  const firstKm = Math.ceil(state.camStartM / kmStep) * kmStep;
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.fillStyle = "#52657d";
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "center";
  for (let m = firstKm; m <= state.camStartM + state.camSpanM; m += kmStep) {
    const x = xOf(m);
    ctx.beginPath();
    ctx.moveTo(x, 22);
    ctx.lineTo(x, h - 18);
    ctx.stroke();
    ctx.fillText(`${(m / 1000).toFixed(kmStep < 1000 ? 1 : 0)} km`, x, h - 5);
  }

  // Lane labels on left
  ctx.textAlign = "left";
  ctx.fillStyle = "#6e849e";
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillText("UP LP", 4, yUpLoop + 3);
  ctx.fillText("UP MN", 4, yUpMain + 3);
  ctx.fillText("DN MN", 4, yDnMain + 3);
  ctx.fillText("DN LP", 4, yDnLoop + 3);

  // Station vertical markers & labels
  const showAllStations = state.camSpanM < 30000;
  ctx.textAlign = "center";
  for (const st of state.trace.geometry.stations) {
    if (st.chainage_m < state.camStartM - 500 || st.chainage_m > state.camStartM + state.camSpanM + 500) continue;
    if (!showAllStations && !st.has_loop) continue;
    const x = xOf(st.chainage_m);
    ctx.strokeStyle = st.has_loop ? "#2c3d54" : "#1a2433";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, 22);
    ctx.lineTo(x, h - 18);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = st.has_loop ? "#d7e3f2" : "#7f92aa";
    ctx.font = st.has_loop ? "bold 11px ui-monospace, monospace" : "10px ui-monospace, monospace";
    ctx.fillText(st.code, x, 14);
  }

  // Draw turnout diagonals connecting Main <-> Loop at each loop station
  ctx.lineWidth = 2;
  for (const st of state.trace.geometry.stations) {
    if (!st.has_loop || st.code === "HWH" || st.code === "BWN") continue;
    const xL0 = xOf(st.chainage_m - 425);
    const xL1 = xOf(st.chainage_m - 375);
    const xR0 = xOf(st.chainage_m + 375);
    const xR1 = xOf(st.chainage_m + 425);
    ctx.strokeStyle = COLORS.tcFree;
    for (const [ym, yl] of [[yUpMain, yUpLoop], [yDnMain, yDnLoop]]) {
      ctx.beginPath();
      ctx.moveTo(xL0, ym);
      ctx.lineTo(xL1, yl);
      ctx.moveTo(xR0, yl);
      ctx.lineTo(xR1, ym);
      ctx.stroke();
    }
  }

  // Draw track circuits with authentic EI colors
  for (const c of state.trace.geometry.circuits) {
    if (c.end_m < state.camStartM || c.start_m > state.camStartM + state.camSpanM) continue;
    const x1 = xOf(c.start_m);
    const x2 = xOf(c.end_m);
    const y = laneY(c.track_role, c.dir);

    let color = COLORS.tcFree;
    let lw = 3;
    if (snap.occupiedSet.has(c.id)) {
      color = COLORS.tcOccupied;
      lw = 5;
    } else if (snap.lockedSet.has(c.id)) {
      color = COLORS.tcLocked;
      lw = 4;
    } else if (snap.overlapSet.has(c.id)) {
      color = COLORS.tcOverlap;
      lw = 4;
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(x1 + 0.5, y);
    ctx.lineTo(Math.max(x1 + 1.5, x2 - 0.5), y);
    ctx.stroke();
  }

  // Draw 4-aspect MACLS signal icons (when zoomed in enough or at stations)
  const showAllSignals = state.camSpanM < 35000;
  for (const sig of state.trace.geometry.signals) {
    if (sig.chainage_m < state.camStartM || sig.chainage_m > state.camStartM + state.camSpanM) continue;
    if (!showAllSignals && sig.signal_type === "AutomaticStop") continue;
    const x = xOf(sig.chainage_m);
    const yBase = laneY(sig.track_role, sig.dir);
    const ySig = sig.dir === "UP" ? yBase - 12 : yBase + 12;
    const asp = snap.aspectMap.get(sig.id) ?? 0;

    if (asp === 2) {
      // DoubleYellow: stacked double yellow lights
      ctx.fillStyle = COLORS.sigYellow;
      ctx.beginPath();
      ctx.arc(x, ySig - 2.5, 2.3, 0, Math.PI * 2);
      ctx.arc(x, ySig + 2.5, 2.3, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle =
        asp === 3 ? COLORS.sigGreen : asp === 1 ? COLORS.sigYellow : COLORS.sigRed;
      ctx.beginPath();
      ctx.arc(x, ySig, 3.0, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Draw active trains to exact physical tail_m..head_m length (min 8 px for visibility)
  state.renderedTrains = [];
  for (const tr of snap.trains) {
    const [id, headM, tailM, speedKmh, delayS, eoaM, kavachBrk, stateBits] = tr;
    const meta = state.trainMetaById.get(id);
    if (!meta) continue;
    const onLoop = (stateBits & 2) !== 0;
    const y =
      meta.dir === "UP"
        ? onLoop ? yUpLoop : yUpMain
        : onLoop ? yDnLoop : yDnMain;

    const xHead = xOf(headM);
    const xTail = xOf(tailM);
    let x1 = Math.min(xHead, xTail);
    let x2 = Math.max(xHead, xTail);
    if (x2 - x1 < 9) {
      const mid = 0.5 * (x1 + x2);
      x1 = mid - 4.5;
      x2 = mid + 4.5;
    }
    if (x2 < padL - 20 || x1 > w + 20) continue;

    // Optional Kavach EoA target line ahead of train nose
    if (state.showEoa) {
      const xEoa = xOf(eoaM);
      ctx.strokeStyle = kavachBrk ? "#ff5252" : "rgba(0, 212, 255, 0.35)";
      ctx.lineWidth = kavachBrk ? 2 : 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xHead, y);
      ctx.lineTo(xEoa, y);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const isSelected = id === state.selectedTrainId;
    const isHovered = id === state.hoveredTrainId;
    const barH = isSelected ? 13 : 10;

    ctx.fillStyle = trainColor(meta);
    ctx.fillRect(x1, y - barH / 2, x2 - x1, barH);

    if (isSelected || isHovered || kavachBrk) {
      ctx.strokeStyle = isSelected ? "#ffffff" : kavachBrk ? "#ff2e2e" : "#cfe8ff";
      ctx.lineWidth = isSelected ? 2 : 1.3;
      ctx.strokeRect(x1 - 1, y - barH / 2 - 1, x2 - x1 + 2, barH + 2);
    }

    // Train number label
    if (isSelected || state.camSpanM < 35000 || x2 - x1 > 28) {
      ctx.fillStyle = isSelected ? "#ffffff" : "#d9e6f2";
      ctx.font = "bold 10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(meta.train_no, 0.5 * (x1 + x2), y - barH / 2 - 4);
    }

    state.renderedTrains.push({ id, x1, x2, y, h: barH + 8, row: tr });
  }
}

// --- Geographic OSM Map View Renderer ---
function drawGeoMap(ctx, w, h, snap) {
  ctx.fillStyle = COLORS.bg;
  ctx.fillRect(0, 0, w, h);

  const corrCls = state.trace.geometry.corridor_centerlines;
  const linesToDraw =
    corrCls && Object.keys(corrCls).length > 0
      ? Object.entries(corrCls)
      : [["Chord", state.trace.geometry.centerline]];

  let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
  for (const [, cl] of linesToDraw) {
    for (const [lat, lon] of cl) {
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
    }
  }

  const pad = 36;
  const spanLon = Math.max(1e-4, maxLon - minLon);
  const spanLat = Math.max(1e-4, maxLat - minLat);
  const scale = Math.min((w - 2 * pad) / spanLon, (h - 2 * pad) / spanLat) * state.mapZoom;
  const cx = w / 2 + state.mapPanX;
  const cy = h / 2 + state.mapPanY;
  const midLon = 0.5 * (minLon + maxLon);
  const midLat = 0.5 * (minLat + maxLat);

  const proj = (lat, lon) => [
    cx + (lon - midLon) * scale,
    cy - (lat - midLat) * scale,
  ];

  // Draw all real OSM corridor polylines simultaneously (Chord, Main, Tarakeswar)
  for (const [corrName, cl] of linesToDraw) {
    ctx.strokeStyle = CORRIDOR_COLORS[corrName] || "#4b5d75";
    ctx.lineWidth = 3;
    ctx.globalAlpha = 0.72;
    ctx.beginPath();
    cl.forEach(([lat, lon], i) => {
      const [x, y] = proj(lat, lon);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;

  // Draw trains on geographic map along their actual assigned corridor
  state.renderedTrains = [];
  for (const st of state.trace.geometry.stations) {
    const [x, y] = proj(st.lat, st.lon);
    ctx.fillStyle = st.has_loop ? "#e2ecf8" : "#6b809a";
    ctx.beginPath();
    ctx.arc(x, y, st.has_loop ? 4 : 2, 0, Math.PI * 2);
    ctx.fill();
    if (st.has_loop || state.mapZoom > 2.2) {
      ctx.fillStyle = st.has_loop ? "#ffffff" : "#8fa4bd";
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(st.code, x + 6, y + 3);
    }
  }

  for (const tr of snap.trains) {
    const [id, headM, _tailM, _spd, _dly, _eoa, kavachBrk] = tr;
    const meta = state.trainMetaById.get(id);
    if (!meta) continue;
    const corr = meta.corridor || "Chord";
    const [lat, lon] = chainageToLatLon(headM, corr);
    const [x, y] = proj(lat, lon);
    const offset = meta.dir === "UP" ? -4 : 4;
    const isSel = id === state.selectedTrainId;

    ctx.fillStyle = trainColor(meta);
    ctx.beginPath();
    ctx.arc(x + offset, y + offset, isSel ? 6.5 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    if (isSel || kavachBrk) {
      ctx.strokeStyle = isSel ? "#ffffff" : "#ff3b3b";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    if (isSel) {
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.fillText(meta.train_no, x + offset + 8, y + offset - 6);
    }
    state.renderedTrains.push({
      id,
      x1: x + offset - 7,
      x2: x + offset + 7,
      y: y + offset,
      h: 14,
      row: tr,
    });
  }
}

// --- COA Time-Distance Stringline Chart Renderer ---
function drawCoaStringline(ctx, w, h) {
  ctx.fillStyle = "#0a0f16";
  ctx.fillRect(0, 0, w, h);

  const padL = 52;
  const padR = 16;
  const padT = 10;
  const padB = 22;
  const plotW = Math.max(10, w - padL - padR);
  const plotH = Math.max(10, h - padT - padB);
  const maxT = 86400;
  const corrLens = state.trace.geometry.corridor_lengths_m || {};
  const maxM =
    state.selectedCorridor !== "All" && corrLens[state.selectedCorridor]
      ? corrLens[state.selectedCorridor]
      : state.trace.meta.corridor_length_m;

  const xOfT = (sec) => padL + (Math.min(sec, maxT) / maxT) * plotW;
  const yOfM = (m) => padT + plotH - (m / maxM) * plotH;

  // Vertical hour gridlines
  ctx.strokeStyle = "#17202e";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#6b7e96";
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "center";
  for (let hr = 0; hr <= 24; hr += 2) {
    const x = xOfT(hr * 3600);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.fillText(`${String(hr).padStart(2, "0")}:00`, x, h - 6);
  }

  // Horizontal station lines for major stations
  ctx.textAlign = "right";
  for (const st of state.trace.geometry.stations) {
    if (!st.has_loop) continue;
    const y = yOfM(st.chainage_m);
    ctx.strokeStyle = "#1d293a";
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = "#91a4bc";
    ctx.fillText(st.code, padL - 6, y + 3);
  }

  // Optional dashed GTFS scheduled lines
  if (state.showGtfs) {
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    for (const meta of state.trace.trains_meta) {
      const isSel = meta.id === state.selectedTrainId;
      ctx.strokeStyle = isSel ? "rgba(255,255,255,0.65)" : "rgba(148,163,184,0.18)";
      ctx.beginPath();
      meta.scheduled_stops.forEach((st, i) => {
        const x = xOfT(st.sch_arr_s);
        const y = yOfM(st.chainage_m);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // Actual simulated trajectories (filtered by selected corridor when applicable)
  state.trace.stringlines.forEach((pts, idx) => {
    if (pts.length < 2) return;
    const meta = state.trainMetaById.get(idx);
    if (!meta) return;
    const metaCorr = meta.corridor || "Chord";
    if (state.selectedCorridor !== "All" && metaCorr !== state.selectedCorridor) return;
    const isSel = idx === state.selectedTrainId;
    ctx.strokeStyle = isSel ? "#ffffff" : trainColor(meta);
    ctx.globalAlpha = isSel ? 1.0 : 0.72;
    ctx.lineWidth = isSel ? 2.6 : 1.25;
    ctx.beginPath();
    pts.forEach(([ts, hm], i) => {
      const x = xOfT(ts);
      const y = yOfM(hm);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  ctx.globalAlpha = 1.0;

  // Optional FCFS baseline overlay for the selected train
  if (state.compareVsFcfs && state.fcfsTrace && state.selectedTrainId !== null) {
    const fcfsPts = state.fcfsTrace.stringlines[state.selectedTrainId];
    if (fcfsPts && fcfsPts.length >= 2) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      fcfsPts.forEach(([ts, hm], i) => {
        const x = xOfT(ts);
        const y = yOfM(hm);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }
  }

  // Live playhead
  const px = xOfT(Math.min(state.t, maxT));
  ctx.strokeStyle = "#00d4ff";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(px, padT);
  ctx.lineTo(px, padT + plotH);
  ctx.stroke();
}

// --- HUD & Inspector Updates ---
function updateHud(snap) {
  clockDisplay.textContent = formatClock(state.t);
  timeScrubber.value = String(Math.floor(state.t));

  document.getElementById("kpi-active").textContent = String(snap.trains.length);
  let doneNow = 0;
  for (const pts of state.trace.stringlines) {
    if (pts.length > 0 && pts[pts.length - 1][0] <= state.t) {
      doneNow += 1;
    }
  }
  document.getElementById("kpi-done").textContent =
    `${doneNow}/${state.trace.stringlines.length}`;
  document.getElementById("kpi-p50").textContent = formatDelay(state.trace.meta.p50_delay_s);
  document.getElementById("kpi-max").textContent = formatDelay(state.trace.meta.max_delay_s);
  const kavachNow = snap.trains.filter((tr) => tr[6] > 0.5).length;
  document.getElementById("kpi-kavach").textContent = String(kavachNow);
  document.getElementById("kpi-spads").textContent = String(state.trace.meta.spads);
  document.getElementById("kpi-coll").textContent = String(state.trace.meta.collisions);

  updateInspector(snap);
}

function updateInspector(snap) {
  if (state.selectedTrainId === null) return;
  const meta = state.trainMetaById.get(state.selectedTrainId);
  if (!meta) return;
  const activeRow = snap.trains.find((tr) => tr[0] === state.selectedTrainId);

  const color = trainColor(meta);
  if (!activeRow) {
    inspectorBody.innerHTML = `
      <div class="insp-title">${meta.train_no} · ${meta.name}</div>
      <div class="insp-sub">
        <span class="badge" style="background:${color}22;color:${color}">${meta.priority}</span>
        <span>${meta.dir} · ${meta.consist} (${meta.length_m} m)</span>
      </div>
      <div class="insp-card">
        <div class="insp-k">STATUS AT ${formatClock(state.t)}</div>
        <div class="insp-v" style="color:#7f92aa">Not active on corridor</div>
        <div class="insp-k" style="margin-top:6px">FINAL ARRIVAL DELAY</div>
        <div class="insp-v">${formatDelay(meta.final_delay_s)}</div>
      </div>
    `;
    return;
  }

  const [_id, headM, _tailM, speedKmh, delayS, eoaM, kavachBrk, stateBits] = activeRow;
  const dwelling = (stateBits & 1) !== 0;
  const onLoop = (stateBits & 2) !== 0;
  const distToEoa = Math.abs(eoaM - headM);
  const nextStop = meta.scheduled_stops.find((s) =>
    meta.dir === "UP" ? s.chainage_m >= headM - 50 : s.chainage_m <= headM + 50
  );

  inspectorBody.innerHTML = `
    <div class="insp-title">${meta.train_no} · ${meta.name}</div>
    <div class="insp-sub">
      <span class="badge" style="background:${color}22;color:${color}">${meta.priority}</span>
      <span>${meta.dir} · ${meta.consist} (${meta.length_m} m)</span>
    </div>
    <div class="insp-grid">
      <div class="insp-card">
        <div class="insp-k">SPEED</div>
        <div class="insp-v">${speedKmh.toFixed(1)} km/h</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">LIVE DELAY</div>
        <div class="insp-v" style="color:${delayS > 120 ? "#ff3b3b" : "#00e676"}">${formatDelay(delayS)}</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">POSITION</div>
        <div class="insp-v">${(headM / 1000).toFixed(2)} km${onLoop ? " (LOOP)" : ""}</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">KAVACH ATP</div>
        <div class="insp-v" style="color:${kavachBrk ? "#f5a623" : "#00e676"}">${kavachBrk ? "BRAKING" : dwelling ? "DWELL" : "NORMAL"}</div>
      </div>
    </div>
    <div class="insp-card" style="margin-bottom:8px">
      <div class="insp-k">DISTANCE TO EoA</div>
      <div class="insp-v">${distToEoa.toFixed(0)} m (EoA @ ${(eoaM / 1000).toFixed(2)} km)</div>
    </div>
    ${
      nextStop
        ? `<div class="insp-card">
             <div class="insp-k">NEXT STOP</div>
             <div class="insp-v">${nextStop.station_code} @ ${(nextStop.chainage_m / 1000).toFixed(1)} km</div>
             <div class="insp-k" style="margin-top:4px">GTFS ARR ${formatClock(nextStop.sch_arr_s)} · DEP ${formatClock(nextStop.sch_dep_s)}</div>
           </div>`
        : ""
    }
  `;
}

function populateTopDelayed() {
  const sorted = [...state.trace.trains_meta].sort((a, b) => b.final_delay_s - a.final_delay_s);
  topDelayedList.innerHTML = "";
  for (const m of sorted.slice(0, 5)) {
    const el = document.createElement("div");
    el.className = "delayed-item";
    el.innerHTML = `
      <div>
        <div class="d-name">${m.train_no} · ${m.name}</div>
        <div class="d-sub">${m.dir} · ${m.priority} · ${m.scheduled_stops.length} stops</div>
      </div>
      <div class="d-val">${formatDelay(m.final_delay_s)}</div>
    `;
    el.addEventListener("click", () => focusTrain(m.id));
    topDelayedList.appendChild(el);
  }
}

function focusTrain(trainId) {
  state.selectedTrainId = trainId;
  const pts = state.trace.stringlines[trainId];
  if (pts && pts.length > 0) {
    // Jump to ~35% through the train's journey so it is active in mid-corridor
    const mid = pts[Math.min(pts.length - 1, Math.floor(pts.length * 0.35))];
    state.t = mid[0];
    state.camSpanM = 12000;
    state.camStartM = Math.max(0, Math.min(state.trace.meta.corridor_length_m - 12000, mid[1] - 6000));
  }
}

function jumpToStation(code) {
  const len = state.trace.meta.corridor_length_m;
  if (code === "full") {
    state.camStartM = 0;
    state.camSpanM = len;
    state.mapZoom = 1.0;
    state.mapPanX = 0;
    state.mapPanY = 0;
    return;
  }
  const st = state.stationByCode.get(code);
  if (!st) return;
  state.camSpanM = 4000;
  state.camStartM = Math.max(0, Math.min(len - 4000, st.chainage_m - 2000));
}

// --- Event Wiring ---
function wireControls() {
  btnPlay.addEventListener("click", () => {
    state.playing = !state.playing;
    btnPlay.textContent = state.playing ? "Pause" : "Play";
  });

  btnStepBack.addEventListener("click", () => {
    state.t = Math.max(0, state.t - 5);
  });

  btnStepFwd.addEventListener("click", () => {
    state.t = Math.min(state.trace.meta.total_duration_s, state.t + 5);
  });

  speedSelect.addEventListener("change", () => {
    state.speed = Number(speedSelect.value);
  });

  timeScrubber.addEventListener("input", () => {
    state.t = Number(timeScrubber.value);
  });

  btnViewMode.addEventListener("click", () => {
    state.viewMode = state.viewMode === "schematic" ? "map" : "schematic";
    btnViewMode.textContent =
      state.viewMode === "schematic" ? "EI Schematic View" : "Geographic OSM Map View";
    document.getElementById("vdu-title").textContent =
      state.viewMode === "schematic"
        ? "EI TRACK-CIRCUIT & 4-ASPECT MACLS VDU"
        : "GEOGRAPHIC OSM CORRIDOR MAP (HWH – BWN CHORD)";
  });

  chkEoa.addEventListener("change", () => {
    state.showEoa = chkEoa.checked;
  });

  chkGtfs.addEventListener("change", () => {
    state.showGtfs = chkGtfs.checked;
  });

  chkCompareFcfs.addEventListener("change", async () => {
    state.compareVsFcfs = chkCompareFcfs.checked;
    if (state.compareVsFcfs && !state.fcfsTrace) {
      await ensureFcfsBaseline();
    }
  });

  replaySelect.addEventListener("change", async () => {
    await loadTrace(replaySelect.value, false);
  });

  if (corridorSelect) {
    corridorSelect.addEventListener("change", () => {
      state.selectedCorridor = corridorSelect.value;
    });
  }

  chkFollow.addEventListener("change", () => {
    state.followTrain = chkFollow.checked;
  });

  document.querySelectorAll(".jump-btn").forEach((btn) => {
    btn.addEventListener("click", () => jumpToStation(btn.dataset.jump));
  });

  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") {
      e.preventDefault();
      btnPlay.click();
    } else if (e.code === "ArrowLeft") {
      state.t = Math.max(0, state.t - 5);
    } else if (e.code === "ArrowRight") {
      state.t = Math.min(state.trace.meta.total_duration_s, state.t + 5);
    }
  });

  // VDU zoom + drag pan + hover/click train selection
  vduCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = vduCanvas.getBoundingClientRect();
    const factor = e.deltaY > 0 ? 1.2 : 0.82;
    if (state.viewMode === "schematic") {
      const padL = 44;
      const plotW = Math.max(10, rect.width - padL - 24);
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / plotW));
      const anchorM = state.camStartM + frac * state.camSpanM;
      const len = state.trace.meta.corridor_length_m;
      const newSpan = Math.max(1200, Math.min(len, state.camSpanM * factor));
      state.camSpanM = newSpan;
      state.camStartM = Math.max(0, Math.min(len - newSpan, anchorM - frac * newSpan));
    } else {
      state.mapZoom = Math.max(0.7, Math.min(18, state.mapZoom / factor));
    }
  });

  vduCanvas.addEventListener("mousedown", (e) => {
    state.draggingVdu = true;
    state.dragLastX = e.clientX;
    state.dragLastY = e.clientY;
  });

  window.addEventListener("mouseup", () => {
    state.draggingVdu = false;
    state.draggingCoa = false;
  });

  vduCanvas.addEventListener("mousemove", (e) => {
    const rect = vduCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (state.draggingVdu) {
      const dx = e.clientX - state.dragLastX;
      const dy = e.clientY - state.dragLastY;
      state.dragLastX = e.clientX;
      state.dragLastY = e.clientY;
      if (state.viewMode === "schematic") {
        const plotW = Math.max(10, rect.width - 68);
        const dm = -(dx / plotW) * state.camSpanM;
        const len = state.trace.meta.corridor_length_m;
        state.camStartM = Math.max(0, Math.min(len - state.camSpanM, state.camStartM + dm));
      } else {
        state.mapPanX += dx;
        state.mapPanY += dy;
      }
      return;
    }

    // Hover hit test
    let found = null;
    for (const rt of state.renderedTrains) {
      if (mx >= rt.x1 - 4 && mx <= rt.x2 + 4 && Math.abs(my - rt.y) <= rt.h / 2 + 3) {
        found = rt;
        break;
      }
    }
    if (found) {
      state.hoveredTrainId = found.id;
      const meta = state.trainMetaById.get(found.id);
      tooltipEl.classList.remove("hidden");
      tooltipEl.style.left = `${Math.min(rect.width - 180, mx + 12)}px`;
      tooltipEl.style.top = `${Math.max(8, my - 38)}px`;
      tooltipEl.textContent = `${meta.train_no} ${meta.name}\n${found.row[3].toFixed(1)} km/h | ${formatDelay(found.row[4])}`;
    } else {
      state.hoveredTrainId = null;
      tooltipEl.classList.add("hidden");
    }
  });

  vduCanvas.addEventListener("click", (e) => {
    const rect = vduCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    for (const rt of state.renderedTrains) {
      if (mx >= rt.x1 - 4 && mx <= rt.x2 + 4 && Math.abs(my - rt.y) <= rt.h / 2 + 3) {
        state.selectedTrainId = rt.id;
        return;
      }
    }
  });

  // COA Stringline seek & click-to-select trajectory
  const seekFromCoa = (e, allowSelectTrain) => {
    const rect = coaCanvas.getBoundingClientRect();
    const padL = 52;
    const padR = 16;
    const padT = 10;
    const padB = 22;
    const plotW = Math.max(10, rect.width - padL - padR);
    const plotH = Math.max(10, rect.height - padT - padB);
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const frac = Math.max(0, Math.min(1, (mx - padL) / plotW));
    state.t = frac * 86400;

    if (allowSelectTrain) {
      const corrLens = state.trace.geometry.corridor_lengths_m || {};
  const maxM =
    state.selectedCorridor !== "All" && corrLens[state.selectedCorridor]
      ? corrLens[state.selectedCorridor]
      : state.trace.meta.corridor_length_m;
      let bestId = null;
      let bestDist = 14;
      state.trace.stringlines.forEach((pts, idx) => {
        for (const [ts, hm] of pts) {
          const px = padL + (Math.min(ts, 86400) / 86400) * plotW;
          const py = padT + plotH - (hm / maxM) * plotH;
          const d = Math.hypot(px - mx, py - my);
          if (d < bestDist) {
            bestDist = d;
            bestId = idx;
          }
        }
      });
      if (bestId !== null) {
        state.selectedTrainId = bestId;
      }
    }
  };

  coaCanvas.addEventListener("mousedown", (e) => {
    state.draggingCoa = true;
    seekFromCoa(e, true);
  });

  coaCanvas.addEventListener("mousemove", (e) => {
    if (state.draggingCoa) seekFromCoa(e, false);
  });

  window.addEventListener("resize", resizeCanvases);
}

// --- Main 60 FPS Render Loop ---
function renderLoop(ts) {
  if (state.lastTimestamp === 0) state.lastTimestamp = ts;
  const dtReal = Math.min(0.1, (ts - state.lastTimestamp) / 1000);
  state.lastTimestamp = ts;

  if (state.playing && state.trace) {
    state.t += dtReal * state.speed;
    if (state.t > state.trace.meta.total_duration_s) {
      state.t = 0;
    }
  }

  if (state.trace) {
    const snap = getInterpolatedState(state.t);
    if (snap) {
      if (state.followTrain && state.selectedTrainId !== null) {
        const activeRow = snap.trains.find((tr) => tr[0] === state.selectedTrainId);
        if (activeRow) {
          const len = state.trace.meta.corridor_length_m;
          state.camStartM = Math.max(
            0,
            Math.min(len - state.camSpanM, activeRow[1] - state.camSpanM * 0.5)
          );
        }
      }

      const vRect = vduCanvas.getBoundingClientRect();
      if (state.viewMode === "schematic") {
        drawSchematic(vduCtx, vRect.width, vRect.height, snap);
      } else {
        drawGeoMap(vduCtx, vRect.width, vRect.height, snap);
      }

      const cRect = coaCanvas.getBoundingClientRect();
      drawCoaStringline(coaCtx, cRect.width, cRect.height);
      updateHud(snap);
    }
  }

  requestAnimationFrame(renderLoop);
}

async function fetchTraceCached(url) {
  if (state.traceCache.has(url)) {
    return state.traceCache.get(url);
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
  const data = await resp.json();
  state.traceCache.set(url, data);
  return data;
}

async function ensureFcfsBaseline() {
  try {
    state.fcfsTrace = await fetchTraceCached(FCFS_BASELINE_URL);
  } catch (err) {
    console.warn("Could not load FCFS baseline trace:", err);
  }
}

async function loadTrace(url, resetCamera) {
  const subtitle = document.getElementById("corridor-subtitle");
  subtitle.textContent = `Loading ${url}...`;
  try {
    const data = await fetchTraceCached(url);
    state.trace = data;
    if (url === FCFS_BASELINE_URL) {
      state.fcfsTrace = data;
    }
    if (resetCamera) {
      state.camStartM = 0;
      state.camSpanM = data.meta.corridor_length_m;
    }
    timeScrubber.max = String(Math.floor(data.meta.total_duration_s));
    state.trainMetaById.clear();
    state.stationByCode.clear();
    for (const m of data.trains_meta) state.trainMetaById.set(m.id, m);
    for (const s of data.geometry.stations) state.stationByCode.set(s.code, s);

    subtitle.textContent =
      `${data.meta.corridor_name} · ${(data.meta.corridor_length_m / 1000).toFixed(1)} km · ${data.meta.dispatcher_name}`;
    populateTopDelayed();
  } catch (err) {
    subtitle.textContent = `Failed to load ${url}`;
    console.error(err);
  }
}

async function init() {
  resizeCanvases();
  wireControls();
  const initialUrl = replaySelect ? replaySelect.value : DEFAULT_TRACE_URL;
  await loadTrace(initialUrl, true);
  requestAnimationFrame(renderLoop);
}

init();
