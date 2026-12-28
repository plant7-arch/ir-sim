// IR-Sim Live WebAssembly EI VDU, Geographic Map & COA Stringline Console
// Pure HTML5 Canvas + MapLibre GL + vanilla ES module (zero JS build tools required)

const DELAY_PROFILE_URL = "./assets/hwh_bwn_delay_profile.json";
const WEIGHTS_URL = "./assets/best_multidiv_gnn.bin";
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

const TERRAIN_CORRIDOR_COLORS = {
  Chord: "#f59e0b",
  Main: "#fbbf24",
  Tarakeswar: "#fb923c",
  // ER Howrah Division (warm amber/gold — unmistakable railway lines over green terrain)
  hwh_bwn_chord: "#f59e0b",
  hwh_bdc_bwn_main: "#fbbf24",
  llh_brmh_branch: "#fde047",
  she_tak_gogt: "#fb923c",
  bwn_bhw_sahibganj: "#f97316",
  rph_dumk_branch: "#fdba74",
  bdc_kwae_az_bhw: "#eab308",
  az_nht_link: "#fcd34d",
  bwn_kwae_branch: "#f59e0b",
  amp_kwae_branch: "#fbbf24",
  // ER Sealdah Division (crisp coral/rose)
  sdah_rha_gede: "#fb7185",
  rha_knj_lgl: "#f43f5e",
  klnp_stb_knj: "#fda4af",
  ddj_bt_bnj: "#f87171",
  bt_hnb_branch: "#fca5a5",
  rha_bnj_branch: "#fb7185",
  kyi_klym_spur: "#fda4af",
  sdah_bln_dh: "#ef4444",
  bln_mjt_bgb: "#f87171",
  spr_cg_branch: "#fb7185",
  brp_lkpr_nmka: "#f43f5e",
  kolkata_circular: "#fecdd3",
  // SER Kharagpur Division (vivid magenta/violet)
  hwh_kgp_rhe_main: "#d946ef",
  src_shm_branch: "#f0abfc",
  src_amz_branch: "#e879f9",
  pku_tmz_hlz: "#ec4899",
  tmz_dgha_branch: "#f472b6",
  kgp_bls_bhc_main: "#c084fc",
  rop_bgy_branch: "#e879f9",
  kgp_mdn_branch: "#d946ef",
  bls_gnpr_spur: "#f472b6",
  // Cross-Division Interchanges (bright ivory-gold)
  dkae_cc_link: "#fef08a",
  bdc_nh_branch: "#fde68a",
  adl_dkae_accl: "#fef08a",
  sdah_dkae_bwn_thru: "#fef08a",
  sdah_nh_bdc_bwn_thru: "#fde68a",
  kgp_adl_dkae_bwn_thru: "#fef08a",
  kgp_adl_dkae_rha_thru: "#fef08a",
};

const QUAD_CORRIDORS = new Set([
  "hwh_bdc_bwn_main",
  "sdah_rha_gede",
  "hwh_kgp_rhe_main",
]);

const CORRIDOR_NAMES = {
  Chord: "Howrah · Barddhaman Chord",
  Main: "Howrah · Bandel · BWN Main",
  Tarakeswar: "Sheoraphuli · Tarakeswar",
  // ER Howrah Division
  hwh_bwn_chord: "Howrah · Barddhaman Chord",
  hwh_bdc_bwn_main: "Howrah · Bandel · BWN Main",
  llh_brmh_branch: "Liluah · Belur Math",
  she_tak_gogt: "Sheoraphuli · Tarakeswar · Goghat",
  bwn_bhw_sahibganj: "Barddhaman · Barharwa Loop",
  rph_dumk_branch: "Rampurhat · Dumka",
  bdc_kwae_az_bhw: "Bandel · Katwa · Azimganj",
  az_nht_link: "Azimganj · Nalhati Link",
  bwn_kwae_branch: "Barddhaman · Katwa",
  amp_kwae_branch: "Ahmadpur · Katwa",
  // ER Sealdah Division
  sdah_rha_gede: "Sealdah · Ranaghat · Gede",
  rha_knj_lgl: "Ranaghat · Krishnanagar · Lalgola",
  klnp_stb_knj: "Kalinarayanpur · Shantipur · KNJ",
  ddj_bt_bnj: "Dum Dum · Barasat · Bangaon",
  bt_hnb_branch: "Barasat · Basirhat · Hasnabad",
  rha_bnj_branch: "Ranaghat · Bangaon",
  kyi_klym_spur: "Kalyani · Kalyani Simanta",
  sdah_bln_dh: "Sealdah · Diamond Harbour",
  bln_mjt_bgb: "Ballygunge · Budge Budge",
  spr_cg_branch: "Sonarpur · Canning",
  brp_lkpr_nmka: "Baruipur · Namkhana",
  kolkata_circular: "Kolkata Circular Railway",
  // SER Kharagpur Division
  hwh_kgp_rhe_main: "Howrah · Kharagpur · RHE",
  src_shm_branch: "Santragachi · Shalimar",
  src_amz_branch: "Santragachi · Amta",
  pku_tmz_hlz: "Panskura · Tamluk · Haldia",
  tmz_dgha_branch: "Tamluk · Kanthi · Digha",
  kgp_bls_bhc_main: "Kharagpur · Balasore · Bhadrak",
  rop_bgy_branch: "Rupsa · Baripada · Bangriposi",
  kgp_mdn_branch: "Kharagpur · Midnapore",
  bls_gnpr_spur: "Balasore · Nilgiri Spur",
  // Cross-Division & Cross-Zone Interchanges / Through-Routes
  dkae_cc_link: "Dankuni · Calcutta Chord Link",
  bdc_nh_branch: "Bandel · Naihati (Sampreeti)",
  adl_dkae_accl: "Andul · Dankuni (ACCL)",
  sdah_dkae_bwn_thru: "Sealdah · Dankuni · BWN Thru",
  sdah_nh_bdc_bwn_thru: "Sealdah · Naihati · BWN Thru",
  kgp_adl_dkae_bwn_thru: "KGP · Andul · Dankuni · BWN",
  kgp_adl_dkae_rha_thru: "KGP · Andul · Dankuni · RHA",
};

function corridorDisplayName(cid) {
  if (!cid) return "Corridor";
  if (CORRIDOR_NAMES[cid]) return CORRIDOR_NAMES[cid];
  return cid.replace(/_/g, " ");
}

function formatTrainNo(raw) {
  if (!raw) return "";
  const s = String(raw).trim();
  if (/^\d{4,6}$/.test(s) || /^FRT[-_]?\d+$/i.test(s)) return s;
  const m5 = s.match(/(?:^|[-_])(\d{5})(?:$|[-_])/);
  if (m5) return m5[1];
  const m4 = s.match(/(?:^|[-_])(\d{4})(?:$|[-_])/);
  if (m4) return m4[1];
  return s;
}

function formatPriority(p) {
  switch (p) {
    case "PremiumExpress": return "Premium Express";
    case "MailExpress": return "Mail / Express";
    case "SuburbanEmu": return "Suburban EMU";
    case "Passenger": return "Passenger";
    case "Freight": return "Freight";
    default: return p || "";
  }
}

const POLICY_SHORT_NAMES = {
  gnn_fast: "Distilled GNN",
  gnn_rollout: "GNN + Rollout",
  static_reroute: "StaticReroute",
  heuristic: "Heuristic",
  fcfs: "FCFS",
};

function policyLabel(code) {
  return POLICY_SHORT_NAMES[code] || code;
}

const COLORS = {
  bg: "#0f0f10",
  grid: "rgba(237, 237, 237, 0.07)",
  tcFree: "#3b4656",
  tcLocked: "#e8edf5",
  tcOccupied: "#e5484d",
  tcOverlap: "#d99b26",
  sigRed: "#e5484d",
  sigYellow: "#eab308",
  sigGreen: "#4cc38a",
  Premium: "#38bdf8",
  Express: "#f472b6",
  SuburbanEmu: "#4cc38a",
  Freight: "#eab308",
};

const state = {
  appMode: "live", // "live" | "replay"
  wasmAvailable: false,
  worker: null,
  workerBusy: false,
  workerDone: false,
  workerSimTime: 0,
  seekTargetT: null,
  pendingActionScenario: null,
  liveKpis: null,
  rolloutVetoes: 0,
  liveToast: "",
  liveToastUntil: 0,
  vduPrompt: "",
  vduPromptUntil: 0,
  lastStringlineT: [],
  lastTopDelayedT: -1e9,
  currentNetworkUrl: "",

  trace: null,
  comparePolicy: "none",
  compareTrace: null,
  comparePwdS: null,
  t: 18000, // start at 05:00:00 morning rush
  playing: false,
  speed: 15,
  viewMode: "schematic", // "schematic" | "map"
  hasInitializedLiveView: false,
  coaCollapsed: false,
  sidebarCollapsed: false,
  customVduFlex: "",
  showEoa: true,
  showGtfs: false,
  selectedCorridor: "All",
  followTrain: false,
  selectedTrainId: null,
  hoveredTrainId: null,
  highlightedStationCode: null,
  lastStationInspT: -1e9,
  lastStationInspCode: null,

  // Schematic camera (chainage meters + vertical pan for stacked corridors)
  camStartM: 0,
  camSpanM: 95100,
  schematicPanY: 0,
  schematicMaxPanY: 0,
  corridorBoxW: 172,
  draggingCorrBoxEdge: false,
  hoveringCorrBoxEdge: false,

  // Geographic map camera
  mapZoom: 1.0,
  mapPanX: 0,
  mapPanY: 0,
  mapCameraAnim: null,
  basemapMode: "dark_geo", // "dark_geo" | "terrain"
  eastIndiaOverview: false,
  indiaGeo: null,
  indiaStatesGeo: null,
  siblingDivisions: null,
  hoveredGhostUrl: null,
  renderedGhostDivisions: [],
  osmTileCache: new Map(),
  insetSvgBuilt: false,
  maplibreMap: null,
  maplibreReady: false,
  maplibreSyncedOnce: false,
  maplibreLastSync: "",

  // Dragging state
  draggingVdu: false,
  dragLastX: 0,
  dragLastY: 0,
  dragMovedPx: 0,
  draggingCoa: false,
  coaSeekHintDismissed: false,
  draggingScrubber: false,
  lastTimestamp: 0,
  lastDpr: 0,

  // Lookup maps
  trainMetaById: new Map(),
  stationByCode: new Map(),
  stationsByCorridor: new Map(),
  stationCallsByCode: new Map(),
  renderedTrains: [], // [{id, x1, x2, y, h, row}] for hit-testing
  renderedStations: [], // [{code, x, y, r}] for click/hover hit-testing
  renderedCorridorBoxes: [], // [{corrId, x1, y1, x2, y2, isBack}] for click-to-focus corridor
  hoveredCorridorBoxKey: null,
  corridorBoxHoverAlpha: new Map(),
};

// DOM references
const vduCanvas = document.getElementById("vdu-canvas");
const vduCtx = vduCanvas.getContext("2d");
const coaCanvas = document.getElementById("coa-canvas");
const coaCtx = coaCanvas.getContext("2d");
const tooltipEl = document.getElementById("vdu-tooltip");

const liveControls = document.getElementById("live-controls");
const liveNetworkSelect = document.getElementById("live-network-select");
const livePolicySelect = document.getElementById("live-policy-select");
const comparePolicySelect = document.getElementById("compare-policy-select");
const btnSwapPolicy = document.getElementById("btn-swap-policy");
const liveScenarioSelect = document.getElementById("live-scenario-select");
const btnJumpAction = document.getElementById("btn-jump-action");
const liveSeedInput = document.getElementById("live-seed-input");
const btnLiveReset = document.getElementById("btn-live-reset");
const btnFaultMenu = document.getElementById("btn-fault-menu");
const faultMenu = document.getElementById("fault-menu");
const btnInjChordOutage = document.getElementById("btn-inj-chord-outage");
const btnInjChordTsr = document.getElementById("btn-inj-chord-tsr");
const btnInjFog = document.getElementById("btn-inj-fog");
const btnClearFaults = document.getElementById("btn-clear-faults");
const liveStatusBadge = document.getElementById("live-status-badge");
const btnPlay = document.getElementById("btn-play");
const speedSelect = document.getElementById("speed-select");
const clockDisplay = document.getElementById("clock-display");
const btnViewMode = document.getElementById("btn-view-mode");
const btnBasemapMode = document.getElementById("btn-basemap-mode");
const btnExpandVdu = document.getElementById("btn-expand-vdu");
const mapOverlayBl = document.getElementById("map-overlay-bl");
const maplibreBgEl = document.getElementById("maplibre-bg");
const indiaInsetEl = document.getElementById("india-inset");
const indiaInsetSvg = document.getElementById("india-inset-svg");
const insetNetLine = document.getElementById("inset-net-line");
const scaleBarLbl = document.getElementById("scale-bar-lbl");
const scaleBarLine = document.getElementById("scale-bar-line");
const btnGuide = document.getElementById("btn-guide");
const btnSettings = document.getElementById("btn-settings");
const settingsPopover = document.getElementById("settings-popover");
const guideModal = document.getElementById("guide-modal");
const btnGuideClose = document.getElementById("btn-guide-close");
const btnToggleCoa = document.getElementById("btn-toggle-coa");
const btnToggleSidebar = document.getElementById("btn-toggle-sidebar");
const coaPanelEl = document.getElementById("coa-panel");
const vduPanelEl = document.getElementById("vdu-panel");
const sidebarPanelEl = document.getElementById("sidebar");
const workspaceEl = document.getElementById("workspace");
const leftColEl = document.getElementById("left-col");
const splitterH = document.getElementById("splitter-h");
const splitterV = document.getElementById("splitter-v");
const splitterSidebar = document.getElementById("splitter-sidebar");
const chkEoa = document.getElementById("chk-eoa");
const chkGtfs = document.getElementById("chk-gtfs");
const corridorSelect = document.getElementById("corridor-select");
const stationSearchInput = document.getElementById("station-search");
const stationDropdown = document.getElementById("station-dropdown");
const btnStationToggle = document.getElementById("btn-station-toggle");
const chkFollow = document.getElementById("chk-follow");
const inspectorTitle = document.getElementById("inspector-title");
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

function toEntries(mapOrObj) {
  if (!mapOrObj) return [];
  if (mapOrObj instanceof Map) return Array.from(mapOrObj.entries());
  return Object.entries(mapOrObj);
}

function getMapVal(mapOrObj, key) {
  if (!mapOrObj) return undefined;
  if (mapOrObj instanceof Map) return mapOrObj.get(key);
  return mapOrObj[key];
}

function trainColor(meta) {
  return COLORS[meta.priority] || "#94a3b8";
}

function resizeCanvases() {
  let changed = false;
  const rawDpr = window.devicePixelRatio || 1;
  state.lastDpr = rawDpr;
  // Supersample at least 2x (up to 3x) with exact ratio transform so Canvas text is razor-sharp at any zoom/DPI
  const dpr = Math.min(3, Math.max(2, rawDpr));
  for (const canvas of [vduCanvas, coaCanvas]) {
    if (!canvas || !canvas.parentElement) continue;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) continue;
    const newW = Math.max(1, Math.round(rect.width * dpr));
    const newH = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== newW || canvas.height !== newH) {
      canvas.width = newW;
      canvas.height = newH;
      canvas.getContext("2d").setTransform(newW / rect.width, 0, 0, newH / rect.height, 0, 0);
      changed = true;
    }
  }
  // Redraw synchronously in the same paint tick so resizing never shows a blank/black frame
  if (changed && state.maplibreMap && state.maplibreReady) {
    state.maplibreMap.resize();
    state.maplibreLastSync = "";
  }
  if (changed && state.trace) {
    const snap = getInterpolatedState(state.t);
    if (snap) {
      const vRect = vduCanvas.getBoundingClientRect();
      if (state.viewMode === "schematic") {
        drawSchematic(vduCtx, vRect.width, vRect.height, snap);
      } else {
        drawGeoMap(vduCtx, vRect.width, vRect.height, snap);
      }
      const cRect = coaCanvas.getBoundingClientRect();
      if (!state.coaCollapsed && cRect.height >= 16) {
        drawCoaStringline(coaCtx, cRect.width, cRect.height);
      }
    }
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
  const clFound = getMapVal(state.trace.geometry.corridor_centerlines, corridorName);
  const cl = clFound && clFound.length ? clFound : state.trace.geometry.centerline;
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

function fitCanvasText(ctx, text, maxW) {
  if (ctx.measureText(text).width <= maxW) return text;
  let s = text;
  while (s.length > 1 && ctx.measureText(`${s}…`).width > maxW) {
    s = s.slice(0, -1);
  }
  return `${s}…`;
}

const STAGE_WINDOW_S = 900; // Show hollow trains 15 min before departure & 15 min after arrival

function parkedTrainChainage(meta, tNow) {
  const stops = meta.scheduled_stops;
  if (!stops || stops.length === 0) return null;
  const firstStop = stops[0];
  const lastStop = stops[stops.length - 1];
  const pts = state.trace && state.trace.stringlines ? state.trace.stringlines[meta.id] : null;
  const alreadyRan = pts && pts.length > 0 && pts[0][0] <= tNow;

  if (alreadyRan) {
    const endT = pts[pts.length - 1][0];
    const sinceEnd = tNow - endT;
    if (sinceEnd >= 0 && sinceEnd <= STAGE_WINDOW_S) {
      return {
        parkM: lastStop.chainage_m,
        stationCode: lastStop.station_code || "END",
        status: "finished",
        alpha: Math.max(0.35, 1.0 - (sinceEnd / STAGE_WINDOW_S) * 0.65),
      };
    }
    return null;
  }

  const untilDep = firstStop.sch_dep_s - tNow;
  if (untilDep >= -120 && untilDep <= STAGE_WINDOW_S) {
    const frac = Math.max(0, Math.min(1, untilDep / STAGE_WINDOW_S));
    return {
      parkM: firstStop.chainage_m,
      stationCode: firstStop.station_code || "ORIG",
      status: "staged",
      alpha: 0.45 + (1.0 - frac) * 0.55,
    };
  }
  return null;
}

function parseActiveFaults() {
  const list = state.liveKpis && state.liveKpis.active_disruptions ? state.liveKpis.active_disruptions : [];
  const faults = [];
  let fogActive = false;
  for (const s of list) {
    if (s.toLowerCase().includes("fog")) {
      fogActive = true;
      continue;
    }
    const hardMatch = /^(\S+)\s+hard outage\s+\(([^)]+)\)/.exec(s);
    if (hardMatch) {
      const [corr, stCode] = hardMatch[1].split("@");
      const remMin = parseInt(hardMatch[2], 10) || 0;
      faults.push({ corridor: corr, stationCode: stCode || null, kind: "outage", speed: 0, remMin });
      continue;
    }
    const tsrMatch = /^(\S+)\s+(\d+)\s+km\/h TSR\s+\(([^)]+)\)/.exec(s);
    if (tsrMatch) {
      const [corr, stCode] = tsrMatch[1].split("@");
      const remMin = parseInt(tsrMatch[3], 10) || 0;
      faults.push({
        corridor: corr,
        stationCode: stCode || null,
        kind: "tsr",
        speed: parseInt(tsrMatch[2], 10) || 25,
        remMin,
      });
    }
  }
  // Deduplicate by (corridor, stationCode, kind) keeping longest remaining duration
  const byKey = new Map();
  for (const f of faults) {
    const key = `${f.corridor}|${f.stationCode || ""}`;
    if (!byKey.has(key)) {
      byKey.set(key, {
        corridor: f.corridor,
        stationCode: f.stationCode,
        outageMin: 0,
        tsrMin: 0,
        tsrSpeed: 25,
      });
    }
    const g = byKey.get(key);
    if (f.kind === "outage") {
      g.outageMin = Math.max(g.outageMin, f.remMin);
    } else {
      if (f.remMin >= g.tsrMin) g.tsrSpeed = f.speed;
      g.tsrMin = Math.max(g.tsrMin, f.remMin);
    }
  }
  const merged = Array.from(byKey.values()).map((g) => {
    const parts = [];
    if (g.outageMin > 0) parts.push(`OUTAGE ${g.outageMin}m`);
    if (g.tsrMin > 0) parts.push(`TSR ${g.tsrSpeed} km/h ${g.tsrMin}m`);
    const prefix = g.stationCode ? `${g.stationCode} · ` : "";
    return {
      corridor: g.corridor,
      stationCode: g.stationCode,
      kind: g.outageMin > 0 ? "outage" : "tsr",
      label: prefix + parts.join(" · "),
    };
  });
  return { faults: merged, fogActive };
}

function drawVduPrompt(ctx, w, hasTopBanner = false) {
  if (!state.vduPrompt || performance.now() > state.vduPromptUntil) return;
  ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
  const tw = ctx.measureText(state.vduPrompt).width;
  const bw = Math.min(w - 24, tw + 18);
  const bx = Math.max(12, w - bw - 12);
  const by = hasTopBanner ? 38 : 10;
  ctx.fillStyle = "#19191b";
  ctx.fillRect(bx, by, bw, 22);
  ctx.strokeStyle = "#d99b26";
  ctx.lineWidth = 1;
  ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 21);
  ctx.fillStyle = "#d99b26";
  ctx.textAlign = "left";
  ctx.fillText(fitCanvasText(ctx, state.vduPrompt, bw - 14), bx + 8, by + 15);
}

function drawFogBanner(ctx, w, fogActive, h = 0) {
  if (!fogActive) return;
  if (h > 0) {
    ctx.fillStyle = "rgba(180, 198, 220, 0.065)";
    ctx.fillRect(0, 0, w, h);
  }
  const text = "WINTER FOG · 75 km/h CAP";
  ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
  const tw = ctx.measureText(text).width;
  const bw = tw + 16;
  const bh = 22;
  const bx = w - bw - 12;
  const by = 10;
  ctx.fillStyle = "#19191b";
  ctx.fillRect(bx, by, bw, bh);
  ctx.strokeStyle = "#d99b26";
  ctx.lineWidth = 1;
  ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);
  ctx.fillStyle = "#d99b26";
  ctx.textAlign = "left";
  ctx.fillText(text, bx + 8, by + 15);
}

// --- EI Schematic View Renderer ---
function drawMultiCorridorSchematic(ctx, w, h, snap, corrEntries) {
  ctx.fillStyle = COLORS.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = state.corridorBoxW;
  const padR = 20;
  const padT = 22;
  const padB = 22;
  const plotW = Math.max(10, w - padL - padR);
  const viewH = Math.max(10, h - padT - padB);
  const list =
    state.selectedCorridor !== "All"
      ? corrEntries.filter(([cid]) => cid === state.selectedCorridor)
      : corrEntries;
  const isSingle = list.length === 1;
  const bandH = isSingle ? Math.max(120, viewH) : 68;
  const totalH = list.length * bandH;
  state.schematicMaxPanY = Math.max(0, totalH - viewH);
  state.schematicPanY = Math.max(0, Math.min(state.schematicMaxPanY, state.schematicPanY));

  const xOf = (m) => padL + ((m - state.camStartM) / state.camSpanM) * plotW;

  // Vertical km gridlines (full height)
  const kmStep = state.camSpanM > 60000 ? 10000 : state.camSpanM > 20000 ? 5000 : state.camSpanM > 6000 ? 1000 : 500;
  const firstKm = Math.ceil(state.camStartM / kmStep) * kmStep;
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.fillStyle = "#85858b";
  ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
  ctx.textAlign = "center";
  for (let m = firstKm; m <= state.camStartM + state.camSpanM; m += kmStep) {
    const x = xOf(m);
    if (x < padL || x > w - padR) continue;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, h - padB);
    ctx.stroke();
    ctx.fillText(`${(m / 1000).toFixed(kmStep < 1000 ? 1 : 0)} km`, x, h - 6);
  }

  // Group active and parked (not-yet-started / finished) trains by corridor
  const activeIds = new Set();
  const trainsByCorr = new Map();
  for (const tr of snap.trains) {
    activeIds.add(tr[0]);
    const meta = state.trainMetaById.get(tr[0]);
    if (!meta) continue;
    const c = meta.corridor || "Chord";
    if (!trainsByCorr.has(c)) trainsByCorr.set(c, []);
    trainsByCorr.get(c).push([tr, meta]);
  }
  const parkedByCorr = new Map();
  for (const meta of state.trace.trains_meta) {
    if (activeIds.has(meta.id)) continue;
    const c = meta.corridor || "Chord";
    if (!parkedByCorr.has(c)) parkedByCorr.set(c, []);
    parkedByCorr.get(c).push(meta);
  }

  const { faults, fogActive } = parseActiveFaults();

  // Clip scrollable corridor bands region
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, padT, w, viewH);
  ctx.clip();

  state.renderedTrains = [];
  state.renderedStations = [];
  state.renderedCorridorBoxes = [];

  for (let idx = 0; idx < list.length; idx++) {
    const [corrId, corrLenM] = list[idx];
    const bandTop = padT + idx * bandH - state.schematicPanY;
    if (bandTop + bandH < padT || bandTop > h - padB) continue;

    const isQuad = QUAD_CORRIDORS.has(corrId);
    const bandTrains = trainsByCorr.get(corrId) || [];
    const corrColor = CORRIDOR_COLORS[corrId] || "#6b7280";

    // Subtle band hairline
    ctx.strokeStyle = "rgba(237, 237, 237, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, bandTop + bandH);
    ctx.lineTo(w, bandTop + bandH);
    ctx.stroke();

    // Left corridor label strip (strictly clipped inside [0, padL - 6])
    const boxW = padL - 6;
    const hoverA = !isSingle ? state.corridorBoxHoverAlpha.get(corrId) || 0 : 0;
    const bgR = Math.round(22 + 13 * hoverA);
    const bgG = Math.round(22 + 13 * hoverA);
    const bgB = Math.round(24 + 13 * hoverA);
    ctx.fillStyle = `rgb(${bgR}, ${bgG}, ${bgB})`;
    ctx.fillRect(0, bandTop, boxW, bandH - 1);
    ctx.strokeStyle = `rgba(255, 255, 255, ${(0.07 + 0.11 * hoverA).toFixed(3)})`;
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, bandTop + 0.5, boxW - 1, bandH - 2);
    ctx.fillStyle = corrColor;
    ctx.fillRect(0, bandTop, 3 + hoverA, bandH - 1);

    ctx.save();
    ctx.beginPath();
    ctx.rect(4, bandTop, boxW - 8, bandH - 1);
    ctx.clip();

    const textMaxW = boxW - 14;
    ctx.textAlign = "left";
    ctx.fillStyle = "#ededed";
    ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
    ctx.fillText(fitCanvasText(ctx, corridorDisplayName(corrId), textMaxW), 10, bandTop + 21);

    ctx.fillStyle = "#85858b";
    ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
    const metaLine = `${(corrLenM / 1000).toFixed(1)} km · ${bandTrains.length} trn${isQuad ? " · 4T" : ""}`;
    ctx.fillText(fitCanvasText(ctx, metaLine, textMaxW), 10, bandTop + 38);

    ctx.fillStyle = "#6b6b72";
    const laneLine = isQuad ? "UP F/S · DN F/S" : "UP/LP · DN/LP";
    ctx.fillText(fitCanvasText(ctx, laneLine, textMaxW), 10, bandTop + 54);

    if (isSingle && corrEntries.length > 1) {
      const btnX = 10;
      const btnY = bandTop + bandH - 32;
      const btnW = boxW - 20;
      const btnH = 22;
      const backA = state.corridorBoxHoverAlpha.get("All") || 0;
      ctx.fillStyle = backA > 0.01 ? `rgba(56, 189, 248, ${(0.05 + 0.11 * backA).toFixed(3)})` : "#232325";
      ctx.fillRect(btnX, btnY, btnW, btnH);
      ctx.strokeStyle = `rgba(56, 189, 248, ${(0.55 + 0.45 * backA).toFixed(3)})`;
      ctx.lineWidth = 1;
      ctx.strokeRect(btnX + 0.5, btnY + 0.5, btnW - 1, btnH - 1);
      ctx.fillStyle = "#38bdf8";
      ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
      ctx.fillText("← All corridors", btnX + 8, btnY + 15);
      state.renderedCorridorBoxes.push({
        corrId: "All",
        x1: btnX,
        y1: btnY,
        x2: btnX + btnW,
        y2: btnY + btnH,
        isBack: true,
      });
    } else if (!isSingle) {
      state.renderedCorridorBoxes.push({
        corrId,
        corrLenM,
        x1: 0,
        y1: bandTop,
        x2: boxW,
        y2: bandTop + bandH,
        isBack: false,
      });
    }

    ctx.restore();

    // Track lane Y coordinates inside this band
    const yUpOuter = isSingle ? bandTop + bandH * 0.24 : bandTop + 14;
    const yUpMain = isSingle ? bandTop + bandH * 0.39 : bandTop + 25;
    const yDnMain = isSingle ? bandTop + bandH * 0.61 : bandTop + 43;
    const yDnOuter = isSingle ? bandTop + bandH * 0.76 : bandTop + 54;

    const rx1 = Math.max(padL, xOf(0));
    const rx2 = Math.min(w - padR, xOf(corrLenM));
    if (rx2 > rx1) {
      // Main UP & DOWN lines
      ctx.strokeStyle = COLORS.tcFree;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(rx1, yUpMain);
      ctx.lineTo(rx2, yUpMain);
      ctx.moveTo(rx1, yDnMain);
      ctx.lineTo(rx2, yDnMain);
      ctx.stroke();

      // Secondary Slow (quad) or Loop reference rails
      ctx.strokeStyle = isQuad ? "rgba(59, 70, 86, 0.75)" : "rgba(59, 70, 86, 0.35)";
      ctx.lineWidth = 1.5;
      if (!isQuad) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(rx1, yUpOuter);
      ctx.lineTo(rx2, yUpOuter);
      ctx.moveTo(rx1, yDnOuter);
      ctx.lineTo(rx2, yDnOuter);
      ctx.stroke();
      ctx.setLineDash([]);

      // End-of-corridor bumper ticks
      ctx.strokeStyle = corrColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(rx2, yUpOuter - 2);
      ctx.lineTo(rx2, yDnOuter + 2);
      ctx.stroke();
    }

    // Highlight active corridor/station outages / severe TSRs directly on the band
    for (const f of faults) {
      if (f.corridor !== corrId) continue;
      let s0 = corrLenM * 0.44;
      let s1 = corrLenM * 0.56;
      if (f.stationCode) {
        const cSt = (state.stationsByCorridor.get(corrId) || []).find(
          (s) => s.code === f.stationCode
        );
        const stObj = state.stationByCode.get(f.stationCode);
        const cm = cSt ? cSt.chainage_m : stObj ? stObj.chainage_m : null;
        if (Number.isFinite(cm)) {
          const halfSpan = Math.max(1500, corrLenM * 0.03);
          s0 = Math.max(0, cm - halfSpan);
          s1 = Math.min(corrLenM, cm + halfSpan);
        }
      }
      const fx0 = Math.max(padL, xOf(s0));
      const fx1 = Math.min(w - padR, xOf(s1));
      if (fx1 <= fx0) continue;
      const isOutage = f.kind === "outage";
      const zoneW = Math.max(12, fx1 - fx0);
      ctx.fillStyle = isOutage ? "rgba(229, 72, 77, 0.16)" : "rgba(217, 155, 38, 0.16)";
      ctx.fillRect(fx0, bandTop + 11, zoneW, bandH - 22);
      ctx.strokeStyle = isOutage ? "#e5484d" : "#d99b26";
      ctx.lineWidth = 1.5;
      if (!isOutage) ctx.setLineDash([4, 3]);
      ctx.strokeRect(fx0 + 0.5, bandTop + 11.5, Math.max(11, zoneW - 1), bandH - 23);
      ctx.setLineDash([]);

      ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
      const tw = ctx.measureText(f.label).width;
      const bw = Math.min(w - padL - padR - 4, tw + 10);
      const bx = Math.max(padL + 2, Math.min(w - padR - bw - 2, 0.5 * (fx0 + fx1) - bw / 2));
      const by = bandTop + bandH - 16;
      ctx.fillStyle = "#141415";
      ctx.fillRect(bx, by, bw, 14);
      ctx.strokeStyle = isOutage ? "#e5484d" : "#d99b26";
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 13);
      ctx.fillStyle = isOutage ? "#e5484d" : "#d99b26";
      ctx.textAlign = "left";
      ctx.fillText(fitCanvasText(ctx, f.label, bw - 8), bx + 4, by + 10.5);
    }

    // Draw station ticks & codes belonging to this corridor (collision-free)
    const corrStations = state.stationsByCorridor.get(corrId) || [];
    if (corrStations.length > 0) {
      const placedStX = [];
      let highlightedDraw = null;
      ctx.font = "9px IBM Plex Mono, ui-monospace, monospace";
      ctx.textAlign = "center";
      for (const st of corrStations) {
        if (st.chainage_m < state.camStartM - 500 || st.chainage_m > state.camStartM + state.camSpanM + 500) {
          continue;
        }
        const sx = xOf(st.chainage_m);
        if (sx < padL - 2 || sx > w - padR + 2) continue;
        const drawSx = Math.max(padL + 2, Math.min(w - padR - 2, sx));
        // Subtle vertical tick across the corridor rails
        ctx.strokeStyle = "rgba(237, 237, 237, 0.14)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(drawSx, yUpOuter);
        ctx.lineTo(drawSx, yDnOuter);
        ctx.stroke();
        state.renderedStations.push({ code: st.code, x: drawSx, y: bandTop + 10, r: 10 });

        if (st.code === state.highlightedStationCode) {
          highlightedDraw = { st, drawSx };
        } else if (!placedStX.some((px) => Math.abs(px - drawSx) < 34)) {
          placedStX.push(drawSx);
          ctx.fillStyle = "#85858b";
          ctx.fillText(st.code, drawSx, bandTop + 10);
        }
      }
      if (highlightedDraw) {
        const { st, drawSx } = highlightedDraw;
        const stMeta = state.stationByCode.get(st.code);
        const stName = stMeta && stMeta.name ? stMeta.name : "";
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(drawSx - 5.5, yUpOuter - 4.5, 11, yDnOuter - yUpOuter + 9);
        ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
        const lbl = `${st.code}${stName ? " · " + stName : ""}`;
        const tw = ctx.measureText(lbl).width;
        const bw = tw + 10;
        const bx = Math.max(padL, Math.min(w - padR - bw, drawSx - bw / 2));
        ctx.fillStyle = "#19191b";
        ctx.fillRect(bx, bandTop + 1, bw, 15);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1;
        ctx.strokeRect(bx + 0.5, bandTop + 1.5, bw - 1, 14);
        ctx.fillStyle = "#38bdf8";
        ctx.textAlign = "left";
        ctx.fillText(lbl, bx + 5, bandTop + 12);
      }
    }

    // Draw parked (staged within 15m / finished within 15m) trains in distinct non-overlapping bay slots
    const bandParked = parkedByCorr.get(corrId) || [];
    const bayBuckets = new Map(); // `${stationCode}|${dir}` -> [{ meta, pk }]
    for (const meta of bandParked) {
      const pk = parkedTrainChainage(meta, state.t);
      if (!pk) continue;
      const bKey = `${pk.stationCode}|${meta.dir}`;
      if (!bayBuckets.has(bKey)) bayBuckets.set(bKey, []);
      bayBuckets.get(bKey).push({ meta, pk });
    }
    for (const items of bayBuckets.values()) {
      const visible = items.slice(0, 3);
      for (let slot = 0; slot < visible.length; slot++) {
        const { meta, pk } = visible[slot];
        const parkM = pk.parkM;
        const tLen = Math.max(200, meta.length_m || 300);
        const xHead = xOf(parkM);
        const xTail =
          meta.dir === "UP"
            ? xOf(Math.max(0, parkM - tLen))
            : xOf(Math.min(corrLenM, parkM + tLen));
        const x1 = Math.min(xHead, xTail);
        const x2 = Math.max(Math.max(xHead, xTail), x1 + 6);
        if (x2 < padL || x1 > w - padR) continue;

        const drawX1 = Math.max(padL, x1);
        const drawX2 = Math.min(w - padR, x2);
        // Separate bay slots cleanly so hollow trains never overlap each other
        const baseY = meta.dir === "UP" ? yUpOuter : yDnOuter;
        const slotShift = meta.dir === "UP" ? -slot * 5 : slot * 5;
        const yBay = Math.max(bandTop + 5, Math.min(bandTop + bandH - 5, baseY + slotShift));
        const isSel = meta.id === state.selectedTrainId;
        const barH = isSel ? 7 : 5;
        const drawW = Math.max(5, drawX2 - drawX1);

        ctx.save();
        ctx.globalAlpha = isSel ? 1.0 : pk.alpha;
        ctx.fillStyle = COLORS.bg;
        ctx.fillRect(drawX1, yBay - barH / 2, drawW, barH);
        ctx.strokeStyle = isSel ? "#ffffff" : trainColor(meta);
        ctx.lineWidth = isSel ? 1.6 : 1.2;
        ctx.strokeRect(drawX1 + 0.5, yBay - barH / 2 + 0.5, Math.max(4, drawW - 1), barH - 1);
        ctx.restore();

        state.renderedTrains.push({
          id: meta.id,
          x1: drawX1,
          x2: Math.max(drawX1 + 6, drawX2),
          y: yBay,
          h: barH + 4,
          row: [meta.id, parkM, parkM, 0, meta.final_delay_s || 0, parkM, 0, 1],
        });
      }
      if (items.length > 3) {
        const { meta, pk } = visible[visible.length - 1];
        const sx = Math.max(padL + 6, Math.min(w - padR - 18, xOf(pk.parkM)));
        const yLbl = meta.dir === "UP" ? bandTop + 10 : bandTop + bandH - 3;
        ctx.fillStyle = "#85858b";
        ctx.font = "9px IBM Plex Mono, ui-monospace, monospace";
        ctx.textAlign = "left";
        ctx.fillText(`+${items.length - 3}`, sx + 4, yLbl);
      }
    }

    // Draw trains belonging strictly to this corridor (active trains on top of bay-parked trains)
    for (const [tr, meta] of bandTrains) {
      const [id, headM, tailM, _speedKmh, _delayS, eoaM, kavachBrk, stateBits] = tr;
      const onLoop = (stateBits & 2) !== 0;
      const isSlowEmu = isQuad && meta.priority === "SuburbanEmu";
      const y =
        meta.dir === "UP"
          ? onLoop
            ? isQuad
              ? yUpOuter - 7
              : yUpOuter
            : isSlowEmu
            ? yUpOuter
            : yUpMain
          : onLoop
          ? isQuad
            ? yDnOuter + 7
            : yDnOuter
          : isSlowEmu
          ? yDnOuter
          : yDnMain;

      const xHead = xOf(headM);
      const xTail = xOf(tailM);
      const x1 = Math.min(xHead, xTail);
      const x2 = Math.max(Math.max(xHead, xTail), x1 + 6);
      if (x2 < padL || x1 > w - padR) continue;

      const drawX1 = Math.max(padL, x1);
      const drawX2 = Math.min(w - padR, x2);

      // Kavach EoA bar
      if (state.showEoa) {
        const xEoa = Math.max(padL, Math.min(w - padR, xOf(eoaM)));
        ctx.strokeStyle = kavachBrk ? "rgba(229, 72, 77, 0.65)" : "rgba(217, 155, 38, 0.35)";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(Math.max(padL, Math.min(w - padR, xHead)), y);
        ctx.lineTo(xEoa, y);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const isSel = id === state.selectedTrainId;
      const barH = isSel ? 9 : 7;
      ctx.fillStyle = trainColor(meta);
      ctx.fillRect(drawX1, y - barH / 2, Math.max(5, drawX2 - drawX1), barH);
      if (isSel || kavachBrk) {
        ctx.strokeStyle = isSel ? "#ffffff" : COLORS.sigRed;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(drawX1 - 0.5, y - barH / 2 - 0.5, Math.max(5, drawX2 - drawX1) + 1, barH + 1);
      }

      if (isSel || state.camSpanM < 25000) {
        ctx.fillStyle = isSel ? "#ffffff" : "#ededed";
        ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(formatTrainNo(meta.train_no), 0.5 * (drawX1 + drawX2), y - barH / 2 - 3);
      }

      state.renderedTrains.push({
        id,
        x1: drawX1,
        x2: Math.max(drawX1 + 6, drawX2),
        y,
        h: barH + 6,
        row: tr,
      });
    }
  }

  ctx.restore();

  // Subtle vertical resize divider along the right edge of the left corridor name boxes
  const edgeX = padL - 6;
  ctx.strokeStyle =
    state.draggingCorrBoxEdge || state.hoveringCorrBoxEdge
      ? "rgba(56, 189, 248, 0.85)"
      : "rgba(255, 255, 255, 0.08)";
  ctx.lineWidth = state.draggingCorrBoxEdge || state.hoveringCorrBoxEdge ? 2 : 1;
  ctx.beginPath();
  ctx.moveTo(edgeX + 0.5, padT);
  ctx.lineTo(edgeX + 0.5, h - padB);
  ctx.stroke();

  drawFogBanner(ctx, w, fogActive, h);
  drawVduPrompt(ctx, w, fogActive);

  // Top header note + right-edge vertical scrollbar indicator
  ctx.fillStyle = "#85858b";
  ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.fillText(
    `Stacked corridors (${list.length}) · drag vertically or 2-finger scroll to browse`,
    10,
    14
  );

  if (state.schematicMaxPanY > 0) {
    const sbW = 6;
    const sbX = w - sbW - 4;
    const thumbH = Math.max(24, (viewH / totalH) * viewH);
    const thumbY = padT + (state.schematicPanY / state.schematicMaxPanY) * (viewH - thumbH);
    ctx.fillStyle = "rgba(237, 237, 237, 0.08)";
    ctx.fillRect(sbX, padT, sbW, viewH);
    ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
    ctx.fillRect(sbX, thumbY, sbW, thumbH);
  }
}

function drawSchematic(ctx, w, h, snap) {
  const corrEntries = toEntries(state.trace.geometry.corridor_lengths_m).sort(
    (a, b) => b[1] - a[1]
  );
  if (corrEntries.length > 1) {
    drawMultiCorridorSchematic(ctx, w, h, snap, corrEntries);
    return;
  }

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
  ctx.fillStyle = "#85858b";
  ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
  ctx.fillText("UP LP", 4, yUpLoop + 3);
  ctx.fillText("UP MN", 4, yUpMain + 3);
  ctx.fillText("DN MN", 4, yDnMain + 3);
  ctx.fillText("DN LP", 4, yDnLoop + 3);

  // Station vertical markers & labels (with horizontal collision avoidance)
  const showAllStations = state.camSpanM < 30000;
  ctx.textAlign = "center";
  const placedStationX = [];
  for (const st of state.trace.geometry.stations) {
    if (st.chainage_m < state.camStartM - 500 || st.chainage_m > state.camStartM + state.camSpanM + 500) continue;
    if (!showAllStations && !st.has_loop) continue;
    const x = xOf(st.chainage_m);
    if (placedStationX.some((px) => Math.abs(px - x) < 36)) continue;
    placedStationX.push(x);

    ctx.strokeStyle = st.has_loop ? "rgba(237, 237, 237, 0.14)" : "rgba(237, 237, 237, 0.06)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, 22);
    ctx.lineTo(x, h - 18);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = st.has_loop ? "#ededed" : "#85858b";
    ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
    ctx.fillText(st.code, x, 14);
  }

  // Group contiguous LoopUp and LoopDown track circuits into exact [start_m, end_m] spans
  // so diagonal turnouts always connect directly to every loop bar's real endpoints.
  const drawLoopTurnouts = (role, yMain, yLoop) => {
    const segs = state.trace.geometry.circuits
      .filter((c) => c.track_role === role)
      .sort((a, b) => a.start_m - b.start_m);
    const spans = [];
    for (const c of segs) {
      if (spans.length > 0 && c.start_m <= spans[spans.length - 1][1] + 5.0) {
        spans[spans.length - 1][1] = Math.max(spans[spans.length - 1][1], c.end_m);
      } else {
        spans.push([c.start_m, c.end_m]);
      }
    }
    ctx.strokeStyle = COLORS.tcFree;
    ctx.lineWidth = 2;
    for (const [s0, s1] of spans) {
      if (s1 + 50 < state.camStartM || s0 - 50 > state.camStartM + state.camSpanM) continue;
      const xL0 = xOf(Math.max(0, s0 - 50));
      const xL1 = xOf(s0);
      const xR0 = xOf(s1);
      const xR1 = xOf(Math.min(state.trace.meta.corridor_length_m, s1 + 50));
      ctx.beginPath();
      ctx.moveTo(xL0, yMain);
      ctx.lineTo(xL1, yLoop);
      ctx.moveTo(xR0, yLoop);
      ctx.lineTo(xR1, yMain);
      ctx.stroke();
    }
  };
  drawLoopTurnouts("LoopUp", yUpMain, yUpLoop);
  drawLoopTurnouts("LoopDown", yDnMain, yDnLoop);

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

    // Continuous track-circuit bar + subtle midpoint-toned IRJ divider (#252a33)
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(x1, y);
    ctx.lineTo(Math.max(x1 + 1, x2), y);
    ctx.stroke();

    if (x2 - x1 > 4) {
      ctx.strokeStyle = "#252a33";
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(x1, y);
      ctx.lineTo(x1 + 1, y);
      ctx.stroke();
    }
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
  state.renderedStations = [];
  state.renderedCorridorBoxes = [];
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
      ctx.fillText(formatTrainNo(meta.train_no), 0.5 * (x1 + x2), y - barH / 2 - 4);
    }

    state.renderedTrains.push({ id, x1, x2, y, h: barH + 8, row: tr });
  }
}

// --- Web Mercator Projection, CARTO Tiles, East India Underlay & India Locator Inset ---
const INDIA_GEO_URL = "./assets/india_geo.json";
const SIBLING_DIVS_URL = "./assets/sibling_divisions.json";
const EAST_INDIA_OVERVIEW_BBOX = [19.4, 83.8, 26.2, 90.6]; // [minLat, minLon, maxLat, maxLon]
const BASEMAP_ORDER = ["dark_geo", "terrain"];
const BASEMAP_LABELS = {
  dark_geo: "Dark Geo",
  terrain: "Terrain",
};

function lonToWorldX(lon) {
  return (lon + 180) / 360;
}

function latToWorldY(lat) {
  const clamped = Math.max(-85.05112878, Math.min(85.05112878, lat));
  const rad = (clamped * Math.PI) / 180;
  return (1 - Math.log(Math.tan(Math.PI / 4 + rad / 2)) / Math.PI) / 2;
}

function worldXToLon(wx) {
  return wx * 360 - 180;
}

function worldYToLat(wy) {
  const n = Math.PI * (1 - 2 * wy);
  return (Math.atan(Math.sinh(n)) * 180) / Math.PI;
}

function getActiveNetworkBbox() {
  if (!state.trace || !state.trace.geometry) {
    return [21.6, 86.7, 24.8, 89.0];
  }
  const corrCls = state.trace.geometry.corridor_centerlines;
  const clsEntries = toEntries(corrCls);
  const linesToDraw =
    clsEntries.length > 0
      ? clsEntries
      : [["Chord", state.trace.geometry.centerline || []]];
  let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
  for (const [, cl] of linesToDraw) {
    for (const [lat, lon] of cl) {
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
    }
  }
  if (minLat > maxLat) return [21.6, 86.7, 24.8, 89.0];
  return [minLat, minLon, maxLat, maxLon];
}

function getGeoTransform(w, h, useBase = false) {
  const activeBbox = getActiveNetworkBbox();
  const [minLat, minLon, maxLat, maxLon] = state.eastIndiaOverview
    ? EAST_INDIA_OVERVIEW_BBOX
    : activeBbox;
  const minWx = lonToWorldX(minLon);
  const maxWx = lonToWorldX(maxLon);
  const minWy = latToWorldY(maxLat); // North = smaller Y
  const maxWy = latToWorldY(minLat); // South = larger Y
  const spanWx = Math.max(1e-6, maxWx - minWx);
  const spanWy = Math.max(1e-6, maxWy - minWy);
  const pad = 36;
  const availW = Math.max(40, w - 2 * pad);
  const availH = Math.max(40, h - 2 * pad);
  const zoom = useBase ? 1.0 : state.mapZoom;
  const panX = useBase ? 0 : state.mapPanX;
  const panY = useBase ? 0 : state.mapPanY;
  const worldPx = Math.min(availW / spanWx, availH / spanWy) * zoom;
  const cx = w * 0.5 + panX;
  const cy = h * 0.5 + panY;
  const midWx = 0.5 * (minWx + maxWx);
  const midWy = 0.5 * (minWy + maxWy);
  const midLat = worldYToLat(midWy);

  const proj = (lat, lon) => [
    cx + (lonToWorldX(lon) - midWx) * worldPx,
    cy + (latToWorldY(lat) - midWy) * worldPx,
  ];
  const unproj = (x, y) => {
    const wx = midWx + (x - cx) / worldPx;
    const wy = midWy + (y - cy) / worldPx;
    return [worldYToLat(wy), worldXToLon(wx)];
  };

  const [nwLat, nwLon] = unproj(0, 0);
  const [seLat, seLon] = unproj(w, h);
  return {
    proj,
    unproj,
    worldPx,
    cx,
    cy,
    midWx,
    midWy,
    midLat,
    activeBbox,
    viewBbox: [seLat, nwLon, nwLat, seLon], // [minLat, minLon, maxLat, maxLon]
  };
}

function captureCurrentMapCamera() {
  if (!state.trace || !vduCanvas) return null;
  const vRect = vduCanvas.getBoundingClientRect();
  if (vRect.width < 20 || vRect.height < 20) return null;
  const tf = getGeoTransform(vRect.width, vRect.height);
  return {
    wx: tf.midWx - state.mapPanX / tf.worldPx,
    wy: tf.midWy - state.mapPanY / tf.worldPx,
    worldPx: tf.worldPx,
  };
}

function startMapCameraGlide(fromCam, speed = 7.0) {
  if (!fromCam || !state.trace || !vduCanvas) {
    state.mapCameraAnim = null;
    state.mapZoom = 1.0;
    state.mapPanX = 0;
    state.mapPanY = 0;
    return;
  }
  const vRect = vduCanvas.getBoundingClientRect();
  if (vRect.width < 20 || vRect.height < 20) {
    state.mapCameraAnim = null;
    state.mapZoom = 1.0;
    state.mapPanX = 0;
    state.mapPanY = 0;
    return;
  }
  const baseTf = getGeoTransform(vRect.width, vRect.height, true);
  const distWx = Math.abs(fromCam.wx - baseTf.midWx);
  const distWy = Math.abs(fromCam.wy - baseTf.midWy);
  const zoomRatio = fromCam.worldPx / baseTf.worldPx;
  if (distWx < 1e-6 && distWy < 1e-6 && Math.abs(zoomRatio - 1) < 1e-3) {
    state.mapCameraAnim = null;
    state.mapZoom = 1.0;
    state.mapPanX = 0;
    state.mapPanY = 0;
    return;
  }
  // Place camera seamlessly at old viewport in new coordinate frame (zero 1-frame jump)
  state.mapZoom = zoomRatio;
  state.mapPanX = (baseTf.midWx - fromCam.wx) * fromCam.worldPx;
  state.mapPanY = (baseTf.midWy - fromCam.wy) * fromCam.worldPx;
  state.mapCameraAnim = {
    speed,
    curWx: fromCam.wx,
    curWy: fromCam.wy,
    curLogWorldPx: Math.log(fromCam.worldPx),
  };
}

function getCachedTile(cache, key, url) {
  let entry = cache.get(key);
  if (!entry) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    entry = { img, loaded: false, failed: false };
    img.onload = () => {
      entry.loaded = true;
    };
    img.onerror = () => {
      entry.failed = true;
    };
    img.src = url;
    if (cache.size > 320) {
      const firstKey = cache.keys().next().value;
      cache.delete(firstKey);
    }
    cache.set(key, entry);
  }
  return entry;
}

function drawRasterBasemapTiles(ctx, w, h, tf) {
  // Canvas fallback for Terrain mode when MapLibre GL is loading or unavailable
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const z = Math.max(4, Math.min(17, Math.ceil(Math.log2((tf.worldPx * dpr) / 256))));
  const n = 1 << z;
  const tilePx = tf.worldPx / n;
  const minWx = tf.midWx - tf.cx / tf.worldPx;
  const maxWx = tf.midWx + (w - tf.cx) / tf.worldPx;
  const minWy = tf.midWy - tf.cy / tf.worldPx;
  const maxWy = tf.midWy + (h - tf.cy) / tf.worldPx;

  const txMin = Math.max(0, Math.floor(minWx * n));
  const txMax = Math.min(n - 1, Math.floor(maxWx * n));
  const tyMin = Math.max(0, Math.floor(minWy * n));
  const tyMax = Math.min(n - 1, Math.floor(maxWy * n));

  const cache = state.osmTileCache;
  const baseUrlOf = (tz, ty, tx) =>
    `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${tz}/${ty}/${tx}`;

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.filter = "brightness(0.78) contrast(1.14) saturate(1.28)";
  for (let ty = tyMin; ty <= tyMax; ty++) {
    for (let tx = txMin; tx <= txMax; tx++) {
      const x0 = tf.cx + (tx / n - tf.midWx) * tf.worldPx;
      const y0 = tf.cy + (ty / n - tf.midWy) * tf.worldPx;
      const base = getCachedTile(cache, `img/${z}/${ty}/${tx}`, baseUrlOf(z, ty, tx));
      if (base.loaded && !base.failed) {
        ctx.drawImage(base.img, x0, y0, tilePx + 0.5, tilePx + 0.5);
      } else if (z > 4) {
        const pz = z - 1;
        const ptx = tx >> 1;
        const pty = ty >> 1;
        const parent = cache.get(`img/${pz}/${pty}/${ptx}`);
        if (parent && parent.loaded && !parent.failed) {
          const sx = (tx & 1) * (parent.img.width * 0.5);
          const sy = (ty & 1) * (parent.img.height * 0.5);
          ctx.drawImage(
            parent.img,
            sx,
            sy,
            parent.img.width * 0.5,
            parent.img.height * 0.5,
            x0,
            y0,
            tilePx + 0.5,
            tilePx + 0.5
          );
        }
      }
    }
  }
  ctx.restore();

  if (state.indiaGeo && state.indiaGeo.east_india && state.indiaGeo.east_india.borders) {
    ctx.save();
    for (const bd of state.indiaGeo.east_india.borders) {
      if (!bd.points || bd.points.length < 2) continue;
      ctx.strokeStyle =
        bd.style === "intl" ? "rgba(255, 255, 255, 0.92)" : "rgba(241, 245, 249, 0.68)";
      ctx.lineWidth = bd.style === "intl" ? 2.4 : 1.6;
      ctx.setLineDash(bd.style === "intl" ? [6, 4] : [3, 4]);
      ctx.beginPath();
      bd.points.forEach(([lat, lon], idx) => {
        const [x, y] = tf.proj(lat, lon);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }
}

function traceGeoJsonRing(ctx, ring, proj) {
  for (let i = 0; i < ring.length; i++) {
    const [lon, lat] = ring[i];
    const [x, y] = proj(lat, lon);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
}

function drawIndiaStatesGeoPath(ctx, tf) {
  if (!state.indiaStatesGeo || !state.indiaStatesGeo.features) return false;
  ctx.beginPath();
  for (const f of state.indiaStatesGeo.features) {
    const g = f.geometry;
    if (!g) continue;
    if (g.type === "Polygon") {
      for (const ring of g.coordinates) traceGeoJsonRing(ctx, ring, tf.proj);
    } else if (g.type === "MultiPolygon") {
      for (const poly of g.coordinates) {
        for (const ring of poly) traceGeoJsonRing(ctx, ring, tf.proj);
      }
    }
  }
  return true;
}

function drawEastIndiaUnderlay(ctx, w, h, tf) {
  const ei = state.indiaGeo && state.indiaGeo.east_india;
  // Deeper Bay of Bengal water base
  ctx.fillStyle = "#080b10";
  ctx.fillRect(0, 0, w, h);

  // Subtle neighboring landmass backdrop (Bangladesh / Nepal / Bhutan / Myanmar)
  if (ei && ei.land_mask && ei.land_mask.length > 2) {
    ctx.fillStyle = "#0d1118";
    ctx.beginPath();
    ei.land_mask.forEach(([lat, lon], idx) => {
      const [x, y] = tf.proj(lat, lon);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fill();
  }

  // High-resolution 36-state Indian landmass fill (matches Terrain precision)
  const hasHighResStates = drawIndiaStatesGeoPath(ctx, tf);
  if (hasHighResStates) {
    ctx.fillStyle = "#131822";
    ctx.fill();
  }

  // Hooghly / Bhagirathi / Ganga / Padma / Damodar / Rupnarayan rivers
  if (ei && ei.rivers) {
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const rv of ei.rivers) {
      if (!rv.points || rv.points.length < 2) continue;
      ctx.strokeStyle = "#162436";
      ctx.lineWidth = Math.max(1.5, (rv.width || 2) * Math.min(2.2, Math.sqrt(state.mapZoom)));
      ctx.beginPath();
      rv.points.forEach(([lat, lon], idx) => {
        const [x, y] = tf.proj(lat, lon);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
  }

  // Crisp high-resolution Indian state & outer boundaries (muted on dark canvas)
  if (hasHighResStates) {
    ctx.save();
    drawIndiaStatesGeoPath(ctx, tf);
    ctx.strokeStyle = "rgba(226, 232, 240, 0.28)";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([3, 2.5]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  } else if (ei && ei.borders) {
    for (const bd of ei.borders) {
      if (!bd.points || bd.points.length < 2) continue;
      ctx.strokeStyle =
        bd.style === "intl" ? "rgba(255, 255, 255, 0.82)" : "rgba(226, 232, 240, 0.48)";
      ctx.lineWidth = bd.style === "intl" ? 2.2 : 1.4;
      ctx.setLineDash(bd.style === "intl" ? [5, 4] : [3, 3]);
      ctx.beginPath();
      bd.points.forEach(([lat, lon], idx) => {
        const [x, y] = tf.proj(lat, lon);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
}

function drawGhostSiblingDivisions(ctx, w, h, tf) {
  state.renderedGhostDivisions = [];
  if (!state.siblingDivisions) return;
  const activeUrl = state.currentNetworkUrl || "";
  // In Greater Kolkata all three divisions are already active
  if (activeUrl.includes("greater_kolkata")) return;

  for (const [url, divData] of Object.entries(state.siblingDivisions)) {
    if (url === activeUrl) continue;
    const isHovered = state.hoveredGhostUrl === url;
    const screenLines = [];
    let sumX = 0, sumY = 0, cnt = 0;

    ctx.save();
    ctx.strokeStyle = isHovered ? "#9fb3c8" : "#7a8a9e";
    ctx.globalAlpha = isHovered ? 0.38 : 0.16;
    ctx.lineWidth = isHovered ? 2.4 : 1.8;
    for (const poly of divData.lines || []) {
      if (poly.length < 2) continue;
      const pts = [];
      ctx.beginPath();
      poly.forEach(([lat, lon], i) => {
        const [x, y] = tf.proj(lat, lon);
        pts.push([x, y]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        sumX += x;
        sumY += y;
        cnt += 1;
      });
      ctx.stroke();
      screenLines.push(pts);
    }
    if (cnt > 0) {
      const lx = sumX / cnt;
      const ly = sumY / cnt;
      if (lx > 10 && lx < w - 10 && ly > 10 && ly < h - 10) {
        ctx.globalAlpha = isHovered ? 0.85 : 0.42;
        ctx.fillStyle = isHovered ? "#cbd5e1" : "#6b7a8f";
        ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(divData.name, lx, ly);
      }
    }
    ctx.restore();
    state.renderedGhostDivisions.push({ url, name: divData.name, lines: screenLines });
  }
}

function drawRegionalLabelsAndStubs(ctx, w, h, tf) {
  const ei = state.indiaGeo && state.indiaGeo.east_india;
  if (!ei) return;

  // Crisp native vector English labels (only in offline Canvas fallback when MapLibre is unavailable)
  const drawOwnLabels = !state.maplibreReady;
  if (drawOwnLabels && ei.regional_labels) {
    const isTerrain = state.basemapMode === "terrain";
    const overviewAlpha = isTerrain
      ? Math.max(0.25, Math.min(1, (4.2 - state.mapZoom) / 2.2))
      : Math.max(0, Math.min(1, (2.9 - state.mapZoom) / 1.1));
    if (overviewAlpha > 0.03) {
      ctx.save();
      ctx.textAlign = "center";
      ctx.lineJoin = "round";
      const placed = [];
      for (const lbl of ei.regional_labels) {
        const tier = lbl.tier || 1;
        if (tier === 2 && state.mapZoom < 1.35) continue;
        const [x, y] = tf.proj(lbl.lat, lbl.lon);
        if (x < -40 || x > w + 40 || y < -20 || y > h + 20) continue;
        const minGapX = lbl.kind === "region" ? 80 : 62;
        const minGapY = 18;
        if (placed.some(([px, py]) => Math.abs(px - x) < minGapX && Math.abs(py - y) < minGapY)) {
          continue;
        }
        placed.push([x, y]);

        if (lbl.kind === "water") {
          ctx.globalAlpha = overviewAlpha * (isTerrain ? 0.85 : 0.72);
          ctx.font = "italic 500 11px Inter, system-ui, sans-serif";
          if (isTerrain) {
            ctx.strokeStyle = "rgba(6, 12, 22, 0.85)";
            ctx.lineWidth = 3;
            ctx.strokeText(lbl.text, x, y);
          }
          ctx.fillStyle = isTerrain ? "#7dd3fc" : "#33557a";
        } else if (lbl.kind === "region") {
          ctx.globalAlpha = overviewAlpha * (isTerrain ? 0.72 : 0.55);
          ctx.font = "600 10.5px Inter, system-ui, sans-serif";
          if (isTerrain) {
            ctx.strokeStyle = "rgba(8, 11, 16, 0.88)";
            ctx.lineWidth = 3;
            ctx.strokeText(lbl.text, x, y);
          }
          ctx.fillStyle = isTerrain ? "#cbd5e1" : "#4b5668";
        } else {
          ctx.globalAlpha = (tier === 2 ? Math.min(1, (state.mapZoom - 1.2) * 1.4) : overviewAlpha) * (isTerrain ? 0.92 : 0.68);
          ctx.font = tier === 1 ? "500 11.5px Inter, system-ui, sans-serif" : "500 10.5px Inter, system-ui, sans-serif";
          if (isTerrain) {
            ctx.strokeStyle = "rgba(8, 11, 16, 0.92)";
            ctx.lineWidth = 3.2;
            ctx.strokeText(lbl.text, x, y);
          }
          ctx.fillStyle = isTerrain ? "#f1f5f9" : "#626e82";
        }
        ctx.fillText(lbl.text, x, y);
      }
      ctx.restore();
    }
  }

  // Outer boundary directional trunk stubs
  if (ei.boundary_stubs) {
    const activeCorrs = new Set(
      toEntries(state.trace?.geometry?.corridor_lengths_m).map(([k]) => k)
    );
    ctx.save();
    ctx.font = "10px IBM Plex Mono, ui-monospace, monospace";
    ctx.textAlign = "center";
    for (const stub of ei.boundary_stubs) {
      const relevant =
        state.eastIndiaOverview ||
        !stub.corridors ||
        stub.corridors.some((c) => activeCorrs.has(c));
      if (!relevant) continue;
      const [x, y] = tf.proj(stub.lat, stub.lon);
      if (x < 30 || x > w - 30 || y < 18 || y > h - 18) continue;
      const tw = ctx.measureText(stub.text).width;
      const bw = tw + 10;
      const bh = 16;
      ctx.fillStyle = "rgba(15, 18, 24, 0.78)";
      ctx.fillRect(x - bw / 2, y - bh / 2, bw, bh);
      ctx.strokeStyle = "rgba(100, 116, 139, 0.34)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x - bw / 2 + 0.5, y - bh / 2 + 0.5, bw - 1, bh - 1);
      ctx.fillStyle = "#8a99ad";
      ctx.fillText(stub.text, x, y + 3.5);
    }
    ctx.restore();
  }
}

function indiaInsetProject(lat, lon) {
  // Fit India Survey of India bounds [6.5..37.2 N, 68.0..97.5 E] inside 135x150 SVG
  const minLon = 67.4, maxLon = 98.2;
  const minLat = 6.2, maxLat = 37.6;
  const padX = 7, padY = 6;
  const w = 135 - 2 * padX;
  const h = 150 - 2 * padY;
  const x = padX + ((lon - minLon) / (maxLon - minLon)) * w;
  const y = padY + ((maxLat - lat) / (maxLat - minLat)) * h;
  return [x, y];
}

function ptsToSvgPath(pts, close = false) {
  if (!pts || pts.length === 0) return "";
  return (
    pts
      .map(([lat, lon], i) => {
        const [x, y] = indiaInsetProject(lat, lon);
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ") + (close ? " Z" : "")
  );
}

function geoRingToInsetSvgPath(ring) {
  if (!ring || ring.length < 3) return "";
  let d = "";
  let lastX = -1e9, lastY = -1e9;
  let kept = 0;
  for (let i = 0; i < ring.length; i++) {
    const [lon, lat] = ring[i];
    const [x, y] = indiaInsetProject(lat, lon);
    if (i === 0 || i === ring.length - 1 || Math.hypot(x - lastX, y - lastY) >= 0.75) {
      d += `${kept === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)} `;
      lastX = x;
      lastY = y;
      kept++;
    }
  }
  return kept >= 3 ? d + "Z" : "";
}

function buildIndiaInsetSvg() {
  if (!indiaInsetSvg || (!state.indiaStatesGeo && !state.indiaGeo)) return;
  const g = state.indiaGeo;
  const parts = [];

  if (state.indiaStatesGeo && state.indiaStatesGeo.features) {
    // Official 36-state DataMeet / Survey of India GeoJSON
    let wbPath = "";
    const otherPaths = [];
    for (const f of state.indiaStatesGeo.features) {
      const geom = f.geometry;
      if (!geom) continue;
      const isWb = /west\s*bengal/i.test((f.properties && f.properties.name) || "");
      const polys = geom.type === "Polygon" ? [geom.coordinates] : geom.type === "MultiPolygon" ? geom.coordinates : [];
      let fd = "";
      for (const poly of polys) {
        if (!poly.length) continue;
        const p = geoRingToInsetSvgPath(poly[0]);
        if (p) fd += p + " ";
      }
      if (!fd) continue;
      if (isWb) wbPath += fd;
      else otherPaths.push(fd);
    }
    if (otherPaths.length > 0) {
      parts.push(
        `<path d="${otherPaths.join(" ")}" fill="#171d27" stroke="#2d3a4d" stroke-width="0.65" stroke-linejoin="round"/>`
      );
    }
    if (wbPath) {
      parts.push(
        `<path d="${wbPath}" fill="rgba(56, 189, 248, 0.22)" stroke="rgba(56, 189, 248, 0.65)" stroke-width="0.8" stroke-linejoin="round"/>`
      );
    }
  } else if (g) {
    // Fallback if india_states.geojson has not loaded yet
    parts.push(
      `<path d="${ptsToSvgPath(g.india_outline, true)}" fill="#171d27" stroke="#334155" stroke-width="0.9" stroke-linejoin="round"/>`
    );
    for (const isl of g.andaman_nicobar || []) {
      parts.push(
        `<path d="${ptsToSvgPath(isl, true)}" fill="#171d27" stroke="#334155" stroke-width="0.7"/>`
      );
    }
    for (const sl of g.india_state_lines || []) {
      parts.push(
        `<path d="${ptsToSvgPath(sl, false)}" fill="none" stroke="#253041" stroke-width="0.55"/>`
      );
    }
    if (g.west_bengal) {
      parts.push(
        `<path d="${ptsToSvgPath(g.west_bengal, true)}" fill="rgba(56, 189, 248, 0.16)" stroke="rgba(56, 189, 248, 0.45)" stroke-width="0.75"/>`
      );
    }
  }
  // 4 National trunk context arcs (Kolkata/Howrah -> DEL, BOM, MAS, GHY)
  if (g && g.national_hubs && g.national_hubs.origin) {
    const [ox, oy] = indiaInsetProject(g.national_hubs.origin.lat, g.national_hubs.origin.lon);
    for (const tgt of g.national_hubs.targets || []) {
      const [tx, ty] = indiaInsetProject(tgt.lat, tgt.lon);
      const mx = (ox + tx) * 0.5;
      const my = (oy + ty) * 0.5 - (tgt.code === "MAS" ? -6 : 9);
      parts.push(
        `<path d="M${ox.toFixed(1)},${oy.toFixed(1)} Q${mx.toFixed(1)},${my.toFixed(1)} ${tx.toFixed(1)},${ty.toFixed(1)}" fill="none" stroke="rgba(148, 163, 184, 0.42)" stroke-width="0.8" stroke-dasharray="2.2,2.2"/>`
      );
      parts.push(
        `<circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="1.6" fill="#94a3b8"/>`
      );
      const dx = tgt.code === "BOM" ? -16 : tgt.code === "DEL" ? -16 : tgt.code === "MAS" ? -17 : 3;
      const dy = tgt.code === "GHY" ? -2 : 3;
      parts.push(
        `<text x="${(tx + dx).toFixed(1)}" y="${(ty + dy).toFixed(1)}" fill="#7c8aa0" font-size="6.5" font-family="IBM Plex Mono, monospace">${tgt.code}</text>`
      );
    }
    parts.push(
      `<circle cx="${ox.toFixed(1)}" cy="${oy.toFixed(1)}" r="2.2" fill="#38bdf8"/>`
    );
  }
  // Dynamic active network footprint + live viewport rectangle
  parts.push(
    `<rect id="inset-active-footprint" x="80" y="65" width="8" height="10" fill="rgba(56, 189, 248, 0.25)" stroke="#38bdf8" stroke-width="1.2"/>`
  );
  parts.push(
    `<rect id="inset-viewport-rect" x="78" y="63" width="12" height="14" fill="none" stroke="#e2e8f0" stroke-width="0.8" stroke-dasharray="2,1.5"/>`
  );

  indiaInsetSvg.innerHTML = parts.join("");
  state.insetSvgBuilt = true;
}

function updateIndiaInsetAndScale(tf) {
  // 1) Update dynamic distance scale bar
  if (scaleBarLbl && scaleBarLine) {
    const metersPerWorld = 40075016.686 * Math.cos((tf.midLat * Math.PI) / 180);
    const metersPerPx = metersPerWorld / tf.worldPx;
    const targetMeters = metersPerPx * 72;
    const niceStepsKm = [1, 2, 5, 10, 20, 50, 100, 200, 500];
    let bestKm = niceStepsKm[0];
    for (const km of niceStepsKm) {
      if (km * 1000 <= targetMeters * 1.35) bestKm = km;
    }
    const barPx = Math.max(28, Math.min(110, Math.round((bestKm * 1000) / metersPerPx)));
    scaleBarLbl.textContent = `${bestKm} km`;
    scaleBarLine.style.width = `${barPx}px`;
  }

  // 2) Update 2-line caption
  if (insetNetLine && liveNetworkSelect) {
    const opt = liveNetworkSelect.options[liveNetworkSelect.selectedIndex];
    if (opt) {
      const km = opt.dataset.km || "";
      insetNetLine.textContent = km ? `${opt.textContent} · ${km}` : opt.textContent;
    }
  }
  if (indiaInsetEl) {
    indiaInsetEl.classList.toggle("is-overview", state.eastIndiaOverview);
  }

  // 3) Update active network footprint & live viewport rectangle in India SVG
  if (!state.insetSvgBuilt) return;
  const fpEl = document.getElementById("inset-active-footprint");
  const vpEl = document.getElementById("inset-viewport-rect");
  if (fpEl && tf.activeBbox) {
    const [aMinLat, aMinLon, aMaxLat, aMaxLon] = tf.activeBbox;
    const [x1, y1] = indiaInsetProject(aMaxLat, aMinLon);
    const [x2, y2] = indiaInsetProject(aMinLat, aMaxLon);
    const fw = Math.max(5, x2 - x1);
    const fh = Math.max(5, y2 - y1);
    fpEl.setAttribute("x", (x1 - (fw - (x2 - x1)) * 0.5).toFixed(1));
    fpEl.setAttribute("y", (y1 - (fh - (y2 - y1)) * 0.5).toFixed(1));
    fpEl.setAttribute("width", fw.toFixed(1));
    fpEl.setAttribute("height", fh.toFixed(1));
  }
  if (vpEl && tf.viewBbox) {
    const [vMinLat, vMinLon, vMaxLat, vMaxLon] = tf.viewBbox;
    const [vx1, vy1] = indiaInsetProject(vMaxLat, vMinLon);
    const [vx2, vy2] = indiaInsetProject(vMinLat, vMaxLon);
    const clX1 = Math.max(1, Math.min(133, vx1));
    const clY1 = Math.max(1, Math.min(148, vy1));
    const clX2 = Math.max(1, Math.min(134, vx2));
    const clY2 = Math.max(1, Math.min(149, vy2));
    vpEl.setAttribute("x", clX1.toFixed(1));
    vpEl.setAttribute("y", clY1.toFixed(1));
    vpEl.setAttribute("width", Math.max(3, clX2 - clX1).toFixed(1));
    vpEl.setAttribute("height", Math.max(3, clY2 - clY1).toFixed(1));
  }
}

function pointToSegDistSq(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  if (dx === 0 && dy === 0) return (px - x1) ** 2 + (py - y1) ** 2;
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)));
  const cx = x1 + t * dx;
  const cy = y1 + t * dy;
  return (px - cx) ** 2 + (py - cy) ** 2;
}

function hitTestGhostDivision(mx, my) {
  if (state.viewMode !== "map" || !state.renderedGhostDivisions.length) return null;
  const threshSq = 10 * 10;
  for (const g of state.renderedGhostDivisions) {
    for (const pts of g.lines) {
      for (let i = 1; i < pts.length; i++) {
        if (pointToSegDistSq(mx, my, pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]) <= threshSq) {
          return g;
        }
      }
    }
  }
  return null;
}

const INDIA_STATES_URL = "./assets/india_states.geojson";

function buildIndiaPolygonGeoJson() {
  if (!state.indiaGeo || !state.indiaGeo.india_outline || state.indiaGeo.india_outline.length < 4) {
    return null;
  }
  const ring = state.indiaGeo.india_outline.map(([lat, lon]) => [lon, lat]);
  const first = ring[0];
  const last = ring[ring.length - 1];
  if (first[0] !== last[0] || first[1] !== last[1]) {
    ring.push([first[0], first[1]]);
  }
  return {
    type: "Feature",
    properties: {},
    geometry: { type: "Polygon", coordinates: [ring] },
  };
}

function updateMapLibreIndiaBorders() {
  if (!state.maplibreMap || !state.maplibreReady) return;
  const indiaPoly = buildIndiaPolygonGeoJson();
  if (indiaPoly && state.maplibreMap.getLayer("place-state")) {
    state.maplibreMap.setFilter("place-state", [
      "all",
      ["==", ["get", "class"], "state"],
      ["within", indiaPoly],
    ]);
  }
}

function initMapLibreTerrain() {
  if (state.maplibreMap || !maplibreBgEl || typeof window.maplibregl === "undefined") return;
  const enName = ["coalesce", ["get", "name:en"], ["get", "name:latin"], ["get", "name"]];
  try {
    const map = new window.maplibregl.Map({
      container: maplibreBgEl,
      interactive: false,
      attributionControl: false,
      fadeDuration: 0,
      center: [88.05, 23.58],
      zoom: 7.4,
      style: {
        version: 8,
        glyphs: "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
        sources: {
          "esri-imagery": {
            type: "raster",
            tiles: [
              "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            ],
            tileSize: 256,
            maxzoom: 17,
          },
          openmaptiles: {
            type: "vector",
            url: "https://tiles.openfreemap.org/planet",
          },
          "india-states": {
            type: "geojson",
            data: INDIA_STATES_URL,
          },
        },
        layers: [
          {
            id: "bg",
            type: "background",
            paint: { "background-color": "#080b10" },
          },
          {
            id: "darkgeo-land",
            type: "fill",
            source: "openmaptiles",
            "source-layer": "landcover",
            layout: { visibility: "visible" },
            paint: { "fill-color": "#0d1118" },
          },
          {
            id: "darkgeo-india-fill",
            type: "fill",
            source: "india-states",
            layout: { visibility: "visible" },
            paint: { "fill-color": "#131822" },
          },
          {
            id: "darkgeo-water",
            type: "fill",
            source: "openmaptiles",
            "source-layer": "water",
            layout: { visibility: "visible" },
            paint: { "fill-color": "#0a1421" },
          },
          {
            id: "darkgeo-waterway",
            type: "line",
            source: "openmaptiles",
            "source-layer": "waterway",
            layout: { visibility: "visible" },
            paint: {
              "line-color": "#162942",
              "line-width": ["interpolate", ["linear"], ["zoom"], 6, 1.0, 12, 3.0],
            },
          },
          {
            id: "esri-imagery-layer",
            type: "raster",
            source: "esri-imagery",
            layout: { visibility: "none" },
            paint: {
              "raster-brightness-max": 0.84,
              "raster-contrast": 0.14,
              "raster-saturation": 0.28,
            },
          },
          {
            id: "india-states-border",
            type: "line",
            source: "india-states",
            paint: {
              "line-color": "rgba(226, 232, 240, 0.28)",
              "line-width": ["interpolate", ["linear"], ["zoom"], 5, 1.5, 10, 2.2],
              "line-dasharray": [3, 2.5],
            },
          },
          {
            id: "boundary-country",
            type: "line",
            source: "openmaptiles",
            "source-layer": "boundary",
            filter: ["==", ["get", "admin_level"], 2],
            paint: {
              "line-color": "rgba(241, 245, 249, 0.45)",
              "line-width": ["interpolate", ["linear"], ["zoom"], 5, 2.2, 10, 3.0],
              "line-dasharray": [5, 2.5],
            },
          },
          {
            id: "water-name",
            type: "symbol",
            source: "openmaptiles",
            "source-layer": "water_name",
            layout: {
              "text-field": enName,
              "text-font": ["Noto Sans Italic"],
              "text-size": ["interpolate", ["linear"], ["zoom"], 5, 11, 12, 13],
              "text-max-width": 8,
            },
            paint: {
              "text-color": "#7dd3fc",
              "text-halo-color": "rgba(6, 12, 22, 0.9)",
              "text-halo-width": 1.4,
            },
          },
          {
            id: "waterway-name",
            type: "symbol",
            source: "openmaptiles",
            "source-layer": "waterway",
            minzoom: 9,
            layout: {
              "symbol-placement": "line",
              "text-field": enName,
              "text-font": ["Noto Sans Italic"],
              "text-size": 11,
            },
            paint: {
              "text-color": "#7dd3fc",
              "text-halo-color": "rgba(6, 12, 22, 0.9)",
              "text-halo-width": 1.2,
            },
          },
          {
            id: "place-state",
            type: "symbol",
            source: "openmaptiles",
            "source-layer": "place",
            filter: ["==", ["get", "class"], "state"],
            maxzoom: 9,
            layout: {
              "text-field": ["upcase", enName],
              "text-font": ["Noto Sans Bold"],
              "text-size": ["interpolate", ["linear"], ["zoom"], 5, 10, 8, 12],
              "text-letter-spacing": 0.14,
            },
            paint: {
              "text-color": "rgba(226, 232, 240, 0.72)",
              "text-halo-color": "rgba(8, 11, 16, 0.88)",
              "text-halo-width": 1.4,
            },
          },
          {
            id: "place-city",
            type: "symbol",
            source: "openmaptiles",
            "source-layer": "place",
            filter: ["==", ["get", "class"], "city"],
            layout: {
              "text-field": enName,
              "text-font": ["Noto Sans Bold"],
              "text-size": ["interpolate", ["linear"], ["zoom"], 5, 11.5, 10, 14.5, 14, 16],
              "text-padding": 4,
            },
            paint: {
              "text-color": "#f8fafc",
              "text-halo-color": "rgba(8, 11, 16, 0.92)",
              "text-halo-width": 1.6,
            },
          },
          {
            id: "place-town",
            type: "symbol",
            source: "openmaptiles",
            "source-layer": "place",
            filter: ["==", ["get", "class"], "town"],
            minzoom: 7,
            layout: {
              "text-field": enName,
              "text-font": ["Noto Sans Regular"],
              "text-size": ["interpolate", ["linear"], ["zoom"], 7, 10.5, 12, 13],
              "text-padding": 3,
            },
            paint: {
              "text-color": "#e2e8f0",
              "text-halo-color": "rgba(8, 11, 16, 0.9)",
              "text-halo-width": 1.4,
            },
          },
          {
            id: "place-suburb-village",
            type: "symbol",
            source: "openmaptiles",
            "source-layer": "place",
            filter: ["in", ["get", "class"], ["literal", ["suburb", "village", "neighbourhood"]]],
            minzoom: 10,
            layout: {
              "text-field": enName,
              "text-font": ["Noto Sans Regular"],
              "text-size": ["interpolate", ["linear"], ["zoom"], 10, 10, 14, 12],
              "text-padding": 3,
            },
            paint: {
              "text-color": "#cbd5e1",
              "text-halo-color": "rgba(8, 11, 16, 0.9)",
              "text-halo-width": 1.3,
            },
          },
          {
            id: "road-label",
            type: "symbol",
            source: "openmaptiles",
            "source-layer": "transportation_name",
            minzoom: 12,
            layout: {
              "symbol-placement": "line",
              "text-field": enName,
              "text-font": ["Noto Sans Regular"],
              "text-size": 10.5,
            },
            paint: {
              "text-color": "rgba(226, 232, 240, 0.8)",
              "text-halo-color": "rgba(8, 11, 16, 0.9)",
              "text-halo-width": 1.2,
            },
          },
        ],
      },
    });
    state.maplibreMap = map;
    map.on("load", () => {
      state.maplibreReady = true;
      updateMapLibreIndiaBorders();
      syncMapLibreBasemapStyle();
      map.resize();
    });
  } catch (err) {
    console.warn("MapLibre GL terrain init failed, using Canvas fallback:", err);
  }
}

function syncMapLibreBasemapStyle() {
  if (!state.maplibreMap || !state.maplibreReady) return;
  const isTerrain = state.basemapMode === "terrain";
  const setVis = (id, show) => {
    if (state.maplibreMap.getLayer(id)) {
      state.maplibreMap.setLayoutProperty(id, "visibility", show ? "visible" : "none");
    }
  };
  setVis("esri-imagery-layer", isTerrain);
  setVis("darkgeo-land", !isTerrain);
  setVis("darkgeo-india-fill", !isTerrain);
  setVis("darkgeo-water", !isTerrain);
  setVis("darkgeo-waterway", !isTerrain);
  setVis("road-label", isTerrain);
  if (state.maplibreMap.getLayer("india-states-border")) {
    state.maplibreMap.setPaintProperty(
      "india-states-border",
      "line-color",
      isTerrain ? "rgba(248, 250, 252, 0.82)" : "rgba(226, 232, 240, 0.28)"
    );
  }
  if (state.maplibreMap.getLayer("boundary-country")) {
    state.maplibreMap.setPaintProperty(
      "boundary-country",
      "line-color",
      isTerrain ? "rgba(255, 255, 255, 0.94)" : "rgba(241, 245, 249, 0.45)"
    );
  }
}

function syncMapLibreCamera(w, h, tf) {
  const useMl =
    state.viewMode === "map" &&
    (state.basemapMode === "terrain" || state.basemapMode === "dark_geo") &&
    state.maplibreMap &&
    state.maplibreReady;
  if (!useMl || !tf) {
    if (maplibreBgEl) maplibreBgEl.classList.add("is-hidden-bg");
    return false;
  }
  const [cLat, cLon] = tf.unproj(w * 0.5, h * 0.5);
  const mlZoom = Math.max(2, Math.min(17, Math.log2(tf.worldPx / 512)));
  const key = `${cLon.toFixed(6)},${cLat.toFixed(6)},${mlZoom.toFixed(5)},${Math.round(w)}x${Math.round(h)}`;
  if (!state.maplibreSyncedOnce) {
    state.maplibreMap.resize();
    state.maplibreMap.jumpTo({ center: [cLon, cLat], zoom: mlZoom });
    state.maplibreLastSync = key;
    state.maplibreSyncedOnce = true;
    // Reveal on next animation frame after MapLibre has rendered at the exact synced viewport size
    requestAnimationFrame(() => {
      if (maplibreBgEl && state.viewMode === "map") {
        maplibreBgEl.classList.remove("is-hidden-bg");
      }
    });
    return false;
  }
  if (maplibreBgEl && maplibreBgEl.classList.contains("is-hidden-bg")) {
    state.maplibreMap.resize();
    state.maplibreLastSync = "";
    maplibreBgEl.classList.remove("is-hidden-bg");
  }
  if (key !== state.maplibreLastSync) {
    state.maplibreLastSync = key;
    state.maplibreMap.jumpTo({ center: [cLon, cLat], zoom: mlZoom });
  }
  return true;
}

// --- Geographic OSM Map View Renderer ---
function drawGeoMap(ctx, w, h, snap) {
  const tf = getGeoTransform(w, h);
  const proj = tf.proj;

  const mlActive = syncMapLibreCamera(w, h, tf);
  if (mlActive) {
    // Transparent canvas so WebGL MapLibre terrain + razor-sharp vector English labels show underneath
    ctx.clearRect(0, 0, w, h);
  } else {
    // Draw Dark Geo underlay first (instant offline fallback + exact East India palette)
    drawEastIndiaUnderlay(ctx, w, h, tf);
    if (state.basemapMode === "terrain") {
      drawRasterBasemapTiles(ctx, w, h, tf);
    }
  }

  // Ghosted sibling divisions (clickable to switch division)
  drawGhostSiblingDivisions(ctx, w, h, tf);

  // Zoom-adaptive regional labels & outer boundary directional stubs
  drawRegionalLabelsAndStubs(ctx, w, h, tf);

  // Update India locator inset & dynamic distance scale bar
  updateIndiaInsetAndScale(tf);

  const corrCls = state.trace.geometry.corridor_centerlines;
  const clsEntries = toEntries(corrCls);
  const linesToDraw =
    clsEntries.length > 0
      ? clsEntries
      : [["Chord", state.trace.geometry.centerline]];

  // Draw all real OSM corridor polylines simultaneously (with subtle dark casing over terrain)
  const needsCasing = state.basemapMode === "terrain";
  for (const [corrName, cl] of linesToDraw) {
    const baseW = state.eastIndiaOverview ? 2.2 : 3;
    ctx.beginPath();
    cl.forEach(([lat, lon], i) => {
      const [x, y] = proj(lat, lon);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (needsCasing) {
      ctx.strokeStyle = "rgba(8, 11, 16, 0.85)";
      ctx.lineWidth = baseW + 2.6;
      ctx.globalAlpha = 1.0;
      ctx.stroke();
    }
    ctx.strokeStyle = needsCasing
      ? TERRAIN_CORRIDOR_COLORS[corrName] || "#f59e0b"
      : CORRIDOR_COLORS[corrName] || "#4b5d75";
    ctx.lineWidth = baseW;
    ctx.globalAlpha = needsCasing ? 0.96 : 0.82;
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;

  // Highlight active corridor/station outages / severe TSRs directly on the OSM map polyline
  const { faults: mapFaults, fogActive: mapFog } = parseActiveFaults();
  for (const f of mapFaults) {
    const cl = getMapVal(corrCls, f.corridor);
    const clen = getMapVal(state.trace.geometry.corridor_lengths_m, f.corridor);
    if (!cl || !cl.length || !clen) continue;
    const isOutage = f.kind === "outage";
    let centerM = clen * 0.5;
    let halfSpan = clen * 0.08;
    let badgeLatLon = null;
    if (f.stationCode) {
      const cSt = (state.stationsByCorridor.get(f.corridor) || []).find(
        (s) => s.code === f.stationCode
      );
      const stObj = state.stationByCode.get(f.stationCode);
      if (cSt && Number.isFinite(cSt.chainage_m)) centerM = cSt.chainage_m;
      else if (stObj && Number.isFinite(stObj.chainage_m)) centerM = stObj.chainage_m;
      halfSpan = Math.max(1800, clen * 0.035);
      if (stObj && Number.isFinite(stObj.lat) && Number.isFinite(stObj.lon)) {
        badgeLatLon = [stObj.lat, stObj.lon];
      }
    }
    const sLo = Math.max(0, centerM - halfSpan);
    const sHi = Math.min(clen, centerM + halfSpan);
    ctx.strokeStyle = isOutage ? "#e5484d" : "#d99b26";
    ctx.lineWidth = 6;
    if (!isOutage) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    let started = false;
    for (const [lat, lon, cm] of cl) {
      if (cm < sLo || cm > sHi) continue;
      const [x, y] = proj(lat, lon);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);

    const [mlat, mlon] = badgeLatLon || chainageToLatLon(centerM, f.corridor);
    const [mx, my] = proj(mlat, mlon);
    if (f.stationCode) {
      ctx.strokeStyle = isOutage ? "#e5484d" : "#d99b26";
      ctx.lineWidth = 2;
      ctx.strokeRect(mx - 9, my - 9, 18, 18);
    }
    ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
    const tw = ctx.measureText(f.label).width;
    const bw = tw + 12;
    const bx = Math.max(4, Math.min(w - bw - 4, mx + 12));
    const by = Math.max(4, Math.min(h - 22, my - 18));
    ctx.fillStyle = "#19191b";
    ctx.fillRect(bx, by, bw, 18);
    ctx.strokeStyle = isOutage ? "#e5484d" : "#d99b26";
    ctx.lineWidth = 1;
    ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 17);
    ctx.fillStyle = isOutage ? "#e5484d" : "#d99b26";
    ctx.textAlign = "left";
    ctx.fillText(f.label, bx + 6, by + 13);
  }
  drawFogBanner(ctx, w, mapFog, h);
  drawVduPrompt(ctx, w, mapFog);

  // Draw stations on geographic map with screen-space label collision avoidance
  state.renderedTrains = [];
  state.renderedStations = [];
  state.renderedCorridorBoxes = [];
  const placedMapLabels = [];
  for (const st of state.trace.geometry.stations) {
    const [x, y] = proj(st.lat, st.lon);
    state.renderedStations.push({ code: st.code, x, y, r: st.has_loop ? 10 : 7 });
    ctx.fillStyle = st.has_loop ? "#ededed" : "#6b6b72";
    ctx.beginPath();
    ctx.arc(x, y, st.has_loop ? 3.5 : 2, 0, Math.PI * 2);
    ctx.fill();
    if (st.has_loop || state.mapZoom > 2.2) {
      const lx = x + 6;
      const ly = y + 3;
      const overlaps = placedMapLabels.some(
        ([px, py]) => Math.abs(px - lx) < 38 && Math.abs(py - ly) < 12
      );
      if (!overlaps) {
        placedMapLabels.push([lx, ly]);
        ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
        ctx.textAlign = "left";
        if (needsCasing) {
          ctx.lineJoin = "round";
          ctx.strokeStyle = "rgba(8, 11, 16, 0.92)";
          ctx.lineWidth = 3;
          ctx.strokeText(st.code, lx, ly);
        }
        ctx.fillStyle = st.has_loop ? "#ffffff" : "#d4d8e0";
        ctx.fillText(st.code, lx, ly);
      }
    }
  }

  // Highlight located station on OSM map with crisp square reticle + label
  if (state.highlightedStationCode) {
    const hst = state.stationByCode.get(state.highlightedStationCode);
    if (hst && Number.isFinite(hst.lat) && Number.isFinite(hst.lon)) {
      const [hx, hy] = proj(hst.lat, hst.lon);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(hx - 7.5, hy - 7.5, 15, 15);
      ctx.beginPath();
      ctx.moveTo(hx - 12, hy);
      ctx.lineTo(hx - 8, hy);
      ctx.moveTo(hx + 8, hy);
      ctx.lineTo(hx + 12, hy);
      ctx.moveTo(hx, hy - 12);
      ctx.lineTo(hx, hy - 8);
      ctx.moveTo(hx, hy + 8);
      ctx.lineTo(hx, hy + 12);
      ctx.stroke();

      ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
      const lbl = `${hst.code}${hst.name ? " · " + hst.name : ""}`;
      const tw = ctx.measureText(lbl).width;
      const bw = tw + 12;
      const bx = Math.max(4, Math.min(w - bw - 4, hx + 11));
      const by = Math.max(4, Math.min(h - 22, hy - 20));
      ctx.fillStyle = "#19191b";
      ctx.fillRect(bx, by, bw, 18);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 17);
      ctx.fillStyle = "#38bdf8";
      ctx.textAlign = "left";
      ctx.fillText(lbl, bx + 6, by + 13);
    }
  }

  // Draw parked (staged within 15m / finished within 15m) trains in distinct bay slots (hollow circles)
  const activeMapIds = new Set(snap.trains.map((tr) => tr[0]));
  const mapBayBuckets = new Map();
  for (const meta of state.trace.trains_meta) {
    if (activeMapIds.has(meta.id)) continue;
    const pk = parkedTrainChainage(meta, state.t);
    if (!pk) continue;
    const bKey = `${meta.corridor || "Chord"}|${pk.stationCode}|${meta.dir}`;
    if (!mapBayBuckets.has(bKey)) mapBayBuckets.set(bKey, []);
    mapBayBuckets.get(bKey).push({ meta, pk });
  }
  for (const items of mapBayBuckets.values()) {
    const visible = items.slice(0, 4);
    for (let slot = 0; slot < visible.length; slot++) {
      const { meta, pk } = visible[slot];
      const corr = meta.corridor || "Chord";
      const [lat, lon] = chainageToLatLon(pk.parkM, corr);
      const [x, y] = proj(lat, lon);
      const [latA, lonA] = chainageToLatLon(Math.max(0, pk.parkM - 200), corr);
      const [latB, lonB] = chainageToLatLon(pk.parkM + 200, corr);
      const [xA, yA] = proj(latA, lonA);
      const [xB, yB] = proj(latB, lonB);
      const tdx = xB - xA;
      const tdy = yB - yA;
      const tlen = Math.hypot(tdx, tdy) || 1;
      const nx = -tdy / tlen;
      const ny = tdx / tlen;
      const side = meta.dir === "UP" ? 1 : -1;
      const dist = 12.5 + slot * 7.5;
      const px = x + nx * side * dist;
      const py = y + ny * side * dist;
      const isSel = meta.id === state.selectedTrainId;

      ctx.save();
      ctx.globalAlpha = isSel ? 1.0 : pk.alpha;
      ctx.fillStyle = COLORS.bg;
      ctx.beginPath();
      ctx.arc(px, py, isSel ? 5.5 : 3.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = isSel ? "#ffffff" : trainColor(meta);
      ctx.lineWidth = isSel ? 1.8 : 1.3;
      ctx.stroke();
      ctx.restore();

      state.renderedTrains.push({
        id: meta.id,
        x1: px - 6,
        x2: px + 6,
        y: py,
        h: 12,
        row: [meta.id, pk.parkM, pk.parkM, 0, meta.final_delay_s || 0, pk.parkM, 0, 1],
      });
    }
  }

  for (const tr of snap.trains) {
    const [id, headM, _tailM, _spd, _dly, _eoa, kavachBrk, stateBits] = tr;
    const meta = state.trainMetaById.get(id);
    if (!meta) continue;
    const corr = meta.corridor || "Chord";
    const [lat, lon] = chainageToLatLon(headM, corr);
    const [x, y] = proj(lat, lon);

    // Compute local screen-space perpendicular normal so UP/DOWN and Fast/Slow/Loop separate cleanly
    const [latA, lonA] = chainageToLatLon(Math.max(0, headM - 200), corr);
    const [latB, lonB] = chainageToLatLon(headM + 200, corr);
    const [xA, yA] = proj(latA, lonA);
    const [xB, yB] = proj(latB, lonB);
    const tdx = xB - xA;
    const tdy = yB - yA;
    const tlen = Math.hypot(tdx, tdy) || 1;
    const nx = -tdy / tlen;
    const ny = tdx / tlen;

    const onLoop = (stateBits & 2) !== 0;
    const isSlow = QUAD_CORRIDORS.has(corr) && meta.priority === "SuburbanEmu";
    const mag = onLoop ? 12.5 : isSlow ? 7.5 : 3.5;
    const side = meta.dir === "UP" ? 1 : -1;
    const px = x + nx * side * mag;
    const py = y + ny * side * mag;
    const isSel = id === state.selectedTrainId;

    ctx.fillStyle = trainColor(meta);
    ctx.beginPath();
    ctx.arc(px, py, isSel ? 6.5 : 4.2, 0, Math.PI * 2);
    ctx.fill();
    if (isSel || kavachBrk) {
      ctx.strokeStyle = isSel ? "#ffffff" : COLORS.sigRed;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    if (isSel) {
      ctx.fillStyle = "#ffffff";
      ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
      ctx.fillText(formatTrainNo(meta.train_no), px + 8, py - 6);
    }
    state.renderedTrains.push({
      id,
      x1: px - 7,
      x2: px + 7,
      y: py,
      h: 14,
      row: tr,
    });
  }
}

// --- COA Time-Distance Stringline Chart Renderer ---
function drawCoaStringline(ctx, w, h) {
  ctx.fillStyle = "#0f0f10";
  ctx.fillRect(0, 0, w, h);

  const padL = 56;
  const padR = 16;
  const padT = 12;
  const padB = 24;
  const plotW = Math.max(10, w - padL - padR);
  const plotH = Math.max(10, h - padT - padB);
  const maxT = 86400;
  const corrLens = state.trace.geometry.corridor_lengths_m;
  const selLen = state.selectedCorridor !== "All" ? getMapVal(corrLens, state.selectedCorridor) : null;
  const maxM = Math.max(
    1000,
    selLen ? selLen : state.trace.meta.corridor_length_m
  );

  const xOfT = (sec) => padL + (Math.min(sec, maxT) / maxT) * plotW;
  const yOfM = (m) => padT + plotH - (Math.max(0, Math.min(maxM, m)) / maxM) * plotH;

  // Vertical hour gridlines (strict pixel-gap guarantee so labels never collide)
  const minHourGapPx = 64;
  const candidates = [1, 2, 3, 4, 6, 8, 12];
  let hrStep = 12;
  for (const step of candidates) {
    if (plotW / (24 / step) >= minHourGapPx) {
      hrStep = step;
      break;
    }
  }
  ctx.strokeStyle = "rgba(237, 237, 237, 0.06)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#85858b";
  ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
  for (let hr = 0; hr <= 24; hr += hrStep) {
    const x = xOfT(hr * 3600);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.textAlign = hr === 0 ? "left" : hr === 24 ? "right" : "center";
    ctx.fillText(`${String(hr).padStart(2, "0")}:00`, x, h - 6);
  }

  // Horizontal station / distance gridlines with strict vertical collision avoidance
  ctx.textAlign = "right";
  const seenCodes = new Set();
  const loopStations = [];
  for (const st of state.trace.geometry.stations) {
    if (!st.has_loop || st.chainage_m < 0 || st.chainage_m > maxM + 1e-3) continue;
    if (seenCodes.has(st.code)) continue;
    seenCodes.add(st.code);
    loopStations.push(st);
  }
  loopStations.sort((a, b) => a.chainage_m - b.chainage_m);

  const placedY = [];
  const minGapPx = 15;
  const tryDrawStationLine = (st) => {
    const y = yOfM(st.chainage_m);
    if (placedY.some((py) => Math.abs(py - y) < minGapPx)) return false;
    placedY.push(y);
    ctx.strokeStyle = "rgba(237, 237, 237, 0.09)";
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = "#a1a1a6";
    ctx.fillText(st.code, padL - 8, y + 4);
    return true;
  };

  if (loopStations.length > 0) {
    // Always prioritize start and end stations, then fill evenly spaced intermediates
    tryDrawStationLine(loopStations[0]);
    if (loopStations.length > 1) {
      tryDrawStationLine(loopStations[loopStations.length - 1]);
    }
    for (let i = 1; i < loopStations.length - 1; i++) {
      tryDrawStationLine(loopStations[i]);
    }
  } else {
    // Fallback clean km ticks if no loop stations match
    const tickCount = Math.max(2, Math.min(6, Math.floor(plotH / 32)));
    for (let i = 0; i <= tickCount; i++) {
      const m = (maxM * i) / tickCount;
      const y = yOfM(m);
      ctx.strokeStyle = "rgba(237, 237, 237, 0.08)";
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#85858b";
      ctx.fillText(`${Math.round(m / 1000)}km`, padL - 8, y + 4);
    }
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

  // Optional comparison policy overlay for the selected train (live shadow WASM)
  if (state.comparePolicy !== "none" && state.selectedTrainId === null) {
    const pLbl = policyLabel(state.comparePolicy);
    const msg = `Compare vs ${pLbl}: select a train to view its curve`;
    ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
    const tw = ctx.measureText(msg).width;
    const bw = Math.min(w - padL - padR - 8, tw + 16);
    const bx = Math.max(padL + 4, w - padR - bw - 4);
    const by = padT + 4;
    ctx.fillStyle = "#19191b";
    ctx.fillRect(bx, by, bw, 22);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 21);
    ctx.fillStyle = "#38bdf8";
    ctx.textAlign = "left";
    ctx.fillText(fitCanvasText(ctx, msg, bw - 12), bx + 8, by + 15);
  } else if (state.comparePolicy !== "none" && state.compareTrace && state.selectedTrainId !== null) {
    const cmpPts = state.compareTrace.stringlines[state.selectedTrainId];
    if (cmpPts && cmpPts.length >= 2) {
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      cmpPts.forEach(([ts, hm], i) => {
        const x = xOfT(ts);
        const y = yOfM(hm);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();

      const livePts = state.trace.stringlines[state.selectedTrainId] || [];
      const liveDly = livePts.length > 0 ? livePts[livePts.length - 1][3] : 0;
      const cmpDly = cmpPts[cmpPts.length - 1][3] || 0;
      const deltaS = Math.round(liveDly - cmpDly);
      const pLbl = policyLabel(state.comparePolicy);
      const deltaTxt =
        deltaS === 0
          ? "same path · 0s diff"
          : deltaS < 0
          ? `${deltaS}s saved vs ${pLbl}`
          : `+${deltaS}s vs ${pLbl}`;
      const metaSel = state.trainMetaById.get(state.selectedTrainId);
      const tLbl = metaSel ? formatTrainNo(metaSel.train_no) : `#${state.selectedTrainId}`;
      const badgeMsg = `Amber dashed: ${tLbl} under ${pLbl} (${deltaTxt})`;
      ctx.font = "11px IBM Plex Mono, ui-monospace, monospace";
      const tw = ctx.measureText(badgeMsg).width;
      const bw = Math.min(w - padL - padR - 8, tw + 16);
      const bx = Math.max(padL + 4, w - padR - bw - 4);
      const by = padT + 4;
      ctx.fillStyle = "#19191b";
      ctx.fillRect(bx, by, bw, 22);
      ctx.strokeStyle = deltaS < 0 ? "#4cc38a" : "#f59e0b";
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 21);
      ctx.fillStyle = deltaS < 0 ? "#4cc38a" : "#f59e0b";
      ctx.textAlign = "left";
      ctx.fillText(fitCanvasText(ctx, badgeMsg, bw - 12), bx + 8, by + 15);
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
function formatDisruptionText(s) {
  const m = String(s).match(/^([a-zA-Z0-9_]+)\s+(.+)$/);
  if (m && CORRIDOR_NAMES[m[1]]) {
    return `${CORRIDOR_NAMES[m[1]]} ${m[2]}`;
  }
  return String(s);
}

function updateLiveBadge() {
  const k = state.liveKpis;
  const pwdEl = document.getElementById("kpi-pwd");
  const rerEl = document.getElementById("kpi-reroutes");
  const yldEl = document.getElementById("kpi-yields");
  const vetEl = document.getElementById("kpi-vetoes");

  if (k) {
    if (pwdEl) {
      let pwdTxt = `${Math.round(k.pwd_s).toLocaleString()}s`;
      if (state.comparePolicy !== "none" && Number.isFinite(state.comparePwdS) && state.comparePwdS > 0) {
        const pct = ((k.pwd_s - state.comparePwdS) / state.comparePwdS) * 100;
        const sign = pct > 0 ? "+" : "";
        pwdTxt = `${pwdTxt} (${sign}${pct.toFixed(1)}%)`;
      }
      pwdEl.textContent = pwdTxt;
    }
    if (rerEl) rerEl.textContent = String(k.dynamic_reroutes);
    if (yldEl) yldEl.textContent = `${k.sl_yields}/${k.merge_yields}`;
    if (vetEl) vetEl.textContent = String(state.rolloutVetoes);

    const hasOutage =
      k.active_disruptions && k.active_disruptions.some((s) => s.includes("outage"));
    const hasAnyDisr = k.active_disruptions && k.active_disruptions.length > 0;
    const isErr = Boolean(hasOutage);
    const isWarn = Boolean(hasAnyDisr && !hasOutage);
    for (const el of [pwdEl, rerEl, yldEl, vetEl]) {
      if (!el) continue;
      el.classList.toggle("is-err", isErr);
      el.classList.toggle("is-warn", isWarn);
    }
  }

  if (state.seekTargetT !== null && !state.workerDone) {
    state.vduPrompt = `Fast forwarding ${formatClock(state.workerSimTime)} to ${formatClock(state.seekTargetT)}...`;
    state.vduPromptUntil = performance.now() + 1500;
  }
}

function updateHud(snap) {
  clockDisplay.textContent = formatClock(state.t);

  if (state.appMode === "live" && state.liveKpis) {
    const k = state.liveKpis;
    document.getElementById("kpi-active").textContent = String(snap ? snap.trains.length : k.active_trains);
    document.getElementById("kpi-done").textContent = `${k.completed_trains}/${k.scheduled_trains}`;
    document.getElementById("kpi-p50").textContent = formatDelay(k.p50_delay_s);
    document.getElementById("kpi-max").textContent = formatDelay(k.max_delay_s);
    const kavachNow = snap ? snap.trains.filter((tr) => tr[6] > 0.5).length : k.kavach_interventions;
    document.getElementById("kpi-kavach").textContent = String(kavachNow);
    document.getElementById("kpi-spads").textContent = String(k.spads);
    document.getElementById("kpi-coll").textContent = String(k.collisions);
    updateLiveBadge();
  } else if (snap) {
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
  }

  if (snap) {
    updateInspector(snap);
  }
}

function renderStationInspector(snap) {
  const code = state.highlightedStationCode;
  const st = code ? state.stationByCode.get(code) : null;
  if (!st) return;

  const nowMs = performance.now();
  if (
    state.lastStationInspCode === code &&
    Math.abs(nowMs - state.lastStationInspT) < 300
  ) {
    return;
  }
  state.lastStationInspCode = code;
  state.lastStationInspT = nowMs;

  const calls = state.stationCallsByCode.get(code) || [];
  const activeById = new Map();
  if (snap && snap.trains) {
    for (const tr of snap.trains) activeById.set(tr[0], tr);
  }

  const atStation = [];
  let delaySum = 0;
  let delayCnt = 0;
  for (const c of calls) {
    const tr = activeById.get(c.trainId);
    if (!tr) continue;
    const dist = Math.abs(tr[1] - c.chainage_m);
    if (dist <= 600) {
      atStation.push({ c, tr });
    }
    if (dist <= 15000) {
      delaySum += tr[4];
      delayCnt += 1;
    }
  }

  const next30m = calls.filter((c) => c.schDep >= state.t - 60 && c.schArr <= state.t + 1800);
  const upcoming = calls
    .filter((c) => c.schDep >= state.t - 300)
    .slice(0, 6);

  const avgDelay = delayCnt > 0 ? delaySum / delayCnt : 0;
  const locText =
    Number.isFinite(st.lat) && Number.isFinite(st.lon)
      ? `${st.lat.toFixed(4)}°N, ${st.lon.toFixed(4)}°E`
      : `${(st.chainage_m / 1000).toFixed(1)} km`;

  const boardHtml =
    upcoming.length > 0
      ? upcoming
          .map((c) => {
            const tr = activeById.get(c.trainId);
            const isHere = tr && Math.abs(tr[1] - c.chainage_m) <= 600;
            let statusTxt = `In ${Math.max(0, Math.round((c.schArr - state.t) / 60))}m`;
            let statusCls = "";
            if (isHere) {
              statusTxt = "AT STN";
              statusCls = "is-here";
            } else if (tr && tr[4] > 120) {
              statusTxt = formatDelay(tr[4]);
              statusCls = "is-late";
            }
            const tNo = formatTrainNo(c.meta.train_no);
            const tCol = trainColor(c.meta);
            return `<button type="button" class="stn-board-row" data-train-id="${c.trainId}">
              <span class="stn-board-no" style="color:${tCol}">${tNo}</span>
              <span class="stn-board-meta">${c.meta.dir} · ${formatClock(c.schArr).slice(0, 5)}</span>
              <span class="stn-board-st ${statusCls}">${statusTxt}</span>
            </button>`;
          })
          .join("")
      : `<div class="empty-msg" style="padding:8px 0">No more scheduled calls after ${formatClock(state.t).slice(0, 5)}.</div>`;

  inspectorBody.innerHTML = `
    <div class="stn-insp-head">
      <div class="insp-title">${st.code}${st.name ? " · " + st.name : ""}</div>
      <button type="button" id="btn-clear-station" class="btn btn-xs">Clear</button>
    </div>
    <div class="insp-sub">
      <span class="badge" style="background:rgba(56,189,248,0.14);color:#38bdf8">${st.has_loop ? "Junction / Loop" : "Station"}</span>
      <span>${locText}</span>
    </div>
    <div class="insp-grid">
      <div class="insp-card">
        <div class="insp-k">At station now</div>
        <div class="insp-v" style="color:${atStation.length > 0 ? "#4cc38a" : "var(--text)"}">${atStation.length}</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">Next 30 min</div>
        <div class="insp-v">${next30m.length}</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">Daily calls</div>
        <div class="insp-v">${calls.length}</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">Local avg delay</div>
        <div class="insp-v" style="color:${avgDelay > 120 ? "#e5484d" : "#4cc38a"}">${delayCnt > 0 ? formatDelay(avgDelay) : "0s"}</div>
      </div>
    </div>
    <div class="insp-card">
      <div class="insp-k" style="margin-bottom:6px">Live arrival / departure board</div>
      <div class="stn-board">${boardHtml}</div>
    </div>
  `;

  const clrBtn = document.getElementById("btn-clear-station");
  if (clrBtn) {
    clrBtn.addEventListener("click", () => {
      state.highlightedStationCode = null;
      state.lastStationInspCode = null;
      if (stationSearchInput) stationSearchInput.value = "";
      updateInspector(snap);
    });
  }
  inspectorBody.querySelectorAll(".stn-board-row").forEach((row) => {
    row.addEventListener("click", () => {
      const tid = Number(row.dataset.trainId);
      if (Number.isFinite(tid)) {
        state.selectedTrainId = tid;
        state.lastStationInspCode = null;
        updateInspector(snap);
      }
    });
  });
}

function updateInspector(snap) {
  if (state.selectedTrainId === null) {
    if (state.highlightedStationCode) {
      if (inspectorTitle && !state.sidebarCollapsed) inspectorTitle.textContent = "Station inspector";
      const _dotStn = document.getElementById("mobile-inspector-dot");
      const _appStn = document.getElementById("app");
      if (_dotStn && _appStn && _appStn.getAttribute("data-mobile-tab") !== "inspector") _dotStn.classList.remove("hidden");
      renderStationInspector(snap);
    } else if (state.lastStationInspCode !== "__empty__") {
      if (inspectorTitle) inspectorTitle.textContent = "Inspector";
      state.lastStationInspCode = "__empty__";
      inspectorBody.innerHTML =
        '<div class="empty-msg">Click any train or station on the map, schematic, or search bar to inspect live telemetry and station departures.</div>';
    }
    return;
  }
  const meta = state.trainMetaById.get(state.selectedTrainId);
  const activeRow = meta && snap ? snap.trains.find((tr) => tr[0] === state.selectedTrainId) : null;
  const parkedInfo = !activeRow && meta ? parkedTrainChainage(meta, state.t) : null;
  if (!meta || (!activeRow && !parkedInfo)) {
    state.selectedTrainId = null;
    if (state.followTrain) {
      state.followTrain = false;
      if (chkFollow) chkFollow.checked = false;
    }
    updateInspector(snap);
    return;
  }
  if (inspectorTitle && !state.sidebarCollapsed) inspectorTitle.textContent = "Train inspector";
  const _dotTrn = document.getElementById("mobile-inspector-dot");
  const _appTrn = document.getElementById("app");
  if (_dotTrn && _appTrn && _appTrn.getAttribute("data-mobile-tab") !== "inspector") _dotTrn.classList.remove("hidden");
  state.lastStationInspCode = null;

  const color = trainColor(meta);
  const tNo = formatTrainNo(meta.train_no);
  const prioLbl = formatPriority(meta.priority);
  if (!activeRow && parkedInfo) {
    const bayStatus =
      parkedInfo.stage === "pre"
        ? `Staged at ${parkedInfo.stationCode}`
        : `Terminated at ${parkedInfo.stationCode}`;
    inspectorBody.innerHTML = `
      <div class="insp-title">${tNo} · ${meta.name}</div>
      <div class="insp-sub">
        <span class="badge" style="background:${color}22;color:${color}">${prioLbl}</span>
        <span>${meta.dir} · ${meta.consist} (${meta.length_m} m)</span>
      </div>
      <div class="insp-card">
        <div class="insp-k">Status at ${formatClock(state.t)}</div>
        <div class="insp-v" style="color:#a1a1a6">${bayStatus}</div>
        <div class="insp-k" style="margin-top:8px">Final arrival delay</div>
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
    <div class="insp-title">${tNo} · ${meta.name}</div>
    <div class="insp-sub">
      <span class="badge" style="background:${color}22;color:${color}">${prioLbl}</span>
      <span>${meta.dir} · ${meta.consist} (${meta.length_m} m)</span>
    </div>
    <div class="insp-grid">
      <div class="insp-card">
        <div class="insp-k">Speed</div>
        <div class="insp-v">${speedKmh.toFixed(1)} km/h</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">Live delay</div>
        <div class="insp-v" style="color:${delayS > 120 ? "#e5484d" : "#4cc38a"}">${formatDelay(delayS)}</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">Position</div>
        <div class="insp-v">${(headM / 1000).toFixed(2)} km${onLoop ? " (Loop)" : ""}</div>
      </div>
      <div class="insp-card">
        <div class="insp-k">Kavach ATP</div>
        <div class="insp-v" style="color:${kavachBrk ? "#d99b26" : "#4cc38a"}">${kavachBrk ? "Braking" : dwelling ? "Dwell" : "Normal"}</div>
      </div>
    </div>
    <div class="insp-card" style="margin-bottom:8px">
      <div class="insp-k">Distance to EoA</div>
      <div class="insp-v">${distToEoa.toFixed(0)} m (EoA ${(eoaM / 1000).toFixed(2)} km)</div>
    </div>
    ${
      nextStop
        ? `<div class="insp-card">
             <div class="insp-k">Next stop</div>
             <div class="insp-v">${nextStop.station_code} · ${(nextStop.chainage_m / 1000).toFixed(1)} km</div>
             <div class="insp-k" style="margin-top:6px">GTFS arr ${formatClock(nextStop.sch_arr_s)} · dep ${formatClock(nextStop.sch_dep_s)}</div>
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
        <div class="d-name">${formatTrainNo(m.train_no)} · ${m.name}</div>
        <div class="d-sub">${m.dir} · ${formatPriority(m.priority)} · ${m.scheduled_stops.length} stops</div>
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

function resolveStationQuery(raw) {
  if (!raw || !state.trace) return null;
  const q = raw.trim();
  if (!q) return null;
  const codePrefix = q.split(/\s+[—\-·]\s+/)[0].trim().toUpperCase();
  if (state.stationByCode.has(codePrefix)) return state.stationByCode.get(codePrefix);
  const upper = q.toUpperCase();
  if (state.stationByCode.has(upper)) return state.stationByCode.get(upper);
  const lower = q.toLowerCase();
  const stations = state.trace.geometry.stations || [];
  return (
    stations.find((s) => (s.name || "").toLowerCase() === lower) ||
    stations.find(
      (s) =>
        s.code.toLowerCase().startsWith(lower) ||
        (s.name || "").toLowerCase().startsWith(lower)
    ) ||
    stations.find(
      (s) =>
        s.code.toLowerCase().includes(lower) ||
        (s.name || "").toLowerCase().includes(lower)
    ) ||
    null
  );
}

function populateStationLocator() {
  if (stationDropdown) {
    stationDropdown.innerHTML = "";
    stationDropdown.classList.add("hidden");
  }
  if (stationSearchInput) {
    stationSearchInput.value = "";
  }
}

function maxCorridorLengthM() {
  if (!state.trace) return 95100;
  let maxL = state.trace.meta.corridor_length_m || 95100;
  const entries = toEntries(state.trace.geometry && state.trace.geometry.corridor_lengths_m);
  for (const [, l] of entries) {
    if (Number.isFinite(l) && l > maxL) maxL = l;
  }
  return maxL;
}

function jumpToStation(code) {
  if (!state.trace) return;
  const len = maxCorridorLengthM();
  if (code === "full") {
    const prevCam = state.viewMode === "map" ? captureCurrentMapCamera() : null;
    state.highlightedStationCode = null;
    state.selectedCorridor = "All";
    if (corridorSelect) {
      corridorSelect.value = "All";
      syncCustomSelect(corridorSelect);
    }
    state.camStartM = 0;
    state.camSpanM = len;
    state.schematicPanY = 0;
    state.eastIndiaOverview = false;
    if (prevCam) {
      startMapCameraGlide(prevCam, 7.0);
    } else {
      state.mapCameraAnim = null;
      state.mapZoom = 1.0;
      state.mapPanX = 0;
      state.mapPanY = 0;
    }
    if (stationSearchInput) stationSearchInput.value = "";
    return;
  }
  const st = state.stationByCode.get(code) || resolveStationQuery(code);
  if (!st) return;
  state.highlightedStationCode = st.code;
  state.selectedTrainId = null;
  state.lastStationInspCode = null;

  // 1) Center EI Schematic horizontally (exact per-corridor chainage) and vertically (corridor band)
  const corrEntries = toEntries(state.trace.geometry.corridor_lengths_m).sort((a, b) => b[1] - a[1]);
  let targetChainageM = st.chainage_m;
  if (corrEntries.length > 1) {
    // Check if the station exists in the currently focused corridor; if not, restore All corridors
    if (state.selectedCorridor !== "All") {
      const selSts = state.stationsByCorridor.get(state.selectedCorridor) || [];
      if (!selSts.some((s) => s.code === st.code)) {
        state.selectedCorridor = "All";
        if (corridorSelect) {
          corridorSelect.value = "All";
          syncCustomSelect(corridorSelect);
        }
      }
    }
    const visibleList =
      state.selectedCorridor !== "All"
        ? corrEntries.filter(([cName]) => cName === state.selectedCorridor)
        : corrEntries;
    const bandIdx = visibleList.findIndex(([cName]) => {
      const cSts = state.stationsByCorridor.get(cName) || [];
      return cSts.some((s) => s.code === st.code);
    });
    if (bandIdx >= 0) {
      const [corrName] = visibleList[bandIdx];
      const matchSt = (state.stationsByCorridor.get(corrName) || []).find(
        (s) => s.code === st.code
      );
      if (matchSt && Number.isFinite(matchSt.chainage_m)) {
        targetChainageM = matchSt.chainage_m;
      }
      const bandH = visibleList.length === 1 ? 0 : 68;
      if (bandH > 0) {
        const vRect = vduCanvas.getBoundingClientRect();
        const viewH = Math.max(10, vRect.height - 44);
        const maxPan = Math.max(0, visibleList.length * bandH - viewH);
        const targetY = Math.max(0, bandIdx * bandH - Math.max(0, (viewH - bandH) * 0.4));
        state.schematicPanY = Math.min(maxPan, targetY);
      } else {
        state.schematicPanY = 0;
      }
    }
  }
  const span = Math.min(len, 12000);
  state.camSpanM = span;
  state.camStartM = Math.max(0, Math.min(Math.max(0, len - span), targetChainageM - span * 0.5));

  // 2) Center Geographic OSM Map on (st.lat, st.lon) using Web Mercator
  if (Number.isFinite(st.lat) && Number.isFinite(st.lon)) {
    state.mapCameraAnim = null;
    state.eastIndiaOverview = false;
    state.mapZoom = Math.max(state.mapZoom, 5.0);
    const vRect = vduCanvas.getBoundingClientRect();
    const tf = getGeoTransform(vRect.width, vRect.height);
    state.mapPanX = -(lonToWorldX(st.lon) - tf.midWx) * tf.worldPx;
    state.mapPanY = -(latToWorldY(st.lat) - tf.midWy) * tf.worldPx;
  }
}

function syncBasemapButton() {
  if (!btnBasemapMode) return;
  btnBasemapMode.textContent = BASEMAP_LABELS[state.basemapMode] || "Dark Geo";
  btnBasemapMode.classList.add("is-active");
}

function setViewMode(mode) {
  state.viewMode = mode;
  const isMap = state.viewMode === "map";
  btnViewMode.textContent = isMap ? "OSM map" : "EI schematic";
  document.getElementById("vdu-title").textContent = isMap
    ? "Geographic OSM corridor map"
    : "EI track-circuit and MACLS schematic";
  if (btnBasemapMode) {
    btnBasemapMode.classList.toggle("hidden", !isMap);
    syncBasemapButton();
  }
  if (mapOverlayBl) {
    mapOverlayBl.classList.toggle("hidden", !isMap);
  }
  if (!isMap && maplibreBgEl) {
    maplibreBgEl.classList.add("is-hidden-bg");
  }
}

const PANEL_ARROW_SVG = {
  down: '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M6 2V10M6 10L2.5 6.5M6 10L9.5 6.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="square"/></svg>',
  up: '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M6 10V2M6 2L2.5 5.5M6 2L9.5 5.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="square"/></svg>',
  right: '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M2 6H10M10 6L6.5 2.5M10 6L6.5 9.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="square"/></svg>',
  left: '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M10 6H2M2 6L5.5 2.5M2 6L5.5 9.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="square"/></svg>',
};

function syncPanelCollapse() {
  if (coaPanelEl) coaPanelEl.classList.toggle("is-collapsed", state.coaCollapsed);
  const isStacked = window.innerWidth <= 1024;
  if (vduPanelEl) {
    vduPanelEl.style.flex = state.coaCollapsed ? "1 1 0%" : state.customVduFlex;
  }
  if (sidebarPanelEl) sidebarPanelEl.classList.toggle("is-collapsed", state.sidebarCollapsed);
  if (btnToggleCoa) {
    btnToggleCoa.innerHTML = state.coaCollapsed ? PANEL_ARROW_SVG.up : PANEL_ARROW_SVG.down;
    const coaLbl = state.coaCollapsed ? "Expand COA panel" : "Shrink COA panel";
    btnToggleCoa.title = coaLbl;
    btnToggleCoa.setAttribute("aria-label", coaLbl);
  }
  if (btnToggleSidebar) {
    btnToggleSidebar.innerHTML = isStacked
      ? (state.sidebarCollapsed ? PANEL_ARROW_SVG.up : PANEL_ARROW_SVG.down)
      : (state.sidebarCollapsed ? PANEL_ARROW_SVG.left : PANEL_ARROW_SVG.right);
    const sideLbl = state.sidebarCollapsed ? "Expand inspector panel" : "Shrink inspector panel";
    btnToggleSidebar.title = sideLbl;
    btnToggleSidebar.setAttribute("aria-label", sideLbl);
  }
  if (inspectorTitle) {
    inspectorTitle.textContent = state.sidebarCollapsed
      ? "Inspector"
      : state.selectedTrainId !== null
      ? "Train inspector"
      : state.highlightedStationCode
      ? "Station inspector"
      : "Inspector";
  }
  const bothCollapsed = state.coaCollapsed && state.sidebarCollapsed;
  if (btnExpandVdu) {
    btnExpandVdu.textContent = bothCollapsed ? "Restore" : "Expand";
    btnExpandVdu.classList.toggle("btn-expand-active", bothCollapsed);
  }
  resizeCanvases();
  requestAnimationFrame(resizeCanvases);
}

function ensureWorker() {
  if (state.worker) return state.worker;
  state.worker = new Worker("./sim_worker.js?v=20261227ai", { type: "module" });
  state.worker.onmessage = (event) => handleWorkerMessage(event.data);
  state.worker.onerror = (err) => {
    state.workerBusy = false;
    if (liveStatusBadge) {
      liveStatusBadge.classList.add("is-err");
      liveStatusBadge.textContent = `Worker error: ${err.message || err}`;
    }
    console.error("SimWorker error:", err);
  };
  return state.worker;
}

function requestNextLiveStep() {
  if (
    state.appMode !== "live" ||
    !state.worker ||
    !state.trace ||
    state.workerBusy ||
    state.workerDone
  ) {
    return;
  }
  const maxT = state.trace.meta.total_duration_s || 86400;
  const isSeeking = state.seekTargetT !== null && state.workerSimTime < state.seekTargetT;
  const stepHorizon = isSeeking
    ? Math.min(300, Math.max(30, state.seekTargetT - state.workerSimTime))
    : Math.max(20, state.speed);
  const targetT = isSeeking
    ? Math.min(maxT, state.workerSimTime + stepHorizon)
    : Math.min(maxT, state.workerSimTime + stepHorizon);
  const maxDecisions = isSeeking ? 800 : 250;
  state.workerBusy = true;
  state.worker.postMessage({
    type: "step",
    targetT,
    maxDecisions,
  });
}

function seekToTime(reqT) {
  if (!state.trace) return;
  const maxBar = state.trace.meta.total_duration_s || 86400;
  const clamped = Math.max(0, Math.min(maxBar, reqT));
  if (state.appMode !== "live") {
    state.t = clamped;
    return;
  }
  if (clamped <= state.workerSimTime || state.workerDone) {
    state.seekTargetT = null;
    state.t = Math.min(clamped, state.workerSimTime);
    updateLiveBadge();
    return;
  }
  state.seekTargetT = clamped;
  updateLiveBadge();
  requestNextLiveStep();
}

function startLiveSession(forceReinit = false) {
  const opt = liveNetworkSelect.options[liveNetworkSelect.selectedIndex];
  const networkUrl = opt.value;
  const freightCount = Number(opt.dataset.freight || 80);
  const policy = livePolicySelect.value;
  const scenario = liveScenarioSelect.value;
  const seed = Number(liveSeedInput.value || opt.dataset.seed || 5000);

  const worker = ensureWorker();
  state.playing = false;
  state.workerBusy = true;
  state.workerDone = false;
  state.workerSimTime = 0;
  state.seekTargetT = null;
  state.liveKpis = null;
  state.rolloutVetoes = 0;

  if (!forceReinit && state.currentNetworkUrl === networkUrl && state.trace) {
    if (liveStatusBadge) {
      liveStatusBadge.classList.remove("is-err", "is-warn");
      liveStatusBadge.textContent = `Resetting ${opt.textContent}...`;
    }
    worker.postMessage({ type: "reset", policy, scenario, seed });
  } else {
    state.currentNetworkUrl = networkUrl;
    if (liveStatusBadge) {
      liveStatusBadge.classList.remove("is-err", "is-warn");
      liveStatusBadge.textContent = `Loading WASM + ${opt.textContent}...`;
    }
    worker.postMessage({
      type: "init",
      networkUrl,
      delayProfileUrl: DELAY_PROFILE_URL,
      weightsUrl: WEIGHTS_URL,
      policy,
      scenario,
      freightCount,
      seed,
    });
  }
}

function buildStationsByCorridor(trainsMeta, corrLengths) {
  state.stationsByCorridor.clear();
  state.stationCallsByCode.clear();
  const seen = new Map(); // corr -> Map<code, chainage_m>
  for (const m of trainsMeta || []) {
    const corr = m.corridor || "Chord";
    const maxLen = getMapVal(corrLengths, corr) || state.trace?.meta?.corridor_length_m || 1e9;
    if (!seen.has(corr)) seen.set(corr, new Map());
    const cmap = seen.get(corr);
    for (const st of m.scheduled_stops || []) {
      if (!st.station_code) continue;
      if (!state.stationCallsByCode.has(st.station_code)) {
        state.stationCallsByCode.set(st.station_code, []);
      }
      state.stationCallsByCode.get(st.station_code).push({
        trainId: m.id,
        meta: m,
        schArr: st.sch_arr_s,
        schDep: st.sch_dep_s,
        chainage_m: st.chainage_m,
      });
      if (cmap.has(st.station_code)) continue;
      if (st.chainage_m >= 0 && st.chainage_m <= maxLen + 100) {
        cmap.set(st.station_code, st.chainage_m);
      }
    }
  }
  for (const arr of state.stationCallsByCode.values()) {
    arr.sort((a, b) => a.schArr - b.schArr);
  }
  for (const [corr, cmap] of seen.entries()) {
    const arr = Array.from(cmap.entries())
      .map(([code, chainage_m]) => ({ code, chainage_m }))
      .sort((a, b) => a.chainage_m - b.chainage_m);
    state.stationsByCorridor.set(corr, arr);
  }
}

function populateCorridorSelect(geometry) {
  if (!corridorSelect) return;
  const entries = toEntries(geometry && geometry.corridor_lengths_m).sort((a, b) => b[1] - a[1]);
  corridorSelect.innerHTML = "";
  const allOpt = document.createElement("option");
  allOpt.value = "All";
  allOpt.textContent = "All corridors";
  corridorSelect.appendChild(allOpt);
  for (const [cid, lenM] of entries) {
    const opt = document.createElement("option");
    opt.value = cid;
    opt.textContent = `${corridorDisplayName(cid)} (${(lenM / 1000).toFixed(1)} km)`;
    corridorSelect.appendChild(opt);
  }
  state.selectedCorridor = "All";
  corridorSelect.value = "All";
}

function handleWorkerMessage(msg) {
  if (!msg || !msg.type) return;

  if (msg.type === "ready") {
    const h = msg.header;
    const prevCam = state.viewMode === "map" && state.trace ? captureCurrentMapCamera() : null;
    state.workerBusy = false;
    state.workerDone = false;
    state.workerSimTime = 0;
    state.seekTargetT = null;
    state.liveKpis = h.initial_kpis || null;
    state.rolloutVetoes = 0;
    state.lastTopDelayedT = -1e9;
    state.lastStringlineT = new Array(h.trains_meta.length).fill(-1e9);

    state.trace = {
      meta: h.meta,
      geometry: h.geometry,
      trains_meta: h.trains_meta,
      stringlines: h.trains_meta.map(() => []),
      frames: [],
    };
    if (msg.compareSync && msg.compareSync.stringlines) {
      state.compareTrace = { stringlines: msg.compareSync.stringlines };
      state.comparePwdS = msg.compareSync.pwd_s;
    } else {
      state.compareTrace = null;
      state.comparePwdS = null;
    }
    state.camStartM = 0;
    state.camSpanM = h.meta.corridor_length_m;
    state.eastIndiaOverview = false;
    if (prevCam) {
      startMapCameraGlide(prevCam, 6.5);
    } else {
      state.mapCameraAnim = null;
      state.mapZoom = 1.0;
      state.mapPanX = 0;
      state.mapPanY = 0;
    }
    state.t = 0;

    state.trainMetaById.clear();
    state.stationByCode.clear();
    for (const m of h.trains_meta) state.trainMetaById.set(m.id, m);
    for (const s of h.geometry.stations) state.stationByCode.set(s.code, s);
    buildStationsByCorridor(h.trains_meta, h.geometry.corridor_lengths_m);
    populateCorridorSelect(h.geometry);
    populateStationLocator(h.geometry);

    const corrCount = toEntries(h.geometry.corridor_centerlines).length;
    if (!state.hasInitializedLiveView) {
      state.hasInitializedLiveView = true;
      if (corrCount > 1) {
        setViewMode("map");
      }
    }

    state.speed = 60;
    if (speedSelect) {
      speedSelect.value = "60";
      syncCustomSelect(speedSelect);
    }
    state.playing = true;
    btnPlay.textContent = "Pause";

    populateTopDelayed();
    updateLiveBadge();
    requestNextLiveStep();
  } else if (msg.type === "frames") {
    state.workerBusy = false;
    const p = msg.payload;
    if (!state.trace) return;

    if (p.corridor_updates && p.corridor_updates.length > 0) {
      for (const [tid, corr] of p.corridor_updates) {
        const meta = state.trainMetaById.get(tid);
        if (meta) meta.corridor = corr;
      }
    }

    if (p.frames && p.frames.length > 0) {
      for (const fr of p.frames) {
        state.trace.frames.push(fr);
        for (const tr of fr.trains) {
          const tid = tr[0];
          if (tid < state.lastStringlineT.length && fr.t_s - state.lastStringlineT[tid] >= 60.0) {
            state.trace.stringlines[tid].push([fr.t_s, tr[1], tr[3], tr[4]]);
            state.lastStringlineT[tid] = fr.t_s;
          }
          const meta = state.trainMetaById.get(tid);
          if (meta) {
            meta.final_delay_s = tr[4];
          }
        }
      }
    }

    state.workerSimTime = p.t_s;
    state.workerDone = p.done;
    state.liveKpis = p.kpis;
    state.rolloutVetoes = p.rollout_vetoes;

    if (msg.comparePoints && state.compareTrace) {
      for (const [tid, ts, hm, spd, dly] of msg.comparePoints) {
        if (tid < state.compareTrace.stringlines.length) {
          state.compareTrace.stringlines[tid].push([ts, hm, spd, dly]);
        }
      }
      if (Number.isFinite(msg.comparePwdS)) state.comparePwdS = msg.comparePwdS;
    }

    if (p.done) {
      if (state.seekTargetT !== null) {
        state.t = Math.min(state.seekTargetT, state.workerSimTime);
        state.seekTargetT = null;
      } else {
        state.t = Math.min(state.t, state.workerSimTime);
      }
    } else if (state.seekTargetT !== null) {
      state.t = Math.min(state.seekTargetT, state.workerSimTime);
      if (state.workerSimTime >= state.seekTargetT) {
        state.seekTargetT = null;
        if (state.pendingActionScenario && state.worker) {
          const sc = state.pendingActionScenario;
          state.pendingActionScenario = null;
          state.worker.postMessage({ type: "set_scenario", scenario: sc });
        }
      }
    }

    if (state.seekTargetT === null && (p.t_s - state.lastTopDelayedT >= 300.0 || p.done)) {
      state.lastTopDelayedT = p.t_s;
      populateTopDelayed();
    }
    updateLiveBadge();

    if (state.appMode === "live" && !state.workerDone) {
      if (
        state.seekTargetT !== null ||
        (state.playing && state.workerSimTime < state.t + Math.max(30, state.speed * 1.5))
      ) {
        requestNextLiveStep();
      }
    }
  } else if (msg.type === "compare_sync") {
    if (msg.policy && msg.policy !== "none" && msg.stringlines) {
      state.compareTrace = { stringlines: msg.stringlines };
      state.comparePwdS = msg.pwd_s;
    } else {
      state.compareTrace = null;
      state.comparePwdS = null;
    }
    updateLiveBadge();
  } else if (msg.type === "policy_changed") {
    state.liveToast = `Policy -> ${msg.policy}`;
    state.liveToastUntil = performance.now() + 4000;
    updateLiveBadge();
  } else if (msg.type === "disruption_injected") {
    if (msg.kpis) state.liveKpis = msg.kpis;
    state.liveToast = formatDisruptionText(msg.message);
    state.liveToastUntil = performance.now() + 6000;
    updateLiveBadge();
  } else if (msg.type === "error") {
    state.workerBusy = false;
    if (liveStatusBadge) {
      liveStatusBadge.classList.add("is-err");
      liveStatusBadge.textContent = `Live WASM error: ${msg.message}`;
    }
    console.error("Live WASM worker error:", msg.message);
  }
}

const customSelectMap = new WeakMap();

function positionFixedMenu(anchorEl, menuEl, minW = 140) {
  const r = anchorEl.getBoundingClientRect();
  const maxAllowedW = Math.max(120, window.innerWidth - 16);
  const mw = Math.min(maxAllowedW, Math.max(minW, Math.round(r.width)));
  menuEl.style.minWidth = `${mw}px`;
  const left = Math.max(8, Math.min(window.innerWidth - mw - 8, r.left));
  const spaceBelow = window.innerHeight - r.bottom - 8;
  const estH = Math.min(260, menuEl.scrollHeight || 200);
  if (spaceBelow >= estH || spaceBelow >= 120) {
    menuEl.style.top = `${Math.round(r.bottom + 2)}px`;
    menuEl.style.bottom = "auto";
  } else {
    menuEl.style.top = "auto";
    menuEl.style.bottom = `${Math.round(window.innerHeight - r.top + 2)}px`;
  }
  menuEl.style.left = `${Math.round(left)}px`;
}

function closeAllCustomMenus(exceptMenu = null) {
  document.querySelectorAll(".custom-select-wrap.is-open").forEach((w) => {
    w.classList.remove("is-open");
  });
  if (btnFaultMenu && exceptMenu !== faultMenu) {
    btnFaultMenu.classList.remove("is-open");
    btnFaultMenu.setAttribute("aria-expanded", "false");
  }
  document.querySelectorAll(".custom-menu").forEach((m) => {
    if (m !== exceptMenu) m.classList.add("hidden");
  });
}

function syncCustomSelect(sel) {
  const entry = customSelectMap.get(sel);
  if (!entry) return;
  const { wrap, btnLabel, menu } = entry;
  wrap.classList.toggle("hidden", sel.classList.contains("hidden"));
  const selectedOpt = sel.options[sel.selectedIndex] || sel.options[0];
  btnLabel.textContent = selectedOpt ? selectedOpt.textContent : "";
  menu.innerHTML = "";
  Array.from(sel.options).forEach((opt) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "custom-menu-item" + (opt.value === sel.value ? " is-selected" : "");
    item.textContent = opt.textContent;
    item.title = opt.textContent;
    item.addEventListener("click", (e) => {
      e.stopPropagation();
      const changed = sel.value !== opt.value;
      sel.value = opt.value;
      syncCustomSelect(sel);
      closeAllCustomMenus();
      if (changed) {
        sel.dispatchEvent(new Event("change", { bubbles: true }));
      }
    });
    menu.appendChild(item);
  });
}

function enhanceAllSelects() {
  document.querySelectorAll("select.select").forEach((sel) => {
    if (customSelectMap.has(sel)) return;
    const wrap = document.createElement("div");
    wrap.className = "custom-select-wrap";
    if (sel.classList.contains("hidden")) wrap.classList.add("hidden");

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "custom-select-btn";
    btn.title = sel.title || "";
    const btnLabel = document.createElement("span");
    btnLabel.className = "custom-select-label";
    btn.appendChild(btnLabel);
    btn.insertAdjacentHTML(
      "beforeend",
      '<svg class="custom-select-caret" width="10" height="10" viewBox="0 0 10 10" fill="none" aria-hidden="true"><path d="M2 3.5L5 6.5L8 3.5" stroke="currentColor" stroke-width="1.3" stroke-linecap="square"/></svg>'
    );

    const menu = document.createElement("div");
    menu.className = "custom-menu hidden";
    menu.setAttribute("role", "listbox");
    document.body.appendChild(menu);

    wrap.appendChild(btn);
    sel.parentNode.insertBefore(wrap, sel.nextSibling);
    sel.classList.add("is-enhanced");

    customSelectMap.set(sel, { wrap, btn, btnLabel, menu });
    syncCustomSelect(sel);

    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = menu.classList.contains("hidden");
      closeAllCustomMenus(willOpen ? menu : null);
      if (willOpen) {
        wrap.classList.add("is-open");
        menu.classList.remove("hidden");
        positionFixedMenu(btn, menu, Math.max(120, Math.round(btn.getBoundingClientRect().width)));
      }
    });

    sel.addEventListener("change", () => syncCustomSelect(sel));

    const obs = new MutationObserver(() => syncCustomSelect(sel));
    obs.observe(sel, { childList: true, attributes: true, attributeFilter: ["class"] });
  });

  if (stationDropdown && stationDropdown.parentElement !== document.body) {
    document.body.appendChild(stationDropdown);
  }
  if (faultMenu && faultMenu.parentElement !== document.body) {
    document.body.appendChild(faultMenu);
  }

  document.addEventListener("click", (e) => {
    closeAllCustomMenus();
    if (
      settingsPopover &&
      !settingsPopover.classList.contains("hidden") &&
      !settingsPopover.contains(e.target) &&
      e.target !== btnSettings &&
      !(btnSettings && btnSettings.contains(e.target))
    ) {
      settingsPopover.classList.add("hidden");
      if (btnSettings) {
        btnSettings.classList.remove("is-open");
        btnSettings.setAttribute("aria-expanded", "false");
      }
    }
  });
  window.addEventListener("resize", () => {
    closeAllCustomMenus();
    if (settingsPopover) settingsPopover.classList.add("hidden");
    if (btnSettings) {
      btnSettings.classList.remove("is-open");
      btnSettings.setAttribute("aria-expanded", "false");
    }
  });
}

function filterStations(raw) {
  if (!state.trace || !state.trace.geometry || !state.trace.geometry.stations) return [];
  const stations = state.trace.geometry.stations;
  const q = (raw || "").trim().toLowerCase();
  const fullItem = { code: "full", name: "Full network", isFull: true };
  if (!q) {
    const priorityHubs = [
      "HWH", "SDAH", "KGP", "BWN", "BDC", "DKAE",
      "RHA", "DDJ", "NH", "SRC", "PKU", "MDN",
      "KWAE", "RPH", "BT", "BP", "SHM", "HIJ",
      "KQU", "MSAE", "SKG",
    ];
    const out = [fullItem];
    const added = new Set();
    for (const c of priorityHubs) {
      const s = state.stationByCode.get(c);
      if (s && !added.has(c)) {
        added.add(c);
        out.push(s);
      }
    }
    const rest = [...stations]
      .filter((s) => s.code && !added.has(s.code))
      .sort((a, b) => a.code.localeCompare(b.code));
    for (const s of rest) out.push(s);
    return out;
  }
  const out = [];
  if ("full network".includes(q)) out.push(fullItem);
  const scored = [];
  for (const s of stations) {
    const code = s.code.toLowerCase();
    const name = (s.name || "").toLowerCase();
    let rank = 99;
    if (code === q || name === q) rank = 0;
    else if (code.startsWith(q)) rank = 1;
    else if (name.startsWith(q)) rank = 2;
    else if (code.includes(q) || name.includes(q)) rank = 3;
    if (rank < 99) scored.push({ rank, s });
  }
  scored.sort((a, b) => a.rank - b.rank || a.s.code.localeCompare(b.s.code));
  return out.concat(scored.slice(0, 24).map((x) => x.s));
}

// --- Event Wiring ---
function wireControls() {
  enhanceAllSelects();

function syncNetworkMetaStrip() {
  if (!liveNetworkSelect) return;
  const opt = liveNetworkSelect.options[liveNetworkSelect.selectedIndex];
  if (!opt) return;
  const kmEl = document.getElementById("net-km-val");
  const frtEl = document.getElementById("net-frt-val");
  if (kmEl && opt.dataset.km) kmEl.textContent = opt.dataset.km;
  if (frtEl && opt.dataset.freight) frtEl.textContent = opt.dataset.freight;
}

  if (liveNetworkSelect) {
    syncNetworkMetaStrip();
    liveNetworkSelect.addEventListener("change", () => {
      syncNetworkMetaStrip();
      const opt = liveNetworkSelect.options[liveNetworkSelect.selectedIndex];
      if (opt && opt.dataset.seed && liveSeedInput) {
        liveSeedInput.value = opt.dataset.seed;
      }
      if (state.appMode === "live") {
        startLiveSession(true);
      }
    });
  }

  if (livePolicySelect) {
    livePolicySelect.addEventListener("change", () => {
      if (state.appMode === "live" && state.worker && state.trace) {
        state.worker.postMessage({ type: "set_policy", policy: livePolicySelect.value });
      }
    });
  }

function pickActionStation() {
  if (!state.trace) return null;
  const { faults } = parseActiveFaults();
  if (faults.length > 0) {
    const f = faults[0];
    if (f.stationCode && state.stationByCode.has(f.stationCode)) {
      return f.stationCode;
    }
    const corrSts = state.stationsByCorridor.get(f.corridor) || [];
    const clen = getMapVal(state.trace.geometry.corridor_lengths_m, f.corridor) || 0;
    if (corrSts.length > 0 && clen > 0) {
      const targetM = clen * 0.5;
      let best = corrSts[0];
      let bestDist = Math.abs(best.chainage_m - targetM);
      for (const s of corrSts) {
        const d = Math.abs(s.chainage_m - targetM);
        if (d < bestDist) {
          best = s;
          bestDist = d;
        }
      }
      if (best && state.stationByCode.has(best.code)) return best.code;
    }
  }
  // Fallback for Normal / Winter Fog: pick the busiest active junction in this network
  const hotspots = ["DKAE", "DDJ", "PKU", "BDC", "NH", "KGP", "RHA", "BWN", "HWH", "SDAH"];
  for (const code of hotspots) {
    if (state.stationByCode.has(code)) return code;
  }
  const all = state.trace.geometry.stations || [];
  return all.length > 0 ? all[Math.floor(all.length / 2)].code : null;
}

function jumpToAction() {
  if (!state.trace || !state.worker) return;
  const scen = liveScenarioSelect ? liveScenarioSelect.value : "normal";
  const stCode = pickActionStation();
  if (stCode) {
    jumpToStation(stCode);
    if (stationSearchInput) {
      const st = state.stationByCode.get(stCode);
      stationSearchInput.value = st && st.name ? `${st.code} · ${st.name}` : stCode;
    }
  }
  const peakT = 25200; // 07:00:00 morning rush
  if (state.t < peakT) {
    if (scen !== "normal" && scen !== "winter_fog") {
      state.pendingActionScenario = scen;
    } else {
      state.pendingActionScenario = null;
    }
    state.liveToast = `Jumping to 07:00 rush${stCode ? " at " + stCode : ""}...`;
    state.liveToastUntil = performance.now() + 5000;
    seekToTime(peakT);
  } else {
    state.liveToast = stCode ? `Focused on active zone (${stCode})` : "Focused on active traffic";
    state.liveToastUntil = performance.now() + 4000;
    updateLiveBadge();
  }
}

  if (btnJumpAction) {
    btnJumpAction.addEventListener("click", jumpToAction);
  }

  if (liveScenarioSelect) {
    liveScenarioSelect.addEventListener("change", () => {
      if (state.worker && state.trace) {
        state.worker.postMessage({
          type: "set_scenario",
          scenario: liveScenarioSelect.value,
        });
      }
    });
  }

  if (btnLiveReset) {
    btnLiveReset.addEventListener("click", () => {
      if (state.appMode === "live") {
        startLiveSession(false);
      }
    });
  }

  const injectFromUi = (kind, durationS) => {
    if (state.appMode !== "live" || !state.worker || !state.trace) return;
    if (kind !== "winter_fog" && !state.highlightedStationCode) {
      state.vduPrompt = "Select a station first (click on map/schematic or Find station) to inject a fault";
      state.vduPromptUntil = performance.now() + 5000;
      return;
    }
    state.vduPrompt = "";
    const corridorHint =
      kind === "winter_fog" ? "" : `station:${state.highlightedStationCode}`;
    state.worker.postMessage({
      type: "inject_disruption",
      kind,
      corridorHint,
      durationS,
    });
  };
  if (btnFaultMenu && faultMenu) {
    btnFaultMenu.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = faultMenu.classList.contains("hidden");
      closeAllCustomMenus(willOpen ? faultMenu : null);
      if (willOpen) {
        btnFaultMenu.classList.add("is-open");
        btnFaultMenu.setAttribute("aria-expanded", "true");
        faultMenu.classList.remove("hidden");
        positionFixedMenu(btnFaultMenu, faultMenu, 176);
      }
    });
  }

  if (btnInjChordOutage) {
    btnInjChordOutage.addEventListener("click", () => {
      closeAllCustomMenus();
      injectFromUi("chord_outage", 10800);
    });
  }
  if (btnInjChordTsr) {
    btnInjChordTsr.addEventListener("click", () => {
      closeAllCustomMenus();
      injectFromUi("chord_tsr", 14400);
    });
  }
  if (btnInjFog) {
    btnInjFog.addEventListener("click", () => {
      closeAllCustomMenus();
      injectFromUi("winter_fog", 14400);
    });
  }
  if (btnClearFaults) {
    btnClearFaults.addEventListener("click", () => {
      closeAllCustomMenus();
      if (!state.worker || !state.trace) return;
      state.worker.postMessage({ type: "clear_disruptions" });
    });
  }

  btnPlay.addEventListener("click", () => {
    state.playing = !state.playing;
    btnPlay.textContent = state.playing ? "Pause" : "Play";
    if (state.playing && state.appMode === "live") {
      requestNextLiveStep();
    }
  });

  speedSelect.addEventListener("change", () => {
    state.speed = Number(speedSelect.value);
  });

  btnViewMode.addEventListener("click", () => {
    setViewMode(state.viewMode === "schematic" ? "map" : "schematic");
  });

  if (btnBasemapMode) {
    syncBasemapButton();
    btnBasemapMode.addEventListener("click", () => {
      const idx = BASEMAP_ORDER.indexOf(state.basemapMode);
      state.basemapMode = BASEMAP_ORDER[(idx + 1) % BASEMAP_ORDER.length];
      syncBasemapButton();
      syncMapLibreBasemapStyle();
    });
  }

  if (indiaInsetEl) {
    const toggleOverview = () => {
      const prevCam = captureCurrentMapCamera();
      state.eastIndiaOverview = !state.eastIndiaOverview;
      if (state.followTrain) {
        state.followTrain = false;
        if (chkFollow) chkFollow.checked = false;
      }
      startMapCameraGlide(prevCam, 7.0);
    };
    indiaInsetEl.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleOverview();
    });
    indiaInsetEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleOverview();
      }
    });
  }

  if (btnExpandVdu) {
    btnExpandVdu.addEventListener("click", () => {
      const collapse = !(state.coaCollapsed && state.sidebarCollapsed);
      state.coaCollapsed = collapse;
      state.sidebarCollapsed = collapse;
      syncPanelCollapse();
    });
  }

  if (btnSettings && settingsPopover) {
    settingsPopover.addEventListener("click", (e) => e.stopPropagation());
    btnSettings.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = settingsPopover.classList.contains("hidden");
      closeAllCustomMenus();
      settingsPopover.classList.toggle("hidden", !willOpen);
      btnSettings.classList.toggle("is-open", willOpen);
      btnSettings.setAttribute("aria-expanded", String(willOpen));
      if (willOpen) {
        const r = btnSettings.getBoundingClientRect();
        const pw = Math.min(344, window.innerWidth - 16);
        const left = Math.max(8, Math.min(window.innerWidth - pw - 8, r.right - pw));
        const ph = settingsPopover.offsetHeight || 260;
        const maxTop = Math.max(8, window.innerHeight - ph - 8);
        const top = Math.min(maxTop, r.bottom + 4);
        settingsPopover.style.left = `${Math.round(left)}px`;
        settingsPopover.style.top = `${Math.round(top)}px`;
      }
    });
  }

  if (btnGuide && guideModal) {
    const closeGuide = () => guideModal.classList.add("hidden");
    btnGuide.addEventListener("click", () => {
      guideModal.classList.remove("hidden");
    });
    if (btnGuideClose) btnGuideClose.addEventListener("click", closeGuide);
    guideModal.addEventListener("click", (e) => {
      if (e.target === guideModal) closeGuide();
    });
  }

  if (btnToggleCoa) {
    btnToggleCoa.addEventListener("click", () => {
      state.coaCollapsed = !state.coaCollapsed;
      syncPanelCollapse();
    });
  }

  if (btnToggleSidebar) {
    btnToggleSidebar.addEventListener("click", () => {
      state.sidebarCollapsed = !state.sidebarCollapsed;
      syncPanelCollapse();
    });
  }

  // Interactive panel resize splitters (horizontal VDU/COA + vertical Left/Sidebar)
  if (splitterH && vduPanelEl && coaPanelEl && leftColEl) {
    let resizingH = false;
    splitterH.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      resizingH = true;
      splitterH.classList.add("is-dragging");
      document.body.style.cursor = "row-resize";
      if (state.coaCollapsed) {
        state.coaCollapsed = false;
        syncPanelCollapse();
      }
    });
    window.addEventListener("pointermove", (e) => {
      if (!resizingH) return;
      const rect = leftColEl.getBoundingClientRect();
      const splitterSize = splitterH.getBoundingClientRect().height || 10;
      const avail = Math.max(240, rect.height - splitterSize);
      const minVdu = window.innerWidth <= 1024 ? 140 : 120;
      const minCoa = window.innerWidth <= 1024 ? 100 : 120;
      const vduH = Math.max(minVdu, Math.min(avail - minCoa, e.clientY - rect.top));
      const vduRatio = Math.max(0.15, Math.min(0.85, vduH / avail));
      const coaRatio = 1 - vduRatio;
      state.customVduFlex = `${vduRatio.toFixed(4)} 1 0%`;
      vduPanelEl.style.flex = state.customVduFlex;
      coaPanelEl.style.flex = `${coaRatio.toFixed(4)} 1 0%`;
      resizeCanvases();
    });
    const endH = () => {
      if (!resizingH) return;
      resizingH = false;
      splitterH.classList.remove("is-dragging");
      document.body.style.cursor = "";
      resizeCanvases();
    };
    window.addEventListener("pointerup", endH);
    window.addEventListener("pointercancel", endH);
  }

  if (splitterV && sidebarPanelEl && workspaceEl) {
    let resizingV = false;
    splitterV.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      resizingV = true;
      splitterV.classList.add("is-dragging");
      document.body.style.cursor = window.innerWidth <= 1024 ? "row-resize" : "col-resize";
      if (state.sidebarCollapsed) {
        state.sidebarCollapsed = false;
        syncPanelCollapse();
      }
    });
    window.addEventListener("pointermove", (e) => {
      if (!resizingV) return;
      const rect = workspaceEl.getBoundingClientRect();
      if (window.innerWidth <= 1024) {
        const padVert = 16;
        const splitterVSize = splitterV.getBoundingClientRect().height || 10;
        const leftMinH = state.coaCollapsed ? 186 : 250;
        const minH = 110;
        const maxH = Math.max(minH, Math.floor(rect.height - padVert - splitterVSize - leftMinH));
        const newH = Math.max(minH, Math.min(maxH, rect.bottom - 8 - e.clientY));
        sidebarPanelEl.style.flex = `0 0 ${Math.round(newH)}px`;
      } else {
        const padRight = 10;
        const minW = 200;
        const maxW = Math.max(minW, Math.min(540, Math.floor(rect.width * 0.5)));
        const newW = Math.max(minW, Math.min(maxW, rect.right - padRight - e.clientX));
        sidebarPanelEl.style.width = `${Math.round(newW)}px`;
      }
      resizeCanvases();
    });
    const endV = () => {
      if (!resizingV) return;
      resizingV = false;
      splitterV.classList.remove("is-dragging");
      document.body.style.cursor = "";
      resizeCanvases();
    };
    window.addEventListener("pointerup", endV);
    window.addEventListener("pointercancel", endV);
  }

  if (splitterSidebar && sidebarPanelEl && topDelayedList) {
    let resizingSb = false;
    splitterSidebar.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      resizingSb = true;
      splitterSidebar.classList.add("is-dragging");
      document.body.style.cursor = "row-resize";
    });
    window.addEventListener("pointermove", (e) => {
      if (!resizingSb) return;
      const rect = sidebarPanelEl.getBoundingClientRect();
      const subHeaderH = 38;
      const minListH = 76;
      const maxListH = Math.max(minListH, rect.height - 150);
      const newH = Math.max(minListH, Math.min(maxListH, rect.bottom - e.clientY - subHeaderH));
      topDelayedList.style.height = `${Math.round(newH)}px`;
    });
    const endSb = () => {
      if (!resizingSb) return;
      resizingSb = false;
      splitterSidebar.classList.remove("is-dragging");
      document.body.style.cursor = "";
    };
    window.addEventListener("pointerup", endSb);
    window.addEventListener("pointercancel", endSb);
  }

  chkEoa.addEventListener("change", () => {
    state.showEoa = chkEoa.checked;
  });

  chkGtfs.addEventListener("change", () => {
    state.showGtfs = chkGtfs.checked;
  });

  if (comparePolicySelect) {
    comparePolicySelect.addEventListener("change", () => {
      state.comparePolicy = comparePolicySelect.value;
      if (state.worker && state.trace) {
        state.worker.postMessage({
          type: "set_compare_policy",
          policy: state.comparePolicy,
        });
      }
    });
  }

  if (btnSwapPolicy && livePolicySelect && comparePolicySelect) {
    btnSwapPolicy.addEventListener("click", () => {
      const activePol = livePolicySelect.value;
      let cmpPol = comparePolicySelect.value;
      if (cmpPol === "none") {
        cmpPol = activePol === "fcfs" ? "gnn_fast" : "fcfs";
        comparePolicySelect.value = cmpPol;
        syncCustomSelect(comparePolicySelect);
        state.comparePolicy = cmpPol;
        if (state.worker && state.trace) {
          state.worker.postMessage({ type: "set_compare_policy", policy: cmpPol });
        }
        return;
      }
      livePolicySelect.value = cmpPol;
      comparePolicySelect.value = activePol;
      syncCustomSelect(livePolicySelect);
      syncCustomSelect(comparePolicySelect);
      state.comparePolicy = activePol;
      if (state.worker && state.trace) {
        state.worker.postMessage({ type: "set_policy", policy: cmpPol });
        state.worker.postMessage({ type: "set_compare_policy", policy: activePol });
      }
    });
  }

  if (corridorSelect) {
    corridorSelect.addEventListener("change", () => {
      state.selectedCorridor = corridorSelect.value;
      if (state.trace) {
        const clen =
          state.selectedCorridor !== "All"
            ? getMapVal(state.trace.geometry.corridor_lengths_m, state.selectedCorridor)
            : state.trace.meta.corridor_length_m;
        if (clen) {
          state.camStartM = 0;
          state.camSpanM = clen;
          state.schematicPanY = 0;
        }
      }
    });
  }

  chkFollow.addEventListener("change", () => {
    state.followTrain = chkFollow.checked;
    if (state.followTrain && state.selectedTrainId === null) {
      state.vduPrompt = "Follow only works with a train selected. Click any train first";
      state.vduPromptUntil = performance.now() + 5000;
    }
  });

  if (stationSearchInput && stationDropdown) {
    let activeIdx = -1;
    let currentMatches = [];

    const selectStationItem = (st) => {
      if (!st) return;
      if (st.isFull || st.code === "full") {
        stationSearchInput.value = "";
        jumpToStation("full");
      } else {
        stationSearchInput.value = st.name ? `${st.code} · ${st.name}` : st.code;
        jumpToStation(st.code);
      }
      stationDropdown.classList.add("hidden");
      stationSearchInput.blur();
    };

    const renderStationMenu = (forceShowAll = false) => {
      currentMatches = filterStations(forceShowAll ? "" : stationSearchInput.value);
      activeIdx = currentMatches.length > 0 ? 0 : -1;
      stationDropdown.innerHTML = "";
      if (currentMatches.length === 0) {
        stationDropdown.classList.add("hidden");
        return;
      }
      currentMatches.forEach((st, idx) => {
        const item = document.createElement("button");
        item.type = "button";
        const isSel = st.isFull
          ? state.highlightedStationCode === null
          : st.code === state.highlightedStationCode;
        item.className =
          "custom-menu-item" +
          (idx === activeIdx ? " is-active" : "") +
          (isSel ? " is-selected" : "");
        item.innerHTML = st.isFull
          ? `<span class="station-menu-code">FULL</span><span class="station-menu-name">Full network</span>`
          : `<span class="station-menu-code">${st.code}</span><span class="station-menu-name">${st.name || ""}</span>`;
        item.addEventListener("mousedown", (e) => {
          e.preventDefault();
          selectStationItem(st);
        });
        stationDropdown.appendChild(item);
      });
      closeAllCustomMenus(stationDropdown);
      stationDropdown.classList.remove("hidden");
      positionFixedMenu(stationSearchInput, stationDropdown, 248);
    };

    const updateActive = () => {
      const items = stationDropdown.querySelectorAll(".custom-menu-item");
      items.forEach((el, i) => el.classList.toggle("is-active", i === activeIdx));
      if (activeIdx >= 0 && items[activeIdx]) {
        items[activeIdx].scrollIntoView({ block: "nearest" });
      }
    };

    stationSearchInput.addEventListener("focus", () => {
      stationSearchInput.select();
      renderStationMenu(true);
    });
    stationSearchInput.addEventListener("input", () => renderStationMenu(false));
    stationSearchInput.addEventListener("click", (e) => {
      e.stopPropagation();
      renderStationMenu(true);
    });
    if (btnStationToggle) {
      btnStationToggle.addEventListener("click", (e) => {
        e.stopPropagation();
        const isOpen = !stationDropdown.classList.contains("hidden");
        if (isOpen) {
          stationDropdown.classList.add("hidden");
        } else {
          stationSearchInput.focus();
          renderStationMenu(true);
        }
      });
    }
    stationSearchInput.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (currentMatches.length > 0) {
          activeIdx = (activeIdx + 1) % currentMatches.length;
          updateActive();
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (currentMatches.length > 0) {
          activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
          updateActive();
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        const pick =
          (activeIdx >= 0 && currentMatches[activeIdx]) ||
          resolveStationQuery(stationSearchInput.value);
        if (pick) selectStationItem(pick);
        else {
          stationDropdown.classList.add("hidden");
          stationSearchInput.blur();
        }
      } else if (e.key === "Escape") {
        stationDropdown.classList.add("hidden");
        stationSearchInput.blur();
      }
    });
  }

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (guideModal && !guideModal.classList.contains("hidden")) {
        e.preventDefault();
        guideModal.classList.add("hidden");
        return;
      }
      if (settingsPopover && !settingsPopover.classList.contains("hidden")) {
        e.preventDefault();
        settingsPopover.classList.add("hidden");
        if (btnSettings) {
          btnSettings.classList.remove("is-open");
          btnSettings.setAttribute("aria-expanded", "false");
        }
        return;
      }
    }
    const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (e.code === "Space") {
      e.preventDefault();
      btnPlay.click();
    } else if (e.code === "KeyF" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      if (btnExpandVdu) btnExpandVdu.click();
    }
  });

  // VDU zoom + drag pan + hover/click train selection
  const zoomVdu = (zoomMult, anchorX, anchorY) => {
    if (!state.trace) return;
    const rect = vduCanvas.getBoundingClientRect();
    const ax = anchorX ?? rect.width * 0.5;
    const ay = anchorY ?? rect.height * 0.5;
    if (state.viewMode === "schematic") {
      const padL = 44;
      const plotW = Math.max(10, rect.width - padL - 24);
      const frac = Math.max(0, Math.min(1, (ax - padL) / plotW));
      const anchorM = state.camStartM + frac * state.camSpanM;
      const len = maxCorridorLengthM();
      const newSpan = Math.max(1200, Math.min(len, state.camSpanM / zoomMult));
      state.camSpanM = newSpan;
      state.camStartM = Math.max(0, Math.min(len - newSpan, anchorM - frac * newSpan));
    } else {
      state.mapCameraAnim = null;
      const oldZoom = state.mapZoom;
      const newZoom = Math.max(0.7, Math.min(18, oldZoom * zoomMult));
      const ratio = newZoom / oldZoom;
      const dx = ax - (rect.width * 0.5 + state.mapPanX);
      const dy = ay - (rect.height * 0.5 + state.mapPanY);
      state.mapPanX -= dx * (ratio - 1);
      state.mapPanY -= dy * (ratio - 1);
      state.mapZoom = newZoom;
    }
  };

  const btnZoomIn = document.getElementById("btn-zoom-in");
  const btnZoomOut = document.getElementById("btn-zoom-out");
  const btnZoomReset = document.getElementById("btn-zoom-reset");
  if (btnZoomIn) btnZoomIn.addEventListener("click", () => zoomVdu(1.25));
  if (btnZoomOut) btnZoomOut.addEventListener("click", () => zoomVdu(0.8));
  if (btnZoomReset) btnZoomReset.addEventListener("click", () => jumpToStation("full"));

  vduCanvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (!state.trace) return;
      const rect = vduCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      // Normalize delta to pixels
      const scaleMode = e.deltaMode === 1 ? 24 : e.deltaMode === 2 ? 240 : 1;
      const dx = e.deltaX * scaleMode;
      const dy = e.deltaY * scaleMode;

      // Touchpad pinch-to-zoom (ctrlKey=true) -> smooth proportional zoom
      if (e.ctrlKey) {
        const clamped = Math.max(-60, Math.min(60, dy));
        zoomVdu(Math.exp(-clamped * 0.006), mx, my);
        return;
      }

      // Two-finger touchpad scroll (pixel mode with horizontal delta or small smooth vertical delta) -> pan!
      const isTouchpadPan =
        e.deltaMode === 0 && (Math.abs(dx) > 0 || Math.abs(dy) < 48);
      if (isTouchpadPan) {
        if ((Math.abs(dx) > 1 || Math.abs(dy) > 1) && state.followTrain) {
          state.followTrain = false;
          if (chkFollow) chkFollow.checked = false;
        }
        if (state.viewMode === "schematic") {
          const plotW = Math.max(10, rect.width - 168);
          const dm = (dx / plotW) * state.camSpanM;
          const len = maxCorridorLengthM();
          state.camStartM = Math.max(0, Math.min(len - state.camSpanM, state.camStartM + dm));
          if (state.schematicMaxPanY > 0) {
            state.schematicPanY = Math.max(
              0,
              Math.min(state.schematicMaxPanY, state.schematicPanY + dy)
            );
          }
        } else {
          state.mapPanX -= dx;
          state.mapPanY -= dy;
        }
        return;
      }

      // Discrete mouse wheel notch -> gentle cursor-centered zoom
      const clamped = Math.max(-120, Math.min(120, dy));
      zoomVdu(Math.exp(-clamped * 0.0016), mx, my);
    },
    { passive: false }
  );

  vduCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const rect = vduCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const isMultiSchem =
      state.viewMode === "schematic" &&
      state.trace &&
      toEntries(state.trace.geometry?.corridor_lengths_m).length > 1;
    if (isMultiSchem && Math.abs(mx - (state.corridorBoxW - 6)) <= 5) {
      state.draggingCorrBoxEdge = true;
      state.dragMovedPx = 999; // suppress synthetic click on pointerup after resizing
      document.body.style.cursor = "col-resize";
      if (vduCanvas.setPointerCapture) {
        try {
          vduCanvas.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
      }
      return;
    }
    state.draggingVdu = true;
    state.dragLastX = e.clientX;
    state.dragLastY = e.clientY;
    state.dragMovedPx = 0;
    vduCanvas.classList.add("is-panning");
    if (vduCanvas.setPointerCapture) {
      try {
        vduCanvas.setPointerCapture(e.pointerId);
      } catch {
        // ignore if synthetic pointer event
      }
    }
  });

  const endVduDrag = (e) => {
    if (state.draggingCorrBoxEdge) {
      state.draggingCorrBoxEdge = false;
      document.body.style.cursor = "";
    }
    if (!state.draggingVdu) return;
    state.draggingVdu = false;
    vduCanvas.classList.remove("is-panning");
    if (e && vduCanvas.releasePointerCapture && vduCanvas.hasPointerCapture?.(e.pointerId)) {
      try {
        vduCanvas.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
    }
  };
  window.addEventListener("pointerup", endVduDrag);
  vduCanvas.addEventListener("pointercancel", endVduDrag);
  window.addEventListener("mouseup", () => {
    state.draggingCorrBoxEdge = false;
    state.draggingVdu = false;
    state.draggingCoa = false;
    document.body.style.cursor = "";
    vduCanvas.classList.remove("is-panning");
  });

  window.addEventListener("pointermove", (e) => {
    if (state.draggingCorrBoxEdge) {
      const rect = vduCanvas.getBoundingClientRect();
      const maxBoxW = Math.min(360, Math.floor(rect.width * 0.45));
      state.corridorBoxW = Math.max(108, Math.min(maxBoxW, Math.round(e.clientX - rect.left + 6)));
      return;
    }
    if (!state.draggingVdu || !state.trace) return;
    const rect = vduCanvas.getBoundingClientRect();
    const dx = e.clientX - state.dragLastX;
    const dy = e.clientY - state.dragLastY;
    state.dragLastX = e.clientX;
    state.dragLastY = e.clientY;
    state.dragMovedPx += Math.hypot(dx, dy);
    if (state.dragMovedPx > 4 && state.followTrain) {
      state.followTrain = false;
      if (chkFollow) chkFollow.checked = false;
    }
    if (state.viewMode === "schematic") {
      const plotW = Math.max(10, rect.width - state.corridorBoxW - 20);
      const dm = -(dx / plotW) * state.camSpanM;
      const len = maxCorridorLengthM();
      const maxStart = Math.max(0, len - state.camSpanM);
      state.camStartM = Math.max(0, Math.min(maxStart, state.camStartM + dm));
      if (state.schematicMaxPanY > 0) {
        state.schematicPanY = Math.max(
          0,
          Math.min(state.schematicMaxPanY, state.schematicPanY - dy)
        );
      }
    } else {
      state.mapCameraAnim = null;
      state.mapPanX += dx;
      state.mapPanY += dy;
    }
  });

  vduCanvas.addEventListener("pointermove", (e) => {
    if (state.draggingVdu || state.draggingCorrBoxEdge) return;
    const rect = vduCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // Check resize handle along right edge of left corridor name boxes in EI schematic
    const isMultiSchem =
      state.viewMode === "schematic" &&
      state.trace &&
      toEntries(state.trace.geometry?.corridor_lengths_m).length > 1;
    if (isMultiSchem && Math.abs(mx - (state.corridorBoxW - 6)) <= 5) {
      state.hoveringCorrBoxEdge = true;
      state.hoveredCorridorBoxKey = null;
      state.hoveredTrainId = null;
      vduCanvas.style.cursor = "col-resize";
      tooltipEl.classList.add("hidden");
      return;
    }
    state.hoveringCorrBoxEdge = false;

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
      state.hoveredGhostUrl = null;
      state.hoveredCorridorBoxKey = null;
      vduCanvas.style.cursor = "pointer";
      const meta = state.trainMetaById.get(found.id);
      tooltipEl.classList.remove("hidden");
      tooltipEl.style.left = `${Math.min(rect.width - 180, mx + 12)}px`;
      tooltipEl.style.top = `${Math.max(8, my - 38)}px`;
      tooltipEl.textContent = `${formatTrainNo(meta.train_no)} ${meta.name}\n${found.row[3].toFixed(1)} km/h | ${formatDelay(found.row[4])}`;
    } else {
      state.hoveredTrainId = null;
      let foundSt = null;
      for (const rs of state.renderedStations) {
        if (Math.hypot(mx - rs.x, my - rs.y) <= rs.r) {
          foundSt = rs;
          break;
        }
      }
      if (foundSt) {
        state.hoveredGhostUrl = null;
        state.hoveredCorridorBoxKey = null;
        vduCanvas.style.cursor = "pointer";
        const st = state.stationByCode.get(foundSt.code);
        tooltipEl.classList.remove("hidden");
        tooltipEl.style.left = `${Math.min(rect.width - 180, mx + 12)}px`;
        tooltipEl.style.top = `${Math.max(8, my - 34)}px`;
        tooltipEl.textContent = `${foundSt.code}${st && st.name ? " · " + st.name : ""}\nClick to inspect station`;
      } else if (state.viewMode === "schematic") {
        state.hoveredGhostUrl = null;
        let foundBox = null;
        for (const cb of state.renderedCorridorBoxes) {
          if (mx >= cb.x1 && mx <= cb.x2 && my >= cb.y1 && my <= cb.y2) {
            foundBox = cb;
            break;
          }
        }
        if (foundBox) {
          state.hoveredCorridorBoxKey = foundBox.corrId;
          vduCanvas.style.cursor = "pointer";
          tooltipEl.classList.remove("hidden");
          tooltipEl.style.left = `${Math.min(rect.width - 190, mx + 12)}px`;
          tooltipEl.style.top = `${Math.max(8, my - 30)}px`;
          tooltipEl.textContent = foundBox.isBack
            ? "Return to all corridors"
            : `${corridorDisplayName(foundBox.corrId)}\nClick to focus corridor`;
        } else {
          state.hoveredCorridorBoxKey = null;
          vduCanvas.style.cursor = "";
          tooltipEl.classList.add("hidden");
        }
      } else {
        state.hoveredCorridorBoxKey = null;
        const ghost = hitTestGhostDivision(mx, my);
        if (ghost) {
          state.hoveredGhostUrl = ghost.url;
          vduCanvas.style.cursor = "pointer";
          tooltipEl.classList.remove("hidden");
          tooltipEl.style.left = `${Math.min(rect.width - 190, mx + 12)}px`;
          tooltipEl.style.top = `${Math.max(8, my - 34)}px`;
          tooltipEl.textContent = `${ghost.name}\nClick to switch division`;
        } else {
          state.hoveredGhostUrl = null;
          vduCanvas.style.cursor = "";
          tooltipEl.classList.add("hidden");
        }
      }
    }
  });

  vduCanvas.addEventListener("pointerleave", () => {
    state.hoveredTrainId = null;
    state.hoveredGhostUrl = null;
    state.hoveredCorridorBoxKey = null;
    state.hoveringCorrBoxEdge = false;
    vduCanvas.style.cursor = "";
    tooltipEl.classList.add("hidden");
  });

  vduCanvas.addEventListener("click", (e) => {
    if (state.dragMovedPx > 5) return;
    const rect = vduCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    for (const rt of state.renderedTrains) {
      if (mx >= rt.x1 - 4 && mx <= rt.x2 + 4 && Math.abs(my - rt.y) <= rt.h / 2 + 3) {
        state.selectedTrainId = rt.id;
        return;
      }
    }
    for (const rs of state.renderedStations) {
      if (Math.hypot(mx - rs.x, my - rs.y) <= rs.r + 2) {
        state.highlightedStationCode = rs.code;
        state.selectedTrainId = null;
        state.lastStationInspCode = null;
        if (stationSearchInput) {
          const st = state.stationByCode.get(rs.code);
          stationSearchInput.value = st && st.name ? `${st.code} · ${st.name}` : rs.code;
        }
        return;
      }
    }
    if (state.viewMode === "map") {
      const ghost = hitTestGhostDivision(mx, my);
      if (ghost && liveNetworkSelect) {
        state.hoveredGhostUrl = null;
        liveNetworkSelect.value = ghost.url;
        syncCustomSelect(liveNetworkSelect);
        liveNetworkSelect.dispatchEvent(new Event("change", { bubbles: true }));
        return;
      }
    }
    if (state.viewMode === "schematic") {
      for (const cb of state.renderedCorridorBoxes) {
        if (mx >= cb.x1 && mx <= cb.x2 && my >= cb.y1 && my <= cb.y2) {
          state.selectedCorridor = cb.corrId;
          if (corridorSelect) {
            corridorSelect.value = cb.corrId;
            syncCustomSelect(corridorSelect);
          }
          const clen =
            cb.corrId === "All"
              ? state.trace.meta.corridor_length_m
              : cb.corrLenM || getMapVal(state.trace.geometry.corridor_lengths_m, cb.corrId);
          if (clen) {
            state.camStartM = 0;
            state.camSpanM = clen;
            state.schematicPanY = 0;
          }
          return;
        }
      }
    }
  });

  // COA Stringline seek & click-to-select trajectory
  const seekFromCoa = (e, allowSelectTrain) => {
    const rect = coaCanvas.getBoundingClientRect();
    const padL = 56;
    const padR = 16;
    const padT = 12;
    const padB = 24;
    const plotW = Math.max(10, rect.width - padL - padR);
    const plotH = Math.max(10, rect.height - padT - padB);
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const frac = Math.max(0, Math.min(1, (mx - padL) / plotW));
    seekToTime(frac * 86400);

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
    if (!state.coaSeekHintDismissed) {
      state.coaSeekHintDismissed = true;
      const hintEl = document.getElementById("coa-seek-hint");
      if (hintEl) hintEl.classList.add("hidden");
    }
    state.draggingCoa = true;
    seekFromCoa(e, true);
  });

  coaCanvas.addEventListener("mousemove", (e) => {
    if (state.draggingCoa) seekFromCoa(e, false);
  });

  const appRootEl = document.getElementById("app");
  const mobileTabBtns = Array.from(document.querySelectorAll(".mobile-tab-btn"));
  const mobileInspectorDot = document.getElementById("mobile-inspector-dot");

  function setMobileTab(tab) {
    if (!appRootEl) return;
    appRootEl.setAttribute("data-mobile-tab", tab);
    for (const btn of mobileTabBtns) {
      const active = btn.dataset.tab === tab;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    if (tab === "inspector" && mobileInspectorDot) {
      mobileInspectorDot.classList.add("hidden");
    }
    resizeCanvases();
    requestAnimationFrame(() => {
      resizeCanvases();
      if (state.maplibreMap && state.maplibreReady) {
        state.maplibreMap.resize();
      }
    });
  }

  for (const btn of mobileTabBtns) {
    btn.addEventListener("click", () => {
      if (btn.dataset.tab) setMobileTab(btn.dataset.tab);
    });
  }

  let lastLayoutTier = null;
  function syncResponsiveLayout() {
    const tier = window.innerWidth <= 768 ? "mobile" : window.innerWidth <= 1024 ? "tablet" : "desktop";
    if (tier !== lastLayoutTier) {
      if (sidebarPanelEl) {
        if (tier !== "desktop") sidebarPanelEl.style.width = "";
        if (tier !== "tablet") sidebarPanelEl.style.flex = "";
      }
      if (tier === "mobile") {
        if (vduPanelEl) vduPanelEl.style.flex = "";
        if (coaPanelEl) coaPanelEl.style.flex = "";
      }
      if (tier !== "desktop" && topDelayedList) {
        topDelayedList.style.height = "";
      }
      lastLayoutTier = tier;
    }
    if (mobileInspectorDot && appRootEl) {
      const hasSelection = state.selectedTrainId !== null || Boolean(state.highlightedStationCode);
      const onInspector = appRootEl.getAttribute("data-mobile-tab") === "inspector";
      mobileInspectorDot.classList.toggle("hidden", !hasSelection || onInspector);
    }
    syncPanelCollapse();
  }

  window.addEventListener("resize", syncResponsiveLayout);
  syncResponsiveLayout();
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => resizeCanvases());
    if (vduCanvas.parentElement) ro.observe(vduCanvas.parentElement);
    if (coaCanvas.parentElement) ro.observe(coaCanvas.parentElement);
  }
}

// --- Main 60 FPS Render Loop ---
function renderLoop(ts) {
  if (state.lastTimestamp === 0) state.lastTimestamp = ts;
  const dtReal = Math.min(0.1, (ts - state.lastTimestamp) / 1000);
  state.lastTimestamp = ts;
  if ((window.devicePixelRatio || 1) !== state.lastDpr) {
    resizeCanvases();
  }

  if (state.playing && state.trace) {
    if (state.appMode === "live") {
      const nextT = state.t + dtReal * state.speed;
      if (state.workerSimTime > 0) {
        state.t = Math.min(nextT, state.workerSimTime);
      }
      if (!state.workerBusy && !state.workerDone && state.workerSimTime < state.t + Math.max(30, state.speed * 1.5)) {
        requestNextLiveStep();
      }
      if (state.workerDone && state.t >= state.workerSimTime) {
        state.playing = false;
        btnPlay.textContent = "Play";
      }
    } else {
      state.t += dtReal * state.speed;
      if (state.t > state.trace.meta.total_duration_s) {
        state.t = 0;
      }
    }
  }

  if (state.trace) {
    const snap = getInterpolatedState(state.t);
    if (snap) {
      const vRect = vduCanvas.getBoundingClientRect();
      if (state.mapCameraAnim && state.viewMode === "map") {
        const anim = state.mapCameraAnim;
        const baseTf = getGeoTransform(vRect.width, vRect.height, true);
        const dtStep = Math.min(0.033, Math.max(0.008, dtReal));
        const alpha = Math.min(1, 1 - Math.exp(-anim.speed * dtStep));
        const targetLogWorldPx = Math.log(baseTf.worldPx);
        anim.curWx += (baseTf.midWx - anim.curWx) * alpha;
        anim.curWy += (baseTf.midWy - anim.curWy) * alpha;
        anim.curLogWorldPx += (targetLogWorldPx - anim.curLogWorldPx) * alpha;
        const worldPx = Math.exp(anim.curLogWorldPx);
        const remPx = Math.hypot(
          (baseTf.midWx - anim.curWx) * worldPx,
          (baseTf.midWy - anim.curWy) * worldPx
        );
        const remZoom = Math.abs(worldPx / baseTf.worldPx - 1);
        if (remPx < 0.35 && remZoom < 0.0015) {
          state.mapZoom = 1.0;
          state.mapPanX = 0;
          state.mapPanY = 0;
          state.mapCameraAnim = null;
        } else {
          state.mapZoom = worldPx / baseTf.worldPx;
          state.mapPanX = (baseTf.midWx - anim.curWx) * worldPx;
          state.mapPanY = (baseTf.midWy - anim.curWy) * worldPx;
        }
      }
      if (state.followTrain && state.selectedTrainId !== null) {
        state.mapCameraAnim = null;
        const activeRow = snap.trains.find((tr) => tr[0] === state.selectedTrainId);
        const meta = state.trainMetaById.get(state.selectedTrainId);
        if (activeRow && meta) {
          const corr = meta.corridor || "Chord";
          const alpha = Math.min(1, 1 - Math.exp(-7.0 * Math.max(0.008, dtReal)));
          if (state.viewMode === "schematic") {
            const len = maxCorridorLengthM();
            const targetSpan = Math.min(len, Math.min(state.camSpanM, 18000));
            state.camSpanM += (targetSpan - state.camSpanM) * alpha;
            const targetStart = Math.max(
              0,
              Math.min(Math.max(0, len - state.camSpanM), activeRow[1] - state.camSpanM * 0.5)
            );
            state.camStartM += (targetStart - state.camStartM) * alpha;
            const corrEntries = toEntries(state.trace.geometry.corridor_lengths_m).sort(
              (a, b) => b[1] - a[1]
            );
            if (corrEntries.length > 1 && state.selectedCorridor === "All") {
              const bIdx = corrEntries.findIndex(([cName]) => cName === corr);
              if (bIdx >= 0) {
                const bandH = 68;
                const viewH = Math.max(10, vRect.height - 44);
                const maxPan = Math.max(0, corrEntries.length * bandH - viewH);
                const targetY = Math.min(
                  maxPan,
                  Math.max(0, bIdx * bandH - Math.max(0, (viewH - bandH) * 0.4))
                );
                state.schematicPanY += (targetY - state.schematicPanY) * alpha;
              }
            }
          } else {
            const [lat, lon] = chainageToLatLon(activeRow[1], corr);
            if (Number.isFinite(lat) && Number.isFinite(lon)) {
              state.eastIndiaOverview = false;
              const targetZoom = Math.max(state.mapZoom, 4.5);
              state.mapZoom += (targetZoom - state.mapZoom) * alpha;
              const tf = getGeoTransform(vRect.width, vRect.height);
              const targetPanX = -(lonToWorldX(lon) - tf.midWx) * tf.worldPx;
              const targetPanY = -(latToWorldY(lat) - tf.midWy) * tf.worldPx;
              state.mapPanX += (targetPanX - state.mapPanX) * alpha;
              state.mapPanY += (targetPanY - state.mapPanY) * alpha;
            }
          }
        }
      }

      if (state.viewMode === "schematic") {
        // Snappy 140ms ease-out hover transition on left corridor boxes (matching .delayed-item cubic-bezier(0.22, 1, 0.36, 1))
        const easeAlpha = Math.min(1, 1 - Math.exp(-28.0 * Math.max(0.008, dtReal)));
        const activeKey = state.hoveredCorridorBoxKey;
        if (activeKey && !state.corridorBoxHoverAlpha.has(activeKey)) {
          state.corridorBoxHoverAlpha.set(activeKey, 0);
        }
        for (const [k, v] of state.corridorBoxHoverAlpha.entries()) {
          const target = k === activeKey ? 1 : 0;
          const next = v + (target - v) * easeAlpha;
          if (Math.abs(target - next) < 0.01) {
            if (target === 0) state.corridorBoxHoverAlpha.delete(k);
            else state.corridorBoxHoverAlpha.set(k, 1);
          } else {
            state.corridorBoxHoverAlpha.set(k, next);
          }
        }
        drawSchematic(vduCtx, vRect.width, vRect.height, snap);
      } else {
        drawGeoMap(vduCtx, vRect.width, vRect.height, snap);
      }

      const cRect = coaCanvas.getBoundingClientRect();
      if (!state.coaCollapsed && cRect.height >= 16) {
        drawCoaStringline(coaCtx, cRect.width, cRect.height);
      }
      updateHud(snap);
    }
  }

  requestAnimationFrame(renderLoop);
}

async function checkWasmAvailable() {
  try {
    const resp = await fetch("./pkg/ir_wasm.js", { method: "HEAD" });
    return resp.ok;
  } catch {
    return false;
  }
}

async function loadMapContextAssets() {
  try {
    const [geoResp, sibResp, statesResp] = await Promise.all([
      fetch(INDIA_GEO_URL),
      fetch(SIBLING_DIVS_URL),
      fetch(INDIA_STATES_URL),
    ]);
    if (geoResp.ok) {
      state.indiaGeo = await geoResp.json();
      buildIndiaInsetSvg();
      updateMapLibreIndiaBorders();
    }
    if (sibResp.ok) {
      state.siblingDivisions = await sibResp.json();
    }
    if (statesResp.ok) {
      state.indiaStatesGeo = await statesResp.json();
      buildIndiaInsetSvg();
    }
  } catch (err) {
    console.warn("Could not load India/sibling map context assets:", err);
  }
}

async function init() {
  resizeCanvases();
  wireControls();
  initMapLibreTerrain();
  loadMapContextAssets();
  state.appMode = "live";
  state.wasmAvailable = await checkWasmAvailable();
  if (state.wasmAvailable) {
    startLiveSession(true);
  } else if (liveStatusBadge) {
    liveStatusBadge.classList.add("is-err");
    liveStatusBadge.textContent = "WASM package (./pkg/ir_wasm.js) not found. Run wasm-pack build.";
  }
  requestAnimationFrame(renderLoop);
}

init();
