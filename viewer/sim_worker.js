// Dedicated ES-module Web Worker running pure-Rust ir-wasm + Distilled GNN in the browser.

import init, { WasmSimSession } from "./pkg/ir_wasm.js?v=20261227ag";

let wasmInitialized = false;
let session = null;
let compareSession = null;
let comparePolicy = "none";
let compareSimTime = 0;
let compareDone = false;
let compareLastSampleT = [];
let comparePwdS = 0;
let mainSimTime = 0;
let lastInit = null;
let injectedLog = [];
const assetCache = new Map();

function freeCompare() {
  if (compareSession) {
    compareSession.free();
    compareSession = null;
  }
  compareSimTime = 0;
  compareDone = false;
  compareLastSampleT = [];
  comparePwdS = 0;
}

function stepCompareTo(targetT, outPoints) {
  if (!compareSession || compareDone) return;
  let guard = 0;
  while (!compareDone && compareSimTime < targetT - 0.5 && guard < 120) {
    guard += 1;
    const stepTarget = Math.min(targetT, compareSimTime + 300);
    const p = compareSession.step_to(stepTarget, 1200);
    compareSimTime = p.t_s;
    compareDone = p.done;
    if (p.kpis && Number.isFinite(p.kpis.pwd_s)) {
      comparePwdS = p.kpis.pwd_s;
    }
    if (p.frames && p.frames.length > 0) {
      for (const fr of p.frames) {
        for (const tr of fr.trains) {
          const tid = tr[0];
          if (tid < compareLastSampleT.length && fr.t_s - compareLastSampleT[tid] >= 60.0) {
            compareLastSampleT[tid] = fr.t_s;
            outPoints.push([tid, fr.t_s, tr[1], tr[3], tr[4]]);
          }
        }
      }
    }
  }
}

function buildCompareShadow(numTrains) {
  freeCompare();
  if (!lastInit || !comparePolicy || comparePolicy === "none") return null;
  compareSession = new WasmSimSession(
    lastInit.snapBytes,
    lastInit.delayBytes,
    lastInit.weightsBytes,
    comparePolicy,
    lastInit.scenario,
    lastInit.freightCount,
    BigInt(lastInit.seed)
  );
  compareLastSampleT = new Array(numTrains).fill(-1e9);
  const stringlines = Array.from({ length: numTrains }, () => []);
  const pts = [];
  let cursor = 0;
  for (const flt of injectedLog) {
    if (flt.atT > cursor) {
      stepCompareTo(flt.atT, pts);
      cursor = flt.atT;
    }
    try {
      if (flt.clear) {
        compareSession.clear_disruptions();
      } else if (flt.scenario) {
        compareSession.set_scenario(flt.scenario);
      } else {
        compareSession.inject_disruption(flt.kind, flt.corridorHint, flt.durationS);
      }
    } catch {
      // ignore if already ended
    }
  }
  if (mainSimTime > cursor) {
    stepCompareTo(mainSimTime, pts);
  }
  for (const [tid, ts, hm, spd, dly] of pts) {
    if (tid < stringlines.length) stringlines[tid].push([ts, hm, spd, dly]);
  }
  return { policy: comparePolicy, stringlines, pwd_s: comparePwdS };
}

async function ensureWasm() {
  if (!wasmInitialized) {
    await init();
    wasmInitialized = true;
  }
}

async function fetchBytesCached(url) {
  if (!url) return new Uint8Array(0);
  if (assetCache.has(url)) {
    return assetCache.get(url);
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  let buf;
  if (url.endsWith(".gz")) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("Browser does not support DecompressionStream('gzip')");
    }
    const ds = new DecompressionStream("gzip");
    buf = await new Response(resp.body.pipeThrough(ds)).arrayBuffer();
  } else {
    buf = await resp.arrayBuffer();
  }
  const bytes = new Uint8Array(buf);
  assetCache.set(url, bytes);
  return bytes;
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  try {
    if (msg.type === "init") {
      await ensureWasm();
      const [snapBytes, delayBytes, weightsBytes] = await Promise.all([
        fetchBytesCached(msg.networkUrl),
        fetchBytesCached(msg.delayProfileUrl),
        fetchBytesCached(msg.weightsUrl),
      ]);
      if (session) {
        session.free();
        session = null;
      }
      freeCompare();
      mainSimTime = 0;
      injectedLog = [];
      lastInit = {
        snapBytes,
        delayBytes,
        weightsBytes,
        scenario: msg.scenario || "normal",
        freightCount: Number(msg.freightCount ?? 80),
        seed: Number(msg.seed ?? 5000),
      };
      session = new WasmSimSession(
        snapBytes,
        delayBytes,
        weightsBytes,
        msg.policy || "gnn_fast",
        lastInit.scenario,
        lastInit.freightCount,
        BigInt(lastInit.seed)
      );
      const header = session.get_header();
      lastInit.numTrains = header.trains_meta ? header.trains_meta.length : 0;
      let compareSync = null;
      if (comparePolicy && comparePolicy !== "none") {
        compareSync = buildCompareShadow(lastInit.numTrains);
      }
      self.postMessage({ type: "ready", header, compareSync });
    } else if (msg.type === "step") {
      if (!session) throw new Error("Simulation session is not initialized");
      const payload = session.step_to(
        Number(msg.targetT ?? 0),
        Number(msg.maxDecisions ?? 250)
      );
      mainSimTime = payload.t_s;
      const comparePoints = [];
      const activeCompare = comparePolicy && comparePolicy !== "none" && compareSession;
      if (activeCompare) {
        stepCompareTo(mainSimTime, comparePoints);
      }
      self.postMessage({
        type: "frames",
        payload,
        comparePoints: activeCompare ? comparePoints : null,
        comparePwdS: activeCompare ? comparePwdS : null,
      });
    } else if (msg.type === "set_policy") {
      if (!session) throw new Error("Simulation session is not initialized");
      session.set_policy(msg.policy);
      self.postMessage({ type: "policy_changed", policy: msg.policy });
    } else if (msg.type === "set_scenario") {
      if (!session) throw new Error("Simulation session is not initialized");
      const message = session.set_scenario(msg.scenario || "normal");
      if (lastInit) lastInit.scenario = msg.scenario || "normal";
      injectedLog.push({ atT: mainSimTime, scenario: msg.scenario || "normal" });
      if (comparePolicy !== "none" && compareSession) {
        try {
          compareSession.set_scenario(msg.scenario || "normal");
        } catch {
          // ignore
        }
      }
      const kpiSnap = session.step_to(mainSimTime, 0);
      self.postMessage({
        type: "disruption_injected",
        message,
        kpis: kpiSnap ? kpiSnap.kpis : null,
      });
    } else if (msg.type === "set_compare_policy") {
      comparePolicy = msg.policy || "none";
      if (comparePolicy === "none") {
        freeCompare();
        self.postMessage({ type: "compare_sync", policy: "none", stringlines: null, pwd_s: 0 });
      } else if (session && lastInit) {
        const sync = buildCompareShadow(lastInit.numTrains || 0);
        self.postMessage({
          type: "compare_sync",
          policy: comparePolicy,
          stringlines: sync ? sync.stringlines : [],
          pwd_s: sync ? sync.pwd_s : 0,
        });
      }
    } else if (msg.type === "inject_disruption") {
      if (!session) throw new Error("Simulation session is not initialized");
      const kind = msg.kind;
      const corridorHint = msg.corridorHint || "";
      const durationS = Number(msg.durationS ?? 3600);
      const message = session.inject_disruption(kind, corridorHint, durationS);
      injectedLog.push({ atT: mainSimTime, kind, corridorHint, durationS });
      if (comparePolicy !== "none" && compareSession) {
        try {
          compareSession.inject_disruption(kind, corridorHint, durationS);
        } catch {
          // ignore
        }
      }
      const kpiSnap = session.step_to(mainSimTime, 0);
      self.postMessage({
        type: "disruption_injected",
        message,
        kpis: kpiSnap ? kpiSnap.kpis : null,
      });
    } else if (msg.type === "clear_disruptions") {
      if (!session) throw new Error("Simulation session is not initialized");
      const message = session.clear_disruptions();
      injectedLog.push({ atT: mainSimTime, clear: true });
      if (comparePolicy !== "none" && compareSession) {
        compareSession.clear_disruptions();
      }
      const kpiSnap = session.step_to(mainSimTime, 0);
      self.postMessage({
        type: "disruption_injected",
        message,
        kpis: kpiSnap ? kpiSnap.kpis : null,
      });
    } else if (msg.type === "reset") {
      if (!session) throw new Error("Simulation session is not initialized");
      freeCompare();
      mainSimTime = 0;
      injectedLog = [];
      if (lastInit) {
        lastInit.scenario = msg.scenario || "normal";
        lastInit.seed = Number(msg.seed ?? 5000);
      }
      const header = session.reset(
        msg.policy || "gnn_fast",
        msg.scenario || "normal",
        BigInt(msg.seed ?? 5000)
      );
      if (lastInit) {
        lastInit.numTrains = header.trains_meta ? header.trains_meta.length : 0;
      }
      let compareSync = null;
      if (comparePolicy && comparePolicy !== "none" && lastInit) {
        compareSync = buildCompareShadow(lastInit.numTrains);
      }
      self.postMessage({ type: "ready", header, compareSync });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
