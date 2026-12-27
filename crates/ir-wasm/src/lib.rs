//! Browser WebAssembly bindings (`WasmSimSession`) and pure-Rust `SimSessionCore`
//! for live interactive Indian Railways digital-twin simulation.

pub mod policy;

use ir_sim::{
    CorridorSnapshot, DelayProfile, DistilledGnnPolicy, DivisionObservation, DivisionRlEnv,
    LiveKpiSnapshot, ScenarioConfig, SeasonalRegime, StressPreset, TraceFrame, TraceGeometry,
    TraceMeta, TraceTrainMeta,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js_obj<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    let ser = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    value
        .serialize(&ser)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

use crate::policy::{select_action, LivePolicy};

/// Serialized header returned to `viewer/app.js` upon session initialization or reset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionHeader {
    pub meta: TraceMeta,
    pub geometry: TraceGeometry,
    pub trains_meta: Vec<TraceTrainMeta>,
    pub first_fault_s: Option<f64>,
    pub initial_kpis: LiveKpiSnapshot,
}

/// Incremental payload returned by `step_to` for streaming Canvas VDU + KPI updates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepBatch {
    pub t_s: f64,
    pub done: bool,
    pub kpis: LiveKpiSnapshot,
    pub rollout_vetoes: usize,
    pub frames: Vec<TraceFrame>,
    pub corridor_updates: Vec<(u32, String)>,
}

fn parse_scenario(name: &str) -> Result<(SeasonalRegime, StressPreset, bool), String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "normal" | "normal_tsr" => Ok((SeasonalRegime::Normal, StressPreset::None, false)),
        "chord_outage_3h" | "dkae_outage_3h" => {
            Ok((SeasonalRegime::Normal, StressPreset::ChordOutage3h, true))
        }
        "winter_fog" | "fog" => Ok((SeasonalRegime::WinterFog, StressPreset::None, false)),
        "severe_tsr_4h" | "chord_severe_tsr_4h" => {
            Ok((SeasonalRegime::Normal, StressPreset::ChordSevereTsr4h, true))
        }
        "fog_compound" | "fog_compound_stress" => Ok((
            SeasonalRegime::WinterFog,
            StressPreset::FogCompoundStress,
            true,
        )),
        other => Err(format!(
            "unknown scenario `{other}` (expected normal, chord_outage_3h, winter_fog, severe_tsr_4h, fog_compound)"
        )),
    }
}

/// Pure-Rust live simulation session (testable natively without a JS runtime).
pub struct SimSessionCore {
    env: DivisionRlEnv,
    gnn: Option<DistilledGnnPolicy>,
    policy: LivePolicy,
    obs: DivisionObservation,
    rollout_vetoes: usize,
}

impl SimSessionCore {
    pub fn new(
        snapshot_bytes: &[u8],
        delay_profile_bytes: &[u8],
        weights_bytes: &[u8],
        policy_name: &str,
        scenario_name: &str,
        freight_count: usize,
        seed: u64,
    ) -> Result<Self, String> {
        let snap = CorridorSnapshot::from_bincode_bytes(snapshot_bytes)?;
        let world = snap.build_sim_world()?;
        let delay_profile = if delay_profile_bytes.is_empty() {
            None
        } else {
            Some(DelayProfile::from_json_bytes(delay_profile_bytes)?)
        };
        let gnn = if weights_bytes.is_empty() {
            None
        } else {
            Some(DistilledGnnPolicy::from_bytes(weights_bytes)?)
        };
        let policy = LivePolicy::parse(policy_name)?;
        let (regime, preset, enable_disruptions) = parse_scenario(scenario_name)?;

        let scenario_cfg = ScenarioConfig {
            seed,
            regime,
            enable_delays: delay_profile.is_some(),
            enable_freight: freight_count > 0,
            enable_tsrs: true,
            freight_trains_per_day: freight_count,
            fog_speed_cap_m_s: if regime == SeasonalRegime::WinterFog {
                Some(75.0 / 3.6)
            } else {
                None
            },
            explicit_caution_orders: Vec::new(),
        };

        let mut env = DivisionRlEnv::new(world, delay_profile, scenario_cfg)
            .with_disruptions(enable_disruptions)
            .with_stress_preset(preset)
            .with_trace_interval(5.0);
        let obs = env.reset_with_label(seed, true, Some(policy.display_name()));

        Ok(Self {
            env,
            gnn,
            policy,
            obs,
            rollout_vetoes: 0,
        })
    }

    pub fn get_header(&self) -> Result<SessionHeader, String> {
        let (meta, geometry, trains_meta) = self.env.trace_header(self.policy.display_name())?;
        Ok(SessionHeader {
            meta,
            geometry,
            trains_meta,
            first_fault_s: self.env.first_disruption_start_s(),
            initial_kpis: self.env.live_kpis(),
        })
    }

    pub fn set_policy(&mut self, policy_name: &str) -> Result<(), String> {
        self.policy = LivePolicy::parse(policy_name)?;
        Ok(())
    }

    pub fn inject_disruption(
        &mut self,
        kind: &str,
        corridor_hint: &str,
        duration_s: f64,
    ) -> Result<String, String> {
        self.env
            .inject_live_disruption(kind, corridor_hint, duration_s)
    }

    pub fn clear_disruptions(&mut self) -> String {
        self.env.clear_live_disruptions()
    }

    pub fn set_scenario(&mut self, scenario_name: &str) -> Result<String, String> {
        let (regime, preset, enable_disruptions) = parse_scenario(scenario_name)?;
        Ok(self
            .env
            .apply_live_scenario(regime, preset, enable_disruptions))
    }

    pub fn reset(
        &mut self,
        policy_name: &str,
        scenario_name: &str,
        seed: u64,
    ) -> Result<SessionHeader, String> {
        let policy = LivePolicy::parse(policy_name)?;
        let (regime, preset, enable_disruptions) = parse_scenario(scenario_name)?;
        self.policy = policy;
        self.rollout_vetoes = 0;
        self.env
            .configure_scenario(regime, preset, enable_disruptions);
        self.obs = self
            .env
            .reset_with_label(seed, true, Some(self.policy.display_name()));
        self.get_header()
    }

    pub fn step_to(&mut self, target_t_s: f64, max_decisions: usize) -> Result<StepBatch, String> {
        let limit = max_decisions.max(1);
        let mut decisions = 0usize;
        while !self.env.is_done() && self.env.sim_time_s() < target_t_s && decisions < limit {
            let (action, vetoed) = select_action(self.policy, &self.obs, &self.env, self.gnn.as_ref());
            if vetoed {
                self.rollout_vetoes += 1;
            }
            let out = self.env.step(action)?;
            self.obs = out.obs;
            decisions += 1;
            if out.terminated {
                break;
            }
        }
        Ok(StepBatch {
            t_s: self.env.sim_time_s(),
            done: self.env.is_done(),
            kpis: self.env.live_kpis(),
            rollout_vetoes: self.rollout_vetoes,
            frames: self.env.drain_trace_frames(),
            corridor_updates: self.env.drain_corridor_updates(),
        })
    }

    pub fn live_kpis(&self) -> LiveKpiSnapshot {
        self.env.live_kpis()
    }

    pub fn is_done(&self) -> bool {
        self.env.is_done()
    }
}

/// WebAssembly entrypoint exposed to the browser Web Worker via `wasm-bindgen`.
#[wasm_bindgen]
pub struct WasmSimSession {
    core: SimSessionCore,
}

#[wasm_bindgen]
impl WasmSimSession {
    #[wasm_bindgen(constructor)]
    pub fn new(
        snapshot_bytes: &[u8],
        delay_profile_bytes: &[u8],
        weights_bytes: &[u8],
        policy: &str,
        scenario: &str,
        freight_count: usize,
        seed: u64,
    ) -> Result<WasmSimSession, JsValue> {
        let core = SimSessionCore::new(
            snapshot_bytes,
            delay_profile_bytes,
            weights_bytes,
            policy,
            scenario,
            freight_count,
            seed,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        Ok(Self { core })
    }

    pub fn get_header(&self) -> Result<JsValue, JsValue> {
        let header = self
            .core
            .get_header()
            .map_err(|e| JsValue::from_str(&e))?;
        to_js_obj(&header)
    }

    pub fn step_to(&mut self, target_t_s: f64, max_decisions: usize) -> Result<JsValue, JsValue> {
        let batch = self
            .core
            .step_to(target_t_s, max_decisions)
            .map_err(|e| JsValue::from_str(&e))?;
        to_js_obj(&batch)
    }

    pub fn set_policy(&mut self, policy: &str) -> Result<(), JsValue> {
        self.core
            .set_policy(policy)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn inject_disruption(
        &mut self,
        kind: &str,
        corridor_hint: &str,
        duration_s: f64,
    ) -> Result<String, JsValue> {
        self.core
            .inject_disruption(kind, corridor_hint, duration_s)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn clear_disruptions(&mut self) -> String {
        self.core.clear_disruptions()
    }

    pub fn set_scenario(&mut self, scenario: &str) -> Result<String, JsValue> {
        self.core
            .set_scenario(scenario)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn reset(&mut self, policy: &str, scenario: &str, seed: u64) -> Result<JsValue, JsValue> {
        let header = self
            .core
            .reset(policy, scenario, seed)
            .map_err(|e| JsValue::from_str(&e))?;
        to_js_obj(&header)
    }
}
