#![allow(clippy::useless_conversion)]

use ir_sim::{
    CorridorRlEnv, CorridorSnapshot, DelayProfile, DivisionEpisodeSummary, DivisionObservation,
    DivisionRlEnv, EpisodeSummary, RlObservation, ScenarioConfig, SeasonalRegime, StressPreset,
    F_COORD, F_FOCAL, F_NODE, N_ACTIONS, N_COORD_ACTIONS, N_LOCAL,
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

fn parse_stress_preset(s: Option<&str>) -> PyResult<StressPreset> {
    match s.map(|v| v.to_lowercase()).as_deref() {
        None | Some("none") | Some("") => Ok(StressPreset::None),
        Some("chord_outage_3h") => Ok(StressPreset::ChordOutage3h),
        Some("chord_severe_tsr_4h") => Ok(StressPreset::ChordSevereTsr4h),
        Some("fog_compound_stress") => Ok(StressPreset::FogCompoundStress),
        Some("stress_mix") => Ok(StressPreset::StressMix),
        Some(other) => Err(PyValueError::new_err(format!(
            "invalid stress_preset '{other}' (expected None, 'chord_outage_3h', 'chord_severe_tsr_4h', 'fog_compound_stress', or 'stress_mix')"
        ))),
    }
}

fn parse_regime(s: &str) -> PyResult<(SeasonalRegime, bool)> {
    match s.to_lowercase().as_str() {
        "normal" => Ok((SeasonalRegime::Normal, false)),
        "monsoon" => Ok((SeasonalRegime::Monsoon, false)),
        "fog" | "winterfog" | "winter_fog" => Ok((SeasonalRegime::WinterFog, false)),
        "mixed" => Ok((SeasonalRegime::Normal, true)),
        other => Err(PyValueError::new_err(format!(
            "invalid regime '{other}' (expected 'normal', 'monsoon', 'fog', or 'mixed')"
        ))),
    }
}

fn obs_batch_to_pydict<'py>(
    py: Python<'py>,
    obs_list: &[RlObservation],
) -> PyResult<Bound<'py, PyDict>> {
    let b = obs_list.len();
    let mut node_flat = Vec::with_capacity(b * N_LOCAL * F_NODE);
    let mut adj_flat = Vec::with_capacity(b * N_LOCAL * N_LOCAL);
    let mut focal_flat = Vec::with_capacity(b * F_FOCAL);
    let mut mask_flat = Vec::with_capacity(b * N_ACTIONS);

    for o in obs_list {
        for row in &o.node_feats {
            node_flat.extend_from_slice(row);
        }
        for row in &o.adj_mask {
            adj_flat.extend_from_slice(row);
        }
        focal_flat.extend_from_slice(&o.focal_feats);
        mask_flat.extend_from_slice(&o.action_mask);
    }

    let node_arr = PyArray1::from_vec_bound(py, node_flat)
        .reshape([b, N_LOCAL, F_NODE])
        .map_err(|e| PyValueError::new_err(format!("reshape node_feats: {e}")))?;
    let adj_arr = PyArray1::from_vec_bound(py, adj_flat)
        .reshape([b, N_LOCAL, N_LOCAL])
        .map_err(|e| PyValueError::new_err(format!("reshape adj_mask: {e}")))?;
    let focal_arr = PyArray1::from_vec_bound(py, focal_flat)
        .reshape([b, F_FOCAL])
        .map_err(|e| PyValueError::new_err(format!("reshape focal_feats: {e}")))?;
    let mask_arr = PyArray1::from_vec_bound(py, mask_flat)
        .reshape([b, N_ACTIONS])
        .map_err(|e| PyValueError::new_err(format!("reshape action_mask: {e}")))?;

    let dict = PyDict::new_bound(py);
    dict.set_item("node_feats", node_arr)?;
    dict.set_item("adj_mask", adj_arr)?;
    dict.set_item("focal_feats", focal_arr)?;
    dict.set_item("action_mask", mask_arr)?;
    Ok(dict)
}

fn summary_to_pydict<'py>(py: Python<'py>, s: &EpisodeSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("seed", s.seed)?;
    d.set_item("trains_scheduled", s.trains_scheduled)?;
    d.set_item("trains_completed", s.trains_completed)?;
    d.set_item("completion_rate", s.completion_rate)?;
    d.set_item("priority_weighted_delay_s", s.priority_weighted_delay_s)?;
    d.set_item("express_p50_delay_s", s.express_p50_delay_s)?;
    d.set_item("express_p90_delay_s", s.express_p90_delay_s)?;
    d.set_item("emu_p50_delay_s", s.emu_p50_delay_s)?;
    d.set_item("emu_p90_delay_s", s.emu_p90_delay_s)?;
    d.set_item("freight_scheduled", s.freight_scheduled)?;
    d.set_item("freight_completed", s.freight_completed)?;
    d.set_item("loop_overtakes", s.loop_overtakes)?;
    d.set_item("spads", s.spads)?;
    d.set_item("collisions", s.collisions)?;
    d.set_item("decision_steps", s.decision_steps)?;
    d.set_item("sim_train_hours", s.sim_train_hours)?;
    Ok(d)
}

type StepReturn<'py> = (
    Bound<'py, PyDict>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyList>,
);

/// GIL-free, Rayon-parallelized vectorized Indian Railways corridor RL environment.
#[pyclass]
pub struct IrVecEnv {
    envs: Vec<CorridorRlEnv>,
    next_auto_seed: u64,
    auto_reset: bool,
}

#[pymethods]
impl IrVecEnv {
    #[new]
    #[pyo3(signature = (
        corridor_bin_path,
        delay_profile_path = None,
        num_envs = 16,
        regime = "normal",
        enable_freight = true,
        enable_tsrs = true,
        base_seed = 0,
        auto_reset = true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        corridor_bin_path: &str,
        delay_profile_path: Option<&str>,
        num_envs: usize,
        regime: &str,
        enable_freight: bool,
        enable_tsrs: bool,
        base_seed: u64,
        auto_reset: bool,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let (reg, is_mixed) = parse_regime(regime)?;
        let snap = CorridorSnapshot::from_bincode_file(corridor_bin_path)
            .map_err(PyValueError::new_err)?;
        let world = snap.build_sim_world().map_err(PyValueError::new_err)?;
        let profile = match delay_profile_path {
            Some(p) => Some(DelayProfile::from_json_file(p).map_err(PyValueError::new_err)?),
            None => None,
        };

        let mut sc = ScenarioConfig::disrupted(base_seed, reg);
        sc.enable_delays = profile.is_some();
        sc.enable_freight = enable_freight;
        sc.enable_tsrs = enable_tsrs;

        let envs: Vec<CorridorRlEnv> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let mut sc_i = sc.clone();
                sc_i.seed = base_seed + i as u64;
                CorridorRlEnv::new(world.clone(), profile.clone(), sc_i).with_mixed_regime(is_mixed)
            })
            .collect();

        Ok(Self {
            envs,
            next_auto_seed: base_seed + num_envs as u64,
            auto_reset,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Resets all environments in parallel (releasing the Python GIL).
    #[pyo3(signature = (seeds = None, record_trace_env0 = false, trace_label = None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Option<Vec<u64>>,
        record_trace_env0: bool,
        trace_label: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = self.envs.len();
        let seed_vec: Vec<u64> = match seeds {
            Some(s) => {
                if s.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "expected {n} seeds, got {}",
                        s.len()
                    )));
                }
                s
            }
            None => {
                let start = self.next_auto_seed;
                self.next_auto_seed += n as u64;
                (0..n).map(|i| start + i as u64).collect()
            }
        };

        let obs_list: Vec<RlObservation> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    env.reset_with_label(seed_vec[i], record_trace_env0 && i == 0, trace_label)
                })
                .collect()
        });

        obs_batch_to_pydict(py, &obs_list)
    }

    /// Steps all environments in parallel with Rayon (releasing the GIL).
    /// Raises `ValueError` with zero state mutation if ANY action violates its EI action mask.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<StepReturn<'py>> {
        let act_slice = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be a contiguous 1D int64 array"))?;
        let n = self.envs.len();
        if act_slice.len() != n {
            return Err(PyValueError::new_err(format!(
                "expected {n} actions, got {}",
                act_slice.len()
            )));
        }

        // Validate bounds AND EI action masks across ALL envs before mutating any state!
        let mut act_usize = Vec::with_capacity(n);
        for (i, &a) in act_slice.iter().enumerate() {
            if a < 0 || (a as usize) >= N_ACTIONS {
                return Err(PyValueError::new_err(format!(
                    "env {i}: action {a} out of range 0..{N_ACTIONS}"
                )));
            }
            let au = a as usize;
            if !self.envs[i].is_action_legal(au) {
                return Err(PyValueError::new_err(format!(
                    "env {i}: illegal action {au} rejected by EI action mask (zero state mutation)"
                )));
            }
            act_usize.push(au);
        }

        let auto_reset = self.auto_reset;
        let base_next_seed = self.next_auto_seed;

        let results: Vec<Result<ir_sim::StepOutcome, String>> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let mut outcome = env.step(act_usize[i])?;
                    if outcome.terminated && auto_reset {
                        outcome.obs = env.reset(base_next_seed + i as u64, false);
                    }
                    Ok(outcome)
                })
                .collect()
        });

        let mut obs_list = Vec::with_capacity(n);
        let mut rewards = Vec::with_capacity(n);
        let mut terminated = Vec::with_capacity(n);
        let mut truncated = Vec::with_capacity(n);
        let infos = PyList::empty_bound(py);

        let mut any_reset = false;
        for res in results {
            let outcome = res.map_err(PyValueError::new_err)?;
            if outcome.terminated {
                any_reset = true;
            }
            obs_list.push(outcome.obs);
            rewards.push(outcome.reward);
            terminated.push(outcome.terminated);
            truncated.push(outcome.truncated);
            match outcome.terminal_info {
                Some(ref s) => infos.append(summary_to_pydict(py, s)?)?,
                None => infos.append(py.None())?,
            }
        }
        if any_reset && auto_reset {
            self.next_auto_seed += n as u64;
        }

        let obs_dict = obs_batch_to_pydict(py, &obs_list)?;
        let rew_arr = PyArray1::from_vec_bound(py, rewards);
        let term_arr = PyArray1::from_vec_bound(py, terminated);
        let trunc_arr = PyArray1::from_vec_bound(py, truncated);

        Ok((obs_dict, rew_arr, term_arr, trunc_arr, infos))
    }

    /// Exports the recorded trace from `env_idx` (requires `reset(..., record_trace_env0=True)`).
    fn export_episode_trace(&mut self, env_idx: usize, out_path: &str) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid env_idx {env_idx}")))?;
        env.export_trace(out_path).map_err(PyValueError::new_err)
    }
}

fn div_obs_batch_to_pydict<'py>(
    py: Python<'py>,
    obs_list: &[DivisionObservation],
) -> PyResult<Bound<'py, PyDict>> {
    let b = obs_list.len();
    let mut level_flat = Vec::with_capacity(b);
    let mut coord_flat = Vec::with_capacity(b * F_COORD);
    let mut cmask_flat = Vec::with_capacity(b * N_COORD_ACTIONS);
    let mut node_flat = Vec::with_capacity(b * N_LOCAL * F_NODE);
    let mut adj_flat = Vec::with_capacity(b * N_LOCAL * N_LOCAL);
    let mut focal_flat = Vec::with_capacity(b * F_FOCAL);
    let mut lmask_flat = Vec::with_capacity(b * N_ACTIONS);

    for o in obs_list {
        level_flat.push(o.decision_level);
        coord_flat.extend_from_slice(&o.coord_feats);
        cmask_flat.extend_from_slice(&o.coord_mask);
        for row in &o.node_feats {
            node_flat.extend_from_slice(row);
        }
        for row in &o.adj_mask {
            adj_flat.extend_from_slice(row);
        }
        focal_flat.extend_from_slice(&o.focal_feats);
        lmask_flat.extend_from_slice(&o.local_mask);
    }

    let level_arr = PyArray1::from_vec_bound(py, level_flat);
    let coord_arr = PyArray1::from_vec_bound(py, coord_flat)
        .reshape([b, F_COORD])
        .map_err(|e| PyValueError::new_err(format!("reshape coord_feats: {e}")))?;
    let cmask_arr = PyArray1::from_vec_bound(py, cmask_flat)
        .reshape([b, N_COORD_ACTIONS])
        .map_err(|e| PyValueError::new_err(format!("reshape coord_mask: {e}")))?;
    let node_arr = PyArray1::from_vec_bound(py, node_flat)
        .reshape([b, N_LOCAL, F_NODE])
        .map_err(|e| PyValueError::new_err(format!("reshape node_feats: {e}")))?;
    let adj_arr = PyArray1::from_vec_bound(py, adj_flat)
        .reshape([b, N_LOCAL, N_LOCAL])
        .map_err(|e| PyValueError::new_err(format!("reshape adj_mask: {e}")))?;
    let focal_arr = PyArray1::from_vec_bound(py, focal_flat)
        .reshape([b, F_FOCAL])
        .map_err(|e| PyValueError::new_err(format!("reshape focal_feats: {e}")))?;
    let lmask_arr = PyArray1::from_vec_bound(py, lmask_flat)
        .reshape([b, N_ACTIONS])
        .map_err(|e| PyValueError::new_err(format!("reshape local_mask: {e}")))?;

    let dict = PyDict::new_bound(py);
    dict.set_item("decision_level", level_arr)?;
    dict.set_item("coord_feats", coord_arr)?;
    dict.set_item("coord_mask", cmask_arr)?;
    dict.set_item("node_feats", node_arr)?;
    dict.set_item("adj_mask", adj_arr)?;
    dict.set_item("focal_feats", focal_arr)?;
    dict.set_item("action_mask", lmask_arr)?;
    Ok(dict)
}

fn div_summary_to_pydict<'py>(
    py: Python<'py>,
    s: &DivisionEpisodeSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("seed", s.seed)?;
    d.set_item("trains_scheduled", s.trains_scheduled)?;
    d.set_item("trains_completed", s.trains_completed)?;
    d.set_item("completion_rate", s.completion_rate)?;
    d.set_item("priority_weighted_delay_s", s.priority_weighted_delay_s)?;
    d.set_item("express_p50_delay_s", s.express_p50_delay_s)?;
    d.set_item("express_p90_delay_s", s.express_p90_delay_s)?;
    d.set_item("emu_p50_delay_s", s.emu_p50_delay_s)?;
    d.set_item("emu_p90_delay_s", s.emu_p90_delay_s)?;
    d.set_item("freight_p50_delay_s", s.freight_p50_delay_s)?;
    d.set_item("freight_scheduled", s.freight_scheduled)?;
    d.set_item("freight_completed", s.freight_completed)?;
    d.set_item("loop_overtakes", s.loop_overtakes)?;
    d.set_item("dynamic_reroutes", s.dynamic_reroutes)?;
    d.set_item("handoffs_logged", s.handoffs_logged)?;
    d.set_item("handoff_violations", s.handoff_violations)?;
    d.set_item("spads", s.spads)?;
    d.set_item("collisions", s.collisions)?;
    d.set_item("decision_steps", s.decision_steps)?;
    d.set_item("coord_decisions", s.coord_decisions)?;
    d.set_item("local_decisions", s.local_decisions)?;
    d.set_item("sl_token_decisions", s.sl_token_decisions)?;
    d.set_item("sl_yields", s.sl_yields)?;
    d.set_item("merge_decisions", s.merge_decisions)?;
    d.set_item("merge_yields", s.merge_yields)?;
    d.set_item("sim_train_hours", s.sim_train_hours)?;
    Ok(d)
}

/// GIL-free, Rayon-parallelized Two-Level Hierarchical Howrah Division RL Environment.
#[pyclass]
pub struct IrDivisionVecEnv {
    envs: Vec<DivisionRlEnv>,
    next_auto_seed: u64,
    auto_reset: bool,
}

#[pymethods]
impl IrDivisionVecEnv {
    #[new]
    #[pyo3(signature = (
        division_bin_path,
        delay_profile_path = None,
        num_envs = 16,
        regime = "mixed",
        enable_freight = true,
        freight_per_day = 40,
        enable_tsrs = true,
        enable_disruptions = true,
        base_seed = 0,
        auto_reset = true,
        stress_preset = None,
        trace_interval_s = 5.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        division_bin_path: &str,
        delay_profile_path: Option<&str>,
        num_envs: usize,
        regime: &str,
        enable_freight: bool,
        freight_per_day: usize,
        enable_tsrs: bool,
        enable_disruptions: bool,
        base_seed: u64,
        auto_reset: bool,
        stress_preset: Option<&str>,
        trace_interval_s: f64,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let (reg, is_mixed) = parse_regime(regime)?;
        let preset = parse_stress_preset(stress_preset)?;
        let snap = CorridorSnapshot::from_bincode_file(division_bin_path)
            .map_err(PyValueError::new_err)?;
        let world = snap.build_sim_world().map_err(PyValueError::new_err)?;
        let profile = match delay_profile_path {
            Some(p) => Some(DelayProfile::from_json_file(p).map_err(PyValueError::new_err)?),
            None => None,
        };

        let mut sc = ScenarioConfig::disrupted(base_seed, reg);
        sc.enable_delays = profile.is_some();
        sc.enable_freight = enable_freight;
        sc.freight_trains_per_day = freight_per_day;
        sc.enable_tsrs = enable_tsrs;

        let envs: Vec<DivisionRlEnv> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let mut sc_i = sc.clone();
                sc_i.seed = base_seed + i as u64;
                DivisionRlEnv::new(world.clone(), profile.clone(), sc_i)
                    .with_disruptions(enable_disruptions)
                    .with_mixed_regime(is_mixed)
                    .with_stress_preset(preset)
                    .with_trace_interval(trace_interval_s)
            })
            .collect();

        Ok(Self {
            envs,
            next_auto_seed: base_seed + num_envs as u64,
            auto_reset,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[pyo3(signature = (seeds = None, record_trace_env0 = false, trace_label = None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Option<Vec<u64>>,
        record_trace_env0: bool,
        trace_label: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = self.envs.len();
        let seed_vec: Vec<u64> = match seeds {
            Some(s) => {
                if s.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "expected {n} seeds, got {}",
                        s.len()
                    )));
                }
                s
            }
            None => {
                let start = self.next_auto_seed;
                self.next_auto_seed += n as u64;
                (0..n).map(|i| start + i as u64).collect()
            }
        };

        let obs_list: Vec<DivisionObservation> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    env.reset_with_label(seed_vec[i], record_trace_env0 && i == 0, trace_label)
                })
                .collect()
        });

        div_obs_batch_to_pydict(py, &obs_list)
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<StepReturn<'py>> {
        let act_slice = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be a contiguous 1D int64 array"))?;
        let n = self.envs.len();
        if act_slice.len() != n {
            return Err(PyValueError::new_err(format!(
                "expected {n} actions, got {}",
                act_slice.len()
            )));
        }

        let auto_reset = self.auto_reset;
        let mut act_usize = Vec::with_capacity(n);
        for (i, &a) in act_slice.iter().enumerate() {
            if !auto_reset && self.envs[i].is_done() {
                act_usize.push(0);
                continue;
            }
            if a < 0 {
                return Err(PyValueError::new_err(format!("env {i}: negative action {a}")));
            }
            let au = a as usize;
            if !self.envs[i].is_action_legal(au) {
                return Err(PyValueError::new_err(format!(
                    "env {i}: illegal action {au} rejected by EI/Coordinator mask (zero state mutation)"
                )));
            }
            act_usize.push(au);
        }

        let base_next_seed = self.next_auto_seed;

        let results: Vec<Result<ir_sim::DivisionStepOutcome, String>> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    if !auto_reset && env.is_done() {
                        return Ok(ir_sim::DivisionStepOutcome {
                            obs: DivisionObservation::default(),
                            reward: 0.0,
                            terminated: true,
                            truncated: false,
                            terminal_info: None,
                        });
                    }
                    let mut outcome = env.step(act_usize[i])?;
                    if outcome.terminated && auto_reset {
                        outcome.obs = env.reset(base_next_seed + i as u64, false);
                    }
                    Ok(outcome)
                })
                .collect()
        });

        let mut obs_list = Vec::with_capacity(n);
        let mut rewards = Vec::with_capacity(n);
        let mut terminated = Vec::with_capacity(n);
        let mut truncated = Vec::with_capacity(n);
        let infos = PyList::empty_bound(py);

        let mut any_reset = false;
        for res in results {
            let outcome = res.map_err(PyValueError::new_err)?;
            if outcome.terminated {
                any_reset = true;
            }
            obs_list.push(outcome.obs);
            rewards.push(outcome.reward);
            terminated.push(outcome.terminated);
            truncated.push(outcome.truncated);
            match outcome.terminal_info {
                Some(ref s) => infos.append(div_summary_to_pydict(py, s)?)?,
                None => infos.append(py.None())?,
            }
        }
        if any_reset && auto_reset {
            self.next_auto_seed += n as u64;
        }

        let obs_dict = div_obs_batch_to_pydict(py, &obs_list)?;
        let rew_arr = PyArray1::from_vec_bound(py, rewards);
        let term_arr = PyArray1::from_vec_bound(py, terminated);
        let trunc_arr = PyArray1::from_vec_bound(py, truncated);

        Ok((obs_dict, rew_arr, term_arr, trunc_arr, infos))
    }

    /// Batched GIL-free Rayon counterfactual rollout verification across `(env_idx, alt_a, base_a)` pairs.
    fn rollout_verify_batch(
        &self,
        py: Python<'_>,
        env_indices: Vec<usize>,
        alt_actions: Vec<usize>,
        base_actions: Vec<usize>,
        horizon_s: f64,
    ) -> PyResult<Vec<(f64, f64)>> {
        let k = env_indices.len();
        if alt_actions.len() != k || base_actions.len() != k {
            return Err(PyValueError::new_err(
                "env_indices, alt_actions, and base_actions must have the same length",
            ));
        }
        for &ei in &env_indices {
            if ei >= self.envs.len() {
                return Err(PyValueError::new_err(format!("invalid env_idx {ei}")));
            }
        }
        let pairs: Vec<(f64, f64)> = py.allow_threads(|| {
            (0..k)
                .into_par_iter()
                .map(|j| {
                    let env = &self.envs[env_indices[j]];
                    env.rollout_pair_pwd(alt_actions[j], base_actions[j], horizon_s)
                })
                .collect()
        });
        Ok(pairs)
    }

    fn export_episode_trace(&mut self, env_idx: usize, out_path: &str) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid env_idx {env_idx}")))?;
        env.export_trace(out_path).map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn ir_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<IrVecEnv>()?;
    m.add_class::<IrDivisionVecEnv>()?;
    m.add("N_LOCAL", N_LOCAL)?;
    m.add("F_NODE", F_NODE)?;
    m.add("F_FOCAL", F_FOCAL)?;
    m.add("N_ACTIONS", N_ACTIONS)?;
    m.add("F_COORD", F_COORD)?;
    m.add("N_COORD_ACTIONS", N_COORD_ACTIONS)?;
    Ok(())
}
