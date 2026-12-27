//! Pure-Rust, zero-dependency `f32` inference engine for `HierarchicalDivisionAgent`
//! (Level-1 `CoordinatorPolicy` + Level-2 `LocalGnnActorCritic`).
//!
//! Designed for both native Rust and `wasm32-unknown-unknown` browser execution with
//! exact numerical parity against PyTorch (`max |logit_rust - logit_torch| < 1e-4`).

const MAGIC: &[u8; 4] = b"IRGN";
const FORMAT_VERSION: u32 = 1;
const LAYER_NORM_EPS: f32 = 1e-5;
const NEG_INF_MASK: f32 = -1e9;

/// Header dimensions inferred from the exported checkpoint binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GnnDims {
    pub coord_dim: usize,
    pub coord_hidden: usize,
    pub coord_actions: usize,
    pub node_dim: usize,
    pub focal_dim: usize,
    pub gnn_dim: usize,
    pub mlp_dim: usize,
    pub local_actions: usize,
}

#[derive(Debug, Clone)]
struct LinearLayer {
    out_dim: usize,
    in_dim: usize,
    weight: Vec<f32>, // row-major [out_dim, in_dim]
    bias: Vec<f32>,   // [out_dim]
}

impl LinearLayer {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut out = Vec::with_capacity(self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out.push(acc);
        }
        out
    }

    fn dot_no_bias(&self, x: &[f32]) -> f32 {
        debug_assert_eq!(self.out_dim, 1);
        debug_assert_eq!(x.len(), self.in_dim);
        let mut acc = 0.0_f32;
        for i in 0..self.in_dim {
            acc += self.weight[i] * x[i];
        }
        acc
    }
}

#[derive(Debug, Clone)]
struct LayerNormParams {
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl LayerNormParams {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let d = x.len();
        debug_assert_eq!(d, self.gamma.len());
        debug_assert_eq!(d, self.beta.len());
        let mean = x.iter().copied().sum::<f32>() / (d as f32);
        let var = x
            .iter()
            .map(|&v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f32>()
            / (d as f32);
        let inv_std = 1.0_f32 / (var + LAYER_NORM_EPS).sqrt();
        let mut out = Vec::with_capacity(d);
        for i in 0..d {
            out.push((x[i] - mean) * inv_std * self.gamma[i] + self.beta[i]);
        }
        out
    }
}

#[derive(Debug, Clone)]
struct GatLayer {
    w_self: LinearLayer,
    w_neigh: LinearLayer,
    attn_src: LinearLayer, // [1, gnn_dim], no bias
    attn_dst: LinearLayer, // [1, gnn_dim], no bias
    norm: LayerNormParams,
}

impl GatLayer {
    fn forward(&self, x: &[Vec<f32>], adj_mask: &[f32]) -> Vec<Vec<f32>> {
        let n = x.len();
        let d = self.w_self.out_dim;
        debug_assert_eq!(adj_mask.len(), n * n);

        let h_self: Vec<Vec<f32>> = x.iter().map(|xi| self.w_self.forward(xi)).collect();
        let h_neigh: Vec<Vec<f32>> = x.iter().map(|xi| self.w_neigh.forward(xi)).collect();
        let e_src: Vec<f32> = h_neigh.iter().map(|h| self.attn_src.dot_no_bias(h)).collect();
        let e_dst: Vec<f32> = h_neigh.iter().map(|h| self.attn_dst.dot_no_bias(h)).collect();

        let mut out = Vec::with_capacity(n);
        let mut logits = vec![0.0_f32; n];
        let mut alpha = vec![0.0_f32; n];
        let mut combined = vec![0.0_f32; d];

        for i in 0..n {
            let row_off = i * n;
            let mut max_val = f32::NEG_INFINITY;
            for j in 0..n {
                let has_edge = adj_mask[row_off + j] > 0.5;
                let safe_mask = has_edge || (i == j);
                let val = if safe_mask {
                    leaky_relu(e_src[i] + e_dst[j], 0.2)
                } else {
                    NEG_INF_MASK
                };
                logits[j] = val;
                if val > max_val {
                    max_val = val;
                }
            }

            let mut denom = 0.0_f32;
            for j in 0..n {
                let ex = (logits[j] - max_val).exp();
                alpha[j] = ex;
                denom += ex;
            }
            let inv_denom = 1.0_f32 / denom;
            for j in 0..n {
                let has_edge = adj_mask[row_off + j] > 0.5;
                alpha[j] = if has_edge { alpha[j] * inv_denom } else { 0.0 };
            }

            for c in 0..d {
                let mut agg = 0.0_f32;
                for j in 0..n {
                    let a = alpha[j];
                    if a != 0.0 {
                        agg += a * h_neigh[j][c];
                    }
                }
                combined[c] = x[i][c] + silu(h_self[i][c] + agg);
            }
            out.push(self.norm.forward(&combined));
        }
        out
    }
}

/// Pure-Rust actor-only `HierarchicalDivisionAgent` loaded from an `IRGN` flat binary.
#[derive(Debug, Clone)]
pub struct DistilledGnnPolicy {
    dims: GnnDims,
    // CoordinatorPolicy
    coord_fc0: LinearLayer,
    coord_ln0: LayerNormParams,
    coord_fc1: LinearLayer,
    coord_ln1: LayerNormParams,
    coord_actor: LinearLayer,
    // LocalGnnActorCritic
    node_fc: LinearLayer,
    node_ln: LayerNormParams,
    gnn1: GatLayer,
    gnn2: GatLayer,
    trunk_fc0: LinearLayer,
    trunk_ln0: LayerNormParams,
    trunk_fc1: LinearLayer,
    trunk_ln1: LayerNormParams,
    local_actor: LinearLayer,
}

impl DistilledGnnPolicy {
    /// Parses a flat little-endian `IRGN` weight binary exported by `rl/export_wasm_weights.py`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 40 {
            return Err(format!(
                "weight buffer too short ({} bytes, need >= 40)",
                bytes.len()
            ));
        }
        if &bytes[0..4] != MAGIC {
            return Err(format!(
                "invalid weight magic {:?} (expected {:?})",
                &bytes[0..4],
                MAGIC
            ));
        }
        let mut cursor = ByteReader::new(&bytes[4..]);
        let version = cursor.read_u32()?;
        if version != FORMAT_VERSION {
            return Err(format!(
                "unsupported weight format version {version} (expected {FORMAT_VERSION})"
            ));
        }

        let dims = GnnDims {
            coord_dim: cursor.read_u32()? as usize,
            coord_hidden: cursor.read_u32()? as usize,
            coord_actions: cursor.read_u32()? as usize,
            node_dim: cursor.read_u32()? as usize,
            focal_dim: cursor.read_u32()? as usize,
            gnn_dim: cursor.read_u32()? as usize,
            mlp_dim: cursor.read_u32()? as usize,
            local_actions: cursor.read_u32()? as usize,
        };
        if dims.coord_dim == 0
            || dims.coord_hidden == 0
            || dims.coord_actions == 0
            || dims.node_dim == 0
            || dims.focal_dim == 0
            || dims.gnn_dim == 0
            || dims.mlp_dim == 0
            || dims.local_actions == 0
        {
            return Err(format!("invalid zero dimension in header: {dims:?}"));
        }

        // CoordinatorPolicy
        let coord_fc0 = cursor.read_linear(dims.coord_hidden, dims.coord_dim)?;
        let coord_ln0 = cursor.read_layer_norm(dims.coord_hidden)?;
        let coord_fc1 = cursor.read_linear(dims.coord_hidden, dims.coord_hidden)?;
        let coord_ln1 = cursor.read_layer_norm(dims.coord_hidden)?;
        let coord_actor =
            cursor.read_linear(dims.coord_actions, dims.coord_hidden + dims.coord_dim)?;

        // LocalGnnActorCritic
        let node_fc = cursor.read_linear(dims.gnn_dim, dims.node_dim)?;
        let node_ln = cursor.read_layer_norm(dims.gnn_dim)?;
        let gnn1 = cursor.read_gat_layer(dims.gnn_dim)?;
        let gnn2 = cursor.read_gat_layer(dims.gnn_dim)?;
        let trunk_fc0 = cursor.read_linear(dims.mlp_dim, dims.gnn_dim * 2 + dims.focal_dim)?;
        let trunk_ln0 = cursor.read_layer_norm(dims.mlp_dim)?;
        let trunk_fc1 = cursor.read_linear(dims.mlp_dim, dims.mlp_dim)?;
        let trunk_ln1 = cursor.read_layer_norm(dims.mlp_dim)?;
        let local_actor =
            cursor.read_linear(dims.local_actions, dims.mlp_dim + dims.focal_dim)?;

        if cursor.remaining() != 0 {
            return Err(format!(
                "trailing {} unexpected bytes after weight payload",
                cursor.remaining()
            ));
        }

        Ok(Self {
            dims,
            coord_fc0,
            coord_ln0,
            coord_fc1,
            coord_ln1,
            coord_actor,
            node_fc,
            node_ln,
            gnn1,
            gnn2,
            trunk_fc0,
            trunk_ln0,
            trunk_fc1,
            trunk_ln1,
            local_actor,
        })
    }

    pub fn dims(&self) -> &GnnDims {
        &self.dims
    }

    /// Runs the Level-1 Coordinator forward pass, returning `(argmax_action, masked_logits)`.
    pub fn act_coordinator(&self, coord_feats: &[f32], coord_mask: &[bool]) -> (usize, Vec<f32>) {
        assert_eq!(
            coord_feats.len(),
            self.dims.coord_dim,
            "coord_feats length mismatch"
        );
        assert_eq!(
            coord_mask.len(),
            self.dims.coord_actions,
            "coord_mask length mismatch"
        );

        let mut h = self.coord_ln0.forward(&self.coord_fc0.forward(coord_feats));
        silu_in_place(&mut h);
        let mut h = self.coord_ln1.forward(&self.coord_fc1.forward(&h));
        silu_in_place(&mut h);

        let mut hf = Vec::with_capacity(self.dims.coord_hidden + self.dims.coord_dim);
        hf.extend_from_slice(&h);
        hf.extend_from_slice(coord_feats);

        let mut logits = self.coord_actor.forward(&hf);
        mask_and_argmax(&mut logits, coord_mask)
    }

    /// Runs the Level-2 Local GNN forward pass, returning `(argmax_action, masked_logits)`.
    pub fn act_local(
        &self,
        node_feats: &[f32],
        num_nodes: usize,
        adj_mask: &[f32],
        focal_feats: &[f32],
        action_mask: &[bool],
    ) -> (usize, Vec<f32>) {
        assert!(num_nodes >= 1, "num_nodes must be >= 1");
        assert_eq!(
            node_feats.len(),
            num_nodes * self.dims.node_dim,
            "node_feats length mismatch"
        );
        assert_eq!(
            adj_mask.len(),
            num_nodes * num_nodes,
            "adj_mask length mismatch"
        );
        assert_eq!(
            focal_feats.len(),
            self.dims.focal_dim,
            "focal_feats length mismatch"
        );
        assert_eq!(
            action_mask.len(),
            self.dims.local_actions,
            "action_mask length mismatch"
        );

        let mut h: Vec<Vec<f32>> = Vec::with_capacity(num_nodes);
        for i in 0..num_nodes {
            let nf = &node_feats[i * self.dims.node_dim..(i + 1) * self.dims.node_dim];
            let mut hi = self.node_ln.forward(&self.node_fc.forward(nf));
            silu_in_place(&mut hi);
            h.push(hi);
        }

        h = self.gnn1.forward(&h, adj_mask);
        h = self.gnn2.forward(&h, adj_mask);

        let focal_node = &h[0];
        let mut pool = vec![0.0_f32; self.dims.gnn_dim];
        let mut valid_count = 0.0_f32;
        for (i, hi) in h.iter().enumerate() {
            if adj_mask[i * num_nodes + i] > 0.5 {
                valid_count += 1.0;
                for c in 0..self.dims.gnn_dim {
                    pool[c] += hi[c];
                }
            }
        }
        let denom = valid_count.max(1.0);
        for v in &mut pool {
            *v /= denom;
        }

        let mut z_in = Vec::with_capacity(self.dims.gnn_dim * 2 + self.dims.focal_dim);
        z_in.extend_from_slice(focal_node);
        z_in.extend_from_slice(&pool);
        z_in.extend_from_slice(focal_feats);

        let mut z = self.trunk_ln0.forward(&self.trunk_fc0.forward(&z_in));
        silu_in_place(&mut z);
        let mut z = self.trunk_ln1.forward(&self.trunk_fc1.forward(&z));
        silu_in_place(&mut z);

        let mut zf = Vec::with_capacity(self.dims.mlp_dim + self.dims.focal_dim);
        zf.extend_from_slice(&z);
        zf.extend_from_slice(focal_feats);

        let mut logits = self.local_actor.forward(&zf);
        mask_and_argmax(&mut logits, action_mask)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu_in_place(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        *v = silu(*v);
    }
}

#[inline]
fn leaky_relu(x: f32, negative_slope: f32) -> f32 {
    if x >= 0.0 {
        x
    } else {
        x * negative_slope
    }
}

fn mask_and_argmax(logits: &mut [f32], mask: &[bool]) -> (usize, Vec<f32>) {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, (&allowed, logit)) in mask.iter().zip(logits.iter_mut()).enumerate() {
        if !allowed {
            *logit = NEG_INF_MASK;
        }
        if *logit > best_val {
            best_val = *logit;
            best_idx = i;
        }
    }
    (best_idx, logits.to_vec())
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.buf.len() {
            return Err(format!(
                "unexpected EOF reading u32 at offset {}",
                self.pos + 4
            ));
        }
        let arr: [u8; 4] = self.buf[self.pos..self.pos + 4]
            .try_into()
            .map_err(|_| "slice conversion failed".to_string())?;
        self.pos += 4;
        Ok(u32::from_le_bytes(arr))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "f32 count overflow".to_string())?;
        if self.pos + byte_len > self.buf.len() {
            return Err(format!(
                "unexpected EOF reading {count} f32s ({byte_len} bytes) at offset {}, remaining {}",
                self.pos + 4,
                self.remaining()
            ));
        }
        let mut out = Vec::with_capacity(count);
        for &chunk in self.buf[self.pos..self.pos + byte_len].as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        self.pos += byte_len;
        Ok(out)
    }

    fn read_linear(&mut self, out_dim: usize, in_dim: usize) -> Result<LinearLayer, String> {
        let weight = self.read_f32_vec(out_dim * in_dim)?;
        let bias = self.read_f32_vec(out_dim)?;
        Ok(LinearLayer {
            out_dim,
            in_dim,
            weight,
            bias,
        })
    }

    fn read_linear_no_bias(
        &mut self,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<LinearLayer, String> {
        let weight = self.read_f32_vec(out_dim * in_dim)?;
        Ok(LinearLayer {
            out_dim,
            in_dim,
            weight,
            bias: vec![0.0; out_dim],
        })
    }

    fn read_layer_norm(&mut self, dim: usize) -> Result<LayerNormParams, String> {
        let gamma = self.read_f32_vec(dim)?;
        let beta = self.read_f32_vec(dim)?;
        Ok(LayerNormParams { gamma, beta })
    }

    fn read_gat_layer(&mut self, dim: usize) -> Result<GatLayer, String> {
        let w_self = self.read_linear(dim, dim)?;
        let w_neigh = self.read_linear(dim, dim)?;
        let attn_src = self.read_linear_no_bias(1, dim)?;
        let attn_dst = self.read_linear_no_bias(1, dim)?;
        let norm = self.read_layer_norm(dim)?;
        Ok(GatLayer {
            w_self,
            w_neigh,
            attn_src,
            attn_dst,
            norm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_magic_and_truncated_buffers() {
        assert!(DistilledGnnPolicy::from_bytes(&[]).is_err());
        assert!(DistilledGnnPolicy::from_bytes(b"NOPE0000").is_err());
        let mut bad_ver = Vec::from(&MAGIC[..]);
        bad_ver.extend_from_slice(&99_u32.to_le_bytes());
        bad_ver.resize(40, 0);
        assert!(DistilledGnnPolicy::from_bytes(&bad_ver).is_err());
    }
}
