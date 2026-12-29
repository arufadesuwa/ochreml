// OchreML Spatial PPO Deep Reinforcement Learning Agent (TAG 124) (*≧ω≦*)
// Pure-Rust 3-Scale ResNet-UNet Actor-Critic with Factored Masked Spatial Policy
// (discrete action_type + masked 2D coordinate heatmap), GAE, Clipped PPO, AdamW, and .dit persistence.

use crate::device::DeviceType;
use crate::dit_io::{ByteReader, check_magic_and_tag, write_f32, write_header, write_usize};
use crate::error::{OchreError, OchreResult};
use crate::nn::optim::{AdamW, clip_grad_norm_};
use crate::nn::tensor::FastRng;
use crate::rl::spatial_unet::SpatialUNet;

/// Binary serialization tag for `SpatialPPO` in `.dit` files.
pub const TAG_RL_SPATIAL_PPO: u8 = 124;

/// Batch inference output from `SpatialPPO::act_batch`.
#[derive(Clone, Debug)]
pub struct SpatialActBatch {
    pub act_types: Vec<usize>,
    pub xy_flats: Vec<usize>,
    pub log_probs: Vec<f32>,
    pub values: Vec<f32>,
    /// Per-batch spatial probability heatmap `[batch * grid_size * grid_size]` for the chosen action.
    pub heatmaps: Vec<f32>,
}

/// Summary diagnostics returned by `SpatialPPO::update_rollout`.
#[derive(Clone, Debug)]
pub struct SpatialPpoMetrics {
    pub pi_loss: f32,
    pub vf_loss: f32,
    pub ent_type: f32,
    pub ent_xy: f32,
    pub approx_kl: f32,
}

/// Summary diagnostics returned by `SpatialPPO::bc_update` (Behavioral Cloning warmstart).
#[derive(Clone, Debug)]
pub struct SpatialBcMetrics {
    pub type_loss: f32,
    pub xy_loss: f32,
    pub vf_loss: f32,
    pub type_acc: f32,
    pub xy_acc: f32,
}

/// Numerically stable masked softmax + log-softmax + entropy over a single distribution row.
fn masked_categorical(logits: &[f32], mask: &[bool]) -> (Vec<f32>, Vec<f32>, f32, bool) {
    let n = logits.len();
    let mut max_v = f32::NEG_INFINITY;
    let mut any_valid = false;
    for i in 0..n {
        if mask[i] {
            any_valid = true;
            if logits[i] > max_v {
                max_v = logits[i];
            }
        }
    }
    if !any_valid {
        let mut probs = vec![0.0f32; n];
        let mut log_p = vec![-1e9f32; n];
        if n > 0 {
            probs[0] = 1.0;
            log_p[0] = 0.0;
        }
        return (probs, log_p, 0.0, false);
    }

    let mut exp_sum = 0.0f64;
    let mut exps = vec![0.0f64; n];
    for i in 0..n {
        if mask[i] {
            let e = f64::from(logits[i] - max_v).exp();
            exps[i] = e;
            exp_sum += e;
        }
    }
    let log_z = f64::from(max_v) + exp_sum.max(1e-30).ln();
    let inv_sum = 1.0 / exp_sum.max(1e-30);
    let mut probs = vec![0.0f32; n];
    let mut log_probs = vec![-1e9f32; n];
    let mut entropy = 0.0f64;
    for i in 0..n {
        if mask[i] {
            let p = exps[i] * inv_sum;
            let lp = f64::from(logits[i]) - log_z;
            probs[i] = p as f32;
            log_probs[i] = lp as f32;
            if p > 1e-30 {
                entropy -= p * lp;
            }
        }
    }
    (probs, log_probs, entropy as f32, true)
}

fn sample_from_probs(probs: &[f32], mask: &[bool], rng: &mut FastRng) -> usize {
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    let mut last_valid = 0usize;
    for (i, (&p, &m)) in probs.iter().zip(mask.iter()).enumerate() {
        if !m {
            continue;
        }
        last_valid = i;
        acc += p;
        if u <= acc {
            return i;
        }
    }
    last_valid
}

fn argmax_masked(logits: &[f32], mask: &[bool]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, (&v, &m)) in logits.iter().zip(mask.iter()).enumerate() {
        if m && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[inline]
fn grids_u8_to_f32(grids_u8: &[u8]) -> Vec<f32> {
    const INV_255: f32 = 1.0 / 255.0;
    grids_u8.iter().map(|&b| f32::from(b) * INV_255).collect()
}

fn read_u64(cur: &mut ByteReader<'_>) -> OchreResult<u64> {
    let bytes = cur.read_exact(8)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    Ok(u64::from_le_bytes(arr))
}

/// Pure-Rust Spatial ResNet-UNet Proximal Policy Optimization (`SpatialPPO`) agent (＾▽＾).
#[derive(Clone, Debug)]
pub struct SpatialPPO {
    pub net: SpatialUNet,
    pub spatial_action_offset: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_range: f32,
    pub vf_coef: f32,
    pub ent_type_coef: f32,
    pub ent_xy_coef: f32,
    pub max_grad_norm: f32,
    pub n_epochs: usize,
    pub batch_size: usize,
    pub total_updates: usize,
    pub seed: u64,
    opt: AdamW,
    rng: FastRng,
}

impl SpatialPPO {
    /// Creates a new `SpatialPPO` agent with a 3-scale ResNet-UNet backbone and AdamW optimizer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
        grid_size: usize,
        scalar_dim: usize,
        num_actions: usize,
        num_spatial_slots: usize,
        base_channels: usize,
        lr: f32,
        weight_decay: f32,
        gamma: f32,
        gae_lambda: f32,
        clip_range: f32,
        vf_coef: f32,
        ent_type_coef: f32,
        ent_xy_coef: f32,
        max_grad_norm: f32,
        n_epochs: usize,
        batch_size: usize,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        if num_actions < num_spatial_slots {
            return Err(OchreError::InvalidParameter(format!(
                "SpatialPPO num_actions ({num_actions}) must be >= num_spatial_slots ({num_spatial_slots}) ( >_< )"
            )));
        }
        if !lr.is_finite() || lr <= 0.0 || !clip_range.is_finite() || clip_range <= 0.0 {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO lr and clip_range must be finite and > 0 ( >_< )".to_string(),
            ));
        }
        if n_epochs == 0 || batch_size == 0 {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO n_epochs and batch_size must be >= 1 ( >_< )".to_string(),
            ));
        }
        let mut rng = FastRng::new(seed);
        let net_seed = rng.next_u64();
        let net = SpatialUNet::new(
            in_channels,
            grid_size,
            scalar_dim,
            num_actions,
            num_spatial_slots,
            base_channels,
            net_seed,
            device.clone(),
        )?;
        let opt = AdamW::with_lr(lr, weight_decay, device)?;
        let spatial_action_offset = num_actions - num_spatial_slots;

        Ok(Self {
            net,
            spatial_action_offset,
            lr,
            weight_decay,
            gamma,
            gae_lambda,
            clip_range,
            vf_coef,
            ent_type_coef,
            ent_xy_coef,
            max_grad_norm,
            n_epochs,
            batch_size,
            total_updates: 0,
            seed,
            opt,
            rng,
        })
    }

    /// Updates optimizer learning rate (e.g. for cosine decay schedules).
    pub fn set_lr(&mut self, lr: f32) -> OchreResult<()> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "SpatialPPO lr ({lr}) must be finite and > 0 ( >_< )"
            )));
        }
        self.lr = lr;
        self.opt.lr = lr;
        Ok(())
    }

    /// Updates entropy coefficients for action-type and spatial-coordinate heads.
    pub fn set_entropy_coefs(&mut self, ent_type_coef: f32, ent_xy_coef: f32) -> OchreResult<()> {
        if !ent_type_coef.is_finite()
            || ent_type_coef < 0.0
            || !ent_xy_coef.is_finite()
            || ent_xy_coef < 0.0
        {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO entropy coefficients must be finite and >= 0 ( >_< )".to_string(),
            ));
        }
        self.ent_type_coef = ent_type_coef;
        self.ent_xy_coef = ent_xy_coef;
        Ok(())
    }

    /// Evaluates state values `V(s)` for a batch of `uint8` grids and float scalars (e.g. GAE bootstrap).
    pub fn predict_values(
        &self,
        grids_u8: &[u8],
        scalars: &[f32],
        batch: usize,
    ) -> OchreResult<Vec<f32>> {
        self.validate_batch_inputs(grids_u8.len(), scalars.len(), batch)?;
        let grids_f32 = grids_u8_to_f32(grids_u8);
        let out = self.net.forward_infer(&grids_f32, scalars, batch)?;
        Ok(out.values)
    }

    /// Selects masked `(action_type, xy_flat)` actions for a batch of spatial environments.
    pub fn act_batch(
        &mut self,
        grids_u8: &[u8],
        scalars: &[f32],
        type_masks: &[bool],
        spatial_masks: &[bool],
        batch: usize,
        deterministic: bool,
    ) -> OchreResult<SpatialActBatch> {
        self.validate_batch_inputs(grids_u8.len(), scalars.len(), batch)?;
        let n_act = self.net.num_actions;
        let n_slots = self.net.num_spatial_slots;
        let hw = self.net.grid_size * self.net.grid_size;
        if type_masks.len() != batch * n_act || spatial_masks.len() != batch * n_slots * hw {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO mask buffer dimensions do not match batch shape ( >_< )".to_string(),
            ));
        }

        let grids_f32 = grids_u8_to_f32(grids_u8);
        let out = self.net.forward_infer(&grids_f32, scalars, batch)?;

        let mut act_types = Vec::with_capacity(batch);
        let mut xy_flats = Vec::with_capacity(batch);
        let mut log_probs = Vec::with_capacity(batch);
        let mut heatmaps = vec![0.0f32; batch * hw];

        for b in 0..batch {
            let t_logits = &out.type_logits[b * n_act..(b + 1) * n_act];
            let t_mask = &type_masks[b * n_act..(b + 1) * n_act];
            let (t_probs, t_logp, _, _) = masked_categorical(t_logits, t_mask);
            let act_t = if deterministic {
                argmax_masked(t_logits, t_mask)
            } else {
                sample_from_probs(&t_probs, t_mask, &mut self.rng)
            };
            let mut lp = t_logp[act_t];

            let xy = if act_t >= self.spatial_action_offset {
                let slot = act_t - self.spatial_action_offset;
                let s_off = (b * n_slots + slot) * hw;
                let s_logits = &out.spatial_logits[s_off..s_off + hw];
                let s_mask = &spatial_masks[s_off..s_off + hw];
                let (s_probs, s_logp, _, valid) = masked_categorical(s_logits, s_mask);
                let chosen = if !valid {
                    0
                } else if deterministic {
                    argmax_masked(s_logits, s_mask)
                } else {
                    sample_from_probs(&s_probs, s_mask, &mut self.rng)
                };
                if valid {
                    lp += s_logp[chosen];
                    heatmaps[b * hw..(b + 1) * hw].copy_from_slice(&s_probs);
                }
                chosen
            } else {
                0
            };

            act_types.push(act_t);
            xy_flats.push(xy);
            log_probs.push(lp);
        }

        Ok(SpatialActBatch {
            act_types,
            xy_flats,
            log_probs,
            values: out.values,
            heatmaps,
        })
    }

    /// Runs GAE advantage estimation + multi-epoch clipped PPO minibatch updates over a `(n_steps, n_envs)` rollout.
    #[allow(clippy::too_many_arguments)]
    pub fn update_rollout(
        &mut self,
        grids_u8: &[u8],
        scalars: &[f32],
        type_masks: &[bool],
        spatial_masks: &[bool],
        act_types: &[usize],
        xy_flats: &[usize],
        old_log_probs: &[f32],
        rewards: &[f32],
        dones: &[f32],
        values: &[f32],
        last_values: &[f32],
        n_steps: usize,
        n_envs: usize,
    ) -> OchreResult<SpatialPpoMetrics> {
        let total = n_steps * n_envs;
        if total == 0 || last_values.len() != n_envs {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO update_rollout requires n_steps > 0, n_envs > 0, and last_values.len() == n_envs ( >_< )".to_string(),
            ));
        }
        self.validate_batch_inputs(grids_u8.len(), scalars.len(), total)?;
        let n_act = self.net.num_actions;
        let n_slots = self.net.num_spatial_slots;
        let hw = self.net.grid_size * self.net.grid_size;
        if type_masks.len() != total * n_act
            || spatial_masks.len() != total * n_slots * hw
            || act_types.len() != total
            || xy_flats.len() != total
            || old_log_probs.len() != total
            || rewards.len() != total
            || dones.len() != total
            || values.len() != total
        {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO rollout array lengths do not match n_steps * n_envs ( >_< )"
                    .to_string(),
            ));
        }

        // 1) Compute GAE advantages & returns over [n_steps, n_envs]
        let mut advantages = vec![0.0f32; total];
        let mut returns = vec![0.0f32; total];
        let mut gae = vec![0.0f32; n_envs];
        for t in (0..n_steps).rev() {
            for e in 0..n_envs {
                let idx = t * n_envs + e;
                let next_v = if t + 1 == n_steps {
                    last_values[e]
                } else {
                    values[(t + 1) * n_envs + e]
                };
                let non_term = 1.0 - dones[idx];
                let delta = rewards[idx] + self.gamma * next_v * non_term - values[idx];
                gae[e] = delta + self.gamma * self.gae_lambda * non_term * gae[e];
                advantages[idx] = gae[e];
                returns[idx] = gae[e] + values[idx];
            }
        }

        // Normalize advantages
        let mean_adv = advantages.iter().map(|&a| f64::from(a)).sum::<f64>() / (total as f64);
        let var_adv = advantages
            .iter()
            .map(|&a| {
                let d = f64::from(a) - mean_adv;
                d * d
            })
            .sum::<f64>()
            / (total as f64);
        let inv_std = 1.0 / (var_adv.sqrt() as f32 + 1e-8);
        for a in &mut advantages {
            *a = (*a - mean_adv as f32) * inv_std;
        }

        // 2) Shuffled minibatch PPO updates
        let epoch_orders = self.build_epoch_orders(total, self.n_epochs);
        let spatial_action_offset = self.spatial_action_offset;
        let clip_range = self.clip_range;
        let vf_coef = self.vf_coef;
        let ent_type_coef = self.ent_type_coef;
        let ent_xy_coef = self.ent_xy_coef;

        let mut pi_sum = 0.0f64;
        let mut vf_sum = 0.0f64;
        let mut et_sum = 0.0f64;
        let mut ex_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut mb_count = 0usize;

        self.run_minibatch_epochs(
            grids_u8,
            scalars,
            &epoch_orders,
            |chunk, out, d_type_logits, d_spatial_logits, d_values| {
                let bsz = chunk.len();
                let inv_b = 1.0f32 / (bsz as f32);
                let mut mb_pi = 0.0f64;
                let mut mb_vf = 0.0f64;
                let mut mb_et = 0.0f64;
                let mut mb_ex = 0.0f64;
                let mut mb_kl = 0.0f64;

                for (bi, &idx) in chunk.iter().enumerate() {
                    let act_t = act_types[idx];
                    let xy = xy_flats[idx];
                    let adv = advantages[idx];
                    let ret = returns[idx];
                    let old_lp = old_log_probs[idx];

                    let t_logits = &out.type_logits[bi * n_act..(bi + 1) * n_act];
                    let t_mask = &type_masks[idx * n_act..(idx + 1) * n_act];
                    let (t_probs, t_logp, ent_t, _) = masked_categorical(t_logits, t_mask);

                    let is_spatial = act_t >= spatial_action_offset;
                    let (s_probs, s_logp, ent_xy, s_valid, slot) = if is_spatial {
                        let sl = act_t - spatial_action_offset;
                        let s_off = (bi * n_slots + sl) * hw;
                        let m_off = (idx * n_slots + sl) * hw;
                        let (sp, slp, se, sv) = masked_categorical(
                            &out.spatial_logits[s_off..s_off + hw],
                            &spatial_masks[m_off..m_off + hw],
                        );
                        (sp, slp, se, sv, sl)
                    } else {
                        (Vec::new(), Vec::new(), 0.0, false, 0)
                    };

                    let new_lp = t_logp[act_t] + if s_valid { s_logp[xy] } else { 0.0 };
                    let log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0);
                    let ratio = log_ratio.exp();

                    let unclipped = -adv * ratio;
                    let clipped_ratio = ratio.clamp(1.0 - clip_range, 1.0 + clip_range);
                    let clipped = -adv * clipped_ratio;
                    let pi_loss = unclipped.max(clipped);

                    // Exact subgradient of max(-adv * r, -adv * clamp(r)) w.r.t. log_prob
                    let use_unclipped = if adv >= 0.0 {
                        ratio <= 1.0 + clip_range
                    } else {
                        ratio >= 1.0 - clip_range
                    };
                    let d_logp = if use_unclipped {
                        (-adv * ratio) * inv_b
                    } else {
                        0.0
                    };

                    // Type head logits gradient (policy + entropy)
                    let dt_row = &mut d_type_logits[bi * n_act..(bi + 1) * n_act];
                    let ent_t_scale = -ent_type_coef * inv_b;
                    for i in 0..n_act {
                        if !t_mask[i] {
                            continue;
                        }
                        let ind = if i == act_t { 1.0 } else { 0.0 };
                        let mut g = d_logp * (ind - t_probs[i]);
                        if t_probs[i] > 1e-30 {
                            g += ent_t_scale * (-t_probs[i] * (t_logp[i] + ent_t));
                        }
                        dt_row[i] = g;
                    }

                    // Spatial head logits gradient (only for chosen spatial slot when valid)
                    if s_valid {
                        let s_off = (bi * n_slots + slot) * hw;
                        let m_off = (idx * n_slots + slot) * hw;
                        let ds_row = &mut d_spatial_logits[s_off..s_off + hw];
                        let s_mask = &spatial_masks[m_off..m_off + hw];
                        let ent_x_scale = -ent_xy_coef * inv_b;
                        for i in 0..hw {
                            if !s_mask[i] {
                                continue;
                            }
                            let ind = if i == xy { 1.0 } else { 0.0 };
                            let mut g = d_logp * (ind - s_probs[i]);
                            if s_probs[i] > 1e-30 {
                                g += ent_x_scale * (-s_probs[i] * (s_logp[i] + ent_xy));
                            }
                            ds_row[i] = g;
                        }
                    }

                    // Value head gradient: 0.5 * vf_coef * (v - ret)^2 / B
                    let v_err = out.values[bi] - ret;
                    d_values[bi] = vf_coef * v_err * inv_b;

                    mb_pi += f64::from(pi_loss);
                    mb_vf += 0.5 * f64::from(v_err * v_err);
                    mb_et += f64::from(ent_t);
                    mb_ex += f64::from(ent_xy);
                    mb_kl += f64::from((ratio - 1.0) - log_ratio);
                }

                let denom = bsz as f64;
                pi_sum += mb_pi / denom;
                vf_sum += mb_vf / denom;
                et_sum += mb_et / denom;
                ex_sum += mb_ex / denom;
                kl_sum += mb_kl / denom;
                mb_count += 1;
            },
        )?;

        self.total_updates = self.total_updates.saturating_add(1);
        let denom = mb_count.max(1) as f64;
        Ok(SpatialPpoMetrics {
            pi_loss: (pi_sum / denom) as f32,
            vf_loss: (vf_sum / denom) as f32,
            ent_type: (et_sum / denom) as f32,
            ent_xy: (ex_sum / denom) as f32,
            approx_kl: (kl_sum / denom) as f32,
        })
    }

    /// Runs supervised Behavioral Cloning (masked cross-entropy + optional critic MSE) over expert demonstrations
    /// on CPU or VRAM-resident CUDA (`SpatialUNet` + AdamW) (＾▽＾).
    #[allow(clippy::too_many_arguments)]
    pub fn bc_update(
        &mut self,
        grids_u8: &[u8],
        scalars: &[f32],
        type_masks: &[bool],
        spatial_masks: &[bool],
        target_act_types: &[usize],
        target_xy_flats: &[usize],
        target_values: Option<&[f32]>,
        n_epochs: usize,
        spatial_loss_weight: f32,
        value_loss_weight: f32,
    ) -> OchreResult<SpatialBcMetrics> {
        let total = target_act_types.len();
        if total == 0 || n_epochs == 0 {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO bc_update requires at least 1 sample and n_epochs >= 1 ( >_< )"
                    .to_string(),
            ));
        }
        self.validate_batch_inputs(grids_u8.len(), scalars.len(), total)?;
        let n_act = self.net.num_actions;
        let n_slots = self.net.num_spatial_slots;
        let hw = self.net.grid_size * self.net.grid_size;
        if type_masks.len() != total * n_act
            || spatial_masks.len() != total * n_slots * hw
            || target_xy_flats.len() != total
            || target_values.is_some_and(|tv| tv.len() != total)
        {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO bc_update array lengths do not match batch size ( >_< )".to_string(),
            ));
        }

        let epoch_orders = self.build_epoch_orders(total, n_epochs);
        let spatial_action_offset = self.spatial_action_offset;
        let mut type_loss_sum = 0.0f64;
        let mut xy_loss_sum = 0.0f64;
        let mut vf_loss_sum = 0.0f64;
        let mut type_hits = 0usize;
        let mut type_total = 0usize;
        let mut xy_hits = 0usize;
        let mut xy_total = 0usize;

        self.run_minibatch_epochs(
            grids_u8,
            scalars,
            &epoch_orders,
            |chunk, out, d_type_logits, d_spatial_logits, d_values| {
                let bsz = chunk.len();
                let inv_b = 1.0f32 / (bsz as f32);

                for (bi, &idx) in chunk.iter().enumerate() {
                    let act_t = target_act_types[idx].min(n_act - 1);
                    let xy = target_xy_flats[idx].min(hw - 1);

                    let t_logits = &out.type_logits[bi * n_act..(bi + 1) * n_act];
                    let t_mask = &type_masks[idx * n_act..(idx + 1) * n_act];
                    let (t_probs, t_logp, _, t_valid) = masked_categorical(t_logits, t_mask);

                    if t_valid && t_mask[act_t] {
                        type_loss_sum += f64::from(-t_logp[act_t]);
                        let mut best_a = act_t;
                        let mut best_v = f32::NEG_INFINITY;
                        for i in 0..n_act {
                            if t_mask[i] && t_logits[i] > best_v {
                                best_v = t_logits[i];
                                best_a = i;
                            }
                        }
                        if best_a == act_t {
                            type_hits += 1;
                        }
                        type_total += 1;

                        let dt_row = &mut d_type_logits[bi * n_act..(bi + 1) * n_act];
                        for i in 0..n_act {
                            if !t_mask[i] {
                                continue;
                            }
                            let ind = if i == act_t { 1.0 } else { 0.0 };
                            dt_row[i] = (t_probs[i] - ind) * inv_b;
                        }
                    }

                    if act_t >= spatial_action_offset {
                        let slot = act_t - spatial_action_offset;
                        if slot < n_slots {
                            let s_off = (bi * n_slots + slot) * hw;
                            let m_off = (idx * n_slots + slot) * hw;
                            let s_logits = &out.spatial_logits[s_off..s_off + hw];
                            let s_mask = &spatial_masks[m_off..m_off + hw];
                            let (s_probs, s_logp, _, s_valid) =
                                masked_categorical(s_logits, s_mask);

                            if s_valid && s_mask[xy] {
                                xy_loss_sum += f64::from(-s_logp[xy]);
                                let mut best_xy = xy;
                                let mut best_sv = f32::NEG_INFINITY;
                                for i in 0..hw {
                                    if s_mask[i] && s_logits[i] > best_sv {
                                        best_sv = s_logits[i];
                                        best_xy = i;
                                    }
                                }
                                if best_xy == xy {
                                    xy_hits += 1;
                                }
                                xy_total += 1;

                                let ds_row = &mut d_spatial_logits[s_off..s_off + hw];
                                let scale = spatial_loss_weight * inv_b;
                                for i in 0..hw {
                                    if !s_mask[i] {
                                        continue;
                                    }
                                    let ind = if i == xy { 1.0 } else { 0.0 };
                                    ds_row[i] = (s_probs[i] - ind) * scale;
                                }
                            }
                        }
                    }

                    if let Some(tv) = target_values {
                        let v_err = out.values[bi] - tv[idx];
                        d_values[bi] = value_loss_weight * v_err * inv_b;
                        vf_loss_sum += 0.5 * f64::from(v_err * v_err);
                    }
                }
            },
        )?;

        self.total_updates = self.total_updates.saturating_add(1);
        let t_den = type_total.max(1) as f64;
        let x_den = xy_total.max(1) as f64;
        let v_den = (total * n_epochs).max(1) as f64;
        Ok(SpatialBcMetrics {
            type_loss: (type_loss_sum / t_den) as f32,
            xy_loss: (xy_loss_sum / x_den) as f32,
            vf_loss: if target_values.is_some() {
                (vf_loss_sum / v_den) as f32
            } else {
                0.0
            },
            type_acc: (type_hits as f64 / t_den) as f32,
            xy_acc: if xy_total > 0 {
                (xy_hits as f64 / x_den) as f32
            } else {
                0.0
            },
        })
    }

    fn build_epoch_orders(&mut self, total: usize, n_epochs: usize) -> Vec<Vec<usize>> {
        let mut indices: Vec<usize> = (0..total).collect();
        let mut epoch_orders = Vec::with_capacity(n_epochs);
        for _ in 0..n_epochs {
            for i in (1..total).rev() {
                let j = (self.rng.next_u64() as usize) % (i + 1);
                indices.swap(i, j);
            }
            epoch_orders.push(indices.clone());
        }
        epoch_orders
    }

    /// Executes shuffled minibatch forward + custom loss/gradient callback + backward + clipped AdamW
    /// on VRAM-resident CUDA (when available) or CPU.
    fn run_minibatch_epochs<F>(
        &mut self,
        grids_u8: &[u8],
        scalars: &[f32],
        epoch_orders: &[Vec<usize>],
        mut on_minibatch: F,
    ) -> OchreResult<()>
    where
        F: FnMut(
            &[usize],
            &crate::rl::spatial_unet::SpatialUNetOutput,
            &mut [f32],
            &mut [f32],
            &mut [f32],
        ),
    {
        let n_act = self.net.num_actions;
        let n_slots = self.net.num_spatial_slots;
        let hw = self.net.grid_size * self.net.grid_size;
        let grid_stride = self.net.in_channels * hw;
        let sc_stride = self.net.scalar_dim;
        let total = epoch_orders.first().map_or(0, Vec::len);

        #[cfg(feature = "cuda-dynamic")]
        if let DeviceType::Gpu(gpu_id) = self.net.device {
            let max_bs = self.batch_size.min(total);
            let (mut opt_step, mut opt_m, mut opt_v) = self.opt.export_state();
            let mut mb_grids = vec![0.0f32; max_bs * grid_stride];
            let mut mb_scalars = vec![0.0f32; max_bs * sc_stride];

            match crate::backends::cuda_spatial::cuda_spatial_ppo_train_rollout(
                gpu_id,
                &mut self.net,
                &mut opt_step,
                &mut opt_m,
                &mut opt_v,
                self.opt.lr,
                self.opt.beta1,
                self.opt.beta2,
                self.opt.eps,
                self.opt.weight_decay,
                self.max_grad_norm,
                max_bs,
                |run_mb| {
                    for order in epoch_orders {
                        for chunk in order.chunks(self.batch_size) {
                            let bsz = chunk.len();
                            for (bi, &idx) in chunk.iter().enumerate() {
                                let src_g = &grids_u8[idx * grid_stride..(idx + 1) * grid_stride];
                                let dst_g = &mut mb_grids[bi * grid_stride..(bi + 1) * grid_stride];
                                for (d, &s) in dst_g.iter_mut().zip(src_g.iter()) {
                                    *d = f32::from(s) * (1.0 / 255.0);
                                }
                                mb_scalars[bi * sc_stride..(bi + 1) * sc_stride].copy_from_slice(
                                    &scalars[idx * sc_stride..(idx + 1) * sc_stride],
                                );
                            }
                            run_mb(
                                &mb_grids[..bsz * grid_stride],
                                &mb_scalars[..bsz * sc_stride],
                                bsz,
                                &mut |out, d_t, d_s, d_v| {
                                    on_minibatch(chunk, out, d_t, d_s, d_v);
                                },
                            )?;
                        }
                    }
                    Ok(())
                },
            ) {
                Some(Ok(())) => {
                    self.opt.restore_state(opt_step, &opt_m, &opt_v);
                    return Ok(());
                }
                Some(Err(e)) if std::env::var_os("OCHREML_DEBUG").is_some() => {
                    eprintln!("[ochreml] SpatialPPO CUDA train fallback to CPU: {e}");
                }
                _ => {}
            }
        }

        for order in epoch_orders {
            for chunk in order.chunks(self.batch_size) {
                let bsz = chunk.len();
                let mut mb_grids = vec![0.0f32; bsz * grid_stride];
                let mut mb_scalars = vec![0.0f32; bsz * sc_stride];
                for (bi, &idx) in chunk.iter().enumerate() {
                    let src_g = &grids_u8[idx * grid_stride..(idx + 1) * grid_stride];
                    let dst_g = &mut mb_grids[bi * grid_stride..(bi + 1) * grid_stride];
                    for (d, &s) in dst_g.iter_mut().zip(src_g.iter()) {
                        *d = f32::from(s) * (1.0 / 255.0);
                    }
                    mb_scalars[bi * sc_stride..(bi + 1) * sc_stride]
                        .copy_from_slice(&scalars[idx * sc_stride..(idx + 1) * sc_stride]);
                }

                let (out, cache) = self.net.forward_train(&mb_grids, &mb_scalars, bsz)?;
                let mut d_type_logits = vec![0.0f32; bsz * n_act];
                let mut d_spatial_logits = vec![0.0f32; bsz * n_slots * hw];
                let mut d_values = vec![0.0f32; bsz];

                on_minibatch(
                    chunk,
                    &out,
                    &mut d_type_logits,
                    &mut d_spatial_logits,
                    &mut d_values,
                );

                let mut grads =
                    self.net
                        .backward(&d_type_logits, &d_spatial_logits, &d_values, &cache)?;
                if self.max_grad_norm > 0.0 {
                    let mut g_refs: Vec<&mut [f32]> =
                        grads.iter_mut().map(|g| g.as_mut_slice()).collect();
                    clip_grad_norm_(&mut g_refs, self.max_grad_norm);
                }
                let mut p_refs = self.net.param_slices_mut();
                let g_immut: Vec<&[f32]> = grads.iter().map(|g| g.as_slice()).collect();
                self.opt.step_slices(&mut p_refs, &g_immut)?;
            }
        }
        Ok(())
    }

    fn validate_batch_inputs(
        &self,
        grids_len: usize,
        scalars_len: usize,
        batch: usize,
    ) -> OchreResult<()> {
        if batch == 0 {
            return Err(OchreError::InvalidParameter(
                "SpatialPPO batch size must be >= 1 ( >_< )".to_string(),
            ));
        }
        let exp_g = batch * self.net.in_channels * self.net.grid_size * self.net.grid_size;
        let exp_s = batch * self.net.scalar_dim;
        if grids_len != exp_g || scalars_len != exp_s {
            return Err(OchreError::InvalidParameter(format!(
                "SpatialPPO expected grids={exp_g} and scalars={exp_s}, got grids={grids_len} and scalars={scalars_len} ( >_< )"
            )));
        }
        Ok(())
    }

    /// Serializes `SpatialPPO` hyperparameters, weights, and RNG state into `DIT\x01` binary bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_SPATIAL_PPO);
        write_usize(&mut buf, self.net.in_channels);
        write_usize(&mut buf, self.net.grid_size);
        write_usize(&mut buf, self.net.scalar_dim);
        write_usize(&mut buf, self.net.num_actions);
        write_usize(&mut buf, self.net.num_spatial_slots);
        write_usize(&mut buf, self.net.base_ch);
        write_f32(&mut buf, self.lr);
        write_f32(&mut buf, self.weight_decay);
        write_f32(&mut buf, self.gamma);
        write_f32(&mut buf, self.gae_lambda);
        write_f32(&mut buf, self.clip_range);
        write_f32(&mut buf, self.vf_coef);
        write_f32(&mut buf, self.ent_type_coef);
        write_f32(&mut buf, self.ent_xy_coef);
        write_f32(&mut buf, self.max_grad_norm);
        write_usize(&mut buf, self.n_epochs);
        write_usize(&mut buf, self.batch_size);
        write_usize(&mut buf, self.total_updates);
        buf.extend_from_slice(&self.seed.to_le_bytes());
        self.net.serialize(&mut buf);
        buf
    }

    /// Deserializes `SpatialPPO` from `DIT\x01` binary bytes onto `device`.
    pub fn from_bytes(data: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut cur = ByteReader::new(data);
        check_magic_and_tag(&mut cur, TAG_RL_SPATIAL_PPO)?;
        let in_channels = cur.read_usize()?;
        let grid_size = cur.read_usize()?;
        let scalar_dim = cur.read_usize()?;
        let num_actions = cur.read_usize()?;
        let num_spatial_slots = cur.read_usize()?;
        let base_ch = cur.read_usize()?;
        let lr = cur.read_f32()?;
        let weight_decay = cur.read_f32()?;
        let gamma = cur.read_f32()?;
        let gae_lambda = cur.read_f32()?;
        let clip_range = cur.read_f32()?;
        let vf_coef = cur.read_f32()?;
        let ent_type_coef = cur.read_f32()?;
        let ent_xy_coef = cur.read_f32()?;
        let max_grad_norm = cur.read_f32()?;
        let n_epochs = cur.read_usize()?;
        let batch_size = cur.read_usize()?;
        let total_updates = cur.read_usize()?;
        let rng_state = read_u64(&mut cur)?;

        let mut agent = Self::new(
            in_channels,
            grid_size,
            scalar_dim,
            num_actions,
            num_spatial_slots,
            base_ch,
            lr,
            weight_decay,
            gamma,
            gae_lambda,
            clip_range,
            vf_coef,
            ent_type_coef,
            ent_xy_coef,
            max_grad_norm,
            n_epochs,
            batch_size,
            rng_state,
            device,
        )?;
        agent.total_updates = total_updates;
        agent.net.deserialize(&mut cur)?;
        Ok(agent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spatial_unet_finite_diff_gradients() {
        let mut net = SpatialUNet::new(4, 8, 6, 5, 3, 8, 7, DeviceType::Cpu).unwrap();
        let batch = 2usize;
        let mut rng = FastRng::new(123);
        let grid: Vec<f32> = (0..batch * 4 * 8 * 8)
            .map(|_| rng.next_f32() - 0.5)
            .collect();
        let scalars: Vec<f32> = (0..batch * 6).map(|_| rng.next_f32() - 0.5).collect();

        let d_type: Vec<f32> = (0..batch * 5).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let d_sp: Vec<f32> = (0..batch * 3 * 64)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let d_val: Vec<f32> = (0..batch).map(|_| rng.next_f32() * 2.0 - 1.0).collect();

        let scalar_loss = |n: &SpatialUNet| -> f64 {
            let out = n.forward_infer(&grid, &scalars, batch).unwrap();
            let l1: f64 = out
                .type_logits
                .iter()
                .zip(d_type.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let l2: f64 = out
                .spatial_logits
                .iter()
                .zip(d_sp.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let l3: f64 = out
                .values
                .iter()
                .zip(d_val.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            l1 + l2 + l3
        };

        let (_, cache) = net.forward_train(&grid, &scalars, batch).unwrap();
        let grads = net.backward(&d_type, &d_sp, &d_val, &cache).unwrap();

        let eps = 1e-3f32;
        // Spot-check gradients across EVERY major module (scalar_proj, stem, enc64, down32, bot16, up64, dec64, type_head, value_head, spatial_head)
        let check_tensors = [0usize, 2, 3, 5, 11, 23, 35, 44, 53, 57, 61, 62];
        for &p_idx in &check_tensors {
            let idx = 0usize;
            let orig = net.param_slices_mut()[p_idx][idx];
            net.param_slices_mut()[p_idx][idx] = orig + eps;
            let lp = scalar_loss(&net);
            net.param_slices_mut()[p_idx][idx] = orig - eps;
            let lm = scalar_loss(&net);
            net.param_slices_mut()[p_idx][idx] = orig;

            let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
            let ag = grads[p_idx][idx];
            let err = (fd - ag).abs() / (fd.abs().max(ag.abs()).max(1.0));
            assert!(
                err < 2e-2,
                "Gradient mismatch on param {p_idx}: fd={fd}, ag={ag}, rel_err={err}"
            );
        }
    }

    #[test]
    fn test_spatial_ppo_act_update_and_dit_roundtrip() {
        let mut agent = SpatialPPO::new(
            4,
            8,
            6,
            5,
            3,
            8,
            3e-4,
            1e-4,
            0.99,
            0.95,
            0.2,
            0.5,
            0.02,
            0.002,
            0.5,
            2,
            4,
            42,
            DeviceType::Cpu,
        )
        .unwrap();

        let n_steps = 4usize;
        let n_envs = 2usize;
        let total = n_steps * n_envs;
        let hw = 64usize;
        let grids_u8 = vec![128u8; total * 4 * hw];
        let scalars = vec![0.25f32; total * 6];
        // Mask out action 1 and most spatial tiles to prove strict legality
        let mut type_masks = vec![false; total * 5];
        let mut spatial_masks = vec![false; total * 3 * hw];
        for b in 0..total {
            type_masks[b * 5] = true;
            type_masks[b * 5 + 2] = true;
            type_masks[b * 5 + 4] = true;
            spatial_masks[(b * 3) * hw + 7] = true;
            spatial_masks[(b * 3) * hw + 19] = true;
            spatial_masks[(b * 3 + 2) * hw + 42] = true;
        }

        let act = agent
            .act_batch(
                &grids_u8,
                &scalars,
                &type_masks,
                &spatial_masks,
                total,
                false,
            )
            .unwrap();
        for b in 0..total {
            assert!(type_masks[b * 5 + act.act_types[b]]);
            if act.act_types[b] >= 2 {
                let slot = act.act_types[b] - 2;
                assert!(spatial_masks[(b * 3 + slot) * hw + act.xy_flats[b]]);
            }
        }

        let rewards = vec![1.0f32; total];
        let dones = vec![0.0f32; total];
        let last_values = vec![0.5f32; n_envs];
        let m = agent
            .update_rollout(
                &grids_u8,
                &scalars,
                &type_masks,
                &spatial_masks,
                &act.act_types,
                &act.xy_flats,
                &act.log_probs,
                &rewards,
                &dones,
                &act.values,
                &last_values,
                n_steps,
                n_envs,
            )
            .unwrap();
        assert!(m.pi_loss.is_finite() && m.vf_loss.is_finite());
        assert_eq!(agent.total_updates, 1);

        // .dit round-trip parity check
        let bytes = agent.to_bytes();
        let mut loaded = SpatialPPO::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        let a1 = agent
            .act_batch(
                &grids_u8[..4 * hw],
                &scalars[..6],
                &type_masks[..5],
                &spatial_masks[..3 * hw],
                1,
                true,
            )
            .unwrap();
        let a2 = loaded
            .act_batch(
                &grids_u8[..4 * hw],
                &scalars[..6],
                &type_masks[..5],
                &spatial_masks[..3 * hw],
                1,
                true,
            )
            .unwrap();
        assert_eq!(a1.act_types, a2.act_types);
        assert_eq!(a1.xy_flats, a2.xy_flats);
        assert!((a1.values[0] - a2.values[0]).abs() < 1e-6);
    }

    #[test]
    fn test_spatial_ppo_bc_update_reduces_loss_and_learns_expert() {
        let mut agent = SpatialPPO::new(
            4,
            8,
            6,
            5,
            3,
            8,
            5e-3,
            0.0,
            0.99,
            0.95,
            0.2,
            0.5,
            0.01,
            0.001,
            1.0,
            2,
            4,
            99,
            DeviceType::Cpu,
        )
        .unwrap();

        let n = 8usize;
        let hw = 64usize;
        let mut grids_u8 = vec![0u8; n * 4 * hw];
        let mut scalars = vec![0.0f32; n * 6];
        let mut target_acts = vec![0usize; n];
        let mut target_xys = vec![0usize; n];
        let mut target_vals = vec![0.0f32; n];

        for b in 0..n {
            let cls = b % 2;
            let fill = if cls == 0 { 40u8 } else { 220u8 };
            grids_u8[b * 4 * hw..(b + 1) * 4 * hw].fill(fill);
            scalars[b * 6] = if cls == 0 { -1.0 } else { 1.0 };
            target_acts[b] = if cls == 0 { 2 } else { 4 };
            target_xys[b] = if cls == 0 { 9 } else { 54 };
            target_vals[b] = if cls == 0 { 1.5 } else { 4.5 };
        }
        let type_masks = vec![true; n * 5];
        let spatial_masks = vec![true; n * 3 * hw];

        let m1 = agent
            .bc_update(
                &grids_u8,
                &scalars,
                &type_masks,
                &spatial_masks,
                &target_acts,
                &target_xys,
                Some(&target_vals),
                2,
                1.0,
                0.5,
            )
            .unwrap();
        let m2 = agent
            .bc_update(
                &grids_u8,
                &scalars,
                &type_masks,
                &spatial_masks,
                &target_acts,
                &target_xys,
                Some(&target_vals),
                12,
                1.0,
                0.5,
            )
            .unwrap();

        assert!(m2.type_loss < m1.type_loss);
        assert!(m2.xy_loss < m1.xy_loss);
        assert!(m2.vf_loss < m1.vf_loss);

        // Verify post-BC deterministic accuracy on the expert batch
        let pred = agent
            .act_batch(&grids_u8, &scalars, &type_masks, &spatial_masks, n, true)
            .unwrap();
        let hits = pred
            .act_types
            .iter()
            .zip(target_acts.iter())
            .filter(|(a, b)| a == b)
            .count();
        assert!(
            hits * 4 >= n * 3,
            "expected >=75% post-BC type accuracy, got {hits}/{n}"
        );
    }
}
