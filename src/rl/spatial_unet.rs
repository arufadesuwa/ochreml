// OchreML 3-Scale ResNet-UNet for Spatial Reinforcement Learning (*≧ω≦*)
// Implements GroupNorm2d, LinearLayer, ConvBlock2d, ResBlock2d, nearest 2x upsampling,
// global avg+max pooling, and SpatialUNet with exact analytical backward passes and CPU/GPU Conv2d.

use crate::backend::get_backend;
use crate::device::DeviceType;
use crate::dit_io::{ByteReader, write_f32_vec};
use crate::error::{OchreError, OchreResult};
use crate::nn::cnn::Conv2d;
use crate::nn::dtype::DType;
use crate::nn::gemm_f32::sgemm;
use crate::nn::tensor::FastRng;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

const GN_EPS: f32 = 1e-5;
static NEXT_SPATIAL_WEIGHT_VERSION: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_weight_version() -> u64 {
    NEXT_SPATIAL_WEIGHT_VERSION.fetch_add(1, Ordering::Relaxed)
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    x * s
}

#[inline]
pub(crate) fn silu_bwd(x: f32, dy: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    dy * s * (1.0 + x * (1.0 - s))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn sgemm_dispatch(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    trans_a: bool,
    trans_b: bool,
    device: &DeviceType,
) -> OchreResult<()> {
    if matches!(device, DeviceType::Cpu) {
        sgemm(m, n, k, a, b, c, trans_a, trans_b, 1.0, 0.0)
    } else {
        let res = get_backend(device).batched_matmul_f32(1, m, n, k, a, b, trans_a, trans_b)?;
        c.copy_from_slice(&res);
        Ok(())
    }
}

/// Dense linear layer `[out_dim, in_dim]` with bias `[out_dim]`.
#[derive(Clone, Debug)]
pub(crate) struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub device: DeviceType,
}

impl LinearLayer {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        scale: f32,
        rng: &mut FastRng,
        device: DeviceType,
    ) -> Self {
        let bound = scale / (in_dim as f32).sqrt();
        let weight = (0..out_dim * in_dim)
            .map(|_| rng.next_f32() * (2.0 * bound) - bound)
            .collect();
        let bias = vec![0.0f32; out_dim];
        Self {
            in_dim,
            out_dim,
            weight,
            bias,
            device,
        }
    }

    pub fn forward(&self, x: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        let mut out = vec![0.0f32; batch * self.out_dim];
        sgemm_dispatch(
            batch,
            self.out_dim,
            self.in_dim,
            x,
            &self.weight,
            &mut out,
            false,
            true,
            &self.device,
        )?;
        for b in 0..batch {
            let row = &mut out[b * self.out_dim..(b + 1) * self.out_dim];
            for (o, &bv) in row.iter_mut().zip(self.bias.iter()) {
                *o += bv;
            }
        }
        Ok(out)
    }

    pub fn backward(
        &self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
    ) -> OchreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut dx = vec![0.0f32; batch * self.in_dim];
        let mut dw = vec![0.0f32; self.out_dim * self.in_dim];
        let mut db = vec![0.0f32; self.out_dim];
        // dx = dy @ W  ([B, out] @ [out, in] -> [B, in])
        sgemm_dispatch(
            batch,
            self.in_dim,
            self.out_dim,
            dy,
            &self.weight,
            &mut dx,
            false,
            false,
            &self.device,
        )?;
        // dw = dy^T @ x ([out, B] @ [B, in] -> [out, in])
        sgemm_dispatch(
            self.out_dim,
            self.in_dim,
            batch,
            dy,
            x,
            &mut dw,
            true,
            false,
            &self.device,
        )?;
        for b in 0..batch {
            let row = &dy[b * self.out_dim..(b + 1) * self.out_dim];
            for (g, &v) in db.iter_mut().zip(row.iter()) {
                *g += v;
            }
        }
        Ok((dx, dw, db))
    }

    pub fn serialize(&self, buf: &mut Vec<u8>) {
        write_f32_vec(buf, &self.weight);
        write_f32_vec(buf, &self.bias);
    }

    pub fn deserialize(&mut self, cur: &mut ByteReader<'_>) -> OchreResult<()> {
        let w = cur.read_f32_vec()?;
        let b = cur.read_f32_vec()?;
        if w.len() != self.weight.len() || b.len() != self.bias.len() {
            return Err(OchreError::CorruptedDitFile);
        }
        self.weight = w;
        self.bias = b;
        Ok(())
    }
}

/// Group Normalization over NCHW `[B, C, H, W]` with affine `gamma` and `beta`.
#[derive(Clone, Debug)]
pub(crate) struct GroupNorm2d {
    pub num_groups: usize,
    pub channels: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

pub(crate) struct GroupNormCache {
    pub x: Vec<f32>,
    pub mean: Vec<f32>,
    pub rstd: Vec<f32>,
}

impl GroupNorm2d {
    pub fn new(num_groups: usize, channels: usize) -> Self {
        let g = num_groups.min(channels).max(1);
        let g = if channels.is_multiple_of(g) { g } else { 1 };
        Self {
            num_groups: g,
            channels,
            gamma: vec![1.0f32; channels],
            beta: vec![0.0f32; channels],
        }
    }

    pub fn forward(
        &self,
        x: &[f32],
        batch: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, GroupNormCache) {
        let hw = h * w;
        let c = self.channels;
        let g = self.num_groups;
        let c_per_g = c / g;
        let group_size = (c_per_g * hw) as f32;
        let mut out = vec![0.0f32; x.len()];
        let mut mean = vec![0.0f32; batch * g];
        let mut rstd = vec![0.0f32; batch * g];

        let group_stride = c_per_g * hw;
        out.par_chunks_mut(group_stride)
            .zip(mean.par_iter_mut())
            .zip(rstd.par_iter_mut())
            .enumerate()
            .for_each(|(bg, ((out_g, m_slot), r_slot))| {
                let b = bg / g;
                let grp = bg % g;
                let c0 = grp * c_per_g;
                let x_g = &x[bg * group_stride..(bg + 1) * group_stride];

                let mut sum = 0.0f64;
                for &v in x_g {
                    sum += f64::from(v);
                }
                let mu = (sum / f64::from(group_size)) as f32;
                let mut var_sum = 0.0f64;
                for &v in x_g {
                    let d = f64::from(v - mu);
                    var_sum += d * d;
                }
                let inv_std = 1.0f32 / ((var_sum / f64::from(group_size)) as f32 + GN_EPS).sqrt();
                *m_slot = mu;
                *r_slot = inv_std;

                let _ = b;
                for ci in 0..c_per_g {
                    let ch = c0 + ci;
                    let gam = self.gamma[ch];
                    let bet = self.beta[ch];
                    let x_c = &x_g[ci * hw..(ci + 1) * hw];
                    let o_c = &mut out_g[ci * hw..(ci + 1) * hw];
                    for (o, &xv) in o_c.iter_mut().zip(x_c.iter()) {
                        *o = (xv - mu) * inv_std * gam + bet;
                    }
                }
            });

        (
            out,
            GroupNormCache {
                x: x.to_vec(),
                mean,
                rstd,
            },
        )
    }

    pub fn forward_infer(&self, x: &[f32], batch: usize, h: usize, w: usize) -> Vec<f32> {
        let (out, _) = self.forward(x, batch, h, w);
        out
    }

    pub fn backward(
        &self,
        dy: &[f32],
        cache: &GroupNormCache,
        batch: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let hw = h * w;
        let c = self.channels;
        let g = self.num_groups;
        let c_per_g = c / g;
        let group_size = (c_per_g * hw) as f32;
        let group_stride = c_per_g * hw;

        let mut dx = vec![0.0f32; dy.len()];
        let mut dgamma_per_bg = vec![0.0f32; batch * c];
        let mut dbeta_per_bg = vec![0.0f32; batch * c];

        dx.par_chunks_mut(group_stride)
            .zip(dgamma_per_bg.par_chunks_mut(c_per_g))
            .zip(dbeta_per_bg.par_chunks_mut(c_per_g))
            .enumerate()
            .for_each(|(bg, ((dx_g, dg_g), db_g))| {
                let grp = bg % g;
                let c0 = grp * c_per_g;
                let mu = cache.mean[bg];
                let inv_std = cache.rstd[bg];
                let x_g = &cache.x[bg * group_stride..(bg + 1) * group_stride];
                let dy_g = &dy[bg * group_stride..(bg + 1) * group_stride];

                let mut sum_dy_gam = 0.0f64;
                let mut sum_dy_gam_xhat = 0.0f64;
                for ci in 0..c_per_g {
                    let ch = c0 + ci;
                    let gam = self.gamma[ch];
                    let x_c = &x_g[ci * hw..(ci + 1) * hw];
                    let dy_c = &dy_g[ci * hw..(ci + 1) * hw];
                    let mut dg_acc = 0.0f64;
                    let mut db_acc = 0.0f64;
                    for (&xv, &dyv) in x_c.iter().zip(dy_c.iter()) {
                        let xhat = (xv - mu) * inv_std;
                        dg_acc += f64::from(dyv * xhat);
                        db_acc += f64::from(dyv);
                        let dy_gam = f64::from(dyv * gam);
                        sum_dy_gam += dy_gam;
                        sum_dy_gam_xhat += dy_gam * f64::from(xhat);
                    }
                    dg_g[ci] = dg_acc as f32;
                    db_g[ci] = db_acc as f32;
                }

                let inv_n = 1.0f32 / group_size;
                let s1 = (sum_dy_gam as f32) * inv_n;
                let s2 = (sum_dy_gam_xhat as f32) * inv_n;
                for ci in 0..c_per_g {
                    let ch = c0 + ci;
                    let gam = self.gamma[ch];
                    let x_c = &x_g[ci * hw..(ci + 1) * hw];
                    let dy_c = &dy_g[ci * hw..(ci + 1) * hw];
                    let dx_c = &mut dx_g[ci * hw..(ci + 1) * hw];
                    for ((dxv, &xv), &dyv) in dx_c.iter_mut().zip(x_c.iter()).zip(dy_c.iter()) {
                        let xhat = (xv - mu) * inv_std;
                        *dxv = inv_std * (dyv * gam - s1 - xhat * s2);
                    }
                }
            });

        let mut dgamma = vec![0.0f32; c];
        let mut dbeta = vec![0.0f32; c];
        for b in 0..batch {
            for ch in 0..c {
                dgamma[ch] += dgamma_per_bg[b * c + ch];
                dbeta[ch] += dbeta_per_bg[b * c + ch];
            }
        }
        (dx, dgamma, dbeta)
    }

    pub fn serialize(&self, buf: &mut Vec<u8>) {
        write_f32_vec(buf, &self.gamma);
        write_f32_vec(buf, &self.beta);
    }

    pub fn deserialize(&mut self, cur: &mut ByteReader<'_>) -> OchreResult<()> {
        let g = cur.read_f32_vec()?;
        let b = cur.read_f32_vec()?;
        if g.len() != self.channels || b.len() != self.channels {
            return Err(OchreError::CorruptedDitFile);
        }
        self.gamma = g;
        self.beta = b;
        Ok(())
    }
}

/// `Conv2d(bias=false) + GroupNorm2d + SiLU` block.
#[derive(Clone, Debug)]
pub(crate) struct ConvGnSilu {
    pub conv: Conv2d,
    pub gn: GroupNorm2d,
}

pub(crate) struct ConvGnSiluCache {
    pub x_in: Vec<f32>,
    pub gn_cache: GroupNormCache,
    pub pre_silu: Vec<f32>,
    pub out_h: usize,
    pub out_w: usize,
}

impl ConvGnSilu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        groups: usize,
        rng: &mut FastRng,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let conv = Conv2d::new(
            in_c,
            out_c,
            (kernel, kernel),
            (stride, stride),
            (padding, padding),
            (1, 1),
            1,
            false,
            DType::F32,
            device,
            rng.next_u64(),
        )?;
        let gn = GroupNorm2d::new(groups, out_c);
        Ok(Self { conv, gn })
    }

    pub fn forward(
        &self,
        x: &[f32],
        batch: usize,
        in_h: usize,
        in_w: usize,
    ) -> OchreResult<(Vec<f32>, ConvGnSiluCache)> {
        let (out_h, out_w) = self.conv.output_shape(in_h, in_w)?;
        let mut c_out = vec![0.0f32; batch * self.conv.out_channels * out_h * out_w];
        self.conv.forward_raw(x, batch, in_h, in_w, &mut c_out)?;
        let (pre_silu, gn_cache) = self.gn.forward(&c_out, batch, out_h, out_w);
        let out: Vec<f32> = pre_silu.iter().map(|&v| silu(v)).collect();
        Ok((
            out,
            ConvGnSiluCache {
                x_in: x.to_vec(),
                gn_cache,
                pre_silu,
                out_h,
                out_w,
            },
        ))
    }

    pub fn forward_infer(
        &self,
        x: &[f32],
        batch: usize,
        in_h: usize,
        in_w: usize,
    ) -> OchreResult<(Vec<f32>, usize, usize)> {
        let (out_h, out_w) = self.conv.output_shape(in_h, in_w)?;
        let mut c_out = vec![0.0f32; batch * self.conv.out_channels * out_h * out_w];
        self.conv.forward_raw(x, batch, in_h, in_w, &mut c_out)?;
        let mut y = self.gn.forward_infer(&c_out, batch, out_h, out_w);
        for v in &mut y {
            *v = silu(*v);
        }
        Ok((y, out_h, out_w))
    }

    #[allow(clippy::type_complexity)]
    pub fn backward(
        &self,
        dy: &[f32],
        cache: &ConvGnSiluCache,
        batch: usize,
        in_h: usize,
        in_w: usize,
    ) -> OchreResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let d_pre: Vec<f32> = cache
            .pre_silu
            .iter()
            .zip(dy.iter())
            .map(|(&z, &g)| silu_bwd(z, g))
            .collect();
        let (d_conv, dgamma, dbeta) =
            self.gn
                .backward(&d_pre, &cache.gn_cache, batch, cache.out_h, cache.out_w);
        let mut dx = vec![0.0f32; cache.x_in.len()];
        let mut dw = vec![0.0f32; self.conv.weight.data.len()];
        self.conv.backward_raw(
            &cache.x_in,
            &d_conv,
            batch,
            in_h,
            in_w,
            Some(&mut dx),
            &mut dw,
            None,
        )?;
        Ok((dx, dw, dgamma, dbeta))
    }

    pub fn serialize(&self, buf: &mut Vec<u8>) {
        write_f32_vec(buf, &self.conv.weight.data);
        self.gn.serialize(buf);
    }

    pub fn deserialize(&mut self, cur: &mut ByteReader<'_>) -> OchreResult<()> {
        let w = cur.read_f32_vec()?;
        if w.len() != self.conv.weight.data.len() {
            return Err(OchreError::CorruptedDitFile);
        }
        self.conv.weight.data = w;
        self.gn.deserialize(cur)
    }
}

/// Residual 2D block: `SiLU(x + GN2(Conv3x3(SiLU(GN1(Conv3x3(x))))))`.
#[derive(Clone, Debug)]
pub(crate) struct ResBlock2d {
    pub conv1: Conv2d,
    pub gn1: GroupNorm2d,
    pub conv2: Conv2d,
    pub gn2: GroupNorm2d,
}

pub(crate) struct ResBlockCache {
    pub x_in: Vec<f32>,
    pub gn1_cache: GroupNormCache,
    pub pre_silu1: Vec<f32>,
    pub h1: Vec<f32>,
    pub gn2_cache: GroupNormCache,
    pub pre_silu2: Vec<f32>,
}

impl ResBlock2d {
    pub fn new(
        channels: usize,
        groups: usize,
        rng: &mut FastRng,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let conv1 = Conv2d::new(
            channels,
            channels,
            (3, 3),
            (1, 1),
            (1, 1),
            (1, 1),
            1,
            false,
            DType::F32,
            device.clone(),
            rng.next_u64(),
        )?;
        let conv2 = Conv2d::new(
            channels,
            channels,
            (3, 3),
            (1, 1),
            (1, 1),
            (1, 1),
            1,
            false,
            DType::F32,
            device,
            rng.next_u64(),
        )?;
        Ok(Self {
            conv1,
            gn1: GroupNorm2d::new(groups, channels),
            conv2,
            gn2: GroupNorm2d::new(groups, channels),
        })
    }

    pub fn forward(
        &self,
        x: &[f32],
        batch: usize,
        h: usize,
        w: usize,
    ) -> OchreResult<(Vec<f32>, ResBlockCache)> {
        let mut c1 = vec![0.0f32; x.len()];
        self.conv1.forward_raw(x, batch, h, w, &mut c1)?;
        let (pre_silu1, gn1_cache) = self.gn1.forward(&c1, batch, h, w);
        let h1: Vec<f32> = pre_silu1.iter().map(|&v| silu(v)).collect();

        let mut c2 = vec![0.0f32; x.len()];
        self.conv2.forward_raw(&h1, batch, h, w, &mut c2)?;
        let (g2, gn2_cache) = self.gn2.forward(&c2, batch, h, w);
        let pre_silu2: Vec<f32> = x.iter().zip(g2.iter()).map(|(&a, &b)| a + b).collect();
        let out: Vec<f32> = pre_silu2.iter().map(|&v| silu(v)).collect();
        Ok((
            out,
            ResBlockCache {
                x_in: x.to_vec(),
                gn1_cache,
                pre_silu1,
                h1,
                gn2_cache,
                pre_silu2,
            },
        ))
    }

    pub fn forward_infer(
        &self,
        x: &[f32],
        batch: usize,
        h: usize,
        w: usize,
    ) -> OchreResult<Vec<f32>> {
        let mut c1 = vec![0.0f32; x.len()];
        self.conv1.forward_raw(x, batch, h, w, &mut c1)?;
        let mut h1 = self.gn1.forward_infer(&c1, batch, h, w);
        for v in &mut h1 {
            *v = silu(*v);
        }
        let mut c2 = vec![0.0f32; x.len()];
        self.conv2.forward_raw(&h1, batch, h, w, &mut c2)?;
        let mut g2 = self.gn2.forward_infer(&c2, batch, h, w);
        for (o, &xv) in g2.iter_mut().zip(x.iter()) {
            *o = silu(*o + xv);
        }
        Ok(g2)
    }

    #[allow(clippy::type_complexity)]
    pub fn backward(
        &self,
        dy: &[f32],
        cache: &ResBlockCache,
        batch: usize,
        h: usize,
        w: usize,
    ) -> OchreResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
    )> {
        let d_sum: Vec<f32> = cache
            .pre_silu2
            .iter()
            .zip(dy.iter())
            .map(|(&z, &g)| silu_bwd(z, g))
            .collect();
        let (d_c2, dg2, db2) = self.gn2.backward(&d_sum, &cache.gn2_cache, batch, h, w);
        let mut d_h1 = vec![0.0f32; cache.h1.len()];
        let mut dw2 = vec![0.0f32; self.conv2.weight.data.len()];
        self.conv2.backward_raw(
            &cache.h1,
            &d_c2,
            batch,
            h,
            w,
            Some(&mut d_h1),
            &mut dw2,
            None,
        )?;
        let d_pre1: Vec<f32> = cache
            .pre_silu1
            .iter()
            .zip(d_h1.iter())
            .map(|(&z, &g)| silu_bwd(z, g))
            .collect();
        let (d_c1, dg1, db1) = self.gn1.backward(&d_pre1, &cache.gn1_cache, batch, h, w);
        let mut dx = vec![0.0f32; cache.x_in.len()];
        let mut dw1 = vec![0.0f32; self.conv1.weight.data.len()];
        self.conv1.backward_raw(
            &cache.x_in,
            &d_c1,
            batch,
            h,
            w,
            Some(&mut dx),
            &mut dw1,
            None,
        )?;
        // Add residual skip gradient
        for (g, &ds) in dx.iter_mut().zip(d_sum.iter()) {
            *g += ds;
        }
        Ok((dx, dw1, dg1, db1, dw2, dg2, db2))
    }

    pub fn serialize(&self, buf: &mut Vec<u8>) {
        write_f32_vec(buf, &self.conv1.weight.data);
        self.gn1.serialize(buf);
        write_f32_vec(buf, &self.conv2.weight.data);
        self.gn2.serialize(buf);
    }

    pub fn deserialize(&mut self, cur: &mut ByteReader<'_>) -> OchreResult<()> {
        let w1 = cur.read_f32_vec()?;
        if w1.len() != self.conv1.weight.data.len() {
            return Err(OchreError::CorruptedDitFile);
        }
        self.conv1.weight.data = w1;
        self.gn1.deserialize(cur)?;
        let w2 = cur.read_f32_vec()?;
        if w2.len() != self.conv2.weight.data.len() {
            return Err(OchreError::CorruptedDitFile);
        }
        self.conv2.weight.data = w2;
        self.gn2.deserialize(cur)
    }
}

/// Nearest-neighbor 2x spatial upsampling `[B, C, H, W] -> [B, C, 2H, 2W]`.
pub(crate) fn upsample_nearest_2x(
    x: &[f32],
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let oh = h * 2;
    let ow = w * 2;
    let in_plane = h * w;
    let out_plane = oh * ow;
    let mut out = vec![0.0f32; batch * c * out_plane];
    for bc in 0..(batch * c) {
        let src = &x[bc * in_plane..(bc + 1) * in_plane];
        let dst = &mut out[bc * out_plane..(bc + 1) * out_plane];
        for iy in 0..h {
            let s_row = &src[iy * w..(iy + 1) * w];
            let d_row0 = (iy * 2) * ow;
            let d_row1 = (iy * 2 + 1) * ow;
            for ix in 0..w {
                let v = s_row[ix];
                dst[d_row0 + ix * 2] = v;
                dst[d_row0 + ix * 2 + 1] = v;
                dst[d_row1 + ix * 2] = v;
                dst[d_row1 + ix * 2 + 1] = v;
            }
        }
    }
    out
}

/// Exact backward pass of 2x nearest upsampling (2x2 spatial sum-pool).
pub(crate) fn upsample_nearest_2x_bwd(
    dy: &[f32],
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let oh = h * 2;
    let ow = w * 2;
    let in_plane = h * w;
    let out_plane = oh * ow;
    let mut dx = vec![0.0f32; batch * c * in_plane];
    for bc in 0..(batch * c) {
        let src = &dy[bc * out_plane..(bc + 1) * out_plane];
        let dst = &mut dx[bc * in_plane..(bc + 1) * in_plane];
        for iy in 0..h {
            let r0 = (iy * 2) * ow;
            let r1 = (iy * 2 + 1) * ow;
            for ix in 0..w {
                dst[iy * w + ix] = src[r0 + ix * 2]
                    + src[r0 + ix * 2 + 1]
                    + src[r1 + ix * 2]
                    + src[r1 + ix * 2 + 1];
            }
        }
    }
    dx
}

/// Concatenates NCHW tensors `a [B, Ca, H, W]` and `b [B, Cb, H, W]` along channel axis.
pub(crate) fn concat_channels(
    a: &[f32],
    ca: usize,
    b: &[f32],
    cb: usize,
    batch: usize,
    hw: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * (ca + cb) * hw];
    let sa = ca * hw;
    let sb = cb * hw;
    let so = (ca + cb) * hw;
    for n in 0..batch {
        out[n * so..n * so + sa].copy_from_slice(&a[n * sa..(n + 1) * sa]);
        out[n * so + sa..(n + 1) * so].copy_from_slice(&b[n * sb..(n + 1) * sb]);
    }
    out
}

/// Splits gradient `[B, Ca + Cb, H, W]` back into `(da, db)`.
pub(crate) fn split_channels_bwd(
    dcat: &[f32],
    ca: usize,
    cb: usize,
    batch: usize,
    hw: usize,
) -> (Vec<f32>, Vec<f32>) {
    let sa = ca * hw;
    let sb = cb * hw;
    let so = (ca + cb) * hw;
    let mut da = vec![0.0f32; batch * sa];
    let mut db = vec![0.0f32; batch * sb];
    for n in 0..batch {
        da[n * sa..(n + 1) * sa].copy_from_slice(&dcat[n * so..n * so + sa]);
        db[n * sb..(n + 1) * sb].copy_from_slice(&dcat[n * so + sa..(n + 1) * so]);
    }
    (da, db)
}

/// Global average + max pool over `[B, C, H, W]` concatenated with `s_emb [B, S]` -> `[B, 2*C + S]`.
pub(crate) fn global_pool_concat(
    x: &[f32],
    s_emb: &[f32],
    batch: usize,
    c: usize,
    hw: usize,
    s_dim: usize,
) -> (Vec<f32>, Vec<usize>) {
    let g_dim = 2 * c + s_dim;
    let mut out = vec![0.0f32; batch * g_dim];
    let mut argmax = vec![0usize; batch * c];
    let inv_hw = 1.0f32 / (hw as f32);
    for b in 0..batch {
        let dst = &mut out[b * g_dim..(b + 1) * g_dim];
        for ch in 0..c {
            let plane = &x[(b * c + ch) * hw..(b * c + ch + 1) * hw];
            let mut sum = 0.0f32;
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &v) in plane.iter().enumerate() {
                sum += v;
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            dst[ch] = sum * inv_hw;
            dst[c + ch] = best_v;
            argmax[b * c + ch] = best_i;
        }
        dst[2 * c..].copy_from_slice(&s_emb[b * s_dim..(b + 1) * s_dim]);
    }
    (out, argmax)
}

/// Exact backward pass of `global_pool_concat` returning `(dx [B, C, H, W], ds_emb [B, S])`.
pub(crate) fn global_pool_concat_bwd(
    dg: &[f32],
    argmax: &[usize],
    batch: usize,
    c: usize,
    hw: usize,
    s_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let g_dim = 2 * c + s_dim;
    let mut dx = vec![0.0f32; batch * c * hw];
    let mut ds = vec![0.0f32; batch * s_dim];
    let inv_hw = 1.0f32 / (hw as f32);
    for b in 0..batch {
        let src = &dg[b * g_dim..(b + 1) * g_dim];
        for ch in 0..c {
            let d_avg = src[ch] * inv_hw;
            let d_max = src[c + ch];
            let plane = &mut dx[(b * c + ch) * hw..(b * c + ch + 1) * hw];
            plane.fill(d_avg);
            plane[argmax[b * c + ch]] += d_max;
        }
        ds[b * s_dim..(b + 1) * s_dim].copy_from_slice(&src[2 * c..]);
    }
    (dx, ds)
}

/// 3-Scale ResNet-UNet Actor-Critic network matching `SpatialMindustryNet` (*≧ω≦*).
#[derive(Clone, Debug)]
pub struct SpatialUNet {
    pub in_channels: usize,
    pub grid_size: usize,
    pub scalar_dim: usize,
    pub num_actions: usize,
    pub num_spatial_slots: usize,
    pub base_ch: usize,
    pub c32: usize,
    pub c16: usize,
    pub device: DeviceType,
    pub(crate) weight_version: u64,
    // Encoder
    pub(crate) scalar_proj: LinearLayer,
    pub(crate) stem: ConvGnSilu,
    pub(crate) enc64: ResBlock2d,
    pub(crate) down32: ConvGnSilu,
    pub(crate) enc32: ResBlock2d,
    pub(crate) down16: ConvGnSilu,
    pub(crate) bot16_a: ResBlock2d,
    pub(crate) bot16_b: ResBlock2d,
    // UNet Decoder
    pub(crate) up32_proj: ConvGnSilu,
    pub(crate) dec32: ResBlock2d,
    pub(crate) up64_proj: ConvGnSilu,
    pub(crate) dec64: ResBlock2d,
    // Heads
    pub(crate) type_fc1: LinearLayer,
    pub(crate) type_fc2: LinearLayer,
    pub(crate) value_fc1: LinearLayer,
    pub(crate) value_fc2: LinearLayer,
    pub(crate) spatial_head: Conv2d,
}

pub(crate) struct SpatialUNetCache {
    pub batch: usize,
    pub scalars: Vec<f32>,
    pub s_pre: Vec<f32>,
    pub stem_c: ConvGnSiluCache,
    pub enc64_c: ResBlockCache,
    pub down32_c: ConvGnSiluCache,
    pub enc32_c: ResBlockCache,
    pub down16_c: ConvGnSiluCache,
    pub bot16_a_c: ResBlockCache,
    pub bot16_b_c: ResBlockCache,
    pub argmax16: Vec<usize>,
    pub g_feat: Vec<f32>,
    pub type_h_pre: Vec<f32>,
    pub type_h: Vec<f32>,
    pub val_h_pre: Vec<f32>,
    pub val_h: Vec<f32>,
    pub up32_proj_c: ConvGnSiluCache,
    pub dec32_c: ResBlockCache,
    pub up64_proj_c: ConvGnSiluCache,
    pub dec64_c: ResBlockCache,
    pub u64: Vec<f32>,
}

pub(crate) struct SpatialUNetOutput {
    pub type_logits: Vec<f32>,
    pub spatial_logits: Vec<f32>,
    pub values: Vec<f32>,
}

impl SpatialUNet {
    /// Builds a 3-scale ResNet-UNet (`base_ch` divisible by 8; `grid_size` divisible by 4).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
        grid_size: usize,
        scalar_dim: usize,
        num_actions: usize,
        num_spatial_slots: usize,
        base_ch: usize,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        if in_channels == 0 || scalar_dim == 0 || num_actions < 2 || num_spatial_slots == 0 {
            return Err(OchreError::InvalidParameter(
                "SpatialUNet dimensions must be positive (num_actions >= 2) ( >_< )".to_string(),
            ));
        }
        if grid_size < 4 || !grid_size.is_multiple_of(4) {
            return Err(OchreError::InvalidParameter(format!(
                "SpatialUNet grid_size={grid_size} must be >= 4 and divisible by 4 ( >_< )"
            )));
        }
        if base_ch < 8 || !base_ch.is_multiple_of(8) {
            return Err(OchreError::InvalidParameter(format!(
                "SpatialUNet base_channels={base_ch} must be >= 8 and divisible by 8 ( >_< )"
            )));
        }
        let c32 = ((base_ch * 4 / 3).div_ceil(8)) * 8;
        let c16 = base_ch * 2;
        let groups = 8usize;
        let mut rng = FastRng::new(seed);

        let scalar_proj = LinearLayer::new(scalar_dim, base_ch, 1.0, &mut rng, device.clone());
        let stem = ConvGnSilu::new(
            in_channels,
            base_ch,
            3,
            1,
            1,
            groups,
            &mut rng,
            device.clone(),
        )?;
        let enc64 = ResBlock2d::new(base_ch, groups, &mut rng, device.clone())?;
        let down32 = ConvGnSilu::new(base_ch, c32, 3, 2, 1, groups, &mut rng, device.clone())?;
        let enc32 = ResBlock2d::new(c32, groups, &mut rng, device.clone())?;
        let down16 = ConvGnSilu::new(c32, c16, 3, 2, 1, groups, &mut rng, device.clone())?;
        let bot16_a = ResBlock2d::new(c16, groups, &mut rng, device.clone())?;
        let bot16_b = ResBlock2d::new(c16, groups, &mut rng, device.clone())?;

        let up32_proj = ConvGnSilu::new(c16 + c32, c32, 1, 1, 0, groups, &mut rng, device.clone())?;
        let dec32 = ResBlock2d::new(c32, groups, &mut rng, device.clone())?;
        let up64_proj = ConvGnSilu::new(
            c32 + base_ch,
            base_ch,
            1,
            1,
            0,
            groups,
            &mut rng,
            device.clone(),
        )?;
        let dec64 = ResBlock2d::new(base_ch, groups, &mut rng, device.clone())?;

        let gdim = c16 * 2 + base_ch;
        let type_fc1 = LinearLayer::new(gdim, 128, 1.0, &mut rng, device.clone());
        let type_fc2 = LinearLayer::new(128, num_actions, 0.05, &mut rng, device.clone());
        let value_fc1 = LinearLayer::new(gdim, 128, 1.0, &mut rng, device.clone());
        let value_fc2 = LinearLayer::new(128, 1, 1.0, &mut rng, device.clone());

        let mut spatial_head = Conv2d::new(
            base_ch,
            num_spatial_slots,
            (1, 1),
            (1, 1),
            (0, 0),
            (1, 1),
            1,
            true,
            DType::F32,
            device.clone(),
            rng.next_u64(),
        )?;
        // Small initial spatial logits for uniform early exploration
        for w in &mut spatial_head.weight.data {
            *w *= 0.05;
        }
        if let Some(ref mut b) = spatial_head.bias {
            b.data.fill(0.0);
        }

        Ok(Self {
            in_channels,
            grid_size,
            scalar_dim,
            num_actions,
            num_spatial_slots,
            base_ch,
            c32,
            c16,
            device,
            weight_version: next_weight_version(),
            scalar_proj,
            stem,
            enc64,
            down32,
            enc32,
            down16,
            bot16_a,
            bot16_b,
            up32_proj,
            dec32,
            up64_proj,
            dec64,
            type_fc1,
            type_fc2,
            value_fc1,
            value_fc2,
            spatial_head,
        })
    }

    /// Total number of trainable float32 parameters.
    pub fn param_count(&self) -> usize {
        self.named_params().iter().map(|(_, v)| v.len()).sum()
    }

    /// Returns ordered `(PyTorch-compatible name, slice)` pairs for state_dict inspection/transfer.
    pub fn named_params(&self) -> Vec<(&'static str, &[f32])> {
        let sh_b = self
            .spatial_head
            .bias
            .as_ref()
            .map(|b| b.data.as_slice())
            .unwrap_or(&[]);
        vec![
            ("scalar_proj.0.weight", &self.scalar_proj.weight),
            ("scalar_proj.0.bias", &self.scalar_proj.bias),
            ("stem.0.weight", &self.stem.conv.weight.data),
            ("stem.1.weight", &self.stem.gn.gamma),
            ("stem.1.bias", &self.stem.gn.beta),
            ("enc64.conv1.weight", &self.enc64.conv1.weight.data),
            ("enc64.gn1.weight", &self.enc64.gn1.gamma),
            ("enc64.gn1.bias", &self.enc64.gn1.beta),
            ("enc64.conv2.weight", &self.enc64.conv2.weight.data),
            ("enc64.gn2.weight", &self.enc64.gn2.gamma),
            ("enc64.gn2.bias", &self.enc64.gn2.beta),
            ("down32.0.weight", &self.down32.conv.weight.data),
            ("down32.1.weight", &self.down32.gn.gamma),
            ("down32.1.bias", &self.down32.gn.beta),
            ("enc32.conv1.weight", &self.enc32.conv1.weight.data),
            ("enc32.gn1.weight", &self.enc32.gn1.gamma),
            ("enc32.gn1.bias", &self.enc32.gn1.beta),
            ("enc32.conv2.weight", &self.enc32.conv2.weight.data),
            ("enc32.gn2.weight", &self.enc32.gn2.gamma),
            ("enc32.gn2.bias", &self.enc32.gn2.beta),
            ("down16.0.weight", &self.down16.conv.weight.data),
            ("down16.1.weight", &self.down16.gn.gamma),
            ("down16.1.bias", &self.down16.gn.beta),
            ("bot16_a.conv1.weight", &self.bot16_a.conv1.weight.data),
            ("bot16_a.gn1.weight", &self.bot16_a.gn1.gamma),
            ("bot16_a.gn1.bias", &self.bot16_a.gn1.beta),
            ("bot16_a.conv2.weight", &self.bot16_a.conv2.weight.data),
            ("bot16_a.gn2.weight", &self.bot16_a.gn2.gamma),
            ("bot16_a.gn2.bias", &self.bot16_a.gn2.beta),
            ("bot16_b.conv1.weight", &self.bot16_b.conv1.weight.data),
            ("bot16_b.gn1.weight", &self.bot16_b.gn1.gamma),
            ("bot16_b.gn1.bias", &self.bot16_b.gn1.beta),
            ("bot16_b.conv2.weight", &self.bot16_b.conv2.weight.data),
            ("bot16_b.gn2.weight", &self.bot16_b.gn2.gamma),
            ("bot16_b.gn2.bias", &self.bot16_b.gn2.beta),
            ("up32_proj.0.weight", &self.up32_proj.conv.weight.data),
            ("up32_proj.1.weight", &self.up32_proj.gn.gamma),
            ("up32_proj.1.bias", &self.up32_proj.gn.beta),
            ("dec32.conv1.weight", &self.dec32.conv1.weight.data),
            ("dec32.gn1.weight", &self.dec32.gn1.gamma),
            ("dec32.gn1.bias", &self.dec32.gn1.beta),
            ("dec32.conv2.weight", &self.dec32.conv2.weight.data),
            ("dec32.gn2.weight", &self.dec32.gn2.gamma),
            ("dec32.gn2.bias", &self.dec32.gn2.beta),
            ("up64_proj.0.weight", &self.up64_proj.conv.weight.data),
            ("up64_proj.1.weight", &self.up64_proj.gn.gamma),
            ("up64_proj.1.bias", &self.up64_proj.gn.beta),
            ("dec64.conv1.weight", &self.dec64.conv1.weight.data),
            ("dec64.gn1.weight", &self.dec64.gn1.gamma),
            ("dec64.gn1.bias", &self.dec64.gn1.beta),
            ("dec64.conv2.weight", &self.dec64.conv2.weight.data),
            ("dec64.gn2.weight", &self.dec64.gn2.gamma),
            ("dec64.gn2.bias", &self.dec64.gn2.beta),
            ("type_head.0.weight", &self.type_fc1.weight),
            ("type_head.0.bias", &self.type_fc1.bias),
            ("type_head.2.weight", &self.type_fc2.weight),
            ("type_head.2.bias", &self.type_fc2.bias),
            ("value_head.0.weight", &self.value_fc1.weight),
            ("value_head.0.bias", &self.value_fc1.bias),
            ("value_head.2.weight", &self.value_fc2.weight),
            ("value_head.2.bias", &self.value_fc2.bias),
            ("spatial_head.weight", &self.spatial_head.weight.data),
            ("spatial_head.bias", sh_b),
        ]
    }

    /// Returns ordered mutable slices matching `named_params()` and `backward()` gradient order.
    pub(crate) fn param_slices_mut(&mut self) -> Vec<&mut [f32]> {
        self.weight_version = next_weight_version();
        let mut out: Vec<&mut [f32]> = Vec::with_capacity(63);
        out.push(&mut self.scalar_proj.weight);
        out.push(&mut self.scalar_proj.bias);
        out.push(&mut self.stem.conv.weight.data);
        out.push(&mut self.stem.gn.gamma);
        out.push(&mut self.stem.gn.beta);
        out.push(&mut self.enc64.conv1.weight.data);
        out.push(&mut self.enc64.gn1.gamma);
        out.push(&mut self.enc64.gn1.beta);
        out.push(&mut self.enc64.conv2.weight.data);
        out.push(&mut self.enc64.gn2.gamma);
        out.push(&mut self.enc64.gn2.beta);
        out.push(&mut self.down32.conv.weight.data);
        out.push(&mut self.down32.gn.gamma);
        out.push(&mut self.down32.gn.beta);
        out.push(&mut self.enc32.conv1.weight.data);
        out.push(&mut self.enc32.gn1.gamma);
        out.push(&mut self.enc32.gn1.beta);
        out.push(&mut self.enc32.conv2.weight.data);
        out.push(&mut self.enc32.gn2.gamma);
        out.push(&mut self.enc32.gn2.beta);
        out.push(&mut self.down16.conv.weight.data);
        out.push(&mut self.down16.gn.gamma);
        out.push(&mut self.down16.gn.beta);
        out.push(&mut self.bot16_a.conv1.weight.data);
        out.push(&mut self.bot16_a.gn1.gamma);
        out.push(&mut self.bot16_a.gn1.beta);
        out.push(&mut self.bot16_a.conv2.weight.data);
        out.push(&mut self.bot16_a.gn2.gamma);
        out.push(&mut self.bot16_a.gn2.beta);
        out.push(&mut self.bot16_b.conv1.weight.data);
        out.push(&mut self.bot16_b.gn1.gamma);
        out.push(&mut self.bot16_b.gn1.beta);
        out.push(&mut self.bot16_b.conv2.weight.data);
        out.push(&mut self.bot16_b.gn2.gamma);
        out.push(&mut self.bot16_b.gn2.beta);
        out.push(&mut self.up32_proj.conv.weight.data);
        out.push(&mut self.up32_proj.gn.gamma);
        out.push(&mut self.up32_proj.gn.beta);
        out.push(&mut self.dec32.conv1.weight.data);
        out.push(&mut self.dec32.gn1.gamma);
        out.push(&mut self.dec32.gn1.beta);
        out.push(&mut self.dec32.conv2.weight.data);
        out.push(&mut self.dec32.gn2.gamma);
        out.push(&mut self.dec32.gn2.beta);
        out.push(&mut self.up64_proj.conv.weight.data);
        out.push(&mut self.up64_proj.gn.gamma);
        out.push(&mut self.up64_proj.gn.beta);
        out.push(&mut self.dec64.conv1.weight.data);
        out.push(&mut self.dec64.gn1.gamma);
        out.push(&mut self.dec64.gn1.beta);
        out.push(&mut self.dec64.conv2.weight.data);
        out.push(&mut self.dec64.gn2.gamma);
        out.push(&mut self.dec64.gn2.beta);
        out.push(&mut self.type_fc1.weight);
        out.push(&mut self.type_fc1.bias);
        out.push(&mut self.type_fc2.weight);
        out.push(&mut self.type_fc2.bias);
        out.push(&mut self.value_fc1.weight);
        out.push(&mut self.value_fc1.bias);
        out.push(&mut self.value_fc2.weight);
        out.push(&mut self.value_fc2.bias);
        out.push(&mut self.spatial_head.weight.data);
        if let Some(ref mut b) = self.spatial_head.bias {
            out.push(&mut b.data);
        }
        out
    }

    /// Loads named parameter vectors (e.g. transferred from PyTorch `state_dict`).
    pub fn load_named_params(&mut self, items: &[(String, Vec<f32>)]) -> OchreResult<usize> {
        let names: Vec<&'static str> = self.named_params().into_iter().map(|(k, _)| k).collect();
        let mut map = std::collections::HashMap::with_capacity(items.len());
        for (k, v) in items {
            map.insert(k.as_str(), v.as_slice());
        }
        let mut slices = self.param_slices_mut();
        let mut loaded = 0usize;
        for (name, dst) in names.iter().zip(slices.iter_mut()) {
            if let Some(src) = map.get(*name) {
                if src.len() != dst.len() {
                    return Err(OchreError::InvalidParameter(format!(
                        "Parameter '{name}' length mismatch: expected {}, got {} ( >_< )",
                        dst.len(),
                        src.len()
                    )));
                }
                dst.copy_from_slice(src);
                loaded += 1;
            }
        }
        Ok(loaded)
    }

    /// Inference-only forward pass (zero activation cache allocation!).
    /// Automatically executes 100% VRAM-resident on CUDA GPUs when `self.device` is `DeviceType::Gpu`.
    pub(crate) fn forward_infer(
        &self,
        grid: &[f32],
        scalars: &[f32],
        batch: usize,
    ) -> OchreResult<SpatialUNetOutput> {
        #[cfg(feature = "cuda-dynamic")]
        if let DeviceType::Gpu(gpu_id) = self.device
            && let Some(res) = crate::backends::cuda_spatial::cuda_spatial_unet_infer(
                gpu_id, self, grid, scalars, batch,
            )
        {
            match res {
                Ok(out) => return Ok(out),
                Err(e) => {
                    if std::env::var_os("OCHREML_DEBUG").is_some() {
                        eprintln!("[ochreml] SpatialUNet CUDA infer fallback to CPU: {e}");
                    }
                }
            }
        }
        let g = self.grid_size;
        let hw64 = g * g;
        let g32 = g / 2;
        let hw32 = g32 * g32;
        let g16 = g / 4;
        let hw16 = g16 * g16;

        let mut s_emb = self.scalar_proj.forward(scalars, batch)?;
        for v in &mut s_emb {
            *v = silu(*v);
        }

        let (mut stem_y, _, _) = self.stem.forward_infer(grid, batch, g, g)?;
        add_spatial_bias(&mut stem_y, &s_emb, batch, self.base_ch, hw64);
        let x64 = self.enc64.forward_infer(&stem_y, batch, g, g)?;

        let (d32, _, _) = self.down32.forward_infer(&x64, batch, g, g)?;
        let x32 = self.enc32.forward_infer(&d32, batch, g32, g32)?;

        let (d16, _, _) = self.down16.forward_infer(&x32, batch, g32, g32)?;
        let b16a = self.bot16_a.forward_infer(&d16, batch, g16, g16)?;
        let x16 = self.bot16_b.forward_infer(&b16a, batch, g16, g16)?;

        let (g_feat, _) = global_pool_concat(&x16, &s_emb, batch, self.c16, hw16, self.base_ch);
        let mut th = self.type_fc1.forward(&g_feat, batch)?;
        for v in &mut th {
            *v = silu(*v);
        }
        let type_logits = self.type_fc2.forward(&th, batch)?;

        let mut vh = self.value_fc1.forward(&g_feat, batch)?;
        for v in &mut vh {
            *v = silu(*v);
        }
        let values = self.value_fc2.forward(&vh, batch)?;

        let up32 = upsample_nearest_2x(&x16, batch, self.c16, g16, g16);
        let cat32 = concat_channels(&up32, self.c16, &x32, self.c32, batch, hw32);
        let (p32, _, _) = self.up32_proj.forward_infer(&cat32, batch, g32, g32)?;
        let u32 = self.dec32.forward_infer(&p32, batch, g32, g32)?;

        let up64 = upsample_nearest_2x(&u32, batch, self.c32, g32, g32);
        let cat64 = concat_channels(&up64, self.c32, &x64, self.base_ch, batch, hw64);
        let (p64, _, _) = self.up64_proj.forward_infer(&cat64, batch, g, g)?;
        let u64 = self.dec64.forward_infer(&p64, batch, g, g)?;

        let mut spatial_logits = vec![0.0f32; batch * self.num_spatial_slots * hw64];
        self.spatial_head
            .forward_raw(&u64, batch, g, g, &mut spatial_logits)?;

        Ok(SpatialUNetOutput {
            type_logits,
            spatial_logits,
            values,
        })
    }

    /// Training forward pass returning outputs and full activation cache for exact backprop.
    pub(crate) fn forward_train(
        &self,
        grid: &[f32],
        scalars: &[f32],
        batch: usize,
    ) -> OchreResult<(SpatialUNetOutput, SpatialUNetCache)> {
        let g = self.grid_size;
        let hw64 = g * g;
        let g32 = g / 2;
        let hw32 = g32 * g32;
        let g16 = g / 4;
        let hw16 = g16 * g16;

        let s_pre = self.scalar_proj.forward(scalars, batch)?;
        let s_emb: Vec<f32> = s_pre.iter().map(|&v| silu(v)).collect();

        let (mut stem_y, stem_c) = self.stem.forward(grid, batch, g, g)?;
        add_spatial_bias(&mut stem_y, &s_emb, batch, self.base_ch, hw64);
        let (x64, enc64_c) = self.enc64.forward(&stem_y, batch, g, g)?;

        let (d32, down32_c) = self.down32.forward(&x64, batch, g, g)?;
        let (x32, enc32_c) = self.enc32.forward(&d32, batch, g32, g32)?;

        let (d16, down16_c) = self.down16.forward(&x32, batch, g32, g32)?;
        let (b16a, bot16_a_c) = self.bot16_a.forward(&d16, batch, g16, g16)?;
        let (x16, bot16_b_c) = self.bot16_b.forward(&b16a, batch, g16, g16)?;

        let (g_feat, argmax16) =
            global_pool_concat(&x16, &s_emb, batch, self.c16, hw16, self.base_ch);

        let type_h_pre = self.type_fc1.forward(&g_feat, batch)?;
        let type_h: Vec<f32> = type_h_pre.iter().map(|&v| silu(v)).collect();
        let type_logits = self.type_fc2.forward(&type_h, batch)?;

        let val_h_pre = self.value_fc1.forward(&g_feat, batch)?;
        let val_h: Vec<f32> = val_h_pre.iter().map(|&v| silu(v)).collect();
        let values = self.value_fc2.forward(&val_h, batch)?;

        let up32 = upsample_nearest_2x(&x16, batch, self.c16, g16, g16);
        let cat32 = concat_channels(&up32, self.c16, &x32, self.c32, batch, hw32);
        let (p32, up32_proj_c) = self.up32_proj.forward(&cat32, batch, g32, g32)?;
        let (u32, dec32_c) = self.dec32.forward(&p32, batch, g32, g32)?;

        let up64 = upsample_nearest_2x(&u32, batch, self.c32, g32, g32);
        let cat64 = concat_channels(&up64, self.c32, &x64, self.base_ch, batch, hw64);
        let (p64, up64_proj_c) = self.up64_proj.forward(&cat64, batch, g, g)?;
        let (u64, dec64_c) = self.dec64.forward(&p64, batch, g, g)?;

        let mut spatial_logits = vec![0.0f32; batch * self.num_spatial_slots * hw64];
        self.spatial_head
            .forward_raw(&u64, batch, g, g, &mut spatial_logits)?;

        Ok((
            SpatialUNetOutput {
                type_logits,
                spatial_logits,
                values,
            },
            SpatialUNetCache {
                batch,
                scalars: scalars.to_vec(),
                s_pre,
                stem_c,
                enc64_c,
                down32_c,
                enc32_c,
                down16_c,
                bot16_a_c,
                bot16_b_c,
                argmax16,
                g_feat,
                type_h_pre,
                type_h,
                val_h_pre,
                val_h,
                up32_proj_c,
                dec32_c,
                up64_proj_c,
                dec64_c,
                u64,
            },
        ))
    }

    /// Exact analytical backward pass returning gradients aligned 1-to-1 with `param_slices_mut()`.
    pub(crate) fn backward(
        &self,
        d_type_logits: &[f32],
        d_spatial_logits: &[f32],
        d_values: &[f32],
        c: &SpatialUNetCache,
    ) -> OchreResult<Vec<Vec<f32>>> {
        let b = c.batch;
        let g = self.grid_size;
        let hw64 = g * g;
        let g32 = g / 2;
        let hw32 = g32 * g32;
        let g16 = g / 4;
        let hw16 = g16 * g16;

        // 1) Spatial head backward
        let mut d_u64 = vec![0.0f32; c.u64.len()];
        let mut d_sh_w = vec![0.0f32; self.spatial_head.weight.data.len()];
        let mut d_sh_b = vec![0.0f32; self.num_spatial_slots];
        self.spatial_head.backward_raw(
            &c.u64,
            d_spatial_logits,
            b,
            g,
            g,
            Some(&mut d_u64),
            &mut d_sh_w,
            Some(&mut d_sh_b),
        )?;

        // 2) Decoder 64 -> 32
        let (d_p64, d_dec64_w1, d_dec64_g1, d_dec64_b1, d_dec64_w2, d_dec64_g2, d_dec64_b2) =
            self.dec64.backward(&d_u64, &c.dec64_c, b, g, g)?;
        let (d_cat64, d_up64_w, d_up64_g, d_up64_b) =
            self.up64_proj.backward(&d_p64, &c.up64_proj_c, b, g, g)?;
        let (d_up64, d_x64_skip) = split_channels_bwd(&d_cat64, self.c32, self.base_ch, b, hw64);
        let d_u32 = upsample_nearest_2x_bwd(&d_up64, b, self.c32, g32, g32);

        let (d_p32, d_dec32_w1, d_dec32_g1, d_dec32_b1, d_dec32_w2, d_dec32_g2, d_dec32_b2) =
            self.dec32.backward(&d_u32, &c.dec32_c, b, g32, g32)?;
        let (d_cat32, d_up32_w, d_up32_g, d_up32_b) =
            self.up32_proj
                .backward(&d_p32, &c.up32_proj_c, b, g32, g32)?;
        let (d_up32, d_x32_skip) = split_channels_bwd(&d_cat32, self.c16, self.c32, b, hw32);
        let mut d_x16 = upsample_nearest_2x_bwd(&d_up32, b, self.c16, g16, g16);

        // 3) Global heads (type_head + value_head)
        let (d_th, d_tfc2_w, d_tfc2_b) = self.type_fc2.backward(&c.type_h, d_type_logits, b)?;
        let d_th_pre: Vec<f32> = c
            .type_h_pre
            .iter()
            .zip(d_th.iter())
            .map(|(&z, &g)| silu_bwd(z, g))
            .collect();
        let (d_g_type, d_tfc1_w, d_tfc1_b) = self.type_fc1.backward(&c.g_feat, &d_th_pre, b)?;

        let (d_vh, d_vfc2_w, d_vfc2_b) = self.value_fc2.backward(&c.val_h, d_values, b)?;
        let d_vh_pre: Vec<f32> = c
            .val_h_pre
            .iter()
            .zip(d_vh.iter())
            .map(|(&z, &g)| silu_bwd(z, g))
            .collect();
        let (d_g_val, d_vfc1_w, d_vfc1_b) = self.value_fc1.backward(&c.g_feat, &d_vh_pre, b)?;

        let d_g: Vec<f32> = d_g_type
            .iter()
            .zip(d_g_val.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let (d_x16_pool, mut d_s_emb) =
            global_pool_concat_bwd(&d_g, &c.argmax16, b, self.c16, hw16, self.base_ch);
        for (dst, &src) in d_x16.iter_mut().zip(d_x16_pool.iter()) {
            *dst += src;
        }

        // 4) Bottleneck 16 -> Encoder 32 -> Encoder 64 -> Stem + Scalar proj
        let (d_b16a, d_b16b_w1, d_b16b_g1, d_b16b_b1, d_b16b_w2, d_b16b_g2, d_b16b_b2) =
            self.bot16_b.backward(&d_x16, &c.bot16_b_c, b, g16, g16)?;
        let (d_d16, d_b16a_w1, d_b16a_g1, d_b16a_b1, d_b16a_w2, d_b16a_g2, d_b16a_b2) =
            self.bot16_a.backward(&d_b16a, &c.bot16_a_c, b, g16, g16)?;
        let (mut d_x32, d_down16_w, d_down16_g, d_down16_b) =
            self.down16.backward(&d_d16, &c.down16_c, b, g32, g32)?;
        for (dst, &src) in d_x32.iter_mut().zip(d_x32_skip.iter()) {
            *dst += src;
        }

        let (d_d32, d_enc32_w1, d_enc32_g1, d_enc32_b1, d_enc32_w2, d_enc32_g2, d_enc32_b2) =
            self.enc32.backward(&d_x32, &c.enc32_c, b, g32, g32)?;
        let (mut d_x64, d_down32_w, d_down32_g, d_down32_b) =
            self.down32.backward(&d_d32, &c.down32_c, b, g, g)?;
        for (dst, &src) in d_x64.iter_mut().zip(d_x64_skip.iter()) {
            *dst += src;
        }

        let (d_stem_sum, d_enc64_w1, d_enc64_g1, d_enc64_b1, d_enc64_w2, d_enc64_g2, d_enc64_b2) =
            self.enc64.backward(&d_x64, &c.enc64_c, b, g, g)?;
        // Spatial bias sum back into d_s_emb
        for n in 0..b {
            for ch in 0..self.base_ch {
                let plane =
                    &d_stem_sum[(n * self.base_ch + ch) * hw64..(n * self.base_ch + ch + 1) * hw64];
                let sum: f32 = plane.iter().sum();
                d_s_emb[n * self.base_ch + ch] += sum;
            }
        }
        let (_, d_stem_w, d_stem_g, d_stem_b) =
            self.stem.backward(&d_stem_sum, &c.stem_c, b, g, g)?;

        let d_s_pre: Vec<f32> = c
            .s_pre
            .iter()
            .zip(d_s_emb.iter())
            .map(|(&z, &g)| silu_bwd(z, g))
            .collect();
        let (_, d_sp_w, d_sp_b) = self.scalar_proj.backward(&c.scalars, &d_s_pre, b)?;

        Ok(vec![
            d_sp_w, d_sp_b, d_stem_w, d_stem_g, d_stem_b, d_enc64_w1, d_enc64_g1, d_enc64_b1,
            d_enc64_w2, d_enc64_g2, d_enc64_b2, d_down32_w, d_down32_g, d_down32_b, d_enc32_w1,
            d_enc32_g1, d_enc32_b1, d_enc32_w2, d_enc32_g2, d_enc32_b2, d_down16_w, d_down16_g,
            d_down16_b, d_b16a_w1, d_b16a_g1, d_b16a_b1, d_b16a_w2, d_b16a_g2, d_b16a_b2,
            d_b16b_w1, d_b16b_g1, d_b16b_b1, d_b16b_w2, d_b16b_g2, d_b16b_b2, d_up32_w, d_up32_g,
            d_up32_b, d_dec32_w1, d_dec32_g1, d_dec32_b1, d_dec32_w2, d_dec32_g2, d_dec32_b2,
            d_up64_w, d_up64_g, d_up64_b, d_dec64_w1, d_dec64_g1, d_dec64_b1, d_dec64_w2,
            d_dec64_g2, d_dec64_b2, d_tfc1_w, d_tfc1_b, d_tfc2_w, d_tfc2_b, d_vfc1_w, d_vfc1_b,
            d_vfc2_w, d_vfc2_b, d_sh_w, d_sh_b,
        ])
    }

    pub fn serialize(&self, buf: &mut Vec<u8>) {
        self.scalar_proj.serialize(buf);
        self.stem.serialize(buf);
        self.enc64.serialize(buf);
        self.down32.serialize(buf);
        self.enc32.serialize(buf);
        self.down16.serialize(buf);
        self.bot16_a.serialize(buf);
        self.bot16_b.serialize(buf);
        self.up32_proj.serialize(buf);
        self.dec32.serialize(buf);
        self.up64_proj.serialize(buf);
        self.dec64.serialize(buf);
        self.type_fc1.serialize(buf);
        self.type_fc2.serialize(buf);
        self.value_fc1.serialize(buf);
        self.value_fc2.serialize(buf);
        write_f32_vec(buf, &self.spatial_head.weight.data);
        let bias = self
            .spatial_head
            .bias
            .as_ref()
            .map(|b| b.data.as_slice())
            .unwrap_or(&[]);
        write_f32_vec(buf, bias);
    }

    pub fn deserialize(&mut self, cur: &mut ByteReader<'_>) -> OchreResult<()> {
        self.scalar_proj.deserialize(cur)?;
        self.stem.deserialize(cur)?;
        self.enc64.deserialize(cur)?;
        self.down32.deserialize(cur)?;
        self.enc32.deserialize(cur)?;
        self.down16.deserialize(cur)?;
        self.bot16_a.deserialize(cur)?;
        self.bot16_b.deserialize(cur)?;
        self.up32_proj.deserialize(cur)?;
        self.dec32.deserialize(cur)?;
        self.up64_proj.deserialize(cur)?;
        self.dec64.deserialize(cur)?;
        self.type_fc1.deserialize(cur)?;
        self.type_fc2.deserialize(cur)?;
        self.value_fc1.deserialize(cur)?;
        self.value_fc2.deserialize(cur)?;
        let sw = cur.read_f32_vec()?;
        let sb = cur.read_f32_vec()?;
        if sw.len() != self.spatial_head.weight.data.len() {
            return Err(OchreError::CorruptedDitFile);
        }
        self.spatial_head.weight.data = sw;
        if let Some(ref mut b) = self.spatial_head.bias {
            if sb.len() != b.data.len() {
                return Err(OchreError::CorruptedDitFile);
            }
            b.data = sb;
        }
        self.weight_version = next_weight_version();
        Ok(())
    }
}

#[inline]
fn add_spatial_bias(y: &mut [f32], s_emb: &[f32], batch: usize, c: usize, hw: usize) {
    for n in 0..batch {
        for ch in 0..c {
            let bv = s_emb[n * c + ch];
            let plane = &mut y[(n * c + ch) * hw..(n * c + ch + 1) * hw];
            for v in plane.iter_mut() {
                *v += bv;
            }
        }
    }
}
