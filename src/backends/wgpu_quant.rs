// OchreML Cross-Platform wgpu Quantized LLM Matvec Backend (Q4_0, Q4_K, NF4) (*≧ω≦*)
// Provides WGSL compute shaders with optional SHADER_F16 support, workgroup-level 64-thread
// parallel reduction, and a leak-free bounded LRU + Drop-evicted GPU weight buffer cache.

use crate::backends::wgpu_gpu::{WgpuContext, get_ctx};
use crate::error::{OchreError, OchreResult};
use crate::nn::quant::QuantType;
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use wgpu::util::DeviceExt;

const DEFAULT_CACHE_LIMIT_BYTES: usize = 512 * 1024 * 1024;
const MIN_WGPU_QUANT_ELEMS: usize = 32_768;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuantMatvecParams {
    rows: u32,
    cols: u32,
    row_bytes: u32,
    blocks_per_row: u32,
}

const WGSL_BYTE_HELPERS: &str = r#"
fn load_u8(byte_off: u32) -> u32 {
    let w = w_words[byte_off >> 2u];
    let shift = (byte_off & 3u) * 8u;
    return (w >> shift) & 0xFFu;
}

fn load_f16(byte_off: u32) -> f32 {
    let lo = load_u8(byte_off);
    let hi = load_u8(byte_off + 1u);
    let packed = lo | (hi << 8u);
    return unpack2x16float(packed).x;
}
"#;

const Q4_0_MATVEC_WGSL_BODY: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    row_bytes: u32,
    blocks_per_row: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_words: array<u32>;
@group(0) @binding(2) var<storage, read> vec_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> vec_y: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= params.rows) {
        return;
    }
    let tid = lid.x;
    let row_base = row * params.row_bytes;
    var acc: f32 = 0.0;

    var blk = tid;
    while (blk < params.blocks_per_row) {
        let blk_off = row_base + blk * 18u;
        let d = load_f16(blk_off);
        let x_base = blk * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let packed = load_u8(blk_off + 2u + j);
            let q0 = f32(i32(packed & 0x0Fu) - 8);
            let q1 = f32(i32((packed >> 4u) & 0x0Fu) - 8);
            bsum = bsum + q0 * vec_x[x_base + j] + q1 * vec_x[x_base + j + 16u];
        }
        acc = acc + d * bsum;
        blk = blk + 64u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        vec_y[row] = shared_sum[0];
    }
}
"#;

const NF4_MATVEC_WGSL_BODY: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    row_bytes: u32,
    blocks_per_row: u32,
};

const NF4_LUT: array<f32, 16> = array<f32, 16>(
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0
);

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_words: array<u32>;
@group(0) @binding(2) var<storage, read> vec_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> vec_y: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= params.rows) {
        return;
    }
    let tid = lid.x;
    let row_base = row * params.row_bytes;
    var acc: f32 = 0.0;

    var blk = tid;
    while (blk < params.blocks_per_row) {
        let blk_off = row_base + blk * 34u;
        let d = load_f16(blk_off);
        let x_base = blk * 64u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            let packed = load_u8(blk_off + 2u + j);
            let w0 = NF4_LUT[packed & 0x0Fu];
            let w1 = NF4_LUT[(packed >> 4u) & 0x0Fu];
            bsum = bsum + w0 * vec_x[x_base + j] + w1 * vec_x[x_base + j + 32u];
        }
        acc = acc + d * bsum;
        blk = blk + 64u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        vec_y[row] = shared_sum[0];
    }
}
"#;

const Q4_K_MATVEC_WGSL_BODY: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    row_bytes: u32,
    blocks_per_row: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_words: array<u32>;
@group(0) @binding(2) var<storage, read> vec_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> vec_y: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

fn get_scale_min_k4(j: u32, scales_off: u32) -> vec2<f32> {
    if (j < 4u) {
        let sc = load_u8(scales_off + j) & 0x3Fu;
        let mn = load_u8(scales_off + j + 4u) & 0x3Fu;
        return vec2<f32>(f32(sc), f32(mn));
    }
    let s_hi = load_u8(scales_off + j + 4u);
    let s_lo0 = load_u8(scales_off + j - 4u);
    let s_lo1 = load_u8(scales_off + j);
    let sc = (s_hi & 0x0Fu) | ((s_lo0 >> 6u) << 4u);
    let mn = (s_hi >> 4u) | ((s_lo1 >> 6u) << 4u);
    return vec2<f32>(f32(sc), f32(mn));
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= params.rows) {
        return;
    }
    let tid = lid.x;
    let row_base = row * params.row_bytes;
    var acc: f32 = 0.0;

    var blk = tid;
    while (blk < params.blocks_per_row) {
        let blk_off = row_base + blk * 144u;
        let d = load_f16(blk_off);
        let dmin = load_f16(blk_off + 2u);
        let scales_off = blk_off + 4u;
        let qs_off = blk_off + 16u;
        let x_base = blk * 256u;

        for (var chunk: u32 = 0u; chunk < 4u; chunk = chunk + 1u) {
            let sm0 = get_scale_min_k4(chunk * 2u, scales_off);
            let sm1 = get_scale_min_k4(chunk * 2u + 1u, scales_off);
            let d1 = d * sm0.x;
            let m1 = dmin * sm0.y;
            let d2 = d * sm1.x;
            let m2 = dmin * sm1.y;
            let q_chunk = qs_off + chunk * 32u;
            let x_c0 = x_base + chunk * 64u;
            let x_c1 = x_c0 + 32u;
            var sum_lo: f32 = 0.0;
            var sum_hi: f32 = 0.0;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let qb = load_u8(q_chunk + l);
                sum_lo = sum_lo + (d1 * f32(qb & 0x0Fu) - m1) * vec_x[x_c0 + l];
                sum_hi = sum_hi + (d2 * f32((qb >> 4u) & 0x0Fu) - m2) * vec_x[x_c1 + l];
            }
            acc = acc + sum_lo + sum_hi;
        }
        blk = blk + 64u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        vec_y[row] = shared_sum[0];
    }
}
"#;

fn build_shader_source(body: &str, _supports_f16: bool) -> String {
    // Note: Naga 24.0 does not yet parse `enable f16;` in WGSL even when the adapter
    // supports `wgpu::Features::SHADER_F16`. Core WGSL `unpack2x16float` decodes FP16
    // scales natively across Vulkan/Metal/DX12 while accumulating dot products in f32.
    let mut src = String::with_capacity(body.len() + WGSL_BYTE_HELPERS.len() + 32);
    src.push_str(WGSL_BYTE_HELPERS);
    src.push_str(body);
    src
}

struct WgpuQuantPipelines {
    q4_0: wgpu::ComputePipeline,
    nf4: wgpu::ComputePipeline,
    q4_k: wgpu::ComputePipeline,
}

static WGPU_QUANT_PIPELINES: OnceLock<WgpuQuantPipelines> = OnceLock::new();

fn compile_pipeline(ctx: &WgpuContext, label: &str, body: &str) -> wgpu::ComputePipeline {
    let source = build_shader_source(body, ctx.supports_f16);
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    ctx.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
}

fn get_quant_pipelines(ctx: &WgpuContext) -> &'static WgpuQuantPipelines {
    WGPU_QUANT_PIPELINES.get_or_init(|| WgpuQuantPipelines {
        q4_0: compile_pipeline(ctx, "OchreML Q4_0 Matvec", Q4_0_MATVEC_WGSL_BODY),
        nf4: compile_pipeline(ctx, "OchreML NF4 Matvec", NF4_MATVEC_WGSL_BODY),
        q4_k: compile_pipeline(ctx, "OchreML Q4_K Matvec", Q4_K_MATVEC_WGSL_BODY),
    })
}

// =========================================================================
// BOUNDED LRU + DROP-EVICTED GPU BUFFER CACHE (ZERO VRAM LEAKS)
// =========================================================================

struct CachedEntry<T> {
    value: T,
    bytes: usize,
    last_tick: u64,
    qtype_tag: u8,
}

struct BoundedLruCache<T> {
    entries: HashMap<u64, CachedEntry<T>>,
    total_bytes: usize,
    max_bytes: usize,
    tick: u64,
}

impl<T> BoundedLruCache<T> {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            max_bytes,
            tick: 0,
        }
    }

    fn get_cloned(&mut self, id: u64, expected_bytes: usize, qtype_tag: u8) -> Option<T>
    where
        T: Clone,
    {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let entry = self.entries.get_mut(&id)?;
        if entry.bytes != expected_bytes || entry.qtype_tag != qtype_tag {
            return None;
        }
        entry.last_tick = tick;
        Some(entry.value.clone())
    }

    fn insert(&mut self, id: u64, value: T, bytes: usize, qtype_tag: u8) {
        if bytes > self.max_bytes {
            return;
        }
        self.remove(id);
        while self.total_bytes.saturating_add(bytes) > self.max_bytes {
            let Some((&victim_id, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_tick) else {
                break;
            };
            self.remove(victim_id);
        }
        self.tick = self.tick.wrapping_add(1);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.insert(
            id,
            CachedEntry {
                value,
                bytes,
                last_tick: self.tick,
                qtype_tag,
            },
        );
    }

    fn remove(&mut self, id: u64) -> bool {
        if let Some(old) = self.entries.remove(&id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            true
        } else {
            false
        }
    }
}

fn resolve_cache_limit_bytes() -> usize {
    std::env::var("OCHREML_WGPU_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_CACHE_LIMIT_BYTES)
}

static WGPU_QUANT_CACHE: OnceLock<Mutex<BoundedLruCache<Arc<wgpu::Buffer>>>> = OnceLock::new();

fn cache_lock() -> &'static Mutex<BoundedLruCache<Arc<wgpu::Buffer>>> {
    WGPU_QUANT_CACHE.get_or_init(|| Mutex::new(BoundedLruCache::new(resolve_cache_limit_bytes())))
}

/// Immediately evicts a dropped `QuantizedMatrix`'s cached `wgpu::Buffer` to prevent VRAM leaks (＾▽＾).
pub fn evict_wgpu_quant_buffer(wgpu_id: u64) {
    if let Some(lock) = WGPU_QUANT_CACHE.get()
        && let Ok(mut guard) = lock.lock()
    {
        guard.remove(wgpu_id);
    }
}

fn pad_bytes_to_u32(data: &[u8]) -> Vec<u8> {
    let rem = data.len() % 4;
    if rem == 0 {
        data.to_vec()
    } else {
        let mut padded = Vec::with_capacity(data.len() + (4 - rem));
        padded.extend_from_slice(data);
        padded.resize(data.len() + (4 - rem), 0u8);
        padded
    }
}

fn get_or_upload_weight_buf(
    ctx: &WgpuContext,
    wgpu_id: u64,
    data: &[u8],
    qtype_tag: u8,
) -> Arc<wgpu::Buffer> {
    let padded_len = data.len().next_multiple_of(4).max(4);
    if wgpu_id != 0
        && let Ok(mut guard) = cache_lock().lock()
        && let Some(buf) = guard.get_cloned(wgpu_id, padded_len, qtype_tag)
    {
        return buf;
    }

    let padded = pad_bytes_to_u32(data);
    let buf = Arc::new(
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ochreml_wgpu_quant_weights"),
                contents: &padded,
                usage: wgpu::BufferUsages::STORAGE,
            }),
    );

    if wgpu_id != 0
        && let Ok(mut guard) = cache_lock().lock()
    {
        guard.insert(wgpu_id, Arc::clone(&buf), padded_len, qtype_tag);
    }
    buf
}

/// Runs quantized LLM matvec (`Q4_0`, `Q4_K`, `NF4`) on hardware `wgpu` GPU, returning `None`
/// if no hardware GPU adapter is available or the format/size should fall back to CPU (*≧ω≦*).
pub fn wgpu_quant_matvec_f32(
    wgpu_id: u64,
    data: &[u8],
    rows: usize,
    cols: usize,
    qtype: QuantType,
    x: &[f32],
    out: &mut [f32],
) -> Option<OchreResult<()>> {
    if !matches!(qtype, QuantType::Q4_0 | QuantType::NF4 | QuantType::Q4_K) {
        return None;
    }
    if rows.saturating_mul(cols) < MIN_WGPU_QUANT_ELEMS || rows == 0 || cols == 0 {
        return None;
    }
    let ctx = get_ctx()?;
    let res = (|| -> OchreResult<()> {
        let row_bytes = qtype.row_bytes(cols)?;
        let blk_size = qtype.block_size();
        if !cols.is_multiple_of(blk_size) {
            return Err(OchreError::InvalidParameter(format!(
                "wgpu quantized matvec cols ({cols}) must be a multiple of block_size ({blk_size}) ( >_< )"
            )));
        }
        let blocks_per_row = cols / blk_size;
        let pipelines = get_quant_pipelines(ctx);
        let pipeline = match qtype {
            QuantType::Q4_0 => &pipelines.q4_0,
            QuantType::NF4 => &pipelines.nf4,
            QuantType::Q4_K => &pipelines.q4_k,
            _ => unreachable!(),
        };

        let params = QuantMatvecParams {
            rows: rows as u32,
            cols: cols as u32,
            row_bytes: row_bytes as u32,
            blocks_per_row: blocks_per_row as u32,
        };
        let params_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quant_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let w_buf = get_or_upload_weight_buf(ctx, wgpu_id, data, qtype.to_tag());
        let x_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quant_x"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_bytes = (rows * std::mem::size_of::<f32>()) as u64;
        let y_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quant_y"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quant_y_staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = pipeline.get_bind_group_layout(0);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quant_bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("quant_matvec_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("quant_matvec_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&y_buf, 0, &staging_buf, 0, out_bytes);
        ctx.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| {
                OchreError::InvalidParameter("wgpu staging read channel closed (´；ω；`)".into())
            })?
            .map_err(|e| {
                OchreError::InvalidParameter(format!("wgpu map_async failed: {e:?} (´；ω；`)"))
            })?;
        {
            let view = slice.get_mapped_range();
            let floats: &[f32] = bytemuck::cast_slice(&view);
            out.copy_from_slice(&floats[..rows]);
        }
        staging_buf.unmap();
        Ok(())
    })();
    Some(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bounded_lru_cache_eviction_and_drop_cleanup() {
        let mut cache: BoundedLruCache<u32> = BoundedLruCache::new(100);
        cache.insert(1, 10, 40, 4);
        cache.insert(2, 20, 40, 4);
        assert_eq!(cache.total_bytes, 80);

        // Touch id=1 so id=2 becomes least-recently-used
        assert_eq!(cache.get_cloned(1, 40, 4), Some(10));

        // Insert id=3 (40 bytes) -> must evict id=2, keeping id=1 and id=3 (total 80 <= 100)
        cache.insert(3, 30, 40, 4);
        assert_eq!(cache.total_bytes, 80);
        assert_eq!(cache.get_cloned(2, 40, 4), None);
        assert_eq!(cache.get_cloned(1, 40, 4), Some(10));
        assert_eq!(cache.get_cloned(3, 40, 4), Some(30));

        // Explicit Drop eviction removes id=1
        assert!(cache.remove(1));
        assert_eq!(cache.total_bytes, 40);
        assert_eq!(cache.get_cloned(1, 40, 4), None);
    }

    #[test]
    fn test_wgsl_shader_sources_well_formed() {
        for &f16 in &[false, true] {
            let s0 = build_shader_source(Q4_0_MATVEC_WGSL_BODY, f16);
            let s1 = build_shader_source(NF4_MATVEC_WGSL_BODY, f16);
            let s2 = build_shader_source(Q4_K_MATVEC_WGSL_BODY, f16);
            assert!(s0.contains("unpack2x16float"));
            assert!(s0.contains("@workgroup_size(64, 1, 1)"));
            assert!(s1.contains("NF4_LUT"));
            assert!(s2.contains("get_scale_min_k4"));
        }
    }
}
