// OchreML Device & Hardware Acceleration Module (＾▽＾)
// Provides unified device management and hardware capability detection for CPU, GPU, Multi-GPU, and TPU.

use crate::error::{OchreError, OchreResult};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceType {
    Cpu,
    Gpu(usize),
    MultiGpu(Vec<usize>),
    Wgpu,
    Tpu(usize),
}

impl std::fmt::Display for DeviceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeviceType::Cpu => write!(f, "cpu"),
            DeviceType::Gpu(id) => write!(f, "cuda:{}", id),
            DeviceType::MultiGpu(ids) => {
                let id_strs: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
                write!(f, "cuda:{}", id_strs.join(","))
            }
            DeviceType::Wgpu => write!(f, "wgpu"),
            DeviceType::Tpu(id) => write!(f, "tpu:{}", id),
        }
    }
}

// Hardware capabilities discovered on host machine (*^▽^*)
#[derive(Debug, Clone)]
pub struct SystemCapabilities {
    pub cpu_cores: usize,
    pub gpu_count: usize,
    pub gpu_names: Vec<String>,
    pub tpu_detected: bool,
    pub tpu_type: Option<String>,
    pub nccl_available: bool,
}

impl SystemCapabilities {
    // Probe system environment for CPU, GPU, Multi-GPU, and TPU availability
    pub fn probe() -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        let (gpu_count, gpu_names) = probe_gpus();
        let (tpu_detected, tpu_type) = probe_tpus();
        let nccl_available = is_nccl_native_ready();

        Self {
            cpu_cores,
            gpu_count,
            gpu_names,
            tpu_detected,
            tpu_type,
            nccl_available,
        }
    }
}

// Probe system for NVIDIA / ROCm / Vulkan GPUs
fn probe_gpus() -> (usize, Vec<String>) {
    let mut names = Vec::new();

    // 1. Check NVIDIA driver in /proc/driver/nvidia
    let nvidia_proc = Path::new("/proc/driver/nvidia/gpus");
    if nvidia_proc.exists()
        && let Ok(entries) = fs::read_dir(nvidia_proc)
    {
        for entry in entries.flatten() {
            if let Ok(file_type) = entry.file_type()
                && file_type.is_dir()
            {
                let name = entry.file_name().to_string_lossy().to_string();
                names.push(format!("NVIDIA GPU ({})", name));
            }
        }
    }

    // 2. Check CUDA environment variables or sysfs DRM
    if names.is_empty()
        && let Ok(val) = env::var("CUDA_VISIBLE_DEVICES")
    {
        let count = val.split(',').filter(|s| !s.trim().is_empty()).count();
        if count > 0 {
            for i in 0..count {
                names.push(format!("CUDA Device {}", i));
            }
        }
    }

    // 3. Check Linux DRM PCI devices
    if names.is_empty() {
        let drm_path = Path::new("/sys/class/drm");
        if drm_path.exists()
            && let Ok(entries) = fs::read_dir(drm_path)
        {
            for entry in entries.flatten() {
                let fname = entry.file_name().to_string_lossy().to_string();
                if fname.starts_with("card") && !fname.contains('-') {
                    names.push(format!("Graphics Accelerator ({})", fname));
                }
            }
        }
    }

    let count = names.len();
    (count, names)
}

// Probe system for Google Cloud TPU or PJRT XLA drivers
fn probe_tpus() -> (bool, Option<String>) {
    // Check standard Google Cloud TPU environment variables
    let tpu_name = env::var("TPU_NAME").ok();
    let tpu_type = env::var("TPU_ACCELERATOR_TYPE").ok();

    if tpu_name.is_some() || tpu_type.is_some() {
        return (true, tpu_type.or(tpu_name));
    }

    // Check PJRT TPU libraries in system and Python site-packages paths
    let pjrt_paths = [
        "/usr/local/lib/libpjrt_c_api_tpu.so",
        "/usr/lib/libpjrt_c_api_tpu.so",
        "/usr/local/lib/libtpu.so",
        "/usr/lib/libtpu.so",
        "/usr/local/lib/libpjrt_c_api.so",
    ];
    for p in &pjrt_paths {
        if Path::new(p).exists() {
            return (true, Some("PJRT TPU Runtime".to_string()));
        }
    }
    if let Ok(entries) = fs::read_dir("/usr/local/lib") {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with("python3") {
                for pkg_dir in ["dist-packages", "site-packages"] {
                    if entry
                        .path()
                        .join(pkg_dir)
                        .join("libtpu")
                        .join("libtpu.so")
                        .exists()
                    {
                        return (true, Some("PJRT TPU Runtime".to_string()));
                    }
                }
            }
        }
    }

    // Check Google Cloud TPU device filesystem node
    if (Path::new("/dev/accel0").exists() || Path::new("/dev/vfio").exists())
        && let Ok(chips) = env::var("TPU_CHIPS_PER_HOST_BOUNDS")
    {
        return (true, Some(format!("Google Cloud TPU (Chips: {})", chips)));
    }

    (false, None)
}

fn is_cuda_native_ready() -> bool {
    #[cfg(feature = "cuda-dynamic")]
    {
        crate::backends::cuda::is_available()
    }
    #[cfg(not(feature = "cuda-dynamic"))]
    {
        false
    }
}

fn is_nccl_native_ready() -> bool {
    #[cfg(feature = "cuda-dynamic")]
    {
        crate::backends::nccl::is_nccl_available()
    }
    #[cfg(not(feature = "cuda-dynamic"))]
    {
        false
    }
}

fn is_wgpu_native_ready() -> bool {
    #[cfg(feature = "wgpu-backend")]
    {
        crate::backends::wgpu_gpu::is_available()
    }
    #[cfg(not(feature = "wgpu-backend"))]
    {
        false
    }
}

// Parse user-specified device string or resolve 'auto' to the highest performance available device
pub fn parse_device(device_str: Option<&str>) -> OchreResult<DeviceType> {
    let caps = SystemCapabilities::probe();
    let cuda_ready = is_cuda_native_ready();
    let dev = device_str.unwrap_or("auto").trim().to_lowercase();

    match dev.as_str() {
        "auto" => {
            // Auto prioritization: TPU -> Multi-GPU CUDA -> Single CUDA -> wgpu -> CPU (*≧ω≦*)
            if caps.tpu_detected {
                Ok(DeviceType::Tpu(0))
            } else if cuda_ready && caps.gpu_count >= 2 {
                let ids: Vec<usize> = (0..caps.gpu_count).collect();
                Ok(DeviceType::MultiGpu(ids))
            } else if cuda_ready && caps.gpu_count == 1 {
                Ok(DeviceType::Gpu(0))
            } else if is_wgpu_native_ready() {
                Ok(DeviceType::Wgpu)
            } else {
                Ok(DeviceType::Cpu)
            }
        }
        "cpu" => Ok(DeviceType::Cpu),
        "tpu" | "tpu:0" => {
            if caps.tpu_detected {
                Ok(DeviceType::Tpu(0))
            } else {
                Err(OchreError::DeviceError(
                    "TPU acceleration was requested ('tpu'), but no active TPU was detected on this host. Troubleshooting: Ensure TPU_NAME or PJRT runtime is initialized, or use device='auto' for automatic hardware fallback".to_string()
                ))
            }
        }
        "cuda" | "cuda:0" | "gpu" | "gpu:0" => {
            if caps.gpu_count > 0 {
                Ok(DeviceType::Gpu(0))
            } else {
                #[cfg(feature = "wgpu-backend")]
                if dev.starts_with("gpu") && crate::backends::wgpu_gpu::is_available() {
                    return Ok(DeviceType::Wgpu);
                }
                Err(OchreError::DeviceError(
                    "GPU acceleration was requested ('cuda:0'), but no GPU device or CUDA driver was detected on this host. Troubleshooting: Ensure NVIDIA drivers or CUDA are active, or use device='auto' for automatic fallback".to_string()
                ))
            }
        }
        "wgpu" | "vulkan" | "metal" | "dx12" => {
            #[cfg(feature = "wgpu-backend")]
            if crate::backends::wgpu_gpu::is_available() {
                return Ok(DeviceType::Wgpu);
            }
            Err(OchreError::DeviceError(
                "Cross-platform GPU ('wgpu') was requested, but no hardware GPU adapter (Vulkan/Metal/DX12) was detected on this host ( >_< )".to_string()
            ))
        }
        "cuda:all" | "multi-gpu" | "gpu:all" => {
            if caps.gpu_count >= 2 {
                let ids: Vec<usize> = (0..caps.gpu_count).collect();
                Ok(DeviceType::MultiGpu(ids))
            } else if caps.gpu_count == 1 {
                Ok(DeviceType::Gpu(0))
            } else {
                Err(OchreError::DeviceError(
                    "Multi-GPU acceleration was requested ('cuda:all'), but no GPUs were detected on this host".to_string()
                ))
            }
        }
        custom => {
            if let Some(id_str) = custom.strip_prefix("cuda:") {
                if id_str.contains(',') {
                    let mut ids = Vec::new();
                    for part in id_str.split(',') {
                        let id = part.trim().parse::<usize>().map_err(|_| {
                            OchreError::DeviceError(format!(
                                "Invalid GPU index in device string '{}'",
                                custom
                            ))
                        })?;
                        ids.push(id);
                    }
                    if ids.is_empty() {
                        return Err(OchreError::DeviceError(
                            "Multi-GPU device string contains no GPU IDs".to_string(),
                        ));
                    }
                    if caps.gpu_count > 0 && ids.iter().all(|&id| id < caps.gpu_count) {
                        Ok(DeviceType::MultiGpu(ids))
                    } else if caps.gpu_count == 0 {
                        Err(OchreError::DeviceError(format!(
                            "Device '{}' was requested, but no GPUs are available",
                            custom
                        )))
                    } else {
                        Err(OchreError::DeviceError(format!(
                            "Requested GPU ID exceeds available GPU count ({})",
                            caps.gpu_count
                        )))
                    }
                } else {
                    let id = id_str.parse::<usize>().map_err(|_| {
                        OchreError::DeviceError(format!(
                            "Invalid GPU index in device string '{}'",
                            custom
                        ))
                    })?;
                    if caps.gpu_count > id {
                        Ok(DeviceType::Gpu(id))
                    } else {
                        Err(OchreError::DeviceError(format!(
                            "GPU device 'cuda:{}' was requested, but system only has {} GPU(s)",
                            id, caps.gpu_count
                        )))
                    }
                }
            } else if let Some(id_str) = custom.strip_prefix("tpu:") {
                let id = id_str.parse::<usize>().map_err(|_| {
                    OchreError::DeviceError(format!(
                        "Invalid TPU index in device string '{}'",
                        custom
                    ))
                })?;
                if caps.tpu_detected {
                    Ok(DeviceType::Tpu(id))
                } else {
                    Err(OchreError::DeviceError(
                        "TPU device was requested, but no TPU runtime was detected".to_string(),
                    ))
                }
            } else {
                Err(OchreError::InvalidDevice(custom.to_string()))
            }
        }
    }
}

// Return human-readable list of available hardware devices
pub fn get_available_devices_list() -> Vec<String> {
    let caps = SystemCapabilities::probe();
    let mut list = vec!["cpu".to_string()];

    if is_cuda_native_ready() && caps.gpu_count > 0 {
        for i in 0..caps.gpu_count {
            list.push(format!("cuda:{}", i));
        }
        if caps.gpu_count > 1 {
            list.push("cuda:all".to_string());
        }
    }

    if caps.tpu_detected {
        list.push("tpu:0".to_string());
    }

    if is_wgpu_native_ready() {
        list.push("wgpu".to_string());
    }

    list
}

// Return detailed system device metadata for diagnostics and user inspection
pub fn get_device_info_map() -> HashMap<String, String> {
    let caps = SystemCapabilities::probe();
    let mut map = HashMap::new();

    map.insert("cpu_cores".to_string(), caps.cpu_cores.to_string());
    map.insert("gpu_count".to_string(), caps.gpu_count.to_string());

    if !caps.gpu_names.is_empty() {
        map.insert("gpu_devices".to_string(), caps.gpu_names.join("; "));
    } else {
        map.insert("gpu_devices".to_string(), "None".to_string());
    }

    map.insert("tpu_detected".to_string(), caps.tpu_detected.to_string());
    if let Some(tpu_type) = caps.tpu_type {
        map.insert("tpu_type".to_string(), tpu_type);
    } else {
        map.insert("tpu_type".to_string(), "None".to_string());
    }

    let auto_dev = parse_device(Some("auto")).unwrap_or(DeviceType::Cpu);
    map.insert("default_auto_device".to_string(), auto_dev.to_string());

    #[cfg(feature = "cuda-dynamic")]
    {
        map.insert(
            "cuda_native_ready".to_string(),
            crate::backends::cuda::is_available().to_string(),
        );
        map.insert(
            "nccl_available".to_string(),
            caps.nccl_available.to_string(),
        );
        map.insert(
            "nccl_version".to_string(),
            crate::backends::nccl::nccl_version()
                .map_or_else(|| "None".to_string(), |v| v.to_string()),
        );
    }
    #[cfg(not(feature = "cuda-dynamic"))]
    {
        map.insert("cuda_native_ready".to_string(), "false".to_string());
        map.insert("nccl_available".to_string(), "false".to_string());
        map.insert("nccl_version".to_string(), "None".to_string());
    }

    #[cfg(feature = "wgpu-backend")]
    {
        map.insert(
            "wgpu_native_ready".to_string(),
            crate::backends::wgpu_gpu::is_available().to_string(),
        );
        map.insert(
            "wgpu_adapter".to_string(),
            crate::backends::wgpu_gpu::adapter_info_string().unwrap_or_else(|| "None".to_string()),
        );
    }
    #[cfg(not(feature = "wgpu-backend"))]
    {
        map.insert("wgpu_native_ready".to_string(), "false".to_string());
        map.insert("wgpu_adapter".to_string(), "None".to_string());
    }

    #[cfg(feature = "tpu-pjrt")]
    {
        map.insert(
            "tpu_native_ready".to_string(),
            crate::backends::tpu::is_available().to_string(),
        );
        map.insert(
            "tpu_runtime".to_string(),
            crate::backends::tpu::tpu_info_string().unwrap_or_else(|| "None".to_string()),
        );
    }
    #[cfg(not(feature = "tpu-pjrt"))]
    {
        map.insert("tpu_native_ready".to_string(), "false".to_string());
        map.insert("tpu_runtime".to_string(), "None".to_string());
    }

    map
}

pub fn resolve_loaded_device(
    saved_device: Option<String>,
    is_fitted: bool,
    device: Option<&str>,
) -> OchreResult<(DeviceType, Option<String>)> {
    let dev = parse_device(device.or(Some("auto")))?;
    let device_ = if saved_device.is_some() || is_fitted {
        Some(dev.to_string())
    } else {
        None
    };
    Ok((dev, device_))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_device_type_display() {
        assert_eq!(DeviceType::Cpu.to_string(), "cpu");
        assert_eq!(DeviceType::Gpu(0).to_string(), "cuda:0");
        assert_eq!(DeviceType::MultiGpu(vec![0, 1]).to_string(), "cuda:0,1");
        assert_eq!(DeviceType::Wgpu.to_string(), "wgpu");
        assert_eq!(DeviceType::Tpu(0).to_string(), "tpu:0");
    }

    #[test]
    fn test_parse_device_cpu() {
        let dev = parse_device(Some("cpu")).unwrap();
        assert_eq!(dev, DeviceType::Cpu);
    }

    #[test]
    fn test_parse_device_auto() {
        let dev = parse_device(Some("auto")).unwrap();
        // On machines without GPU/TPU, auto defaults cleanly to CPU
        assert!(matches!(
            dev,
            DeviceType::Cpu
                | DeviceType::Gpu(_)
                | DeviceType::MultiGpu(_)
                | DeviceType::Wgpu
                | DeviceType::Tpu(_)
        ));
    }

    #[test]
    fn test_parse_invalid_device() {
        let res = parse_device(Some("quantum_supercomputer"));
        assert!(res.is_err());
        assert!(
            res.unwrap_err()
                .to_string()
                .contains("Unrecognized device string")
        );
    }

    #[test]
    fn test_get_available_devices_list() {
        let list = get_available_devices_list();
        assert!(!list.is_empty());
        assert!(list.contains(&"cpu".to_string()));
    }

    #[test]
    fn test_get_device_info_map() {
        let info = get_device_info_map();
        assert!(info.contains_key("cpu_cores"));
        assert!(info.contains_key("default_auto_device"));
        assert!(info.contains_key("nccl_available"));
    }
}
