// OchreML Native Hardware Accelerator Backends (*≧ω≦*)
// Houses runtime-loaded native drivers (CUDA/cuBLAS, and upcoming wgpu & TPU PJRT).

#[cfg(feature = "cuda-dynamic")]
pub mod cuda;
#[cfg(feature = "cuda-dynamic")]
pub mod cuda_nn;
#[cfg(feature = "cuda-dynamic")]
pub mod cuda_primitives;
#[cfg(feature = "cuda-dynamic")]
pub(crate) mod cuda_rnn_ptx;
#[cfg(feature = "cuda-dynamic")]
pub(crate) mod cuda_spatial;
#[cfg(feature = "cuda-dynamic")]
pub mod cudnn;
#[cfg(feature = "cuda-dynamic")]
pub mod nccl;

#[cfg(feature = "wgpu-backend")]
pub mod wgpu_gpu;
#[cfg(feature = "wgpu-backend")]
pub mod wgpu_nn;
#[cfg(feature = "wgpu-backend")]
pub mod wgpu_primitives;
#[cfg(feature = "wgpu-backend")]
pub mod wgpu_quant;

#[cfg(feature = "tpu-pjrt")]
pub mod tpu;
#[cfg(feature = "tpu-pjrt")]
pub mod tpu_nn;
#[cfg(feature = "tpu-pjrt")]
pub mod tpu_primitives;
