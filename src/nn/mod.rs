// OchreML Deep Learning & Neural Network Engine (*≧ω≦*)
// Autograd Tensor Core, MLP/CNN/RNN/Transformer Layers, FlashAttention, LoRA, Optimizers & PyO3 Bindings.

pub mod attention;
pub mod autograd;
pub mod cnn;
pub mod dataset;
pub mod distributed;
pub mod dtype;
pub mod gemm_f32;
pub mod gguf;
pub mod json_lite;
pub mod layers;
pub mod lora;
pub mod losses;
pub mod norm;
pub mod optim;
#[cfg(feature = "python")]
pub mod py_bindings;
#[cfg(feature = "cuda-dynamic")]
pub(crate) mod qlora_cuda;
pub mod qlora_train;
pub mod quant;
pub mod rnn;
pub mod safetensors;
pub mod sequential;
pub mod simd_math;
pub mod tensor;
pub mod tokenizer;
#[cfg(feature = "tpu-pjrt")]
pub mod tpu_llm;
pub mod transformer;
