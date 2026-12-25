// OchreML Reinforcement Learning Module (＾ω＾)
// Pure-Rust environments, bandits, tabular RL, replay/rollout buffers, deep RL agents, and PyO3 bindings.

pub mod bandits;
pub mod buffers;
pub mod envs;
pub mod networks;
pub mod offpolicy_ac;
pub mod policy_gradient;
#[cfg(feature = "python")]
pub mod py_bindings;
pub mod spatial_ppo;
pub mod spatial_unet;
pub mod tabular;
pub mod value_based;

pub use bandits::{TAG_RL_EPSILON_GREEDY, TAG_RL_THOMPSON_SAMPLING, TAG_RL_UCB1};
pub use spatial_ppo::TAG_RL_SPATIAL_PPO;
pub use tabular::{TAG_RL_EXPECTED_SARSA, TAG_RL_Q_LEARNING, TAG_RL_SARSA};

/// Binary serialization tag for `DQN` in `.dit` files.
pub const TAG_RL_DQN: u8 = 116;
/// Binary serialization tag for `DoubleDQN` in `.dit` files.
pub const TAG_RL_DOUBLE_DQN: u8 = 117;
/// Binary serialization tag for `DuelingDQN` in `.dit` files.
pub const TAG_RL_DUELING_DQN: u8 = 118;
/// Binary serialization tag for `REINFORCE` in `.dit` files.
pub const TAG_RL_REINFORCE: u8 = 119;
/// Binary serialization tag for `A2C` in `.dit` files.
pub const TAG_RL_A2C: u8 = 120;
/// Binary serialization tag for `PPO` in `.dit` files.
pub const TAG_RL_PPO: u8 = 121;
/// Binary serialization tag for `SAC` in `.dit` files.
pub const TAG_RL_SAC: u8 = 122;
/// Binary serialization tag for `TD3` in `.dit` files.
pub const TAG_RL_TD3: u8 = 123;
