// OchreML Multi-Armed Bandits Module (*≧ω≦*)
// Implements EpsilonGreedy (TAG 110), UCB1 (TAG 111), and ThompsonSampling (TAG 112)
// with pure-Rust Marsaglia-Tsang Gamma/Beta & Normal-Inverse-Gamma samplers and .dit persistence.

use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_f64, write_f64_vec, write_header, write_i64, write_str,
    write_usize, write_usize_vec,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::tensor::FastRng;
use crate::rl::envs::{BanditEnv, next_f64, next_normal_f64, next_usize};
use std::f64::consts::SQRT_2;

/// Binary serialization tag for `EpsilonGreedy` in `.dit` files.
pub const TAG_RL_EPSILON_GREEDY: u8 = 110;
/// Binary serialization tag for `UCB1` in `.dit` files.
pub const TAG_RL_UCB1: u8 = 111;
/// Binary serialization tag for `ThompsonSampling` in `.dit` files.
pub const TAG_RL_THOMPSON_SAMPLING: u8 = 112;

// ============================================================================
// Internal Math & Sampling Helpers
// ============================================================================

/// Deterministic argmax over a non-empty slice (first index wins ties).
#[inline]
fn argmax_deterministic(values: &[f64]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

/// Argmax with uniform reservoir tie-breaking (zero heap allocations).
#[inline]
fn argmax_random_tie(values: &[f64], rng: &mut FastRng) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut tie_count = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > best_val + 1e-12 {
            best_val = v;
            best_idx = i;
            tie_count = 1;
        } else if (v - best_val).abs() <= 1e-12 {
            tie_count += 1;
            if next_usize(rng, tie_count) == 0 {
                best_idx = i;
            }
        }
    }
    best_idx
}

/// Pure-Rust Marsaglia & Tsang (2000) sampler for `Gamma(shape, scale = 1.0)`.
fn sample_gamma(shape: f64, rng: &mut FastRng) -> f64 {
    if !shape.is_finite() || shape <= 0.0 {
        return 0.0;
    }
    if shape < 1.0 {
        // Ahrens-Dieter / Marsaglia-Tsang boost for shape in (0, 1)
        let u = next_f64(rng).max(1e-15);
        return sample_gamma(shape + 1.0, rng) * u.powf(1.0 / shape);
    }

    let d = shape - 1.0 / 3.0;
    let c = (9.0 * d).sqrt().recip();

    loop {
        let z = next_normal_f64(rng);
        let base = 1.0 + c * z;
        if base <= 0.0 {
            continue;
        }
        let v = base * base * base;
        let u = next_f64(rng).max(1e-15);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 {
            return d * v;
        }
        if u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Pure-Rust `Beta(alpha, beta)` sampler backed by `sample_gamma`.
fn sample_beta(alpha: f64, beta: f64, rng: &mut FastRng) -> f64 {
    let x = sample_gamma(alpha, rng);
    let y = sample_gamma(beta, rng);
    let denom = x + y;
    if denom > 0.0 && denom.is_finite() {
        x / denom
    } else {
        alpha / (alpha + beta)
    }
}

fn validate_arm_and_reward(arm: usize, n_arms: usize, reward: f64) -> OchreResult<()> {
    if arm >= n_arms {
        return Err(OchreError::InvalidParameter(format!(
            "Arm index {arm} out of bounds for n_arms={n_arms} ( >_< )"
        )));
    }
    if !reward.is_finite() {
        return Err(OchreError::InvalidParameter(
            "Bandit reward must be a finite number ( >_< )".to_string(),
        ));
    }
    Ok(())
}

// ============================================================================
// EpsilonGreedy Bandit Agent (TAG 110) (＾▽＾)
// ============================================================================

/// Epsilon-Greedy multi-armed bandit with exponential epsilon decay and incremental sample means.
#[derive(Clone, Debug)]
pub struct EpsilonGreedy {
    n_arms: usize,
    epsilon: f64,
    epsilon_decay: f64,
    min_epsilon: f64,
    seed: u64,
    q_values: Vec<f64>,
    counts: Vec<usize>,
    total_steps: usize,
    rng: FastRng,
}

impl EpsilonGreedy {
    /// Creates a new `EpsilonGreedy` bandit agent.
    pub fn new(
        n_arms: usize,
        epsilon: f64,
        epsilon_decay: f64,
        min_epsilon: f64,
        seed: u64,
    ) -> OchreResult<Self> {
        if n_arms == 0 {
            return Err(OchreError::InvalidParameter(
                "EpsilonGreedy requires n_arms >= 1 ( >_< )".to_string(),
            ));
        }
        if !epsilon.is_finite() || !(0.0..=1.0).contains(&epsilon) {
            return Err(OchreError::InvalidParameter(format!(
                "EpsilonGreedy epsilon ({epsilon}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if !epsilon_decay.is_finite() || !(0.0 < epsilon_decay && epsilon_decay <= 1.0) {
            return Err(OchreError::InvalidParameter(format!(
                "EpsilonGreedy epsilon_decay ({epsilon_decay}) must be finite and in (0.0, 1.0] ( >_< )"
            )));
        }
        if !min_epsilon.is_finite() || !(0.0..=1.0).contains(&min_epsilon) {
            return Err(OchreError::InvalidParameter(format!(
                "EpsilonGreedy min_epsilon ({min_epsilon}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }

        Ok(Self {
            n_arms,
            epsilon,
            epsilon_decay,
            min_epsilon,
            seed,
            q_values: vec![0.0; n_arms],
            counts: vec![0; n_arms],
            total_steps: 0,
            rng: FastRng::new(seed),
        })
    }

    pub fn n_arms(&self) -> usize {
        self.n_arms
    }

    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn epsilon_decay(&self) -> f64 {
        self.epsilon_decay
    }

    pub fn min_epsilon(&self) -> f64 {
        self.min_epsilon
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn q_values(&self) -> &[f64] {
        &self.q_values
    }

    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Selects an arm via epsilon-greedy exploration with random tie-breaking.
    pub fn select_action(&mut self) -> usize {
        if next_f64(&mut self.rng) < self.epsilon {
            next_usize(&mut self.rng, self.n_arms)
        } else {
            argmax_random_tie(&self.q_values, &mut self.rng)
        }
    }

    /// Returns the deterministic greedy best arm (`argmax Q(a)`).
    pub fn predict(&self) -> usize {
        argmax_deterministic(&self.q_values)
    }

    /// Updates arm value estimate with incremental sample mean and decays `epsilon`.
    pub fn update(&mut self, arm: usize, reward: f64) -> OchreResult<()> {
        validate_arm_and_reward(arm, self.n_arms, reward)?;
        self.counts[arm] += 1;
        self.total_steps += 1;
        let n = self.counts[arm] as f64;
        self.q_values[arm] += (reward - self.q_values[arm]) / n;
        self.epsilon = (self.epsilon * self.epsilon_decay).max(self.min_epsilon);
        Ok(())
    }

    /// Runs `steps` pulls on a `BanditEnv`, updating estimates online, and returns total cumulative reward.
    pub fn fit_env(&mut self, env: &mut BanditEnv, steps: usize) -> OchreResult<f64> {
        if env.n_arms() != self.n_arms {
            return Err(OchreError::InvalidParameter(format!(
                "EpsilonGreedy n_arms ({}) does not match BanditEnv n_arms ({}) ( >_< )",
                self.n_arms,
                env.n_arms()
            )));
        }
        let mut total_reward = 0.0;
        for _ in 0..steps {
            let arm = self.select_action();
            let reward = env.step(arm)?;
            self.update(arm, reward)?;
            total_reward += reward;
        }
        Ok(total_reward)
    }

    /// Serializes the agent to OchreML `.dit` binary format (`TAG_RL_EPSILON_GREEDY = 110`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_EPSILON_GREEDY);
        write_usize(&mut buf, self.n_arms);
        write_f64(&mut buf, self.epsilon);
        write_f64(&mut buf, self.epsilon_decay);
        write_f64(&mut buf, self.min_epsilon);
        write_i64(&mut buf, self.seed as i64);
        write_f64_vec(&mut buf, &self.q_values);
        write_usize_vec(&mut buf, &self.counts);
        write_usize(&mut buf, self.total_steps);
        buf
    }

    /// Deserializes an `EpsilonGreedy` agent from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8]) -> OchreResult<Self> {
        let mut r = ByteReader::new(bytes);
        check_magic_and_tag(&mut r, TAG_RL_EPSILON_GREEDY)?;
        let n_arms = r.read_usize()?;
        let epsilon = r.read_f64()?;
        let epsilon_decay = r.read_f64()?;
        let min_epsilon = r.read_f64()?;
        let seed = r.read_i64()? as u64;
        let q_values = r.read_f64_vec()?;
        let counts = r.read_usize_vec()?;
        let total_steps = r.read_usize()?;

        let mut agent = Self::new(n_arms, epsilon, epsilon_decay, min_epsilon, seed)?;
        if q_values.len() != n_arms || counts.len() != n_arms {
            return Err(OchreError::CorruptedDitFile);
        }
        if q_values.iter().any(|v| !v.is_finite()) {
            return Err(OchreError::CorruptedDitFile);
        }
        agent.q_values = q_values;
        agent.counts = counts;
        agent.total_steps = total_steps;
        agent.rng = FastRng::new(seed.wrapping_add(total_steps as u64));
        Ok(agent)
    }
}

// ============================================================================
// UCB1 Bandit Agent (TAG 111) (*≧ω≦*)
// ============================================================================

/// Upper Confidence Bound (`UCB1`) multi-armed bandit agent.
#[derive(Clone, Debug)]
pub struct UCB1 {
    n_arms: usize,
    c: f64,
    q_values: Vec<f64>,
    counts: Vec<usize>,
    total_steps: usize,
}

impl UCB1 {
    /// Creates a new `UCB1` bandit agent with exploration constant `c` (typically `sqrt(2)`).
    pub fn new(n_arms: usize, c: f64) -> OchreResult<Self> {
        if n_arms == 0 {
            return Err(OchreError::InvalidParameter(
                "UCB1 requires n_arms >= 1 ( >_< )".to_string(),
            ));
        }
        if !c.is_finite() || c < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "UCB1 exploration constant c ({c}) must be finite and >= 0.0 ( >_< )"
            )));
        }
        Ok(Self {
            n_arms,
            c,
            q_values: vec![0.0; n_arms],
            counts: vec![0; n_arms],
            total_steps: 0,
        })
    }

    /// Creates a new `UCB1` agent with the default exploration constant `c = sqrt(2)`.
    pub fn with_default_c(n_arms: usize) -> OchreResult<Self> {
        Self::new(n_arms, SQRT_2)
    }

    pub fn n_arms(&self) -> usize {
        self.n_arms
    }

    pub fn c(&self) -> f64 {
        self.c
    }

    pub fn q_values(&self) -> &[f64] {
        &self.q_values
    }

    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Selects an arm by first sampling each unvisited arm once, then maximizing `Q(a) + c * sqrt(ln(t) / N(a))`.
    pub fn select_action(&mut self) -> usize {
        for (i, &count) in self.counts.iter().enumerate() {
            if count == 0 {
                return i;
            }
        }
        let ln_t = (self.total_steps.max(1) as f64).ln();
        let mut best_arm = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for a in 0..self.n_arms {
            let bonus = self.c * (ln_t / (self.counts[a] as f64)).sqrt();
            let score = self.q_values[a] + bonus;
            if score > best_score {
                best_score = score;
                best_arm = a;
            }
        }
        best_arm
    }

    /// Returns the deterministic greedy best arm (`argmax Q(a)`).
    pub fn predict(&self) -> usize {
        argmax_deterministic(&self.q_values)
    }

    /// Updates arm value estimate with incremental sample mean.
    pub fn update(&mut self, arm: usize, reward: f64) -> OchreResult<()> {
        validate_arm_and_reward(arm, self.n_arms, reward)?;
        self.counts[arm] += 1;
        self.total_steps += 1;
        let n = self.counts[arm] as f64;
        self.q_values[arm] += (reward - self.q_values[arm]) / n;
        Ok(())
    }

    /// Runs `steps` pulls on a `BanditEnv` and returns total cumulative reward.
    pub fn fit_env(&mut self, env: &mut BanditEnv, steps: usize) -> OchreResult<f64> {
        if env.n_arms() != self.n_arms {
            return Err(OchreError::InvalidParameter(format!(
                "UCB1 n_arms ({}) does not match BanditEnv n_arms ({}) ( >_< )",
                self.n_arms,
                env.n_arms()
            )));
        }
        let mut total_reward = 0.0;
        for _ in 0..steps {
            let arm = self.select_action();
            let reward = env.step(arm)?;
            self.update(arm, reward)?;
            total_reward += reward;
        }
        Ok(total_reward)
    }

    /// Serializes the agent to OchreML `.dit` binary format (`TAG_RL_UCB1 = 111`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_UCB1);
        write_usize(&mut buf, self.n_arms);
        write_f64(&mut buf, self.c);
        write_f64_vec(&mut buf, &self.q_values);
        write_usize_vec(&mut buf, &self.counts);
        write_usize(&mut buf, self.total_steps);
        buf
    }

    /// Deserializes a `UCB1` agent from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8]) -> OchreResult<Self> {
        let mut r = ByteReader::new(bytes);
        check_magic_and_tag(&mut r, TAG_RL_UCB1)?;
        let n_arms = r.read_usize()?;
        let c = r.read_f64()?;
        let q_values = r.read_f64_vec()?;
        let counts = r.read_usize_vec()?;
        let total_steps = r.read_usize()?;

        let mut agent = Self::new(n_arms, c)?;
        if q_values.len() != n_arms || counts.len() != n_arms {
            return Err(OchreError::CorruptedDitFile);
        }
        if q_values.iter().any(|v| !v.is_finite()) {
            return Err(OchreError::CorruptedDitFile);
        }
        agent.q_values = q_values;
        agent.counts = counts;
        agent.total_steps = total_steps;
        Ok(agent)
    }
}

// ============================================================================
// ThompsonSampling Bandit Agent (TAG 112) (＾▽＾)
// ============================================================================

/// Conjugate posterior family for `ThompsonSampling`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThompsonMode {
    Bernoulli,
    Gaussian,
}

impl ThompsonMode {
    fn parse(s: &str) -> OchreResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bernoulli" => Ok(Self::Bernoulli),
            "gaussian" => Ok(Self::Gaussian),
            other => Err(OchreError::InvalidParameter(format!(
                "ThompsonSampling mode must be 'bernoulli' or 'gaussian', got '{other}' ( >_< )"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Bernoulli => "bernoulli",
            Self::Gaussian => "gaussian",
        }
    }
}

/// Bayesian Thompson Sampling bandit supporting conjugate Beta-Bernoulli (`"bernoulli"`)
/// and Normal-Inverse-Gamma (`"gaussian"`) posteriors.
#[derive(Clone, Debug)]
pub struct ThompsonSampling {
    n_arms: usize,
    mode: ThompsonMode,
    seed: u64,
    /// Posterior mean estimates (for Bernoulli: `alpha / (alpha + beta)`; for Gaussian: `mu`).
    q_values: Vec<f64>,
    counts: Vec<usize>,
    total_steps: usize,
    /// Beta `alpha` (Bernoulli) or Inverse-Gamma `alpha` (Gaussian).
    alphas: Vec<f64>,
    /// Beta `beta` (Bernoulli) or Inverse-Gamma `beta` (Gaussian).
    betas: Vec<f64>,
    /// Normal-Inverse-Gamma posterior mean `mu` (used in Gaussian mode).
    mu: Vec<f64>,
    /// Normal-Inverse-Gamma precision weight `lambda` (used in Gaussian mode).
    lambda: Vec<f64>,
    rng: FastRng,
}

impl ThompsonSampling {
    /// Creates a new `ThompsonSampling` bandit agent (`mode` is `"bernoulli"` or `"gaussian"`).
    pub fn new(n_arms: usize, mode: &str, seed: u64) -> OchreResult<Self> {
        if n_arms == 0 {
            return Err(OchreError::InvalidParameter(
                "ThompsonSampling requires n_arms >= 1 ( >_< )".to_string(),
            ));
        }
        let parsed_mode = ThompsonMode::parse(mode)?;
        let init_q = match parsed_mode {
            ThompsonMode::Bernoulli => vec![0.5; n_arms],
            ThompsonMode::Gaussian => vec![0.0; n_arms],
        };

        Ok(Self {
            n_arms,
            mode: parsed_mode,
            seed,
            q_values: init_q,
            counts: vec![0; n_arms],
            total_steps: 0,
            alphas: vec![1.0; n_arms],
            betas: vec![1.0; n_arms],
            mu: vec![0.0; n_arms],
            lambda: vec![1.0; n_arms],
            rng: FastRng::new(seed),
        })
    }

    pub fn n_arms(&self) -> usize {
        self.n_arms
    }

    pub fn mode(&self) -> &str {
        self.mode.as_str()
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn q_values(&self) -> &[f64] {
        &self.q_values
    }

    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    pub fn alphas(&self) -> &[f64] {
        &self.alphas
    }

    pub fn betas(&self) -> &[f64] {
        &self.betas
    }

    /// Draws one posterior sample per arm and returns the arm with the largest draw.
    pub fn select_action(&mut self) -> usize {
        let mut best_arm = 0usize;
        let mut best_sample = f64::NEG_INFINITY;

        for a in 0..self.n_arms {
            let draw = match self.mode {
                ThompsonMode::Bernoulli => {
                    sample_beta(self.alphas[a], self.betas[a], &mut self.rng)
                }
                ThompsonMode::Gaussian => {
                    // Sample sigma^2 ~ InvGamma(alpha, beta) via g ~ Gamma(alpha, 1), sigma^2 = beta / g
                    let g = sample_gamma(self.alphas[a], &mut self.rng).max(1e-12);
                    let sigma2 = self.betas[a] / g;
                    let std = (sigma2 / self.lambda[a]).sqrt();
                    self.mu[a] + std * next_normal_f64(&mut self.rng)
                }
            };
            if draw > best_sample {
                best_sample = draw;
                best_arm = a;
            }
        }
        best_arm
    }

    /// Returns the deterministic greedy best arm by posterior mean (`argmax q_values`).
    pub fn predict(&self) -> usize {
        argmax_deterministic(&self.q_values)
    }

    /// Performs an exact conjugate posterior update for `arm` given observed `reward`.
    pub fn update(&mut self, arm: usize, reward: f64) -> OchreResult<()> {
        validate_arm_and_reward(arm, self.n_arms, reward)?;
        match self.mode {
            ThompsonMode::Bernoulli => {
                if !(0.0..=1.0).contains(&reward) {
                    return Err(OchreError::InvalidParameter(format!(
                        "Bernoulli ThompsonSampling reward ({reward}) must be in [0.0, 1.0] ( >_< )"
                    )));
                }
                self.alphas[arm] += reward;
                self.betas[arm] += 1.0 - reward;
                self.q_values[arm] = self.alphas[arm] / (self.alphas[arm] + self.betas[arm]);
            }
            ThompsonMode::Gaussian => {
                let mu_0 = self.mu[arm];
                let lam_0 = self.lambda[arm];
                let lam_n = lam_0 + 1.0;
                let diff = reward - mu_0;

                self.mu[arm] = (lam_0 * mu_0 + reward) / lam_n;
                self.lambda[arm] = lam_n;
                self.alphas[arm] += 0.5;
                self.betas[arm] += 0.5 * (lam_0 / lam_n) * diff * diff;
                self.q_values[arm] = self.mu[arm];
            }
        }
        self.counts[arm] += 1;
        self.total_steps += 1;
        Ok(())
    }

    /// Runs `steps` pulls on a `BanditEnv` and returns total cumulative reward.
    pub fn fit_env(&mut self, env: &mut BanditEnv, steps: usize) -> OchreResult<f64> {
        if env.n_arms() != self.n_arms {
            return Err(OchreError::InvalidParameter(format!(
                "ThompsonSampling n_arms ({}) does not match BanditEnv n_arms ({}) ( >_< )",
                self.n_arms,
                env.n_arms()
            )));
        }
        let mut total_reward = 0.0;
        for _ in 0..steps {
            let arm = self.select_action();
            let reward = env.step(arm)?;
            self.update(arm, reward)?;
            total_reward += reward;
        }
        Ok(total_reward)
    }

    /// Serializes the agent to OchreML `.dit` binary format (`TAG_RL_THOMPSON_SAMPLING = 112`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_THOMPSON_SAMPLING);
        write_usize(&mut buf, self.n_arms);
        write_str(&mut buf, self.mode.as_str());
        write_i64(&mut buf, self.seed as i64);
        write_f64_vec(&mut buf, &self.q_values);
        write_usize_vec(&mut buf, &self.counts);
        write_usize(&mut buf, self.total_steps);
        write_f64_vec(&mut buf, &self.alphas);
        write_f64_vec(&mut buf, &self.betas);
        write_f64_vec(&mut buf, &self.mu);
        write_f64_vec(&mut buf, &self.lambda);
        buf
    }

    /// Deserializes a `ThompsonSampling` agent from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8]) -> OchreResult<Self> {
        let mut r = ByteReader::new(bytes);
        check_magic_and_tag(&mut r, TAG_RL_THOMPSON_SAMPLING)?;
        let n_arms = r.read_usize()?;
        let mode_str = r.read_str()?;
        let seed = r.read_i64()? as u64;
        let q_values = r.read_f64_vec()?;
        let counts = r.read_usize_vec()?;
        let total_steps = r.read_usize()?;
        let alphas = r.read_f64_vec()?;
        let betas = r.read_f64_vec()?;
        let mu = r.read_f64_vec()?;
        let lambda = r.read_f64_vec()?;

        let mut agent = Self::new(n_arms, &mode_str, seed)?;
        if q_values.len() != n_arms
            || counts.len() != n_arms
            || alphas.len() != n_arms
            || betas.len() != n_arms
            || mu.len() != n_arms
            || lambda.len() != n_arms
        {
            return Err(OchreError::CorruptedDitFile);
        }
        if alphas.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || betas.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || lambda.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || q_values.iter().any(|v| !v.is_finite())
            || mu.iter().any(|v| !v.is_finite())
        {
            return Err(OchreError::CorruptedDitFile);
        }

        agent.q_values = q_values;
        agent.counts = counts;
        agent.total_steps = total_steps;
        agent.alphas = alphas;
        agent.betas = betas;
        agent.mu = mu;
        agent.lambda = lambda;
        agent.rng = FastRng::new(seed.wrapping_add(total_steps as u64));
        Ok(agent)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_epsilon_greedy_convergence_and_dit_roundtrip() {
        let mut env =
            BanditEnv::new(4, "bernoulli", vec![0.1, 0.25, 0.85, 0.4], None, 1, 42).unwrap();
        let mut agent = EpsilonGreedy::new(4, 0.5, 0.998, 0.05, 101).unwrap();

        let total_rew = agent.fit_env(&mut env, 2000).unwrap();
        assert!(total_rew > 1200.0, "expected high reward, got {total_rew}");
        assert_eq!(agent.predict(), 2);
        assert_eq!(agent.total_steps(), 2000);
        assert!((agent.q_values()[2] - 0.85).abs() < 0.06);

        let bytes = agent.to_bytes();
        let restored = EpsilonGreedy::from_bytes(&bytes).unwrap();
        assert_eq!(restored.predict(), agent.predict());
        assert_eq!(restored.q_values(), agent.q_values());
        assert_eq!(restored.counts(), agent.counts());
        assert_eq!(restored.total_steps(), agent.total_steps());
        assert!((restored.epsilon() - agent.epsilon()).abs() < 1e-12);

        // Wrong tag fails cleanly
        assert!(UCB1::from_bytes(&bytes).is_err());
    }

    #[test]
    fn test_ucb1_convergence_and_dit_roundtrip() {
        let mut env = BanditEnv::new(
            4,
            "gaussian",
            vec![0.2, 1.8, -0.5, 0.6],
            Some(vec![0.5, 0.5, 0.5, 0.5]),
            1,
            77,
        )
        .unwrap();
        let mut agent = UCB1::with_default_c(4).unwrap();

        let total_rew = agent.fit_env(&mut env, 1500).unwrap();
        assert!(
            total_rew > 2200.0,
            "expected strong UCB1 reward, got {total_rew}"
        );
        assert_eq!(agent.predict(), 1);
        assert_eq!(agent.total_steps(), 1500);
        assert!(agent.counts()[1] > 1100);

        let bytes = agent.to_bytes();
        let restored = UCB1::from_bytes(&bytes).unwrap();
        assert_eq!(restored.predict(), 1);
        assert_eq!(restored.q_values(), agent.q_values());
        assert_eq!(restored.counts(), agent.counts());
        assert_eq!(restored.total_steps(), 1500);
        assert!((restored.c() - SQRT_2).abs() < 1e-12);
    }

    #[test]
    fn test_thompson_sampling_bernoulli_and_gaussian_plus_dit() {
        // Bernoulli TS
        let mut bern_env =
            BanditEnv::new(4, "bernoulli", vec![0.15, 0.35, 0.2, 0.88], None, 1, 9).unwrap();
        let mut bern_ts = ThompsonSampling::new(4, "bernoulli", 2025).unwrap();
        let rew = bern_ts.fit_env(&mut bern_env, 1500).unwrap();
        assert!(
            rew > 1150.0,
            "expected strong Bernoulli TS reward, got {rew}"
        );
        assert_eq!(bern_ts.predict(), 3);

        let b_bytes = bern_ts.to_bytes();
        let b_restored = ThompsonSampling::from_bytes(&b_bytes).unwrap();
        assert_eq!(b_restored.predict(), 3);
        assert_eq!(b_restored.mode(), "bernoulli");
        assert_eq!(b_restored.q_values(), bern_ts.q_values());
        assert_eq!(b_restored.alphas(), bern_ts.alphas());
        assert_eq!(b_restored.betas(), bern_ts.betas());

        // Gaussian NIG TS
        let mut gauss_env = BanditEnv::new(
            3,
            "gaussian",
            vec![-1.0, 2.5, 0.5],
            Some(vec![0.8, 0.6, 0.7]),
            1,
            314,
        )
        .unwrap();
        let mut gauss_ts = ThompsonSampling::new(3, "gaussian", 99).unwrap();
        let g_rew = gauss_ts.fit_env(&mut gauss_env, 1500).unwrap();
        assert!(
            g_rew > 3200.0,
            "expected strong Gaussian TS reward, got {g_rew}"
        );
        assert_eq!(gauss_ts.predict(), 1);
        assert!((gauss_ts.q_values()[1] - 2.5).abs() < 0.15);

        let g_bytes = gauss_ts.to_bytes();
        let g_restored = ThompsonSampling::from_bytes(&g_bytes).unwrap();
        assert_eq!(g_restored.predict(), 1);
        assert_eq!(g_restored.mode(), "gaussian");
        assert_eq!(g_restored.q_values(), gauss_ts.q_values());
        assert_eq!(g_restored.counts(), gauss_ts.counts());
        assert_eq!(g_restored.total_steps(), 1500);
    }

    #[test]
    fn test_gamma_and_beta_sampler_moments() {
        let mut rng = FastRng::new(12345);
        // Gamma(0.5, 1) has mean 0.5, var 0.5 (tests shape < 1 boost path)
        let n = 10_000usize;
        let mut sum_small = 0.0;
        for _ in 0..n {
            let x = sample_gamma(0.5, &mut rng);
            assert!(x >= 0.0 && x.is_finite());
            sum_small += x;
        }
        assert!((sum_small / n as f64 - 0.5).abs() < 0.04);

        // Beta(2.0, 6.0) has mean 2 / 8 = 0.25
        let mut sum_beta = 0.0;
        for _ in 0..n {
            let b = sample_beta(2.0, 6.0, &mut rng);
            assert!((0.0..=1.0).contains(&b));
            sum_beta += b;
        }
        assert!((sum_beta / n as f64 - 0.25).abs() < 0.02);
    }
}
