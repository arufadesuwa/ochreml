// OchreML Pure-Rust Unified .dit Runtime Loader & Dispatcher (*≧ω≦*)
// Loads DIT\x01 models (Classical ML, nn::Sequential, nn::CausalLM) without Python,
// stripping self-delimiting OMFN feature-name trailers before binary deserialization.

use crate::decision_tree::{DecisionTreeClassifier, DecisionTreeRegressor};
use crate::device::parse_device;
use crate::dit_io::{DIT_MAGIC, strip_omfn_trailer, validate_dit_path};
use crate::error::{OchreError, OchreResult};
use crate::forest::{RandomForestClassifier, RandomForestRegressor};
use crate::linear_regression::LinearRegression;
use crate::linear_svm::LinearSVC;
use crate::logistic_regression::LogisticRegression;
use crate::matrix::Matrix;
use crate::naive_bayes::{BernoulliNB, ComplementNB, MultinomialNB};
use crate::neural_network::{MLPClassifier, MLPRegressor};
use crate::nn::sequential::{Sequential, SequentialLayer};
use crate::nn::transformer::CausalLM;
use crate::ridge::{Ridge, RidgeClassifier};
use crate::{
    TAG_BERNOULLI_NB, TAG_COMPLEMENT_NB, TAG_DT_CLASSIFIER, TAG_DT_REGRESSOR,
    TAG_LINEAR_REGRESSION, TAG_LINEAR_SVC, TAG_LOGISTIC_REGRESSION, TAG_MLP_CLASSIFIER,
    TAG_MLP_REGRESSOR, TAG_MULTINOMIAL_NB, TAG_NN_CAUSAL_LM_COMPACT, TAG_NN_SEQUENTIAL,
    TAG_NN_TRANSFORMER_LM, TAG_RANDOM_FOREST_CLASSIFIER, TAG_RANDOM_FOREST_REGRESSOR, TAG_RIDGE,
    TAG_RIDGE_CLASSIFIER,
};

/// Pure-Rust loaded `.dit` model supporting inference, inspection, and edge/ONNX export (＾▽＾).
#[derive(Clone)]
pub enum LoadedModel {
    LinearRegression(LinearRegression),
    Ridge(Ridge),
    RidgeClassifier(RidgeClassifier),
    LogisticRegression(LogisticRegression),
    LinearSVC(LinearSVC),
    DecisionTreeClassifier(DecisionTreeClassifier),
    DecisionTreeRegressor(DecisionTreeRegressor),
    RandomForestClassifier(RandomForestClassifier),
    RandomForestRegressor(RandomForestRegressor),
    MLPClassifier(MLPClassifier),
    MLPRegressor(MLPRegressor),
    MultinomialNB(MultinomialNB),
    BernoulliNB(BernoulliNB),
    ComplementNB(ComplementNB),
    Sequential(Sequential),
    CausalLM(Box<CausalLM>),
}

/// Loaded `.dit` model bundled with optional `OMFN` feature names (o´∀｀o).
#[derive(Clone)]
pub struct LoadedDit {
    pub model: LoadedModel,
    pub feature_names: Option<Vec<String>>,
}

impl LoadedModel {
    /// Deserializes a `.dit` payload (automatically stripping any `OMFN` trailer first) (*≧ω≦*).
    pub fn from_dit_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<LoadedDit> {
        let (clean, feature_names) = strip_omfn_trailer(bytes);
        if clean.len() < 5 || &clean[..4] != DIT_MAGIC {
            return Err(OchreError::InvalidDitHeader);
        }
        let tag = clean[4];
        let model = match tag {
            TAG_LINEAR_REGRESSION => {
                LoadedModel::LinearRegression(LinearRegression::from_bytes(clean, device)?)
            }
            TAG_RIDGE => LoadedModel::Ridge(Ridge::from_bytes(clean, device)?),
            TAG_RIDGE_CLASSIFIER => {
                LoadedModel::RidgeClassifier(RidgeClassifier::from_bytes(clean, device)?)
            }
            TAG_LOGISTIC_REGRESSION => {
                LoadedModel::LogisticRegression(LogisticRegression::from_bytes(clean, device)?)
            }
            TAG_LINEAR_SVC => LoadedModel::LinearSVC(LinearSVC::from_bytes(clean, device)?),
            TAG_DT_CLASSIFIER => LoadedModel::DecisionTreeClassifier(
                DecisionTreeClassifier::from_bytes(clean, device)?,
            ),
            TAG_DT_REGRESSOR => LoadedModel::DecisionTreeRegressor(
                DecisionTreeRegressor::from_bytes(clean, device)?,
            ),
            TAG_RANDOM_FOREST_CLASSIFIER => LoadedModel::RandomForestClassifier(
                RandomForestClassifier::from_bytes(clean, device)?,
            ),
            TAG_RANDOM_FOREST_REGRESSOR => LoadedModel::RandomForestRegressor(
                RandomForestRegressor::from_bytes(clean, device)?,
            ),
            TAG_MLP_CLASSIFIER => {
                LoadedModel::MLPClassifier(MLPClassifier::from_bytes(clean, device)?)
            }
            TAG_MLP_REGRESSOR => {
                LoadedModel::MLPRegressor(MLPRegressor::from_bytes(clean, device)?)
            }
            TAG_MULTINOMIAL_NB => {
                LoadedModel::MultinomialNB(MultinomialNB::from_bytes(clean, device)?)
            }
            TAG_BERNOULLI_NB => LoadedModel::BernoulliNB(BernoulliNB::from_bytes(clean, device)?),
            TAG_COMPLEMENT_NB => {
                LoadedModel::ComplementNB(ComplementNB::from_bytes(clean, device)?)
            }
            TAG_NN_SEQUENTIAL => {
                let dev = parse_device(device)?;
                LoadedModel::Sequential(Sequential::from_dit_bytes(clean, dev)?)
            }
            TAG_NN_TRANSFORMER_LM | TAG_NN_CAUSAL_LM_COMPACT => {
                let dev = parse_device(device)?;
                LoadedModel::CausalLM(Box::new(CausalLM::from_dit_bytes(clean, dev)?))
            }
            other => {
                return Err(OchreError::InvalidParameter(format!(
                    "Unsupported .dit model tag {other} in pure-Rust runtime ( >_< )"
                )));
            }
        };
        Ok(LoadedDit {
            model,
            feature_names,
        })
    }

    /// Loads a `.dit` file from disk into a pure-Rust `LoadedDit` (＾▽＾).
    pub fn from_dit_path(path: &str, device: Option<&str>) -> OchreResult<LoadedDit> {
        validate_dit_path(path)?;
        let bytes = std::fs::read(path).map_err(|e| {
            OchreError::InvalidParameter(format!(
                "Failed to read .dit file '{path}': {e} (´；ω；`)"
            ))
        })?;
        Self::from_dit_bytes(&bytes, device)
    }

    /// Binary `DIT\x01` tag byte identifying the loaded model variant.
    pub fn tag(&self) -> u8 {
        match self {
            LoadedModel::LinearRegression(_) => TAG_LINEAR_REGRESSION,
            LoadedModel::Ridge(_) => TAG_RIDGE,
            LoadedModel::RidgeClassifier(_) => TAG_RIDGE_CLASSIFIER,
            LoadedModel::LogisticRegression(_) => TAG_LOGISTIC_REGRESSION,
            LoadedModel::LinearSVC(_) => TAG_LINEAR_SVC,
            LoadedModel::DecisionTreeClassifier(_) => TAG_DT_CLASSIFIER,
            LoadedModel::DecisionTreeRegressor(_) => TAG_DT_REGRESSOR,
            LoadedModel::RandomForestClassifier(_) => TAG_RANDOM_FOREST_CLASSIFIER,
            LoadedModel::RandomForestRegressor(_) => TAG_RANDOM_FOREST_REGRESSOR,
            LoadedModel::MLPClassifier(_) => TAG_MLP_CLASSIFIER,
            LoadedModel::MLPRegressor(_) => TAG_MLP_REGRESSOR,
            LoadedModel::MultinomialNB(_) => TAG_MULTINOMIAL_NB,
            LoadedModel::BernoulliNB(_) => TAG_BERNOULLI_NB,
            LoadedModel::ComplementNB(_) => TAG_COMPLEMENT_NB,
            LoadedModel::Sequential(_) => TAG_NN_SEQUENTIAL,
            LoadedModel::CausalLM(_) => TAG_NN_TRANSFORMER_LM,
        }
    }

    /// Human-readable model class name.
    pub fn model_name(&self) -> &'static str {
        match self {
            LoadedModel::LinearRegression(_) => "LinearRegression",
            LoadedModel::Ridge(_) => "Ridge",
            LoadedModel::RidgeClassifier(_) => "RidgeClassifier",
            LoadedModel::LogisticRegression(_) => "LogisticRegression",
            LoadedModel::LinearSVC(_) => "LinearSVC",
            LoadedModel::DecisionTreeClassifier(_) => "DecisionTreeClassifier",
            LoadedModel::DecisionTreeRegressor(_) => "DecisionTreeRegressor",
            LoadedModel::RandomForestClassifier(_) => "RandomForestClassifier",
            LoadedModel::RandomForestRegressor(_) => "RandomForestRegressor",
            LoadedModel::MLPClassifier(_) => "MLPClassifier",
            LoadedModel::MLPRegressor(_) => "MLPRegressor",
            LoadedModel::MultinomialNB(_) => "MultinomialNB",
            LoadedModel::BernoulliNB(_) => "BernoulliNB",
            LoadedModel::ComplementNB(_) => "ComplementNB",
            LoadedModel::Sequential(_) => "Sequential",
            LoadedModel::CausalLM(_) => "CausalLM",
        }
    }

    /// Number of expected input features (if known).
    pub fn n_features_in(&self) -> Option<usize> {
        match self {
            LoadedModel::LinearRegression(m) => m.n_features_in_,
            LoadedModel::Ridge(m) => m.n_features_in_,
            LoadedModel::RidgeClassifier(m) => m.n_features_in_,
            LoadedModel::LogisticRegression(m) => m.n_features_in_,
            LoadedModel::LinearSVC(m) => m.n_features_in_,
            LoadedModel::DecisionTreeClassifier(m) => m.n_features_in_,
            LoadedModel::DecisionTreeRegressor(m) => m.n_features_in_,
            LoadedModel::RandomForestClassifier(m) => m.n_features_in(),
            LoadedModel::RandomForestRegressor(m) => m.n_features_in(),
            LoadedModel::MLPClassifier(m) => m.n_features_in(),
            LoadedModel::MLPRegressor(m) => m.n_features_in(),
            LoadedModel::MultinomialNB(m) => m.n_features_in_,
            LoadedModel::BernoulliNB(m) => m.n_features_in_,
            LoadedModel::ComplementNB(m) => m.n_features_in_,
            LoadedModel::Sequential(m) => m.layers.iter().find_map(|layer| match layer {
                SequentialLayer::Linear(lin) => Some(lin.in_features),
                _ => None,
            }),
            LoadedModel::CausalLM(m) => Some(m.config.vocab_size),
        }
    }

    /// Number of scalar outputs per sample produced by `predict_f64`.
    pub fn n_outputs(&self) -> usize {
        match self {
            LoadedModel::LinearRegression(m) => {
                if m.is_multi_target_ {
                    m.n_targets_.max(1)
                } else {
                    1
                }
            }
            LoadedModel::Ridge(m) => {
                if m.is_multi_target_ {
                    m.n_targets_.max(1)
                } else {
                    1
                }
            }
            LoadedModel::MLPRegressor(m) => m.n_outputs().unwrap_or(1).max(1),
            LoadedModel::Sequential(m) => m
                .layers
                .iter()
                .rev()
                .find_map(|layer| match layer {
                    SequentialLayer::Linear(lin) => Some(lin.out_features),
                    _ => None,
                })
                .unwrap_or(1),
            _ => 1,
        }
    }

    /// Runs batched `f64` prediction on a row-major `Matrix`, returning flattened `[n_rows * n_outputs]` (*≧ω≦*).
    pub fn predict_f64(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        match self {
            LoadedModel::LinearRegression(m) => {
                if m.is_multi_target_ {
                    Ok(m.predict_multi(x)?.data)
                } else {
                    m.predict(x)
                }
            }
            LoadedModel::Ridge(m) => {
                if m.is_multi_target_ {
                    Ok(m.predict_multi(x)?.data)
                } else {
                    m.predict(x)
                }
            }
            LoadedModel::RidgeClassifier(m) => m.predict(x),
            LoadedModel::LogisticRegression(m) => m.predict(x),
            LoadedModel::LinearSVC(m) => m.predict(x),
            LoadedModel::DecisionTreeClassifier(m) => m.predict(x),
            LoadedModel::DecisionTreeRegressor(m) => m.predict(x),
            LoadedModel::RandomForestClassifier(m) => m.predict(x),
            LoadedModel::RandomForestRegressor(m) => m.predict(x),
            LoadedModel::MLPClassifier(m) => m.predict(x),
            LoadedModel::MLPRegressor(m) => Ok(m.predict(x)?.data),
            LoadedModel::MultinomialNB(m) => m.predict(x),
            LoadedModel::BernoulliNB(m) => m.predict(x),
            LoadedModel::ComplementNB(m) => m.predict(x),
            LoadedModel::Sequential(m) => {
                let x_f32: Vec<f32> = x.data.iter().map(|&v| v as f32).collect();
                let (out_f32, _out_dim) = m.predict(&x_f32, x.rows, x.cols, x.rows.max(1))?;
                Ok(out_f32.into_iter().map(|v| v as f64).collect())
            }
            LoadedModel::CausalLM(_) => Err(OchreError::InvalidParameter(
                "CausalLM models use generate_tokens() instead of predict_f64() ( >_< )"
                    .to_string(),
            )),
        }
    }

    /// Runs autoregressive token generation for loaded `CausalLM` models (＾▽＾).
    pub fn generate_tokens(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> OchreResult<Vec<u32>> {
        let LoadedModel::CausalLM(lm) = self else {
            return Err(OchreError::InvalidParameter(format!(
                "Model '{}' is not a CausalLM and does not support token generation ( >_< )",
                self.model_name()
            )));
        };
        let prompt_usize: Vec<usize> = prompt_tokens.iter().map(|&t| t as usize).collect();
        let out = lm.generate(
            &prompt_usize,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed,
        )?;
        Ok(out.into_iter().map(|t| t as u32).collect())
    }
}
