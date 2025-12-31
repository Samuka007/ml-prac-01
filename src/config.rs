use burn::config::Config;
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::AdamWConfig;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    rnn::RnnConfig,
    train::{EarlyStoppingConfig, HyperParameters, TrainingMode},
};

/// Adam configuration.
#[derive(Config, Debug, JsonSchema)]
pub struct AdamWConfigProxy {
    /// Parameter for Adam.
    #[schemars(default = "default_beta_1")]
    beta_1: f32,
    /// Parameter for Adam.
    #[schemars(default = "default_beta_2")]
    beta_2: f32,
    /// A value required for numerical stability.
    #[schemars(default = "default_epsilon")]
    epsilon: f32,
    /// Weight decay config.
    #[schemars(default = "default_weight_decay")]
    weight_decay: f32,

    #[schemars(default)]
    continous_weight_decay: bool,

    /// [Gradient Clipping](GradientClippingConfig) config.
    #[schemars(with = "Option<GradientClippingConfigProxy>")]
    #[schemars(default)]
    grad_clipping: Option<GradientClippingConfig>,
}

fn default_beta_1() -> f32 {
    0.9
}

fn default_beta_2() -> f32 {
    0.999
}

fn default_epsilon() -> f32 {
    1e-5
}

fn default_weight_decay() -> f32 {
    1e-4
}

#[derive(Config, Debug, JsonSchema)]
/// Gradient Clipping provides a way to mitigate exploding gradients
pub enum GradientClippingConfigProxy {
    Value(f32),
    Norm(f32),
}

/// Training configuration loaded from JSON files
#[derive(Clone, Serialize, Deserialize, Debug, JsonSchema)]
pub struct TrainingConfig {
    pub model: RnnConfig,
    pub hyperparameters: HyperParameters,
    pub training: TrainingMode,
    #[schemars(with = "AdamWConfigProxy")]
    #[serde(default = "AdamWConfig::new")]
    pub optimizer: AdamWConfig,
    #[serde(default)]
    pub early_stopping: Option<EarlyStoppingConfig>,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            model: RnnConfig::new(),
            hyperparameters: HyperParameters::new(),
            training: TrainingMode::TeacherForcing {
                loss_decay_gamma: 1.0,
            },
            optimizer: AdamWConfig::new(),
            early_stopping: None,
        }
    }
}
