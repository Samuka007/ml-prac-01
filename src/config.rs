use burn::config::Config;
use schemars::JsonSchema;

use crate::{
    rnn::RnnConfig,
    train::{HyperParameters, TrainingMode},
};

#[derive(Config, Debug, JsonSchema)]
pub struct ProjectConfig {
    pub model: RnnConfig,
    pub hyperparameters: HyperParameters,
    pub training: TrainingMode,
    pub pretrained_model: Option<String>,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        Self {
            model: RnnConfig::new(),
            hyperparameters: HyperParameters::new(),
            training: TrainingMode::TeacherForcing {
                loss_decay_gamma: 1.0,
            },
            pretrained_model: None
        }
    }
}
