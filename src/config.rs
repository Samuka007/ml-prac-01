use burn::config::Config;
use schemars::JsonSchema;

use crate::{rnn::RnnConfig, train::TrainingConfig};

#[derive(Config, Debug, JsonSchema)]
pub struct ProjectConfig {
    // pub output_dir: String,
    pub model: RnnConfig,
    pub training: TrainingConfig,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        Self {
            // output_dir: "./bin".to_string(),
            model: RnnConfig::new(),
            training: TrainingConfig::new(),
        }
    }
}
