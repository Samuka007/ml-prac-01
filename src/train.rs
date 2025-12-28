use burn::{
    config::Config,
    data::dataloader::DataLoaderBuilder,
    module::Module,
    optim::AdamConfig,
    record::CompactRecorder,
    tensor::backend::AutodiffBackend,
    train::{LearnerBuilder, LearningStrategy, metric::LossMetric},
};
use schemars::JsonSchema;

use crate::{
    data::{TrigBatcher, TrigDataset},
    rnn::{RnnConfig, TrainingMode, TrainingParams},
};

/// Training configuration for RNN time series prediction.
///
/// All parameters can be set via TOML config files. The JSON schema is auto-generated
/// from this struct using the `schemars` crate via `cargo run --bin gen_schema`.
///
/// # Training Modes
///
/// - `use_autoregressive = false` (Teacher Forcing): Uses ground truth values at each
///   timestep during training. Faster convergence but may suffer from exposure bias.
///
/// - `use_autoregressive = true` (Autoregressive): Uses model's own predictions as input
///   at each timestep. Better matches inference behavior and improves multi-step accuracy.
///
/// # K-Step Loss
///
/// The model predicts K future steps and computes a weighted loss with exponential decay:
/// Loss = Σ(γ^t * MSE(pred_t, target_t)) where t ∈ [0, K-1]
///
/// - `loss_decay_gamma = 1.0`: All steps weighted equally
/// - `loss_decay_gamma = 0.9`: Exponential decay (default, balanced)
/// - `loss_decay_gamma = 0.0`: Only last step matters
#[derive(Config, Debug, JsonSchema)]
pub struct TrainingConfig {
    /// RNN model architecture configuration (hidden_size)
    pub model: RnnConfig,

    /// Number of training epochs (default: 10, recommended: 50+)
    #[config(default = 10)]
    pub epochs: usize,

    /// Batch size for training (default: 64)
    #[config(default = 64)]
    pub batch_size: usize,

    /// Number of worker threads for data loading (default: 4)
    #[config(default = 4)]
    pub num_workers: usize,

    /// Random seed for reproducibility (default: 42)
    #[config(default = 42)]
    pub seed: u64,

    /// SGD learning rate (default: 0.0001, recommended: 0.001 for faster convergence)
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,

    /// Gradient clipping norm (currently unused, reserved for future Adam implementation)
    #[config(default = 1.0)]
    pub grad_clip_norm: f64,

    /// Number of future steps to predict for multi-step loss computation (default: 10)
    #[config(default = 10)]
    pub k_steps: usize,

    /// Training mode: false=teacher forcing (fast), true=autoregressive (accurate)
    #[config(default = false)]
    pub use_autoregressive: bool,

    /// Use scheduled sampling (overrides use_autoregressive)
    #[config(default = false)]
    pub use_scheduled: bool,

    /// K-step loss decay factor: γ^t for step t (1.0=uniform, 0.9=decay, 0.0=last only)
    #[config(default = 0.9)]
    pub loss_decay_gamma: f32,
}

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn train<B: AutodiffBackend>(artifact_dir: &str, config: TrainingConfig, device: B::Device) {
    create_artifact_dir(artifact_dir);
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    B::seed(&device, config.seed);

    let training_mode = if config.use_scheduled {
        TrainingMode::ScheduledSampling
    } else if config.use_autoregressive {
        TrainingMode::Autoregressive
    } else {
        TrainingMode::TeacherForcing
    };

    let batcher = TrigBatcher {
        training_params: TrainingParams {
            mode: training_mode,
            loss_decay_gamma: config.loss_decay_gamma,
            teacher_forcing_ratio: 0.5,
        },
    };
    let k_steps = config.k_steps;

    // Create training dataset and get normalization stats
    let train_dataset = TrigDataset::new(2000, 100, Some(0.0), 4, k_steps);
    let norm_stats = train_dataset.norm_stats.clone();

    // Save normalization stats for inference
    let norm_stats_path = format!("{artifact_dir}/norm_stats.json");
    let norm_json = serde_json::json!({
        "mean": norm_stats.mean,
        "std": norm_stats.std
    });
    std::fs::write(
        &norm_stats_path,
        serde_json::to_string_pretty(&norm_json).unwrap(),
    )
    .expect("Should be able to save norm stats");
    log::info!("Saved normalization stats to {}", norm_stats_path);

    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        // .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(train_dataset);

    // Use same normalization stats for validation dataset
    let valid_dataset = TrigDataset::new_with_stats(100, 100, Some(0.0), 4, k_steps, norm_stats);
    let dataloader_test = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        // .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(valid_dataset);

    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .learning_strategy(LearningStrategy::SingleDevice(device.clone()))
        .grads_accumulation(1)
        .num_epochs(config.epochs)
        .summary()
        .build(
            config.model.init::<B>(&device),
            AdamConfig::new().init(),
            config.learning_rate,
        );

    let result = learner.fit(dataloader_train, dataloader_test);

    result
        .model
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
}
