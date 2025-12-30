use std::sync::Arc;

use burn::{
    Tensor,
    config::Config,
    data::dataloader::{DataLoader, DataLoaderBuilder},
    module::Module,
    prelude::Backend,
    record::{CompactRecorder, Recorder},
    tensor::backend::AutodiffBackend,
    train::{
        LearnerBuilder, LearningStrategy, MetricEarlyStoppingStrategy, RegressionOutput,
        StoppingCondition, TrainOutput, TrainStep, ValidStep,
        metric::{
            LossMetric,
            store::{Aggregate, Direction, Split},
        },
    },
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    config::TrainingConfig,
    data::{TrigBatch, TrigBatcher, TrigDataset},
    rnn::Rnn,
};

/// Training mode for K-step loss computation
#[derive(Clone, Copy, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrainingMode {
    /// Use ground truth inputs at each timestep (faster convergence)
    TeacherForcing { loss_decay_gamma: f32 },
    /// Use model's own predictions as input (better multi-step accuracy)
    AutoRegressive { loss_decay_gamma: f32 },
}

#[derive(Config, Debug, JsonSchema)]
pub struct HyperParameters {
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
}

#[derive(Config, Debug, JsonSchema)]
pub struct EarlyStoppingConfig {
    /// Number of epochs with no improvement to wait before stopping
    #[config(default = 5)]
    pub patience: usize,
}

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

fn prepare_data<B0: AutodiffBackend, B1: Backend>(
    training: TrainingMode,
    artifact_dir: &str,
    params: &HyperParameters,
) -> (
    Arc<dyn DataLoader<B0, TrigBatch<B0>>>,
    Arc<dyn DataLoader<B1, TrigBatch<B1>>>,
) {
    let batcher = TrigBatcher { training };

    // Create training dataset and get normalization stats
    let train_dataset = TrigDataset::new(2000, 100, Some(0.0), 4, params.k_steps);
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
        .batch_size(params.batch_size)
        .num_workers(params.num_workers)
        .build(train_dataset);

    // Use same normalization stats for validation dataset
    let valid_dataset =
        TrigDataset::new_with_stats(100, 100, Some(0.0), 4, params.k_steps, norm_stats);
    let dataloader_test = DataLoaderBuilder::new(batcher.clone())
        .batch_size(params.batch_size)
        .num_workers(params.num_workers)
        .build(valid_dataset);

    (dataloader_train, dataloader_test)
}

pub fn train<B: AutodiffBackend>(
    artifact_dir: &str,
    config: crate::config::TrainingConfig,
    device: B::Device,
    pretrained_model_path: Option<String>,
) {
    create_artifact_dir(artifact_dir);

    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Should save config");

    let TrainingConfig {
        model,
        hyperparameters,
        training,
        optimizer,
        early_stopping,
    } = &config;

    let HyperParameters {
        epochs,
        learning_rate,
        ..
    } = *hyperparameters;

    B::seed(&device, hyperparameters.seed);

    let recorder = CompactRecorder::new();

    let mut model = model.init::<B>(&device);

    if let Some(pretrained) = pretrained_model_path {
        let record = recorder
            .load(format!("{pretrained}/model").into(), &device)
            .expect("Pretrained model not exist!");
        model = model.load_record(record);
    }

    let model = model;

    let train_metric = LossMetric::new();

    let mut learner_builder = LearnerBuilder::new(&artifact_dir);

    if let Some(early_stopping) = early_stopping {
        let early_stoping_strategy = MetricEarlyStoppingStrategy::new(
            &train_metric,
            Aggregate::Mean,
            Direction::Lowest,
            Split::Train,
            StoppingCondition::NoImprovementSince {
                n_epochs: early_stopping.patience,
            },
        );

        learner_builder = learner_builder.early_stopping(early_stoping_strategy);
    }

    let learner = learner_builder
        .metric_train_numeric(train_metric)
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(recorder.clone())
        .learning_strategy(LearningStrategy::SingleDevice(device))
        .grads_accumulation(1)
        .num_epochs(epochs)
        .summary()
        .build(model, optimizer.init(), learning_rate);

    let (dataloader_train, dataloader_test) =
        prepare_data(training.clone(), artifact_dir, hyperparameters);

    let result = learner.fit(dataloader_train, dataloader_test);

    result
        .model
        .save_file(format!("{artifact_dir}/model"), &recorder)
        .expect("Trained model should be saved successfully");
}

impl<B: AutodiffBackend> TrainStep<TrigBatch<B>, RegressionOutput<B>> for Rnn<B> {
    fn step(&self, batch: TrigBatch<B>) -> burn::train::TrainOutput<RegressionOutput<B>> {
        let k_steps = batch.targets.dims()[1];

        let [_batch_size, seq_length] = batch.seq.dims();
        let device = batch.seq.device();

        let mut hidden = self.warmup(batch.seq.clone(), None);

        let mut outputs: Vec<Tensor<B, 2>> = Vec::with_capacity(k_steps);
        let mut last_input = batch.seq.narrow(1, seq_length - 1, 1);

        // Use training params from batch
        let (regressive, weights) = match batch.training {
            TrainingMode::AutoRegressive { loss_decay_gamma } => {
                // Exponential decay weights: [γ^0, γ^1, γ^2, ..., γ^(K-1)]
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (true, weights_tensor)
            }
            TrainingMode::TeacherForcing { loss_decay_gamma } => {
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (false, weights_tensor)
            }
        };

        for t in 0..k_steps {
            (last_input, hidden) = self.forward_step(last_input, hidden);
            outputs.push(last_input.clone());
            if !regressive {
                last_input = batch.targets.clone().narrow(1, t, 1);
            }
        }

        let stacked = Tensor::cat(outputs, 1);

        // Weighted MSE: element-wise (output - target)^2 * weights, then mean over batch
        let diff = stacked.clone() - batch.targets.clone();
        let squared = diff.clone() * diff;
        let weighted = squared * weights; // broadcast [batch, K] * [1, K]
        let loss = weighted.mean();

        let item = RegressionOutput::new(loss, stacked, batch.targets);
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<TrigBatch<B>, RegressionOutput<B>> for Rnn<B> {
    fn step(&self, batch: TrigBatch<B>) -> RegressionOutput<B> {
        let k_steps = batch.targets.dims()[1];
        let [_batch_size, seq_length] = batch.seq.dims();
        let device = batch.seq.device();

        let mut hidden = self.warmup(batch.seq.clone(), None);

        let mut outputs: Vec<Tensor<B, 2>> = Vec::with_capacity(k_steps);
        let mut last_input = batch.seq.narrow(1, seq_length - 1, 1);

        // Use training params from batch
        let (regressive, weights) = match batch.training {
            TrainingMode::AutoRegressive { loss_decay_gamma } => {
                // Exponential decay weights: [γ^0, γ^1, γ^2, ..., γ^(K-1)]
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (true, weights_tensor)
            }
            TrainingMode::TeacherForcing { loss_decay_gamma } => {
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (false, weights_tensor)
            }
        };

        for t in 0..k_steps {
            (last_input, hidden) = self.forward_step(last_input, hidden);
            outputs.push(last_input.clone());
            if !regressive {
                last_input = batch.targets.clone().narrow(1, t, 1);
            }
        }

        let stacked = Tensor::cat(outputs, 1);

        // Weighted MSE: element-wise (output - target)^2 * weights, then mean over batch
        let diff = stacked.clone() - batch.targets.clone();
        let squared = diff.clone() * diff;
        let weighted = squared * weights; // broadcast [batch, K] * [1, K]
        let loss = weighted.mean();

        RegressionOutput::new(loss, stacked, batch.targets)
    }
}
