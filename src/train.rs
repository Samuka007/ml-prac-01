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
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrainingMode {
    /// Use ground truth inputs at each timestep (faster convergence)
    TeacherForcing { loss_decay_gamma: f32 },
    /// Use model's own predictions as input (better multi-step accuracy)
    AutoRegressive { loss_decay_gamma: f32 },
    /// Mix of ground truth and predictions (bridges TF/AR gap)
    /// teacher_forcing_ratio: probability of using ground truth (0.0=pure AR, 1.0=pure TF)
    ScheduledSampling {
        loss_decay_gamma: f32,
        teacher_forcing_ratio: f32,
    },
    /// Gradually increase k_steps and adjust teacher_forcing_ratio during training
    CurriculumLearning {
        loss_decay_gamma: f32,
        stages: Vec<CurriculumStage>,
    },
}

/// A stage in curriculum learning
#[derive(Clone, Copy, Debug, Deserialize, Serialize, JsonSchema)]
pub struct CurriculumStage {
    /// Starting epoch for this stage (inclusive)
    pub start_epoch: usize,
    /// k_steps for this stage
    pub k_steps: usize,
    /// Teacher forcing ratio for this stage
    pub teacher_forcing_ratio: f32,
}

impl TrainingMode {
    /// Get current curriculum stage parameters based on epoch
    pub fn get_curriculum_params(&self, current_epoch: usize) -> Option<(usize, f32)> {
        match self {
            TrainingMode::CurriculumLearning { stages, .. } => {
                // Find the stage for current epoch (latest stage that has started)
                stages
                    .iter()
                    .filter(|s| s.start_epoch <= current_epoch)
                    .max_by_key(|s| s.start_epoch)
                    .map(|stage| (stage.k_steps, stage.teacher_forcing_ratio))
            }
            _ => None,
        }
    }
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

fn prepare_data<B0: AutodiffBackend, B1: Backend>(
    training: TrainingMode,
    artifact_dir: &str,
    params: &HyperParameters,
) -> (
    Arc<dyn DataLoader<B0, TrigBatch<B0>>>,
    Arc<dyn DataLoader<B1, TrigBatch<B1>>>,
) {
    let batcher = TrigBatcher { training: training.clone() };

    // For curriculum learning, use the maximum k_steps across all stages
    let k_steps = match &training {
        TrainingMode::CurriculumLearning { stages, .. } => {
            stages.iter().map(|s| s.k_steps).max().unwrap_or(params.k_steps)
        }
        _ => params.k_steps,
    };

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
        .batch_size(params.batch_size)
        .num_workers(params.num_workers)
        .build(train_dataset);

    // Use same normalization stats for validation dataset
    let valid_dataset =
        TrigDataset::new_with_stats(100, 100, Some(0.0), 4, k_steps, norm_stats);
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
    std::fs::create_dir_all(artifact_dir).expect("Should create");

    std::fs::write(
        format!("{artifact_dir}/config.json"),
        serde_json::to_string(&config).unwrap(),
    )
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

    log::info!("Training complete. Use scripts/metrics_monitor.py to extract metrics from training log.");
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
        let (mode_type, weights, tf_ratio) = match &batch.training {
            TrainingMode::AutoRegressive { loss_decay_gamma } => {
                // Exponential decay weights: [γ^0, γ^1, γ^2, ..., γ^(K-1)]
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (0, weights_tensor, 0.0) // mode 0 = pure AR
            }
            TrainingMode::TeacherForcing { loss_decay_gamma } => {
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (1, weights_tensor, 1.0) // mode 1 = pure TF
            }
            TrainingMode::ScheduledSampling {
                loss_decay_gamma,
                teacher_forcing_ratio,
            } => {
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (2, weights_tensor, *teacher_forcing_ratio) // mode 2 = scheduled sampling
            }
            TrainingMode::CurriculumLearning { .. } => {
                panic!("Curriculum learning should be handled at training orchestration level, not in individual batches");
            }
        };

        for t in 0..k_steps {
            (last_input, hidden) = self.forward_step(last_input, hidden);
            outputs.push(last_input.clone());

            // Decide whether to use ground truth or prediction for next step
            if mode_type == 1 {
                // Pure teacher forcing: always use ground truth
                last_input = batch.targets.clone().narrow(1, t, 1);
            } else if mode_type == 2 {
                // Scheduled sampling: randomly choose based on tf_ratio
                let use_ground_truth = rand::random::<f32>() < tf_ratio;
                if use_ground_truth {
                    last_input = batch.targets.clone().narrow(1, t, 1);
                }
            }
            // mode_type == 0 (AR): do nothing, keep model prediction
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
        let (mode_type, weights) = match &batch.training {
            TrainingMode::AutoRegressive { loss_decay_gamma } => {
                // Exponential decay weights: [γ^0, γ^1, γ^2, ..., γ^(K-1)]
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (0, weights_tensor) // mode 0 = AR
            }
            TrainingMode::TeacherForcing { loss_decay_gamma } => {
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (1, weights_tensor) // mode 1 = TF
            }
            TrainingMode::ScheduledSampling {
                loss_decay_gamma, ..
            } => {
                // During validation, scheduled sampling behaves like pure AR
                let weights: Vec<f32> = (0..k_steps)
                    .map(|t| loss_decay_gamma.powi(t as i32))
                    .collect();
                let weight_sum: f32 = weights.iter().sum();
                let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
                    .unsqueeze::<2>()  // [1, K]
                    / weight_sum; // normalize so weights sum to 1

                (0, weights_tensor) // mode 0 = AR for validation
            }
            TrainingMode::CurriculumLearning { .. } => {
                panic!("Curriculum learning should be handled at training orchestration level, not in individual batches");
            }
        };

        for t in 0..k_steps {
            (last_input, hidden) = self.forward_step(last_input, hidden);
            outputs.push(last_input.clone());
            // Only use ground truth for next step if mode_type == 1 (pure TF)
            if mode_type == 1 {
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
