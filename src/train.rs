use burn::{
    Tensor,
    config::Config,
    data::dataloader::DataLoaderBuilder,
    module::Module,
    optim::AdamConfig,
    prelude::Backend,
    record::CompactRecorder,
    tensor::backend::AutodiffBackend,
    train::{
        LearnerBuilder, LearningStrategy, RegressionOutput, TrainOutput, TrainStep, ValidStep,
        metric::LossMetric,
    },
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    config::ProjectConfig,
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

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn train<B: AutodiffBackend>(artifact_dir: &str, config: ProjectConfig, device: B::Device) {
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    let ProjectConfig {
        model,
        hyperparameters,
        training,
        pretrained_model,
    } = config;
    create_artifact_dir(artifact_dir);
    B::seed(&device, hyperparameters.seed);

    let batcher = TrigBatcher { training };
    let k_steps = hyperparameters.k_steps;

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
        .batch_size(hyperparameters.batch_size)
        .num_workers(hyperparameters.num_workers)
        .build(train_dataset);

    // Use same normalization stats for validation dataset
    let valid_dataset = TrigDataset::new_with_stats(100, 100, Some(0.0), 4, k_steps, norm_stats);
    let dataloader_test = DataLoaderBuilder::new(batcher.clone())
        .batch_size(hyperparameters.batch_size)
        .num_workers(hyperparameters.num_workers)
        .build(valid_dataset);

    let learner = LearnerBuilder::new(&artifact_dir)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .learning_strategy(LearningStrategy::SingleDevice(device.clone()))
        .grads_accumulation(1)
        .num_epochs(hyperparameters.epochs)
        .summary()
        .build(
            model.init::<B>(&device),
            AdamConfig::new().init(),
            hyperparameters.learning_rate,
        );

    let result = learner.fit(dataloader_train, dataloader_test);

    result
        .model
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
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
            let input = last_input;
            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
            let output = self.w_hy.forward(hidden.clone());
            outputs.push(output.clone());
            last_input = if regressive {
                output
            } else {
                batch.targets.clone().narrow(1, t, 1)
            };
        }

        let stacked = Tensor::cat(outputs, 1);

        // Debug: print outputs every 1000 iterations to track training progress
        static ITER_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let iter = ITER_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if iter.is_multiple_of(1000) {
            log::debug!(
                "[iter {}] outputs[0, 0..5]: {:?}",
                iter,
                stacked
                    .clone()
                    .narrow(0, 0, 1)
                    .narrow(1, 0, 5)
                    .into_data()
                    .to_vec::<f32>()
            );
        }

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
        let [batch_size, seq_length] = batch.seq.dims();
        let device = batch.seq.device();

        let mut hidden = Tensor::zeros([batch_size, self.d_hidden], &device);

        for t in 0..(seq_length - 1) {
            let input = batch.seq.clone().narrow(1, t, 1); // [batch, 1]
            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
        }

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
            let input = last_input;
            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
            let output = self.w_hy.forward(hidden.clone());
            outputs.push(output.clone());
            last_input = if regressive {
                output
            } else {
                batch.targets.clone().narrow(1, t, 1)
            };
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
