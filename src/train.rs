use burn::{
    config::Config,
    data::dataloader::DataLoaderBuilder,
    module::Module,
    optim::SgdConfig,
    record::CompactRecorder,
    tensor::backend::AutodiffBackend,
    train::{LearnerBuilder, LearningStrategy, metric::LossMetric},
};

use crate::{
    data::{TrigBatcher, TrigDataset},
    rnn::{RnnConfig, TrainingMode, TrainingParams},
};

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: RnnConfig,
    pub optimizer: SgdConfig,
    #[config(default = 10)]
    pub epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 4)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
    #[config(default = 1.0)]
    pub grad_clip_norm: f64,
    #[config(default = 10)]
    pub k_steps: usize,
    #[config(default = false)]
    pub use_autoregressive: bool,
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

    let training_mode = if config.use_autoregressive {
        TrainingMode::Autoregressive
    } else {
        TrainingMode::TeacherForcing
    };

    let batcher = TrigBatcher {
        training_params: TrainingParams {
            mode: training_mode,
            loss_decay_gamma: config.loss_decay_gamma,
        },
    };
    let k_steps = config.k_steps;

    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        // .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(TrigDataset::new(2000, 100, None, 4, k_steps));

    let dataloader_test = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        // .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(TrigDataset::new(100, 100, None, 4, k_steps));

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
            // TODO: grad_clip_norm is defined in config but not used
            // Burn's SgdConfig doesn't support gradient clipping directly
            // Consider using AdamConfig or implementing custom gradient clipping
            config.optimizer.init(),
            config.learning_rate,
        );

    let result = learner.fit(dataloader_train, dataloader_test);

    result
        .model
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
}
