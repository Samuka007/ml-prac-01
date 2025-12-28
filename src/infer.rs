use burn::{
    prelude::*,
    record::{CompactRecorder, Recorder as _},
    train::{RegressionOutput, ValidStep},
};

use crate::{
    config::ProjectConfig,
    data::{NormStats, TrigBatch, TrigDataGenerator},
    rnn::Rnn,
};

#[derive(Debug)]
pub struct InferenceLoss {
    pub mse: f32,
    pub rmse: f32,
    pub mae: f32,
    pub weighted_mse: f32,      // 使用训练时的gamma加权
    pub per_step_mse: Vec<f32>, // 每一步的MSE
}

impl InferenceLoss {
    pub fn compute(predictions: &[f32], labels: &[f32], gamma: f32) -> Self {
        assert_eq!(predictions.len(), labels.len());

        let n = predictions.len() as f32;
        let mut sum_squared_error = 0.0;
        let mut sum_abs_error = 0.0;
        let mut per_step_mse = Vec::with_capacity(predictions.len());

        // 计算每步误差和总体指标
        for (pred, label) in predictions.iter().zip(labels.iter()) {
            let error = pred - label;
            let squared_error = error * error;
            sum_squared_error += squared_error;
            sum_abs_error += error.abs();
            per_step_mse.push(squared_error);
        }

        // 计算加权MSE（和训练一致）
        let weights: Vec<f32> = (0..predictions.len())
            .map(|t| gamma.powi(t as i32))
            .collect();
        let weight_sum: f32 = weights.iter().sum();
        let normalized_weights: Vec<f32> = weights.iter().map(|w| w / weight_sum).collect();

        let mut weighted_mse = 0.0;
        for (i, &squared_error) in per_step_mse.iter().enumerate() {
            weighted_mse += squared_error * normalized_weights[i];
        }

        InferenceLoss {
            mse: sum_squared_error / n,
            rmse: (sum_squared_error / n).sqrt(),
            mae: sum_abs_error / n,
            weighted_mse,
            per_step_mse,
        }
    }

    pub fn print_analysis(&self, gamma: f32, predictions: &[f32], labels: &[f32]) {
        log::info!("=== Inference Loss Analysis ===");
        log::info!("Overall metrics:");
        log::info!("  Uniform MSE:  {:.6}", self.mse);
        log::info!("  Uniform RMSE: {:.6}", self.rmse);
        log::info!("  MAE:          {:.6}", self.mae);
        log::info!(
            "  Weighted MSE (gamma={:.2}): {:.6}",
            gamma,
            self.weighted_mse
        );

        // Baseline: always predict 0
        let baseline_mse: f32 = labels.iter().map(|&l| l * l).sum::<f32>() / labels.len() as f32;
        log::info!("  Baseline MSE (predict 0): {:.6}", baseline_mse);
        log::info!(
            "  Model improvement: {:.2}%",
            (1.0 - self.mse / baseline_mse) * 100.0
        );
        log::info!("");

        // 打印前30步的实际值对比
        log::info!("First 30 steps - pred vs true:");
        for i in 0..30.min(predictions.len()) {
            log::info!(
                "  Step {:3}: pred = {:8.5}, true = {:8.5}, error = {:8.5}",
                i + 1,
                predictions[i],
                labels[i],
                predictions[i] - labels[i]
            );
        }

        log::info!("");
        // 分段统计：每10步的平均MSE
        log::info!("Per-step MSE breakdown (10-step windows):");
        let step_size = 10;
        for chunk_idx in 0..(self.per_step_mse.len() / step_size) {
            let start = chunk_idx * step_size;
            let end = (start + step_size).min(self.per_step_mse.len());
            let chunk_mse: f32 =
                self.per_step_mse[start..end].iter().sum::<f32>() / (end - start) as f32;
            log::info!("  Steps {:3}-{:3}: MSE = {:.6}", start + 1, end, chunk_mse);
        }

        log::info!("");
        log::info!("Key observations:");
        let first_10_mse: f32 = self.per_step_mse[..10].iter().sum::<f32>() / 10.0;
        let last_10_mse: f32 = self.per_step_mse[self.per_step_mse.len() - 10..]
            .iter()
            .sum::<f32>()
            / 10.0;
        log::info!("  First 10 steps avg MSE: {:.6}", first_10_mse);
        log::info!("  Last 10 steps avg MSE:  {:.6}", last_10_mse);
        log::info!(
            "  Degradation ratio:      {:.2}x",
            last_10_mse / first_10_mse
        );
    }
}

/// Load normalization stats from artifact directory
fn load_norm_stats(artifact_dir: &str) -> NormStats {
    let norm_stats_path = format!("{artifact_dir}/norm_stats.json");
    let norm_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&norm_stats_path)
            .expect("norm_stats.json should exist; run train first"),
    )
    .expect("norm_stats.json should be valid JSON");

    let mean = norm_json["mean"].as_f64().unwrap() as f32;
    let std = norm_json["std"].as_f64().unwrap() as f32;

    log::info!(
        "Loaded normalization stats: mean={:.6}, std={:.6}",
        mean,
        std
    );
    NormStats { mean, std }
}

pub fn infer<B: Backend>(
    artifact_dir: &str,
    device: B::Device,
    steps: usize,
) -> (Vec<f32>, Vec<f32>) {
    let ProjectConfig {
        model,
        hyperparameters,
        training,
    } = ProjectConfig::load(format!("{artifact_dir}/config.json"))
        .expect("Config should exist for the model; run train first");
    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = model.init::<B>(&device).load_record(record);

    // Load normalization stats from training
    let norm_stats = load_norm_stats(artifact_dir);

    let steps_per_period = 100;
    let generator = TrigDataGenerator::new(steps_per_period, Some(0.0));
    // Generate 4 periods for warmup + 1 period for prediction targets (same as training)
    let full_sequence: Vec<f32> = generator.take(4 * steps_per_period + steps).collect();
    let seq_len = full_sequence.len() - steps;

    // Store raw labels for comparison (before normalization)
    let raw_labels = full_sequence[seq_len..].to_vec();

    // Normalize input sequence
    let sequence: Vec<f32> = full_sequence[..seq_len]
        .iter()
        .map(|&x| norm_stats.normalize(x))
        .collect();

    // Normalize labels for loss computation
    let normalized_labels: Vec<f32> = raw_labels
        .iter()
        .map(|&x| norm_stats.normalize(x))
        .collect();

    let last_input = sequence[seq_len - 1];
    log::info!("=== Inference Debug ===");
    log::info!("seq_len: {}", seq_len);
    log::info!("labels len: {}", raw_labels.len());
    log::info!("last_input (normalized seq[-1]): {}", last_input);
    log::info!("raw labels[0..5]: {:?}", &raw_labels[..5]);
    log::info!("normalized labels[0..5]: {:?}", &normalized_labels[..5]);

    let seq =
        Tensor::<B, 1, Float>::from_data(TensorData::new(sequence, Shape::new([seq_len])), &device);
    let seq = Tensor::stack(vec![seq], 0);

    // Create dummy targets tensor for forward_k_steps (not used in autoregressive mode)
    let dummy_targets = Tensor::<B, 2, Float>::zeros([1, steps], &device);

    // Use forward_k_steps directly (same as training)
    let (outputs, _) = model.forward_k_steps(
        seq,
        dummy_targets,
        steps,
        // TrainingMode::Autoregressive,
        None,
    );

    log::info!("outputs shape: {:?}", outputs.dims());
    log::info!(
        "normalized outputs[0, 0..5]: {:?}",
        outputs.clone().narrow(1, 0, 5).into_data().to_vec::<f32>()
    );

    // Extract float values from tensor (these are in normalized space)
    let normalized_preds: Vec<f32> = outputs.into_data().to_vec::<f32>().unwrap();

    // Denormalize predictions for display
    let denorm_preds: Vec<f32> = normalized_preds
        .iter()
        .map(|&x| norm_stats.denormalize(x))
        .collect();

    log::info!("denormalized outputs[0..5]: {:?}", &denorm_preds[..5]);

    // Compute loss in normalized space (same as training)
    let loss = InferenceLoss::compute(
        &normalized_preds,
        &normalized_labels,
        training.loss_decay_gamma,
    );
    loss.print_analysis(
        training.loss_decay_gamma,
        &normalized_preds,
        &normalized_labels,
    );

    // Also report raw (denormalized) loss for interpretability
    log::info!("");
    log::info!("=== Raw (Denormalized) Loss ===");
    let raw_loss = InferenceLoss::compute(&denorm_preds, &raw_labels, training.loss_decay_gamma);
    log::info!("  Raw MSE:  {:.6}", raw_loss.mse);
    log::info!("  Raw RMSE: {:.6}", raw_loss.rmse);

    // Return denormalized predictions and raw labels for visualization
    (denorm_preds, raw_labels)
}

impl<B: Backend> ValidStep<TrigBatch<B>, RegressionOutput<B>> for Rnn<B> {
    fn step(&self, batch: TrigBatch<B>) -> RegressionOutput<B> {
        let k_steps = batch.targets.dims()[1];
        let device = batch.seq.device();

        // Use training params from batch
        let mode = batch.training_params.mode;
        let gamma = batch.training_params.loss_decay_gamma;

        let (outputs, _) = self.forward_k_steps(
            batch.seq.clone(),
            batch.targets.clone(),
            k_steps,
            // mode,
            None,
        );

        // Exponential decay weights for validation too
        let weights: Vec<f32> = (0..k_steps).map(|t| gamma.powi(t as i32)).collect();
        let weight_sum: f32 = weights.iter().sum();
        let weights_tensor =
            Tensor::<B, 1>::from_floats(weights.as_slice(), &device).unsqueeze::<2>() / weight_sum;

        let diff = outputs.clone() - batch.targets.clone();
        let squared = diff.clone() * diff;
        let weighted = squared * weights_tensor;
        let loss = weighted.mean();

        RegressionOutput::new(loss, outputs, batch.targets)
    }
}
