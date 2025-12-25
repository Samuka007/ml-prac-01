use burn::{
    prelude::*,
    record::{CompactRecorder, Recorder as _},
};

use crate::{data::TrigDataGenerator, train::TrainingConfig};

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

pub fn infer<B: Backend>(
    artifact_dir: &str,
    device: B::Device,
    steps: usize,
) -> (Vec<f32>, Vec<f32>) {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("Config should exist for the model; run train first");
    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = config.model.init::<B>(&device).load_record(record);

    let steps_per_period = 100;
    let generator = TrigDataGenerator::new(steps_per_period, None);
    let mut sequence: Vec<f32> = generator.take(4 * steps_per_period).collect();
    let mut labels: Vec<f32> = vec![];

    for _ in 0..steps {
        labels.push(sequence.pop().unwrap());
    }
    let len = sequence.len();
    let seq =
        Tensor::<B, 1, Float>::from_data(TensorData::new(sequence, Shape::new([len])), &device);
    let seq = Tensor::stack(vec![seq], 0);

    let mut pred_y: Vec<_> = vec![];
    let (mut t_label, mut hidden) = model.forward(seq, None);
    pred_y.push(t_label.clone());
    for _i in 1..steps {
        (t_label, hidden) = model.forward(t_label, Some(hidden));
        pred_y.push(t_label.clone());
    }

    // Extract float values from tensors
    let pred_floats: Vec<f32> = pred_y
        .into_iter()
        .map(|t| t.into_data().iter::<f32>().next().unwrap())
        .collect();

    // The labels were popped from the end, so they are in reverse chronological order.
    // Reverse them to match the predictions.
    labels.reverse();

    let loss = InferenceLoss::compute(&pred_floats, &labels, config.loss_decay_gamma);
    loss.print_analysis(config.loss_decay_gamma, &pred_floats, &labels);

    (pred_floats, labels)
}
