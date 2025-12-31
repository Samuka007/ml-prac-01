use burn::{
    prelude::*,
    record::{CompactRecorder, Recorder as _},
};

use crate::{
    config::TrainingConfig,
    data::{NormStats, TrigDataGenerator},
};

pub fn infer<B: Backend>(
    artifact_dir: &str,
    device: B::Device,
    steps: usize,
) -> (Vec<f32>, Vec<f32>) {
    // Load inference metadata (single source of truth)
    let config: TrainingConfig = serde_json::from_str(
        &std::fs::read_to_string(format!("{artifact_dir}/config.json"))
            .expect("Training config should exist"),
    )
    .expect("Error config");

    log::info!("=== Inference Configuration ===");
    log::info!("Model: hidden_size={}", &config.model.hidden_size);
    log::info!("Predicting {} steps", steps);

    log::info!("Training mode: {:?}", &config.training);
    log::info!("Trained with k_steps={}", config.hyperparameters.k_steps);

    if steps > config.hyperparameters.k_steps {
        log::warn!(
            "⚠️  Predicting {} steps, but model was trained with k_steps={}. Performance may degrade.",
            steps,
            config.hyperparameters.k_steps
        );
    }

    // Load model weights
    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Model weights not found");

    let model = config.model.init::<B>(&device).load_record(record);

    // Generate test sequence
    let steps_per_period = 100;
    let generator = TrigDataGenerator::new(steps_per_period, Some(0.0));

    let mut full_sequence: Vec<f32> = generator.take(4 * steps_per_period + steps).collect();
    let norm_stats = NormStats::from_data(&full_sequence);
    norm_stats.normalize_slice(&mut full_sequence);
    let seq_len = full_sequence.len() - steps;

    let raw_labels = full_sequence[seq_len..].to_vec();

    let seq = Tensor::<B, 1, Float>::from_data(
        TensorData::new(full_sequence[..seq_len].to_vec(), Shape::new([seq_len])),
        &device,
    );

    let seq = Tensor::stack(vec![seq], 0);

    let mut outputs: Vec<Tensor<B, 2>> = Vec::with_capacity(steps);
    let mut last_input = seq.clone().narrow(1, seq_len - 1, 1);
    let mut hidden = model.warmup(seq, None);

    // Auto-regressive prediction
    for _t in 0..steps {
        (last_input, hidden) = model.forward_step(last_input, hidden.clone());
        outputs.push(last_input.clone());
    }

    let normalized_preds: Vec<f32> = outputs
        .into_iter()
        .map(|t| t.into_data().to_vec().unwrap()[0])
        .collect();

    // Denormalize for display
    let denorm_preds: Vec<f32> = normalized_preds
        .iter()
        .map(|&x| norm_stats.denormalize(x))
        .collect();

    let denorm_labels: Vec<f32> = raw_labels
        .iter()
        .map(|&x| norm_stats.denormalize(x))
        .collect();

    log::info!("Inference complete");
    log::info!("=== Prediction Sample (first 10 steps) ===");
    for i in 0..std::cmp::min(10, steps) {
        log::info!(
            "Step {:3}: Predicted={:8.4}, Actual={:8.4}, Error={:8.4}",
            i + 1,
            denorm_preds[i],
            denorm_labels[i],
            (denorm_preds[i] - denorm_labels[i]).abs()
        );
    }

    // Calculate MSE
    let mse: f32 = denorm_preds.iter()
        .zip(denorm_labels.iter())
        .map(|(p, a)| (p - a).powi(2))
        .sum::<f32>() / steps as f32;
    log::info!("Mean Squared Error: {:.6}", mse);
    log::info!("Root Mean Squared Error: {:.6}", mse.sqrt());

    (normalized_preds, raw_labels)
}
