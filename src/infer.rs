use burn::{
    prelude::*,
    record::{CompactRecorder, Recorder as _},
};

use crate::{
    data::{NormStats, TrigDataGenerator},
    rnn::RnnConfig,
};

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
    let model =
        RnnConfig::load(format!("{artifact_dir}/model.json")).expect("Model config should exist");

    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = model.init::<B>(&device).load_record(record);

    // Load normalization stats from training
    let norm_stats = load_norm_stats(artifact_dir);

    let steps_per_period = 100;
    let generator = TrigDataGenerator::new(steps_per_period, Some(0.0));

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

    let seq =
        Tensor::<B, 1, Float>::from_data(TensorData::new(sequence, Shape::new([seq_len])), &device);
    let seq = Tensor::stack(vec![seq], 0);
    let mut outputs: Vec<Tensor<B, 2>> = Vec::with_capacity(steps);

    let mut last_input = seq.clone().narrow(1, seq_len - 1, 1);

    let mut hidden = model.warmup(seq, None);

    log::info!("=== Inference Debug ===");
    log::info!("seq_len: {}", seq_len);
    log::info!("labels len: {}", raw_labels.len());
    log::info!("last_input (normalized seq[-1]): {}", last_input);
    log::info!("raw labels[0..5]: {:?}", &raw_labels[..5]);
    log::info!("normalized labels[0..5]: {:?}", &normalized_labels[..5]);

    for _t in 0..(steps) {
        (last_input, hidden) = model.forward_step(last_input, hidden.clone());
        outputs.push(last_input.clone());
    }

    // Extract float values from tensor (these are in normalized space)
    let normalized_preds: Vec<f32> = outputs
        .into_iter()
        .map(|t| t.into_data().to_vec().unwrap()[0])
        .collect();

    // Denormalize predictions for display
    let denorm_preds: Vec<f32> = normalized_preds
        .iter()
        .map(|&x| norm_stats.denormalize(x))
        .collect();

    log::info!("denormalized outputs[0..5]: {:?}", &denorm_preds[..5]);

    // Return denormalized predictions and raw labels for visualization
    (denorm_preds, raw_labels)
}
