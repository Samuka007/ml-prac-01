use burn::{
    prelude::*,
    record::{CompactRecorder, Recorder as _},
};

use crate::{data::TrigDataGenerator, train::TrainingConfig};

pub fn infer<B: Backend>(artifact_dir: &str, device: B::Device, steps: usize) -> (Vec<f32>, Vec<f32>) {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("Config should exist for the model; run train first");
    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = config.model.init::<B>(&device).load_record(record);

    let steps_per_period = 100;
    let generator = TrigDataGenerator::new(steps_per_period, None);
    let mut sequence: Vec<f32> = generator.take(3 * steps_per_period).collect();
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

    log::info!("Generated {} steps", pred_floats.len());
    (pred_floats, labels)
}
