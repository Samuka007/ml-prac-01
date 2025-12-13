use burn::{
    Tensor,
    data::{
        dataloader::batcher::Batcher,
        dataset::{Dataset, InMemDataset},
    },
    prelude::Backend,
    tensor::{Float, Shape, TensorData},
};
use rand::{Rng, rngs::ThreadRng};

pub struct TrigDataGenerator {
    x: f32,
    step: f32,
    rng: ThreadRng,
}

impl TrigDataGenerator {
    pub fn new(step_per_period: usize, start_pos: Option<f32>) -> Self {
        let mut rng = rand::rng();
        let x = start_pos.unwrap_or_else(|| rng.random_range(0.0..(2.0 * std::f32::consts::PI)));
        TrigDataGenerator {
            x,
            step: 2.0 * std::f32::consts::PI / step_per_period as f32,
            rng,
        }
    }
}

impl Iterator for TrigDataGenerator {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let sin_x = self.x.sin();

        let noise = self.rng.random_range(-0.1..0.1);

        self.x += self.step;

        Some(sin_x + noise)
    }
}

pub struct TrigDataset {
    dataset: InMemDataset<TrigItem>,
}

impl TrigDataset {
    pub fn new(
        num_sequences: usize,
        step_per_period: usize,
        start_pos: Option<f32>,
        period: usize,
    ) -> Self {
        let mut items = vec![];
        for _ in 0..num_sequences {
            let generator = TrigDataGenerator::new(step_per_period, start_pos);
            let mut sequence: Vec<f32> = generator.take(period * step_per_period).collect();
            let target = sequence.pop().unwrap();
            items.push(TrigItem { sequence, target });
        }
        let dataset = InMemDataset::new(items);
        Self { dataset }
    }
}

impl Dataset<TrigItem> for TrigDataset {
    fn get(&self, index: usize) -> Option<TrigItem> {
        self.dataset.get(index)
    }

    fn len(&self) -> usize {
        self.dataset.len()
    }
}

#[derive(Clone, Debug)]
pub struct TrigItem {
    pub sequence: Vec<f32>,
    pub target: f32,
}

#[derive(Clone, Default)]
pub struct TrigBatcher {}

#[derive(Clone, Debug)]
pub struct TrigBatch<B: Backend> {
    pub seq: Tensor<B, 2>,    // [Batch, seq_len]
    pub target: Tensor<B, 2>, // [Batch, 1]
}

impl<B: Backend> Batcher<B, TrigItem, TrigBatch<B>> for TrigBatcher {
    fn batch(&self, items: Vec<TrigItem>, device: &B::Device) -> TrigBatch<B> {
        let mut len = None;
        let (seq, target): (Vec<_>, Vec<_>) = items
            .into_iter()
            .map(|item| (item.sequence, item.target))
            .map(|(seq, tar)| {
                if len.is_none() {
                    len = Some(seq.len());
                }
                assert!(seq.len() == len.unwrap(), "Invalid Dataset");
                (
                    Tensor::<B, 1, Float>::from_data(
                        TensorData::new(seq, Shape::new([len.unwrap()])),
                        device,
                    ),
                    Tensor::<B, 1, Float>::from_data([tar], device),
                )
            })
            .unzip();

        let seq = Tensor::stack(seq, 0);
        let target = Tensor::stack(target, 0);

        TrigBatch { seq, target }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trig_data_generator() {
        let mut data_gen = TrigDataGenerator::new(100, Some(0.0));

        for _ in 0..100 {
            let val = data_gen.next().unwrap();
            assert!(val >= -1.1 && val <= 1.1);
            println!("{val}");
        }
    }

    // use burn::backend::Backend;
    use burn::{Tensor, backend::Wgpu, tensor::Shape};
    #[test]
    fn example() {
        let device = Default::default();
        type B = Wgpu;
        // Create a 3D tensor with dimensions [2, 3, 4]
        let tensor = Tensor::<B, 3>::ones(Shape::new([2, 3, 4]), &device);
        println!("{tensor}");

        // Flatten the tensor from dimensions 1 to 2 (inclusive).
        // The resulting tensor will have dimensions [2, 12]
        let flattened: Tensor<B, 2> = tensor.flatten(1, 2);
        println!("{flattened}");
    }

    #[test]
    fn test_trig_batcher() {
        type B = Wgpu;
        let device: <B as Backend>::Device = Default::default();
        let batcher = TrigBatcher::default();

        let items = vec![
            TrigItem {
                sequence: vec![0.1, 0.2, 0.3],
                target: 0.4,
            },
            TrigItem {
                sequence: vec![0.5, 0.6, 0.7],
                target: 0.8,
            },
        ];

        let batch: TrigBatch<B> = batcher.batch(items, &device);

        assert_eq!(batch.seq.dims(), [2, 3]);
        assert_eq!(batch.target.dims(), [2, 1]);

        let seq_data = batch.seq.into_data();
        let seq_floats: Vec<f32> = seq_data.iter::<f32>().collect();
        assert_eq!(seq_floats, vec![0.1, 0.2, 0.3, 0.5, 0.6, 0.7]);

        let target_data = batch.target.into_data();
        let target_floats: Vec<f32> = target_data.iter::<f32>().collect();
        assert_eq!(target_floats, vec![0.4, 0.8]);
    }
}
