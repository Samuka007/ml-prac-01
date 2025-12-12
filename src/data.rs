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
    type Item = (f32, f32);

    fn next(&mut self) -> Option<Self::Item> {
        let sin_x = self.x.sin();
        let cos_x = self.x.cos();

        let noise_sin = self.rng.random_range(-0.1..0.1);
        let noise_cos = self.rng.random_range(-0.1..0.1);

        self.x += self.step;

        Some((sin_x + noise_sin, cos_x + noise_cos))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trig_data_generator() {
        let mut data_gen = TrigDataGenerator::new(100, Some(0.0));

        for _ in 0..10 {
            let (sin_val, cos_val) = data_gen.next().unwrap();
            assert!(sin_val >= -1.1 && sin_val <= 1.1);
            assert!(cos_val >= -1.1 && cos_val <= 1.1);
        }
    }
}
