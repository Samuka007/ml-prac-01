use burn::{
    Tensor,
    config::Config,
    nn::{
        Linear, LinearConfig, Tanh,
        loss::{MseLoss, Reduction},
    },
    prelude::*,
    tensor::backend::AutodiffBackend,
    train::{RegressionOutput, TrainOutput, TrainStep, ValidStep},
};

use crate::data::TrigBatch;

#[derive(Module, Debug)]
pub struct Rnn<B: Backend> {
    w_xh: Linear<B>,
    w_hh: Linear<B>,
    w_hy: Linear<B>,
    // hidden: Tensor<B, 1>,
    tanh: Tanh,
    d_hidden: usize,
}

impl<B: Backend> Rnn<B> {
    /// # Shapes
    ///   - Input [batch_size, sequence_length]
    ///   - Output [batch_size]
    pub fn forward(
        &self,
        x: Tensor<B, 2>,
        hidden: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [batch_size, seq_length] = x.dims();
        let device = x.device();

        self.forward_iter(
            x.iter_dim(1).zip(0..seq_length),
            hidden,
            batch_size,
            seq_length,
            &device,
        )
    }

    pub fn forward_iter<I: Iterator<Item = (Tensor<B, 2>, usize)>>(
        &self,
        input_timestep_iter: I,
        state: Option<Tensor<B, 2>>,
        batch_size: usize,
        _seq_length: usize,
        device: &B::Device,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let mut hidden =
            state.unwrap_or_else(|| Tensor::zeros([batch_size, self.d_hidden], device));

        for (input, _timestep) in input_timestep_iter {
            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
        }

        let output = self.tanh.forward(self.w_hy.forward(hidden.clone()));
        // let output = output.flatten(0, 1);

        (output, hidden)
    }
}

impl<B: AutodiffBackend> TrainStep<TrigBatch<B>, RegressionOutput<B>> for Rnn<B> {
    fn step(&self, batch: TrigBatch<B>) -> burn::train::TrainOutput<RegressionOutput<B>> {
        let (output, _state) = self.forward(batch.seq, None);
        let loss = MseLoss::new().forward(output.clone(), batch.target.clone(), Reduction::Mean);
        let item = RegressionOutput::new(loss, output, batch.target);
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<TrigBatch<B>, RegressionOutput<B>> for Rnn<B> {
    fn step(&self, batch: TrigBatch<B>) -> RegressionOutput<B> {
        let (output, _state) = self.forward(batch.seq, None);
        let loss = MseLoss::new().forward(output.clone(), batch.target.clone(), Reduction::Mean);
        
        RegressionOutput::new(loss, output, batch.target)
    }
}

#[derive(Config, Debug)]
pub struct RnnConfig {
    hidden_size: usize,
}

impl RnnConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Rnn<B> {
        let conf_xh = LinearConfig::new(1, self.hidden_size);
        let conf_hh = LinearConfig::new(self.hidden_size, self.hidden_size);
        let conf_hy = LinearConfig::new(self.hidden_size, 1);

        Rnn {
            w_xh: conf_xh.init(device),
            w_hh: conf_hh.init(device),
            w_hy: conf_hy.init(device),
            // hidden: Tensor::<B, 2, Float>::random(
            //     [self.hidden_size, self.hidden_size],
            //     burn::tensor::Distribution::Default,
            //     device,
            // ),
            tanh: Tanh::new(),
            d_hidden: self.hidden_size,
        }
    }
}
