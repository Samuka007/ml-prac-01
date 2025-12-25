use burn::{
    Tensor,
    config::Config,
    nn::{Linear, LinearConfig, Tanh},
    prelude::*,
    tensor::backend::AutodiffBackend,
    train::{RegressionOutput, TrainOutput, TrainStep, ValidStep},
};
use schemars::JsonSchema;

use crate::data::TrigBatch;

/// Training mode for K-step loss computation
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum TrainingMode {
    /// Use ground truth inputs at each timestep (faster convergence)
    #[default]
    TeacherForcing,
    /// Use model's own predictions as input (better multi-step accuracy)
    Autoregressive,
}

/// Training parameters passed alongside the model
#[derive(Clone, Copy, Debug)]
pub struct TrainingParams {
    pub mode: TrainingMode,
    pub loss_decay_gamma: f32,
}

impl Default for TrainingParams {
    fn default() -> Self {
        Self {
            mode: TrainingMode::default(),
            loss_decay_gamma: 0.9,
        }
    }
}

#[derive(Module, Debug)]
pub struct Rnn<B: Backend> {
    w_xh: Linear<B>,
    w_hh: Linear<B>,
    w_hy: Linear<B>,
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

    /// K-step forward pass for training with multi-step loss
    ///
    /// # Shapes
    ///   - x: [batch, seq_len] - full input sequence
    ///   - returns: ([batch, K], [batch, hidden_size]) - K outputs and final hidden state
    ///
    /// # Phases
    ///   1. Warmup: Process first (seq_len - K) steps, only update hidden state
    ///   2. K-step: Collect outputs for last K steps, using teacher forcing or autoregressive
    pub fn forward_k_steps(
        &self,
        x: Tensor<B, 2>,
        k_steps: usize,
        mode: TrainingMode,
        hidden: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [batch_size, seq_length] = x.dims();
        let device = x.device();
        let warmup_steps = seq_length.saturating_sub(k_steps);

        let mut hidden =
            hidden.unwrap_or_else(|| Tensor::zeros([batch_size, self.d_hidden], &device));

        // Phase 1: Warmup - process first (seq_len - K) steps, no output collection
        for t in 0..warmup_steps {
            let input = x.clone().narrow(1, t, 1); // [batch, 1]
            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
        }

        // Phase 2: K-step prediction - collect outputs
        let mut outputs: Vec<Tensor<B, 2>> = Vec::with_capacity(k_steps);
        let mut last_output: Option<Tensor<B, 2>> = None;

        for t in warmup_steps..seq_length {
            let input_from_seq = x.clone().narrow(1, t, 1); // [batch, 1]
            let input = match mode {
                TrainingMode::TeacherForcing => input_from_seq,
                TrainingMode::Autoregressive => {
                    match &last_output {
                        None => input_from_seq, // First K-step uses ground truth
                        Some(prev) => prev.clone(),
                    }
                }
            };

            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
            let output = self.tanh.forward(self.w_hy.forward(hidden.clone()));
            last_output = Some(output.clone());
            outputs.push(output); // [batch, 1]
        }

        let stacked = Tensor::cat(outputs, 1); // [batch, K]
        (stacked, hidden)
    }
}

impl<B: AutodiffBackend> TrainStep<TrigBatch<B>, RegressionOutput<B>> for Rnn<B> {
    fn step(&self, batch: TrigBatch<B>) -> burn::train::TrainOutput<RegressionOutput<B>> {
        let k_steps = batch.targets.dims()[1];
        let device = batch.seq.device();

        // Use training params from batch
        let mode = batch.training_params.mode;
        let gamma = batch.training_params.loss_decay_gamma;

        let (outputs, _) = self.forward_k_steps(batch.seq.clone(), k_steps, mode, None);

        // Exponential decay weights: [γ^0, γ^1, γ^2, ..., γ^(K-1)]
        let weights: Vec<f32> = (0..k_steps).map(|t| gamma.powi(t as i32)).collect();
        let weight_sum: f32 = weights.iter().sum();
        let weights_tensor = Tensor::<B, 1>::from_floats(weights.as_slice(), &device)
            .unsqueeze::<2>()  // [1, K]
            / weight_sum; // normalize so weights sum to 1

        // Weighted MSE: element-wise (output - target)^2 * weights, then mean over batch
        let diff = outputs.clone() - batch.targets.clone();
        let squared = diff.clone() * diff;
        let weighted = squared * weights_tensor; // broadcast [batch, K] * [1, K]
        let loss = weighted.mean();

        let item = RegressionOutput::new(loss, outputs, batch.targets);
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<TrigBatch<B>, RegressionOutput<B>> for Rnn<B> {
    fn step(&self, batch: TrigBatch<B>) -> RegressionOutput<B> {
        let k_steps = batch.targets.dims()[1];
        let device = batch.seq.device();

        // Use training params from batch
        let mode = batch.training_params.mode;
        let gamma = batch.training_params.loss_decay_gamma;

        let (outputs, _) = self.forward_k_steps(batch.seq.clone(), k_steps, mode, None);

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

/// RNN model architecture configuration.
///
/// This struct defines the architecture of the vanilla RNN model used for time series prediction.
///
/// # Model Structure
///
/// The RNN consists of three weight matrices:
/// - `w_xh`: Input to hidden (input_size × hidden_size)
/// - `w_hh`: Hidden to hidden (hidden_size × hidden_size)
/// - `w_hy`: Hidden to output (hidden_size × output_size)
///
/// The forward pass computes: h_t = tanh(w_xh * x_t + w_hh * h_{t-1})
///
/// # Hidden Size Selection
///
/// - 1024: Default, good for complex patterns
/// - 512: Faster training, sufficient for simple sine waves
/// - 256: Very fast, may underfit on complex tasks
///
/// Larger hidden sizes increase model capacity but also training time and memory usage.
#[derive(Config, Debug, JsonSchema)]
pub struct RnnConfig {
    /// Dimension of the RNN hidden state (default: determined by caller, typically 1024)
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
            tanh: Tanh::new(),
            d_hidden: self.hidden_size,
        }
    }
}
