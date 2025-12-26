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
    /// Scheduled sampling: mix of teacher forcing and autoregressive
    /// The ratio determines probability of using ground truth (1.0 = all teacher forcing, 0.0 = all autoregressive)
    ScheduledSampling,
}

/// Training parameters passed alongside the model
#[derive(Clone, Copy, Debug)]
pub struct TrainingParams {
    pub mode: TrainingMode,
    pub loss_decay_gamma: f32,
    /// For scheduled sampling: probability of using ground truth (0.0 to 1.0)
    pub teacher_forcing_ratio: f32,
}

impl Default for TrainingParams {
    fn default() -> Self {
        Self {
            mode: TrainingMode::default(),
            loss_decay_gamma: 0.9,
            teacher_forcing_ratio: 0.5,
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
    /// Warmup: process a sequence to build hidden state (no output)
    /// # Shapes
    ///   - Input [batch_size, sequence_length]
    ///   - Output: hidden state [batch_size, hidden_size]
    pub fn warmup(&self, x: Tensor<B, 2>, hidden: Option<Tensor<B, 2>>) -> Tensor<B, 2> {
        let [batch_size, seq_length] = x.dims();
        let device = x.device();

        let mut hidden =
            hidden.unwrap_or_else(|| Tensor::zeros([batch_size, self.d_hidden], &device));

        // Process seq[0..N-1], leaving seq[-1] for the first prediction step
        for t in 0..(seq_length - 1) {
            let input = x.clone().narrow(1, t, 1);
            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
        }

        hidden
    }

    /// Single step prediction: given input, update hidden and predict next value
    /// # Shapes
    ///   - input: [batch_size, 1]
    ///   - hidden: [batch_size, hidden_size]
    ///   - returns: (output [batch_size, 1], new_hidden [batch_size, hidden_size])
    pub fn forward_step(
        &self,
        input: Tensor<B, 2>,
        hidden: Tensor<B, 2>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let hidden = self
            .tanh
            .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
        // Remove tanh on output to allow unbounded predictions
        let output = self.w_hy.forward(hidden.clone());
        (output, hidden)
    }

    /// K-step forward pass for training with multi-step loss
    ///
    /// # Shapes
    ///   - x: [batch, seq_len] - input sequence (used for warmup and teacher forcing)
    ///   - targets: [batch, K] - target values for K-step prediction
    ///   - returns: ([batch, K], [batch, hidden_size]) - K outputs and final hidden state
    ///
    /// # Phases
    ///   1. Warmup: Process all seq_len steps, only update hidden state
    ///   2. K-step: Predict K future steps, each output predicts next value
    ///
    /// # Key insight
    ///   - After processing seq[0..N], output should predict seq[N] (the next value)
    ///   - In autoregressive mode, we use our own predictions as input for subsequent steps
    ///   - In teacher forcing mode, we use targets as input for subsequent steps
    pub fn forward_k_steps(
        &self,
        x: Tensor<B, 2>,
        targets: Tensor<B, 2>,
        k_steps: usize,
        mode: TrainingMode,
        hidden: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [batch_size, seq_length] = x.dims();
        let device = x.device();

        let mut hidden =
            hidden.unwrap_or_else(|| Tensor::zeros([batch_size, self.d_hidden], &device));

        // Phase 1: Warmup - process seq[0..N-1], leaving seq[-1] for K-step phase
        for t in 0..(seq_length - 1) {
            let input = x.clone().narrow(1, t, 1); // [batch, 1]
            hidden = self
                .tanh
                .forward(self.w_xh.forward(input) + self.w_hh.forward(hidden));
        }

        // Phase 2: K-step prediction
        // After warmup, hidden state has seen seq[0..N-1]
        // Now predict targets[0], targets[1], ..., targets[K-1]
        let mut outputs: Vec<Tensor<B, 2>> = Vec::with_capacity(k_steps);
        let mut last_input = x.clone().narrow(1, seq_length - 1, 1);

        // Scheduled sampling: first half uses teacher forcing, second half uses autoregressive
        let switch_point = k_steps / 2;

        for t in 0..k_steps {
            // Update hidden with current input, then output prediction
            hidden = self
                .tanh
                .forward(self.w_xh.forward(last_input) + self.w_hh.forward(hidden));
            // Remove tanh on output to allow unbounded predictions
            let output = self.w_hy.forward(hidden.clone());
            outputs.push(output.clone());

            // Prepare input for next step
            last_input = match mode {
                TrainingMode::TeacherForcing => {
                    // Use ground truth target as next input
                    targets.clone().narrow(1, t, 1)
                }
                TrainingMode::Autoregressive => {
                    // Use our own prediction as next input
                    output
                }
                TrainingMode::ScheduledSampling => {
                    // First half: teacher forcing, second half: autoregressive
                    if t < switch_point {
                        targets.clone().narrow(1, t, 1)
                    } else {
                        output
                    }
                }
            };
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

        let (outputs, _) = self.forward_k_steps(
            batch.seq.clone(),
            batch.targets.clone(),
            k_steps,
            mode,
            None,
        );

        // Debug: print outputs every 1000 iterations to track training progress
        static ITER_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let iter = ITER_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if iter % 1000 == 0 {
            log::info!(
                "[iter {}] outputs[0, 0..5]: {:?}",
                iter,
                outputs
                    .clone()
                    .narrow(0, 0, 1)
                    .narrow(1, 0, 5)
                    .into_data()
                    .to_vec::<f32>()
            );
        }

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

        let (outputs, _) = self.forward_k_steps(
            batch.seq.clone(),
            batch.targets.clone(),
            k_steps,
            mode,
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
