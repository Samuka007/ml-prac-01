use burn::{
    Tensor,
    config::Config,
    nn::{Linear, LinearConfig, Tanh},
    prelude::*,
};
use schemars::JsonSchema;

#[derive(Module, Debug)]
pub struct Rnn<B: Backend> {
    pub w_xh: Linear<B>,
    pub w_hh: Linear<B>,
    pub w_hy: Linear<B>,
    pub tanh: Tanh,
    pub d_hidden: usize,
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
        // No activation on output to allow unbounded predictions
        let output = self.w_hy.forward(hidden.clone());
        (output, hidden)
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
/// The forward pass computes: h_t = activation(w_xh * x_t + w_hh * h_{t-1})
///
/// # Hidden Size Selection
///
/// - 1024: Default, good for complex patterns
/// - 512: Faster training, sufficient for simple sine waves
/// - 256: Very fast, may underfit on complex tasks
///
/// Larger hidden sizes increase model capacity but also training time and memory usage.
///
/// # Activation Function
///
///
/// The RNN now uses Tanh activation by default, which is bounded [-1,1] and better suited for periodic signals.
#[derive(Config, Debug, JsonSchema)]
pub struct RnnConfig {
    /// Dimension of the RNN hidden state (default: determined by caller, typically 1024)
    #[config(default = 1024)]
    pub hidden_size: usize,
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
