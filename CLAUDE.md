# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build and Run Commands

```bash
# Build
cargo build --release

# Run training
cargo run -- train

# Run inference (CLI chart output)
cargo run -- infer --steps 100

# Run inference (PNG output)
cargo run -- infer --steps 100 --png output.png

# Run all tests
cargo test

# Run a single test
cargo test test_trig_data_generator
```

## Architecture

This is a Burn-based RNN project for time series prediction (sine wave with noise).

### Core Components

- **RNN Model** (`src/rnn.rs`): Vanilla RNN with `w_xh`, `w_hh`, `w_hy` weight matrices. Implements Burn's `TrainStep` and `ValidStep` traits. The `forward()` method processes sequences and returns `(output, hidden_state)`.

- **Data Pipeline** (`src/data.rs`):
  - `TrigDataGenerator`: Iterator producing noisy sine values
  - `TrigDataset`: Generates sequences where input is `[x₀..x_{n-1}]` and target is `x_n`
  - `TrigBatcher`: Implements Burn's `Batcher` trait, produces `TrigBatch { seq, target }`

- **Training** (`src/train.rs`): Uses Burn's `LearnerBuilder` with SGD optimizer, MSE loss metric

- **Inference** (`src/infer.rs`): Autoregressive generation - feeds model predictions back as input for multi-step forecasting

### Tensor Shapes

- Input sequence: `[batch_size, seq_length]`
- Hidden state: `[batch_size, hidden_size]`
- Output: `[batch_size, 1]`

### Backend

Uses CUDA backend (`Autodiff<Cuda>`) for training, plain `Cuda` for inference.
