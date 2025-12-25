# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build and Run Commands

```bash
# Build
cargo build --release

# Run training (default: teacher forcing mode)
cargo run -- train

# Run training with autoregressive mode
cargo run -- train --autoregressive

# Run training with custom gamma for K-step loss decay
cargo run -- train --gamma 0.95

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

## Recent Fixes

### Unused Configuration Parameters

Two configuration parameters were defined but never used:

1. **`grad_clip_norm`**: Defined in `TrainingConfig` but not applied during training. Burn's `SgdConfig` doesn't support gradient clipping directly. Consider using `AdamConfig` or implementing custom gradient clipping in the training loop.

2. **`training_params.mode`**: The `TrainingMode::Autoregressive` enum variant was implemented but never activated because `TrigBatcher::default()` always used `TeacherForcing` mode.

### Fixes Applied

- Added `use_autoregressive` and `loss_decay_gamma` parameters to `TrainingConfig`
- Modified `train.rs` to construct `TrigBatcher` with configurable `TrainingParams`
- Added CLI flags: `--autoregressive` and `--gamma` to the `train` command
- `grad_clip_norm` remains unused with a TODO comment for future implementation

### Training Modes

- **Teacher Forcing** (default): Uses ground truth inputs at each timestep. Faster convergence but may suffer from exposure bias.
- **Autoregressive** (`--autoregressive`): Uses model's own predictions as input. Better matches inference behavior and improves multi-step prediction accuracy.
