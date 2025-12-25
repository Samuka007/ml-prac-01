# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build and Run Commands

```bash
# Build
cargo build --release

# Generate JSON schema from Rust types
cargo run --bin gen_schema > config.schema.json

# Run training with default config
cargo run -- -c config.toml train

# Run training with optimized config (recommended: 5x better performance)
cargo run -- -c config.optimized.toml train

# Run inference
cargo run -- infer

# Run all tests
cargo test

# Run a single test
cargo test test_trig_data_generator
```

## Configuration System

All parameters are configured via TOML files. The JSON schema is auto-generated from Rust types using `schemars` and can be used for TOML validation.

- **`config.toml`**: Default settings (LR=0.0001, 10 epochs, teacher forcing)
- **`config.optimized.toml`**: Recommended settings (LR=0.001, 50 epochs, autoregressive)
- **`config.schema.json`**: JSON schema for validation

Configuration structure and parameter documentation are in `src/train.rs` and `src/rnn.rs` source code comments.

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

## Training Recommendations

### Quick Start Improvements

The project uses conservative hyperparameters. For significantly better results (5x performance improvement):

1. **Switch to Adam optimizer** instead of SGD
2. **Increase learning rate** from `1e-4` to `1e-3`
3. **Train for more epochs** (50+ instead of 10)
4. **Enable data shuffling** (uncomment `.shuffle()` in train.rs)

See `docs/QUICK_IMPROVEMENTS.md` for detailed optimization guide.

### Training Documentation

See `docs/` directory for training guides and recommendations.

### Expected Results

**Before optimization:**
- Training loss: ~0.04-0.05
- Validation loss: ~0.06-0.07
- 10-step prediction: barely follows trend

**After optimization:**
- Training loss: ~0.008-0.01 (5x better)
- Validation loss: ~0.012-0.015 (4x better)
- 10-step prediction: closely follows curve
- 50-step prediction: maintains periodicity

### Key Issues Identified

1. ⭐⭐⭐⭐⭐ **Optimizer**: SGD without momentum is suboptimal for RNN
2. ⭐⭐⭐⭐⭐ **Learning rate**: 1e-4 is too conservative
3. ⭐⭐⭐⭐ **Epochs**: 10 epochs insufficient for convergence
4. ⭐⭐⭐ **Shuffle**: Data not shuffled during training
5. ⭐⭐ **Model size**: hidden_size=1024 may be excessive for sine waves
