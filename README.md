# ML-Prac-01: RNN Time Series Prediction

Vanilla RNN implementation using [Burn](https://github.com/tracel-ai/burn) for sine wave forecasting.

## Usage

```bash
# Train with default config
cargo run -- -c config.toml train

# Train with optimized config (5x better performance)
cargo run -- -c config.optimized.toml train

# Run inference
cargo run -- infer

# Generate JSON schema from Rust types
cargo run --bin gen_schema > config.schema.json
```

## Configuration

All parameters are in TOML files. Config structure and documentation are in `src/train.rs` and `src/rnn.rs`.

- `config.toml` - Default (LR=0.0001, 10 epochs, teacher forcing)
- `config.optimized.toml` - Recommended (LR=0.001, 50 epochs, autoregressive)
- `config.schema.json` - JSON schema auto-generated via `schemars` for TOML validation

## Architecture

- Vanilla RNN with input-to-hidden, hidden-to-hidden, and hidden-to-output matrices
- K-step loss with exponential decay weighting
- Teacher forcing vs autoregressive training modes
- CUDA backend

## Performance

| Config | Training Loss | Val Loss |
|--------|--------------|----------|
| Default | ~0.045 | ~0.065 |
| Optimized | ~0.009 | ~0.013 |

## Documentation

See `docs/` for additional training recommendations and optimization guides.