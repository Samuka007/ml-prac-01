# Documentation

## Training Guides

- **QUICK_IMPROVEMENTS.md** - 5-minute optimization guide for better performance
- **TRAINING_RECOMMENDATIONS.md** - Comprehensive training tips and hyperparameter tuning
- **SUMMARY.md** - Executive summary of training issues and solutions

## Technical Reference

- **CLAUDE.md** - Project architecture, build commands, and AI assistant context
- **FIXES.md** - Record of bug fixes and configuration improvements

## Configuration

All configuration parameters are documented in the source code:
- `src/train.rs` - Training hyperparameters and K-step loss explanation
- `src/rnn.rs` - Model architecture and hidden size selection

Edit TOML config files and regenerate schema with `cargo run --bin gen_schema > config.schema.json`.