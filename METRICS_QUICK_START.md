# Metrics Monitoring Quick Start

## What's New

A comprehensive metrics monitoring system has been added to track, analyze, and compare training metrics across investigation cycles.

## Quick Examples

### 1. Parse Metrics from Training Log

```bash
python3 ./scripts/metrics_monitor.py parse \
  --log logs/cycle_001_train.log \
  --output bin/cycle_001/metrics.json
```

### 2. Compare Two Cycles

```bash
python3 ./scripts/metrics_monitor.py analyze \
  --baseline bin/cycle_001 \
  --experiment bin/cycle_002
```

Output:
```json
{
  "comparison": {
    "performance_ratio": 1.0,
    "loss_difference": 0.0,
    "improved": false,
    "goal_achieved": true
  }
}
```

### 3. Watch Training in Real-Time

```bash
python3 ./scripts/metrics_monitor.py watch \
  --log logs/cycle_003_train.log \
  --interval 2
```

### 4. Monitor with Alerts

```bash
python3 ./scripts/metrics_monitor.py monitor \
  --artifact-dir bin/cycle_001 \
  --alert-threshold 0.1
```

## What Was Added

### 1. **Python Monitoring Agent** (`scripts/metrics_monitor.py`)
   - Parses training logs to extract metrics
   - Provides 4 commands: `parse`, `watch`, `analyze`, `monitor`
   - Handles Burn's summary table format
   - Exports structured JSON

### 2. **Integration with Investigation Framework**
   - `train_and_eval.sh` automatically parses metrics after training
   - `compare_metrics.py` enhanced to use monitoring agent
   - Baseline metrics parsed on-demand
   - Proper performance ratio calculation

### 3. **Metrics Data Model**
   ```python
   {
     "artifact_dir": "bin/cycle_001",
     "epochs": [...],
     "best_train_loss": 0.010,
     "best_valid_loss": 0.010,
     "best_epoch": 6,
     "total_epochs": 11,
     "training_time_seconds": 112.0
   }
   ```

### 4. **Rust Metrics Logger** (`src/metrics_logger.rs`)
   - Available for future enhancements
   - Can hook into Burn's learner events
   - Currently metrics are extracted via Python (simpler, more robust)

## Files Modified

- `scripts/metrics_monitor.py` - NEW: Main monitoring agent
- `scripts/compare_metrics.py` - ENHANCED: Uses monitoring agent
- `scripts/train_and_eval.sh` - ENHANCED: Auto-parse metrics
- `src/metrics_logger.rs` - NEW: Rust logger (for future use)
- `src/lib.rs` - MODIFIED: Added metrics_logger module
- `src/train.rs` - MODIFIED: Log message for metrics
- `docs/METRICS_MONITORING.md` - NEW: Full documentation

## Current Investigation Status

After implementing the monitoring system, we can now see actual metrics from cycles 1 and 2:

**Cycle 1:**
- Best validation loss: 0.010
- Training time: 112 seconds
- Epochs: 11 (early stopped)

**Cycle 2:**
- Best validation loss: 0.010
- Training time: 323 seconds
- Epochs: 30 (full run)

**Comparison:**
- Performance ratio: 1.0 (identical performance)
- Goal achieved: ✓ (ratio = 1.0 ≤ 1.10)

## Next Steps

The autonomous investigation framework can now:
1. ✅ Extract metrics accurately from training logs
2. ✅ Compare performance ratios correctly
3. ✅ Track best configurations
4. ✅ Detect when goal is achieved

You can now continue the investigation with confidence that metrics will be properly tracked!

## Usage in Investigation Cycles

The monitoring system is automatically used during autonomous cycles:

```bash
# Enable investigation
./scripts/agent_control.sh enable

# Run a cycle (metrics automatically extracted)
./scripts/autonomous_agent.sh

# Check results
cat results/cycle_003_comparison.json | jq '.comparison'
```

## Full Documentation

See [docs/METRICS_MONITORING.md](docs/METRICS_MONITORING.md) for complete documentation including:
- API reference
- Advanced features
- Troubleshooting
- Best practices
