# Metrics Monitoring System

## Overview

The Metrics Monitoring System provides comprehensive tracking, analysis, and comparison of training metrics for the autonomous RNN investigation framework. It includes:

- **Automatic metric extraction** from training logs
- **Real-time monitoring** of ongoing training sessions
- **Performance comparison** between different training runs
- **Anomaly detection** and alerting
- **Structured JSON export** for analysis

## Architecture

### Components

1. **Rust Metrics Logger** (`src/metrics_logger.rs`)
   - Exports metrics from Burn's learner
   - Saves structured JSON during training
   - Located in artifact directory as `metrics.json`

2. **Python Monitoring Agent** (`scripts/metrics_monitor.py`)
   - Parses training logs to extract metrics
   - Provides real-time monitoring capabilities
   - Analyzes and compares training runs
   - Detects anomalies and convergence

3. **Integration Layer**
   - `train_and_eval.sh` - Automatic metric parsing after training
   - `compare_metrics.py` - Enhanced with monitoring agent support
   - Investigation framework - Seamless metric tracking

### Data Flow

```
Training
  ↓
Rust Logger → metrics.json (partial)
  ↓
Training Log → logs/cycle_XXX_train.log
  ↓
Monitoring Agent → Parse → Complete metrics.json
  ↓
Comparison Script → Performance analysis
  ↓
Investigation State → Best metrics tracking
```

## Usage

### Command Line Interface

The monitoring agent provides four main commands:

#### 1. Parse Training Logs

Extract metrics from completed training runs:

```bash
./scripts/metrics_monitor.py parse \
  --log logs/cycle_001_train.log \
  --output bin/cycle_001/metrics.json
```

**Output format:**
```json
{
  "artifact_dir": "bin/cycle_001",
  "epochs": [
    {
      "epoch": 6,
      "train_loss": 0.010,
      "valid_loss": 0.010,
      "timestamp": null
    }
  ],
  "best_train_loss": 0.010,
  "best_valid_loss": 0.010,
  "best_epoch": 6,
  "total_epochs": 11,
  "training_time_seconds": 112.0
}
```

#### 2. Watch Training in Real-Time

Monitor a training session as it runs:

```bash
./scripts/metrics_monitor.py watch \
  --log logs/cycle_001_train.log \
  --interval 5
```

**Features:**
- Tails the log file and displays new content
- Updates every N seconds (default: 5)
- Useful for long-running training sessions

#### 3. Analyze and Compare Runs

Compare two training runs:

```bash
./scripts/metrics_monitor.py analyze \
  --baseline bin/pretrain \
  --experiment bin/cycle_001 \
  --output results/comparison.json
```

**Output includes:**
- Best metrics from each run
- Performance ratio (experiment/baseline)
- Loss difference
- Training time comparison
- Goal achievement status (ratio ≤ 1.10)

**Example output:**
```json
{
  "baseline": {
    "artifact_dir": "bin/pretrain",
    "total_epochs": 30,
    "best_train_loss": 0.010,
    "best_valid_loss": 0.010,
    "best_epoch": 28,
    "training_time_seconds": 350.0,
    "converged": true
  },
  "experiment": {
    "artifact_dir": "bin/cycle_001",
    "total_epochs": 11,
    "best_train_loss": 0.010,
    "best_valid_loss": 0.010,
    "best_epoch": 6,
    "training_time_seconds": 112.0,
    "converged": false
  },
  "comparison": {
    "performance_ratio": 1.0,
    "loss_difference": 0.0,
    "training_time_difference": -238.0,
    "improved": false,
    "goal_achieved": true
  }
}
```

#### 4. Monitor Artifact Directory

Monitor an artifact directory for metric updates with alerting:

```bash
./scripts/metrics_monitor.py monitor \
  --artifact-dir bin/cycle_001 \
  --interval 10 \
  --alert-threshold 0.1
```

**Features:**
- Watches `metrics.json` for updates
- Reports new metric values
- Alerts if loss increases by more than threshold
- Updates every N seconds (default: 10)

## Integration with Investigation Framework

### Automatic Metric Extraction

The investigation framework automatically extracts metrics after each training cycle:

```bash
# In train_and_eval.sh (Step 4)
python3 ./scripts/metrics_monitor.py parse \
  --log "$LOG_FILE" \
  --output "$ARTIFACT_DIR/metrics.json"
```

### Enhanced Comparison

The `compare_metrics.py` script uses the monitoring agent to load metrics:

1. **First attempt**: Load from `metrics.json` (if exists)
2. **Fallback**: Use monitoring agent to parse training log
3. **Result**: Structured metric data with proper typing

### Investigation State Updates

The autonomous agent uses metrics to track progress:

```bash
# Extract performance ratio
RATIO=$(jq -r '.performance_ratio // 999.0' "$COMPARISON_FILE")

# Update best metrics
if [ $RATIO < $BEST_RATIO ]; then
    cp "$CONFIG_FILE" results/best_config.json
    # Update state with new best ratio
fi
```

## Metrics Data Model

### EpochMetrics

```python
@dataclass
class EpochMetrics:
    epoch: int                    # Epoch number
    train_loss: Optional[float]   # Training loss
    valid_loss: Optional[float]   # Validation loss
    timestamp: Optional[str]      # ISO timestamp
```

### TrainingMetrics

```python
@dataclass
class TrainingMetrics:
    artifact_dir: str                      # Path to artifacts
    epochs: List[EpochMetrics]             # Per-epoch data
    best_train_loss: Optional[float]       # Best training loss
    best_valid_loss: Optional[float]       # Best validation loss
    best_epoch: Optional[int]              # Epoch with best valid loss
    total_epochs: int                      # Total epochs run
    training_time_seconds: Optional[float] # Total training time
```

## Advanced Features

### Convergence Detection

The analyzer checks if training has converged:

```python
def _check_convergence(self, metrics: TrainingMetrics) -> bool:
    # Check if last 3 epochs have similar loss
    recent = metrics.epochs[-3:]
    valid_losses = [e.valid_loss for e in recent if e.valid_loss]

    # Calculate variance
    mean_loss = sum(valid_losses) / len(valid_losses)
    variance = sum((x - mean_loss) ** 2 for x in valid_losses) / len(valid_losses)

    return variance < 0.0001  # Convergence threshold
```

### Anomaly Alerts

When monitoring in real-time, the system alerts on:

- **Loss increase**: Validation loss increases beyond threshold
- **Training stalls**: No improvement for extended periods
- **Resource issues**: Based on safety checks

### Log Parsing Patterns

The parser recognizes multiple log formats:

1. **Summary Table** (from Burn's learner summary):
   ```
   | Train | Loss   | 0.010    | 6        | 0.026    | 1        |
   | Valid | Loss   | 0.010    | 4        | 0.010    | 1        |
   ```

2. **Progress Messages**:
   ```
   TrainingProgress { epoch: 10, items_processed: 1000, items_total: 2000 }
   ```

3. **Timing Information**:
   ```
   Training complete (112s)
   ```

## Examples

### Example 1: Parse Existing Cycle

```bash
# Parse metrics from cycle 1
./scripts/metrics_monitor.py parse \
  --log logs/cycle_001_train.log \
  --output bin/cycle_001/metrics.json

# View results
cat bin/cycle_001/metrics.json | jq '.'
```

### Example 2: Compare Two Cycles

```bash
# Compare cycle 1 vs cycle 2
./scripts/metrics_monitor.py analyze \
  --baseline bin/cycle_001 \
  --experiment bin/cycle_002 | jq '.comparison'
```

Output:
```json
{
  "performance_ratio": 1.0,
  "loss_difference": 0.0,
  "training_time_difference": 211.0,
  "improved": false,
  "goal_achieved": true
}
```

### Example 3: Real-time Monitoring

Terminal 1 (start training):
```bash
./scripts/autonomous_agent.sh
```

Terminal 2 (monitor progress):
```bash
./scripts/metrics_monitor.py watch \
  --log logs/cycle_003_train.log \
  --interval 2
```

### Example 4: Parse All Cycles

```bash
# Parse metrics for all completed cycles
for log in logs/cycle_*_train.log; do
  cycle=$(basename "$log" | sed 's/cycle_\(.*\)_train.log/\1/')
  echo "Parsing cycle $cycle..."
  ./scripts/metrics_monitor.py parse \
    --log "$log" \
    --output "bin/cycle_$cycle/metrics.json"
done
```

## Troubleshooting

### Issue: No metrics found

**Cause**: Training log doesn't contain summary table

**Solution**: Ensure training completes successfully and Burn's learner prints summary

### Issue: Metrics parsing fails

**Cause**: Log format doesn't match expected patterns

**Solution**: Check log file format and update regex patterns in `MetricsParser`

### Issue: Performance ratio is null

**Cause**: Baseline or experiment metrics are missing

**Solution**: Parse both baseline and experiment logs first

### Issue: Real-time watch doesn't update

**Cause**: Log file not being written or interval too short

**Solution**: Increase interval or check file write permissions

## Best Practices

1. **Always parse metrics after training** - Include in automated pipelines
2. **Save metrics.json in artifact directory** - Keeps data with model
3. **Use real-time monitoring for long runs** - Catch issues early
4. **Compare against baseline regularly** - Track progress over cycles
5. **Set appropriate alert thresholds** - Balance sensitivity vs noise

## Future Enhancements

Planned improvements:

- [ ] Real-time metric collection during training (Burn event hooks)
- [ ] Web-based visualization dashboard
- [ ] Metric trend analysis across multiple cycles
- [ ] Automatic hyperparameter correlation analysis
- [ ] Export to TensorBoard format
- [ ] GPU/CPU utilization tracking
- [ ] Advanced anomaly detection (ML-based)

## API Reference

See inline documentation in `scripts/metrics_monitor.py` for detailed API reference.

## See Also

- [AGENT.md](../AGENT.md) - Autonomous investigation protocol
- [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) - Performance analysis
- [Investigation Logs](../results/investigation_log.jsonl) - Historical data
