#!/usr/bin/env bash

# Training and evaluation pipeline for one investigation cycle
# Usage: ./train_and_eval.sh CYCLE_NUMBER

set -euo pipefail

CYCLE="${1:-}"
if [ -z "$CYCLE" ]; then
    echo "Usage: $0 CYCLE_NUMBER" >&2
    exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Pad cycle number for consistent naming
CYCLE_PADDED=$(printf "%03d" "$CYCLE")

CONFIG="experiments/cycle_${CYCLE_PADDED}_config.json"
ARTIFACT_DIR="bin/cycle_${CYCLE_PADDED}"
RESULTS_DIR="results"
LOGS_DIR="logs"

# Create directories
mkdir -p "$ARTIFACT_DIR" "$RESULTS_DIR" "$LOGS_DIR"

LOG_FILE="$LOGS_DIR/cycle_${CYCLE_PADDED}_train.log"

echo "=== Investigation Cycle $CYCLE ===" | tee "$LOG_FILE"
echo "Config: $CONFIG" | tee -a "$LOG_FILE"
echo "Artifact dir: $ARTIFACT_DIR" | tee -a "$LOG_FILE"
echo "Start time: $(date)" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Check if config exists
if [ ! -f "$CONFIG" ]; then
    echo "ERROR: Config file not found: $CONFIG" | tee -a "$LOG_FILE"
    exit 1
fi

# Validate config JSON syntax
if ! jq empty "$CONFIG" 2>/dev/null; then
    echo "ERROR: Invalid JSON in config file" | tee -a "$LOG_FILE"
    exit 1
fi

echo "Step 1: Building release binary..." | tee -a "$LOG_FILE"
if ! timeout 5m cargo build --release 2>&1 | tee -a "$LOG_FILE"; then
    echo "ERROR: Build failed or timed out" | tee -a "$LOG_FILE"
    exit 1
fi
echo "Build complete" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Copy config to artifact dir for reproducibility
cp "$CONFIG" "$ARTIFACT_DIR/config.json"

echo "Step 2: Training model..." | tee -a "$LOG_FILE"
TRAIN_START=$(date +%s)

# Run training with timeout (30 minutes)
if timeout 30m ./target/release/ml-prac-01 \
    --artifact-dir "$ARTIFACT_DIR" \
    train --config "$CONFIG" \
    2>&1 | tee -a "$LOG_FILE"; then

    TRAIN_END=$(date +%s)
    TRAIN_DURATION=$((TRAIN_END - TRAIN_START))
    echo "Training complete (${TRAIN_DURATION}s)" | tee -a "$LOG_FILE"
else
    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 124 ]; then
        echo "ERROR: Training timed out (30 minutes)" | tee -a "$LOG_FILE"
    else
        echo "ERROR: Training failed with exit code $EXIT_CODE" | tee -a "$LOG_FILE"
    fi
    exit 1
fi
echo "" | tee -a "$LOG_FILE"

echo "Step 3: Running inference..." | tee -a "$LOG_FILE"
INFER_LOG="$LOGS_DIR/cycle_${CYCLE_PADDED}_infer.log"

# Run inference with timeout (5 minutes)
if timeout 5m ./target/release/ml-prac-01 \
    --artifact-dir "$ARTIFACT_DIR" \
    infer --steps 100 \
    2>&1 | tee "$INFER_LOG"; then

    echo "Inference complete" | tee -a "$LOG_FILE"
else
    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 124 ]; then
        echo "ERROR: Inference timed out (5 minutes)" | tee -a "$LOG_FILE"
    else
        echo "ERROR: Inference failed with exit code $EXIT_CODE" | tee -a "$LOG_FILE"
    fi
    exit 1
fi
echo "" | tee -a "$LOG_FILE"

echo "Step 4: Parsing metrics from training log..." | tee -a "$LOG_FILE"

# Parse metrics using the monitoring agent
METRICS_JSON="$ARTIFACT_DIR/metrics.json"
if python3 ./scripts/metrics_monitor.py parse \
    --log "$LOG_FILE" \
    --output "$METRICS_JSON" \
    2>&1 | tee -a "$LOG_FILE"; then

    echo "Metrics parsed successfully" | tee -a "$LOG_FILE"
else
    echo "WARNING: Metrics parsing failed" | tee -a "$LOG_FILE"
fi
echo "" | tee -a "$LOG_FILE"

echo "Step 5: Comparing with baseline..." | tee -a "$LOG_FILE"

# Determine baseline directory
BASELINE_DIR="bin/pretrain"
if [ ! -d "$BASELINE_DIR" ]; then
    # Try alternative baseline locations
    if [ -d "bin/baseline_tf" ]; then
        BASELINE_DIR="bin/baseline_tf"
    else
        echo "WARNING: No baseline found, skipping comparison" | tee -a "$LOG_FILE"
        echo "Create baseline first with:" | tee -a "$LOG_FILE"
        echo "  cargo run --release -- train --config config.json --artifact-dir bin/pretrain" | tee -a "$LOG_FILE"

        # Create placeholder comparison
        cat > "$RESULTS_DIR/cycle_${CYCLE_PADDED}_comparison.json" <<EOF
{
  "cycle": $CYCLE,
  "status": "no_baseline",
  "note": "Baseline not found. Create baseline first."
}
EOF
        exit 0
    fi
fi

# Parse baseline metrics if not already done
BASELINE_METRICS="$BASELINE_DIR/metrics.json"
if [ ! -f "$BASELINE_METRICS" ]; then
    echo "Parsing baseline metrics..." | tee -a "$LOG_FILE"
    BASELINE_LOG=$(ls -t logs/*pretrain*train.log 2>/dev/null | head -1 || echo "")
    if [ -n "$BASELINE_LOG" ] && [ -f "$BASELINE_LOG" ]; then
        python3 ./scripts/metrics_monitor.py parse \
            --log "$BASELINE_LOG" \
            --output "$BASELINE_METRICS" \
            2>&1 | tee -a "$LOG_FILE" || true
    fi
fi

# Run comparison script
if ./scripts/compare_metrics.py \
    --baseline "$BASELINE_DIR" \
    --experiment "$ARTIFACT_DIR" \
    --cycle "$CYCLE" \
    --output "$RESULTS_DIR/cycle_${CYCLE_PADDED}_comparison.json" \
    2>&1 | tee -a "$LOG_FILE"; then

    echo "Comparison complete" | tee -a "$LOG_FILE"
else
    echo "WARNING: Comparison script failed (continuing anyway)" | tee -a "$LOG_FILE"
fi
echo "" | tee -a "$LOG_FILE"

echo "Step 6: Phase shift analysis..." | tee -a "$LOG_FILE"

# Check if prediction/target files exist (implementation dependent)
PRED_FILE="$ARTIFACT_DIR/predictions.npy"
TARGET_FILE="$ARTIFACT_DIR/targets.npy"

# For now, create placeholder if files don't exist
if [ ! -f "$PRED_FILE" ] || [ ! -f "$TARGET_FILE" ]; then
    echo "NOTE: Prediction files not found (phase analysis requires implementation)" | tee -a "$LOG_FILE"

    cat > "$RESULTS_DIR/cycle_${CYCLE_PADDED}_phase_analysis.json" <<EOF
{
  "status": "skipped",
  "reason": "Prediction files not generated by inference (requires implementation)"
}
EOF
else
    # Run phase shift detection
    ./scripts/phase_shift_detector.py \
        --predictions "$PRED_FILE" \
        --targets "$TARGET_FILE" \
        --output "$RESULTS_DIR/cycle_${CYCLE_PADDED}_phase_analysis.json" \
        2>&1 | tee -a "$LOG_FILE"
fi
echo "" | tee -a "$LOG_FILE"

echo "Step 7: Updating summary..." | tee -a "$LOG_FILE"

# Update summary.json
SUMMARY_FILE="$RESULTS_DIR/summary.json"

if [ -f "$SUMMARY_FILE" ]; then
    # Update existing summary
    # Extract current best ratio
    CURRENT_RATIO=$(jq -r '.performance_ratio // 999.0' "$RESULTS_DIR/cycle_${CYCLE_PADDED}_comparison.json")

    # Update summary with jq
    TMP_SUMMARY=$(mktemp)
    jq --arg cycle "$CYCLE" \
       --arg ratio "$CURRENT_RATIO" \
       --arg timestamp "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
       '.cycles_completed = ($cycle | tonumber) |
        .last_updated = $timestamp |
        .progress += [{cycle: ($cycle | tonumber), ratio: ($ratio | tonumber)}] |
        if ($ratio | tonumber) < (.best_ratio // 999.0) then
          .best_ratio = ($ratio | tonumber) |
          .best_cycle = ($cycle | tonumber)
        else . end' \
       "$SUMMARY_FILE" > "$TMP_SUMMARY" && mv "$TMP_SUMMARY" "$SUMMARY_FILE"

    echo "Summary updated" | tee -a "$LOG_FILE"
else
    # Create new summary
    cat > "$SUMMARY_FILE" <<EOF
{
  "investigation_id": "rnn-autoregressive-$(date +%Y%m%d)",
  "status": "running",
  "cycles_completed": $CYCLE,
  "best_cycle": null,
  "best_ratio": null,
  "start_time": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")",
  "progress": []
}
EOF
    echo "Summary created" | tee -a "$LOG_FILE"
fi
echo "" | tee -a "$LOG_FILE"

echo "=== Cycle $CYCLE Complete ===" | tee -a "$LOG_FILE"
echo "End time: $(date)" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Print results
if [ -f "$RESULTS_DIR/cycle_${CYCLE_PADDED}_comparison.json" ]; then
    echo "Results:" | tee -a "$LOG_FILE"
    jq '.' "$RESULTS_DIR/cycle_${CYCLE_PADDED}_comparison.json" | tee -a "$LOG_FILE"
fi

exit 0
