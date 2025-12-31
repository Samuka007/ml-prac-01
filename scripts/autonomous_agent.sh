#!/usr/bin/env bash

# Autonomous investigation agent - Main orchestrator
# Reads AGENT.md protocol, determines next experiment, runs training cycle

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

STATE_FILE=".investigation_enabled"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

info() {
    echo -e "${GREEN}[AGENT] $1${NC}"
}

warn() {
    echo -e "${YELLOW}[AGENT] $1${NC}"
}

error() {
    echo -e "${RED}[AGENT] $1${NC}" >&2
}

section() {
    echo -e "${BLUE}=== $1 ===${NC}"
}

# Check if investigation is enabled
if [ ! -f "$STATE_FILE" ]; then
    error "Investigation not enabled. Run: ./scripts/agent_control.sh enable"
    exit 1
fi

# Check if enabled
ENABLED=$(jq -r '.enabled // false' "$STATE_FILE")
if [ "$ENABLED" != "true" ]; then
    warn "Investigation is disabled. Exiting."
    exit 0
fi

# Safety checks
section "Safety Checks"
if ! ./scripts/safety_checks.sh; then
    error "Safety checks failed. Aborting cycle."
    exit 1
fi
echo ""

# Load state
CYCLE=$(jq -r '.cycles_completed + 1' "$STATE_FILE")
MAX_CYCLES=$(jq -r '.max_cycles // 20' "$STATE_FILE")
CURRENT_PHASE=$(jq -r '.current_phase // "quick_wins"' "$STATE_FILE")
BEST_RATIO=$(jq -r '.best_ratio // 999.0' "$STATE_FILE")

section "Investigation Cycle $CYCLE/$MAX_CYCLES"
info "Current phase: $CURRENT_PHASE"
info "Best ratio so far: $BEST_RATIO"
echo ""

# Check if max cycles reached
if [ "$CYCLE" -gt "$MAX_CYCLES" ]; then
    warn "Max cycles ($MAX_CYCLES) reached. Terminating investigation."
    ./scripts/agent_control.sh disable
    exit 0
fi

# Check if goal already achieved
if awk "BEGIN {exit !($BEST_RATIO <= 1.10)}"; then
    info "Goal already achieved (ratio $BEST_RATIO ≤ 1.10)!"
    ./scripts/agent_control.sh disable
    exit 0
fi

# Determine next experiment based on phase and cycle
section "Determining Next Experiment"

CYCLE_PADDED=$(printf "%03d" "$CYCLE")
CONFIG_FILE="experiments/cycle_${CYCLE_PADDED}_config.json"

# Phase 1: Quick Wins (Cycles 1-3)
if [ "$CURRENT_PHASE" == "quick_wins" ]; then
    info "Phase: Quick Wins - Testing known fixes"

    case $CYCLE in
        1)
            info "Cycle 1: Fix epochs and patience (match teacher forcing)"
            info "  Changes: epochs 5→30, patience 1→5"

            # Start from post.config.json template
            jq '.hyperparameters.epochs = 30 |
                .early_stopping.patience = 5' \
                post.config.json > "$CONFIG_FILE"
            ;;

        2)
            info "Cycle 2: Add uniform loss weighting"
            info "  Changes: gamma 0.99→1.0"

            # Build on cycle 1
            if [ -f "experiments/cycle_001_config.json" ]; then
                jq '.training.auto_regressive.loss_decay_gamma = 1.0' \
                    experiments/cycle_001_config.json > "$CONFIG_FILE"
            else
                # Fallback: start from post.config.json
                jq '.hyperparameters.epochs = 30 |
                    .early_stopping.patience = 5 |
                    .training.auto_regressive.loss_decay_gamma = 1.0' \
                    post.config.json > "$CONFIG_FILE"
            fi
            ;;

        3)
            info "Cycle 3: Switch to Tanh activation (if available)"
            info "  Changes: activation Relu→Tanh"

            # Build on cycle 2
            if [ -f "experiments/cycle_002_config.json" ]; then
                # Add activation field if RNN supports it
                jq '.model.activation = "tanh"' \
                    experiments/cycle_002_config.json > "$CONFIG_FILE"
            else
                # Fallback: all quick wins
                jq '.hyperparameters.epochs = 30 |
                    .early_stopping.patience = 5 |
                    .training.auto_regressive.loss_decay_gamma = 1.0 |
                    .model.activation = "tanh"' \
                    post.config.json > "$CONFIG_FILE"
            fi

            # Update phase to architecture after this cycle
            TMP=$(mktemp)
            jq '.current_phase = "architecture"' "$STATE_FILE" > "$TMP" && mv "$TMP" "$STATE_FILE"
            ;;

        *)
            warn "Unexpected cycle in quick_wins phase. Moving to architecture."
            TMP=$(mktemp)
            jq '.current_phase = "architecture"' "$STATE_FILE" > "$TMP" && mv "$TMP" "$STATE_FILE"

            # Use best config so far
            if [ -f "results/best_config.json" ]; then
                cp results/best_config.json "$CONFIG_FILE"
            else
                cp post.config.json "$CONFIG_FILE"
            fi
            ;;
    esac

elif [ "$CURRENT_PHASE" == "architecture" ]; then
    info "Phase: Architecture Optimization"

    # Start from best config
    if [ -f "results/best_config.json" ]; then
        BEST_CONFIG="results/best_config.json"
    else
        BEST_CONFIG="post.config.json"
    fi

    # Try variations
    ARCH_CYCLE=$((CYCLE - 3))  # Cycles 4-8 in architecture phase

    case $((ARCH_CYCLE % 5)) in
        1)
            info "Trying hidden_size=512"
            jq '.model.hidden_size = 512' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
        2)
            info "Trying hidden_size=1536"
            jq '.model.hidden_size = 1536' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
        3)
            info "Trying gradient clipping=3.0"
            jq '.optimizer.grad_clipping.Norm = 3.0' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
        4)
            info "Trying no gradient clipping"
            jq '.optimizer.grad_clipping = null' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
        0)
            info "Trying weight_decay=0.001"
            jq '.optimizer.weight_decay = 0.001' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
    esac

    # Move to next phase after cycle 8
    if [ "$CYCLE" -ge 8 ]; then
        TMP=$(mktemp)
        jq '.current_phase = "training_dynamics"' "$STATE_FILE" > "$TMP" && mv "$TMP" "$STATE_FILE"
    fi

elif [ "$CURRENT_PHASE" == "training_dynamics" ]; then
    info "Phase: Training Dynamics"

    # Start from best config
    if [ -f "results/best_config.json" ]; then
        BEST_CONFIG="results/best_config.json"
    else
        BEST_CONFIG="post.config.json"
    fi

    # Try learning rate variations, longer training, etc.
    DYN_CYCLE=$((CYCLE - 8))

    case $((DYN_CYCLE % 4)) in
        1)
            info "Trying learning_rate=0.0005"
            jq '.hyperparameters.learning_rate = 0.0005' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
        2)
            info "Trying learning_rate=0.002"
            jq '.hyperparameters.learning_rate = 0.002' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
        3)
            info "Trying epochs=50 (extended training)"
            jq '.hyperparameters.epochs = 50' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
        0)
            info "Trying patience=10 (more patience)"
            jq '.early_stopping.patience = 10' "$BEST_CONFIG" > "$CONFIG_FILE"
            ;;
    esac

    # Move to advanced after cycle 15
    if [ "$CYCLE" -ge 15 ]; then
        TMP=$(mktemp)
        jq '.current_phase = "advanced"' "$STATE_FILE" > "$TMP" && mv "$TMP" "$STATE_FILE"
    fi

else
    # Advanced or unknown phase
    info "Phase: Advanced / Continuing with best config"

    if [ -f "results/best_config.json" ]; then
        cp results/best_config.json "$CONFIG_FILE"
    else
        cp post.config.json "$CONFIG_FILE"
    fi
fi

echo ""

# Execute training and evaluation
section "Executing Training Pipeline"
if ! ./scripts/train_and_eval.sh "$CYCLE"; then
    error "Training pipeline failed for cycle $CYCLE"
    exit 1
fi
echo ""

# Update investigation state
section "Updating Investigation State"
TMP=$(mktemp)
jq ".cycles_completed = $CYCLE" "$STATE_FILE" > "$TMP" && mv "$TMP" "$STATE_FILE"

# Check results and update best config
COMPARISON_FILE="results/cycle_${CYCLE_PADDED}_comparison.json"
if [ -f "$COMPARISON_FILE" ]; then
    RATIO=$(jq -r '.performance_ratio // 999.0' "$COMPARISON_FILE")

    info "Cycle $CYCLE results: ratio = $RATIO"

    # Update best ratio if improved
    if awk "BEGIN {exit !($RATIO < $BEST_RATIO)}"; then
        info "New best ratio: $RATIO (previous: $BEST_RATIO)"

        # Save as best config
        cp "$CONFIG_FILE" results/best_config.json

        # Update state
        TMP=$(mktemp)
        jq ".best_ratio = $RATIO | .best_cycle = $CYCLE" "$STATE_FILE" > "$TMP" && mv "$TMP" "$STATE_FILE"

        BEST_RATIO="$RATIO"
    else
        info "No improvement (best: $BEST_RATIO)"
    fi

    # Check if goal achieved
    if awk "BEGIN {exit !($RATIO <= 1.10)}"; then
        echo ""
        section "🎉 SUCCESS! Goal Achieved 🎉"
        info "Performance ratio: $RATIO ≤ 1.10"
        info "Cycle: $CYCLE"
        info "Best config saved to: results/best_config.json"

        # Disable investigation
        ./scripts/agent_control.sh disable

        # Optional: Create success commit
        if command -v git &> /dev/null; then
            info "Creating success commit..."
            git add results/ experiments/ || true
            git commit -m "[AGENT] Investigation SUCCESS - Goal achieved in cycle $CYCLE (ratio=$RATIO)" || true
        fi

        exit 0
    fi
fi

echo ""
info "Cycle $CYCLE complete"
info "Next cycle will run on next commit (or manual trigger)"

exit 0
