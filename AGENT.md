# Autonomous RNN Training Investigation Protocol

## Mission

**Goal**: Improve autoregressive RNN performance to within 10% of teacher forcing baseline through systematic experimentation.

**Success Criteria**: Performance Ratio = (Autoregressive Valid Loss / Teacher Forcing Valid Loss) ≤ 1.10

**Current Baseline**:
- Teacher Forcing: 30 epochs, patience=5, gamma=1.0, hidden=1024, ReLU activation
- Autoregressive (original): 5 epochs, patience=1, gamma=0.99, hidden=1024, ReLU activation
- Task: 100-step sine wave prediction (k_steps=100)
- Performance Gap: ~4.5x (needs ~75% improvement to reach goal)

---

## Investigation Phases

### Phase 1: Quick Wins (Cycles 1-3)
**Goal**: Fix obvious configuration mismatches

**Experiments**:
1. **Cycle 1**: Match training duration
   - Change: epochs 5→30, patience 1→5
   - Expected: 50-60% gap closure (ratio: 4.5→~1.8)

2. **Cycle 2**: Uniform loss weighting
   - Change: gamma 0.99→1.0 (equal weight to all timesteps)
   - Expected: 10-15% additional improvement (ratio: ~1.8→~1.5)

3. **Cycle 3**: Switch to Tanh activation
   - Change: activation ReLU→Tanh (bounded for periodic signals)
   - Expected: 20-30% improvement (ratio: ~1.5→~1.05-1.15)

**Success**: If ratio ≤ 1.10 after these cycles, mission complete!

### Phase 2: Architecture Optimization (Cycles 4-8)
**Goal**: Fine-tune model architecture if Phase 1 insufficient

**Experiments**:
1. Hidden size variations (512, 1024, 1536, 2048)
2. Gradient clipping adjustments (3.0, 5.0, 10.0, none)
3. Weight decay tuning (0.0, 0.0001, 0.001)
4. Output activation experiments (none, tanh, custom)

**Method**: Grid search or sequential testing based on validation loss trends

### Phase 3: Training Dynamics (Cycles 9-15)
**Goal**: Optimize training procedure for better convergence

**Experiments**:
1. Learning rate scheduling (step decay, cosine annealing)
2. Curriculum learning (progressive k_steps: 10→25→50→100)
3. Scheduled sampling (mix teacher forcing ratio: 1.0→0.5→0.0)
4. Loss reweighting (linear decay, inverse decay, emphasize late steps)
5. Warmup strategies (more/fewer warmup steps)

**Method**: Dynamic adaptation based on training curves

### Phase 4: Advanced Techniques (Cycles 16+)
**Goal**: Advanced methods if simpler approaches fail

**Experiments**:
1. Pre-training with teacher forcing, fine-tune autoregressive
2. Residual connections in RNN
3. Layer normalization
4. Different optimizers (SGD with momentum, AdamW variations)
5. Ensemble methods

**Risk**: Higher complexity, longer training times

---

## Cycle Execution Protocol

### Step 1: Analysis (Read Previous Results)

**Files to check**:
```bash
# Investigation log (all past cycles)
cat results/investigation_log.jsonl | tail -5

# Current best configuration
cat results/best_config.json

# Baseline metrics
cat results/baseline_metrics.json

# Latest comparison
cat results/cycle_NNN_comparison.json
```

**Questions to answer**:
1. What is the current best performance ratio?
2. What was tried in the last 3 cycles?
3. Are we stuck in a plateau (no improvement for 3+ cycles)?
4. What failure patterns were observed (phase drift, divergence, etc.)?
5. Which phase are we in (quick wins, architecture, training dynamics, advanced)?

### Step 2: Hypothesis Formation

**Document in cycle plan**:
```markdown
## Cycle N Hypothesis

**What**: [Specific configuration change to test]

**Why**: [Reasoning based on previous results and analysis]

**Expected Impact**: [Quantitative prediction, e.g., "reduce ratio by 0.15"]

**Risk Level**: LOW / MEDIUM / HIGH
- LOW: Simple config change (epochs, learning rate)
- MEDIUM: Architecture change (hidden size, activation)
- HIGH: Complex modification (new training procedure)

**Config Changes**:
- parameter_1: old_value → new_value
- parameter_2: old_value → new_value
```

### Step 3: Configuration Modification

**Create experimental config**:
```bash
# Copy template or best config
cp experiments/templates/base_autoregressive.json experiments/cycle_NNN_config.json

# OR copy current best
cp results/best_config.json experiments/cycle_NNN_config.json

# Edit with planned changes
# Ensure JSON schema compliance
```

**Validate config**:
```bash
# Check JSON syntax
jq empty experiments/cycle_NNN_config.json

# Verify schema (if validator available)
# jsonschema -i experiments/cycle_NNN_config.json config.schema.json
```

### Step 4: Training Execution

**Run training pipeline**:
```bash
# This script handles: build, train, infer, compare, log
./scripts/train_and_eval.sh NNN
```

**Timeout limits**:
- Build: 5 minutes
- Training: 30 minutes
- Inference: 5 minutes
- Total cycle: 40 minutes max

**Monitor**:
```bash
# Watch training progress
tail -f logs/cycle_NNN_train.log

# Check if process is running
ps aux | grep ml-prac-01
```

### Step 5: Evaluation

**Automatic evaluation** (done by train_and_eval.sh):
1. Extract final train/valid loss from Burn's output
2. Run autoregressive inference on validation set
3. Compute performance ratio vs baseline
4. Analyze phase shift and prediction quality
5. Generate comparison JSON

**Manual checks** (if needed):
```bash
# View comparison results
cat results/cycle_NNN_comparison.json | jq

# Check phase shift analysis
cat results/cycle_NNN_phase_analysis.json | jq

# Compare with baseline
echo "Baseline: $(jq -r '.valid_loss' results/baseline_metrics.json)"
echo "Experiment: $(jq -r '.experiment.valid_loss' results/cycle_NNN_comparison.json)"
echo "Ratio: $(jq -r '.performance_ratio' results/cycle_NNN_comparison.json)"
```

### Step 6: Results Logging

**Auto-logged to investigation_log.jsonl**:
```json
{
  "cycle": N,
  "timestamp": "ISO8601",
  "phase": "quick_wins|architecture|training_dynamics|advanced",
  "hypothesis": "...",
  "config_changes": {...},
  "training": {
    "epochs_completed": int,
    "final_train_loss": float,
    "final_valid_loss": float,
    "duration_seconds": int
  },
  "evaluation": {
    "baseline_valid_loss": float,
    "experiment_valid_loss": float,
    "performance_ratio": float
  },
  "phase_analysis": {
    "phase_shift_degrees": float,
    "has_phase_drift": boolean
  },
  "result": {
    "success": boolean,
    "improved": boolean
  },
  "decision": {
    "action": "SUCCESS|CONTINUE|PIVOT|REVERT",
    "next_hypothesis": "..."
  }
}
```

**Update best config if improved**:
```bash
if [ $(echo "$RATIO < $BEST_RATIO" | bc -l) -eq 1 ]; then
  cp experiments/cycle_NNN_config.json results/best_config.json
  echo "$RATIO" > results/best_ratio.txt
fi
```

### Step 7: Decision Logic

```
┌─ Check performance_ratio ─┐
│                            │
├─ ratio ≤ 1.10 → SUCCESS   │ Generate final report, exit investigation
│                            │
├─ ratio > 2.0 → CRITICAL   │ Check for crashes/divergence, debug
│                            │
└─ 1.10 < ratio ≤ 2.0       │ Continue to comparison analysis
         ↓
┌─ Compare with previous cycles ─┐
│                                 │
├─ ratio < previous_best → IMPROVEMENT
│   ├─ Save as new best_config.json
│   ├─ Continue current strategy
│   └─ Formulate similar next hypothesis
│
├─ ratio ≈ previous_best (±2%) → PLATEAU
│   ├─ plateau_count < 3 → Tweak parameters (try smaller changes)
│   └─ plateau_count ≥ 3 → PIVOT to next phase
│
└─ ratio > previous_best → REGRESSION
    ├─ Revert to previous best config
    ├─ Mark hypothesis as failed
    └─ Try alternative approach
         ↓
┌─ Check limits ─┐
│                │
├─ cycles ≥ 20 → TIMEOUT (max cycles reached)
├─ time ≥ 10h → TIMEOUT (time budget exceeded)
├─ disk < 5GB → ERROR (resource exhaustion)
└─ crash_count ≥ 3 → ERROR (repeated failures)
         ↓
┌─ Determine next action ─┐
│                         │
├─ SUCCESS → Generate report, disable investigation
├─ TIMEOUT → Generate partial report, exit
├─ CONTINUE → Formulate next hypothesis, increment cycle
├─ PIVOT → Move to next phase, new hypothesis strategy
└─ ERROR → Log error, generate diagnostic report
```

---

## Safety Mechanisms

### Resource Limits

**Per-cycle limits**:
- Training timeout: 30 minutes
- Inference timeout: 5 minutes
- Total cycle time: 40 minutes
- Minimum disk space: 5GB free

**Global limits**:
- Maximum cycles: 20
- Total investigation time: 10 hours
- Maximum disk usage: 50GB (cumulative artifacts)
- Hung process threshold: 3 concurrent training processes

**Check before each cycle**:
```bash
./scripts/safety_checks.sh || exit 1
```

### Termination Conditions

**Automatic termination**:
1. **SUCCESS**: Achieved ratio ≤ 1.10
2. **TIMEOUT**: Exceeded max cycles (20) or time (10 hours)
3. **STUCK**: No improvement for 5 consecutive cycles
4. **ERROR**: Repeated training failures (3+ crashes)
5. **RESOURCE**: Disk space exhausted (< 5GB free)

**Manual termination**:
```bash
# Disable investigation mode
./scripts/agent_control.sh disable

# Kill running processes
pkill -f autonomous_agent
pkill -f ml-prac-01
```

### State Preservation

**Auto-save every cycle**:
- `results/investigation_log.jsonl` - Append-only log (never deleted)
- `results/best_config.json` - Current best configuration
- `results/best_ratio.txt` - Current best performance ratio
- `.investigation_enabled` - Current cycle count and phase

**Keep artifacts**:
- Last 3 best model checkpoints (by performance ratio)
- All experiment configs (for reproducibility)
- All comparison JSONs (for analysis)

**Cleanup old artifacts** (to save disk space):
```bash
# Keep only best 3 models, delete others
# Compress old logs after 10 cycles
```

### Loop Prevention

**Git commit loops**:
```bash
# In post-commit hook
if git log -1 --pretty=%B | grep -q "\[AGENT\]"; then
  echo "Skipping agent-generated commit"
  exit 0
fi
```

**Stuck detection**:
```python
# If no improvement for 3 cycles
if len([c for c in last_3_cycles if not c['improved']]) == 3:
    if current_phase < max_phase:
        advance_to_next_phase()
    else:
        terminate("No further improvement possible")
```

---

## Analysis Tools

### Primary Metrics

1. **Performance Ratio** (PRIMARY GOAL)
   ```
   ratio = experiment_valid_loss / baseline_valid_loss
   ```
   - Target: ≤ 1.10
   - Direction: Lower is better
   - Threshold: Success if ≤ 1.10

2. **Training Loss** (Convergence Check)
   ```
   final_train_loss from last epoch
   ```
   - Indicates if model is learning
   - Compare with baseline
   - Check for underfitting (high train loss)

3. **Validation Loss** (Generalization)
   ```
   final_valid_loss from last epoch
   ```
   - Primary metric for comparison
   - Check for overfitting (train << valid)

### Secondary Metrics

1. **Phase Shift** (Periodic Signal Quality)
   ```
   phase_shift_degrees = (lag_steps / 100) * 360
   ```
   - Measured via cross-correlation
   - Target: < 7.2° (< 2 steps lag)
   - Indicates delayed predictions

2. **Early vs Late Performance**
   ```
   degradation_ratio = late_mse / early_mse
   ```
   - Early: first 20 steps, Late: last 20 steps
   - Target: < 2.0 (less than 2x degradation)
   - Indicates error accumulation

3. **Correlation** (Signal Matching)
   ```
   correlation = max(cross_corr) / (norm(pred) * norm(target))
   ```
   - Target: > 0.95
   - Indicates overall shape matching

### Diagnostic Metrics

1. **Gradient Norms** (Training Stability)
   - Check for exploding/vanishing gradients
   - Gradient clipping effectiveness
   - (Requires instrumentation in training code)

2. **Prediction Statistics**
   - Mean, std of predictions vs targets
   - Check for mode collapse (constant predictions)
   - Check for divergence (predictions → ∞)

3. **Training Time**
   - Epochs completed vs requested
   - Early stopping triggered?
   - Convergence speed

---

## Failure Pattern Detection

### Pattern 1: Phase Drift
**Symptoms**:
- Phase shift > 7.2 degrees
- Predictions lag behind ground truth
- Correlation is high but MSE is moderate

**Root Causes**:
- Activation function (ReLU) allows unbounded drift
- Model learns "copy and delay" instead of "predict next"
- Insufficient warmup steps

**Fixes**:
- Switch to Tanh activation (bounded)
- Increase warmup steps
- Add output regularization

### Pattern 2: Amplitude Decay
**Symptoms**:
- Prediction magnitude decreases over time
- Early predictions good, late predictions flat
- Degradation ratio > 3.0

**Root Causes**:
- Gradient vanishing through long sequences
- Weight decay too high
- Hidden state saturation

**Fixes**:
- Reduce weight decay
- Layer normalization
- Residual connections
- Shorter k_steps for training

### Pattern 3: Frequency Drift
**Symptoms**:
- FFT shows different dominant frequency
- Predictions have wrong periodicity
- Signal shape is wrong

**Root Causes**:
- Model hasn't learned the period
- Training data not diverse enough
- Hidden size too small

**Fixes**:
- Increase hidden size
- More training epochs
- Verify data generation

### Pattern 4: Divergence
**Symptoms**:
- Predictions blow up (→ ±∞)
- NaN losses
- Training crashes

**Root Causes**:
- Learning rate too high
- Gradient exploding
- Numerical instability

**Fixes**:
- Reduce learning rate
- Tighter gradient clipping
- Add normalization layers
- Check for bugs in forward pass

### Pattern 5: Mode Collapse
**Symptoms**:
- Predictions converge to constant (mean)
- Zero variance in predictions
- Very low MSE but useless predictions

**Root Causes**:
- Loss function allows trivial solution
- Model capacity too low
- Optimization stuck in local minimum

**Fixes**:
- Add variance penalty to loss
- Increase model capacity
- Different initialization
- Add regularization

---

## Phase-Specific Strategies

### Quick Wins (Cycles 1-3)
**Strategy**: Direct fixes based on known issues

**Decision making**:
- If improvement > 20%: Continue similar changes
- If improvement < 5%: Skip to next fix
- If regression: Revert immediately

**No plateau detection**: Each cycle tests a different known fix

### Architecture (Cycles 4-8)
**Strategy**: Grid search or sequential testing

**Decision making**:
- Test one parameter at a time
- Keep best from each test
- If 2 consecutive regressions: Revert to Phase 1 best

**Plateau detection**: 3 cycles without improvement → pivot to Phase 3

### Training Dynamics (Cycles 9-15)
**Strategy**: Curriculum and scheduling

**Decision making**:
- Test dynamic strategies (scheduling, curriculum)
- Compare converged loss, not just final epoch
- Allow longer training for fair comparison

**Plateau detection**: 3 cycles without improvement → pivot to Phase 4

### Advanced (Cycles 16+)
**Strategy**: Complex architectural changes

**Decision making**:
- Each change requires multiple cycles to tune
- Higher risk of regression
- Only try if goal not yet met

**Termination**: If no improvement by cycle 20, terminate with partial success

---

## Reporting

### During Investigation (Every Cycle)

**Update summary.json**:
```json
{
  "status": "running",
  "cycles_completed": N,
  "current_phase": "quick_wins|architecture|...",
  "best_cycle": N,
  "best_ratio": float,
  "progress": [
    {"cycle": 1, "ratio": 4.5},
    {"cycle": 2, "ratio": 1.8},
    ...
  ]
}
```

### After Each Phase

**Phase completion report**:
```markdown
## Phase N Completion Report

- Cycles completed: X-Y
- Best result: ratio=Z.ZZ (cycle N)
- Improvements found:
  * Change 1: improvement X%
  * Change 2: improvement Y%
- Failed approaches:
  * Change A: regression X%
  * Change B: no impact

Next phase: [name]
```

### Final Report (Success or Termination)

**File**: `docs/INVESTIGATION_REPORT.md`

**Sections**:
1. Executive summary (goal achieved? best result?)
2. Timeline (how many cycles, how long)
3. All experiments table (cycle, changes, ratio, result)
4. Best configuration found
5. Key insights learned
6. Recommendations for future work

---

## Quick Reference Commands

### Investigation Control
```bash
# Check status
./scripts/agent_control.sh status

# View latest results
tail -5 results/investigation_log.jsonl | jq

# See current best
cat results/best_config.json | jq
cat results/best_ratio.txt

# Manual trigger (for testing)
./scripts/autonomous_agent.sh

# Disable investigation
./scripts/agent_control.sh disable
```

### Monitoring
```bash
# Watch training logs
tail -f logs/cycle_NNN_train.log

# Check disk space
df -h .

# List all experiments
ls -lh experiments/*.json

# View progress
cat results/summary.json | jq
```

### Debugging
```bash
# Check for errors in last cycle
tail -100 logs/agent_run.log

# Verify config syntax
jq empty experiments/cycle_NNN_config.json

# Test training manually
cargo build --release
./target/release/ml-prac-01 train --config experiments/cycle_NNN_config.json
```

---

## Autonomous Execution Flow

**When this protocol is triggered** (via git post-commit hook or manual run):

1. Read this AGENT.md file to understand the protocol
2. Check `.investigation_enabled` for current cycle number and phase
3. Execute Step 1 (Analysis) - read all result files
4. Execute Step 2 (Hypothesis) - decide next experiment based on phase and results
5. Execute Step 3 (Configuration) - create cycle_NNN_config.json
6. Execute Step 4 (Training) - run train_and_eval.sh
7. Execute Step 5 (Evaluation) - automated by train_and_eval.sh
8. Execute Step 6 (Logging) - automated by compare_metrics.py
9. Execute Step 7 (Decision) - determine next action
10. Update `.investigation_enabled` with new cycle count
11. If SUCCESS: generate final report and exit
12. If CONTINUE: wait for next trigger
13. If TIMEOUT/ERROR: generate diagnostic report and exit

**This protocol enables fully autonomous operation - Claude can execute investigation cycles without human intervention.**
