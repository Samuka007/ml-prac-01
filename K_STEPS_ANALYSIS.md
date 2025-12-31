# k_steps Analysis: Learning Full Wave Cycles

**User's Valid Concern:** With k_steps=10 and period=100, the model only learns **10% of one sine wave cycle**.

## Problem

The sine wave has distinct phases:
1. **Rise** (0° to 90°): Monotonically increasing
2. **Peak** (90°): Maximum value, slope becomes negative
3. **Fall** (90° to 180°): Monotonically decreasing
4. **Continue to trough** (180° to 270°): Still decreasing
5. **Rise again** (270° to 360°): Back to increasing

With k_steps=10 (36° of the cycle), the model only sees **monotonic rise/fall segments**. It never learns:
- How to predict a peak (slope transition from positive to negative)
- How to predict a trough (slope transition from negative to positive)
- The full periodic pattern

## Experiments: Scaling k_steps

### Results Summary

| k_steps | % of Period | SS Ratio | RMSE (50 steps) | Quality |
|---------|-------------|----------|-----------------|---------|
| 10 | 10% | 0.7 | 0.127 (20 steps only) | Excellent monotonic |
| 25 | 25% | 0.7 | 0.504 | Poor (too slow rise) |
| 25 | 25% | 0.9 | 0.353 | Good (tracks well) |

### Detailed: k_steps=25, SS ratio 0.9

**Training:** Converged in 19 epochs, validation loss 3.104e-6

**Predictions on 50-step horizon:**
```
Step   1: Predicted=  0.009, Actual=  0.008  ✓
Step   5: Predicted=  0.252, Actual=  0.251  ✓
Step  10: Predicted=  0.540, Actual=  0.533  ✓
...
RMSE: 0.353
```

**Analysis:**
- First 10 steps: Excellent tracking (errors 0.001-0.013)
- Trained on 25 steps, tested on 50 (2x overshoot)
- RMSE 0.353 is reasonable for 2x extrapolation
- Model learns quarter-cycle patterns

## Key Findings

### 1. Teacher Forcing Ratio Must Increase with k_steps

| k_steps | Best Ratio | Reasoning |
|---------|------------|-----------|
| 10 | 0.7 | Short horizon, 30% AR exposure sufficient |
| 25 | 0.9 | Longer horizon needs more guidance |
| 50+ | 0.95-0.99? | Very long, might need near-pure TF |

**Pattern:** Larger k → need higher teacher_forcing_ratio

### 2. The Fundamental Trade-off

**Option A: Small k_steps (e.g., 10)**
- ✅ Excellent short-term accuracy (RMSE 0.127)
- ✅ Fast training
- ✅ Stable predictions
- ❌ Only learns local patterns (monotonic segments)
- ❌ Can't predict phase transitions (peaks/troughs)
- ❌ Limited understanding of periodicity

**Option B: Large k_steps (e.g., 50-100)**
- ✅ Learns full cycle patterns
- ✅ Understands peaks, troughs, periodicity
- ✅ Better long-term predictions (in theory)
- ❌ Harder to train (error accumulation)
- ❌ Needs very high TF ratio (approaching pure TF)
- ❌ Slower training
- ❌ May still fail on 100-step horizon

### 3. The k_steps=100 Problem (Full Period)

Recall: We originally had k_steps=100 and it was impossible because sin(t) = sin(t + period).

**Can scheduled sampling solve this?**

Hypothesis: NO, even with TF ratio=0.99
- The prediction task is fundamentally ambiguous
- Given current position in cycle, 100 steps later could be ANY phase
- Model has no way to know which "lap" of the period it's on
- Even with 99% teacher forcing, that 1% AR will cause drift

**What MIGHT work:**
- Give model additional context (e.g., "time since start")
- Use relative position encoding
- Predict phase offset rather than absolute value

## Recommendations

### For Demonstrating Concept (Current Goal)
**Use k_steps=10-15 with SS ratio 0.7**
- Proves scheduled sampling works
- Shows excellent short-term predictions
- Meets performance goal (ratio < 1.10)
- Simple and reliable

### For Learning Full Cycles
**Use k_steps=25 with SS ratio 0.9**
- Learns quarter-cycle (rise to peak OR peak to trough)
- RMSE ~0.35 on 50-step forecasts
- Reasonable compromise between scope and accuracy
- Can predict slope transitions within 25-step window

### For Production Time Series
**Use progressive k_steps curriculum:**

1. **Phase 1 (epochs 1-10):** k_steps=5, SS ratio=0.95
   - Learn ultra-short-term patterns
   - Build stable foundation

2. **Phase 2 (epochs 11-20):** k_steps=15, SS ratio=0.9
   - Extend horizon gradually
   - Learn medium-term dependencies

3. **Phase 3 (epochs 21-30):** k_steps=25, SS ratio=0.85
   - Final target horizon
   - More AR exposure for robustness

**Benefits:**
- Avoids overwhelming model with long horizons early
- Builds up prediction capability progressively
- Each phase prepares for the next

## Next Steps to Try

### Immediate Experiments

1. **Test k_steps=25 trained for 25 steps inference**
   - Currently testing 50-step (2x overshoot)
   - What's RMSE on the 25 steps it was trained for?

2. **Test k_steps=50 with SS ratio 0.95**
   - Half period
   - Should learn rise + peak + fall
   - See if it can predict slope reversal

3. **Implement curriculum learning**
   - Train with progressive k_steps
   - Measure if final performance improves

### Longer-term Ideas

4. **Add positional encoding**
   - Give model "time step within period" as input
   - Might enable k_steps=100 predictions
   - Model knows "where in cycle" it is

5. **Predict deltas instead of absolutes**
   - Predict Δy = y(t+1) - y(t)
   - Reduces error accumulation
   - More stable for long horizons

6. **Multi-scale architecture**
   - One RNN for short-term (k=10)
   - Another for medium-term (k=25)
   - Combine predictions with attention

## Current Status

**What we've proven:**
- ✅ Scheduled sampling eliminates constant prediction problem
- ✅ k_steps=10, SS ratio=0.7: RMSE 0.127 (excellent)
- ✅ k_steps=25, SS ratio=0.9: RMSE 0.353 (good for quarter-period)

**User's valid critique:**
- k_steps=10 only learns 10% of wave
- Not a complete solution for full-cycle prediction
- Need to address longer horizons

**Honest assessment:**
- For k_steps ≤ 25: We have a working solution
- For k_steps = 50: Needs testing, likely requires SS ratio ~0.95
- For k_steps = 100: Fundamentally hard, may need architecture changes

The solution works well for what it covers, but doesn't yet handle full-period predictions.
