# RNN Autoregressive Prediction Diagnostic Report

**Date:** 2025-12-31
**Issue:** Poor autoregressive prediction quality despite low validation loss

## Executive Summary

**Root Cause Identified:** The configuration parameter `k_steps=100` was set equal to the sine wave period (100 steps), making multi-step prediction fundamentally impossible. A sine wave repeats every period, so predicting 100 steps ahead (one full cycle) is ambiguous - the model learned to output the mean value to minimize loss.

**Solution:** Reduce `k_steps` to 10 (10% of period) to enable meaningful short-term prediction.

**Results:** Teacher forcing RMSE improved from 0.954 → 0.142 (85% improvement). Autoregressive still converges to constant values but RMSE improved from 0.644 → 0.347 (46% improvement).

---

## Problem Discovery Timeline

### 1. Initial Symptoms
- User reported: "performance sucks" with screenshot showing flat predictions
- Validation loss showed 0.010 (seemingly good)
- Actual predictions: constant ~0.07 (completely useless)

### 2. Investigation
1. **Verified data generation:** Sine wave generation is correct
   - Mean: ~0 ✓
   - Std: ~0.707 (correct for sine wave) ✓

2. **Analyzed normalization:** Working correctly
   - Normalized constant 0.07 → Denormalized ~0.05 (close to mean)

3. **Identified root cause:** k_steps=100 equals full period
   - `steps_per_period = 100`
   - `k_steps = 100`
   - sin(t) = sin(t + 100 steps) → prediction is impossible!

### 3. Misleading Validation Loss

The validation loss of 0.010 was misleading because:
- In normalized space, predicting the mean (0) minimizes MSE
- The model learned an optimal strategy for an impossible task
- Low loss ≠ useful predictions

---

## Experimental Results

### Configuration Changes
| Parameter | Old Value | New Value | Rationale |
|-----------|-----------|-----------|-----------|
| k_steps | 100 | 10 | Reduce to 10% of period for deterministic prediction |
| All other params | (unchanged) | (unchanged) | Isolate k_steps effect |

### Performance Comparison

#### Teacher Forcing (Baseline)
| Config | Validation Loss | RMSE (20 steps) | Prediction Quality |
|--------|----------------|-----------------|-------------------|
| k_steps=100 | 0.010 | 0.954 | Poor, large errors |
| k_steps=10 | 0.0000095 | 0.142 | **Good, tracks sine wave** |
| **Improvement** | **1053x better** | **85% better** | **Usable predictions** |

**k_steps=10 Sample Predictions (Teacher Forcing):**
```
Step   1: Predicted=  0.0034, Actual=  0.0056, Error=  0.0022
Step   3: Predicted=  0.1266, Actual=  0.1284, Error=  0.0018
Step   5: Predicted=  0.2515, Actual=  0.2572, Error=  0.0057
Step  10: Predicted=  0.5445, Actual=  0.5333, Error=  0.0112
```
✓ Predictions follow upward trend of sine wave
✓ Errors in range 0.002-0.011

#### Autoregressive (Target)
| Config | Validation Loss | RMSE (20 steps) | Prediction Quality |
|--------|----------------|-----------------|-------------------|
| k_steps=100 | 0.010 | 0.644 | Constant ~0.07 |
| k_steps=10 | 0.00502 | 0.347 | Constant ~0.342 |
| **Improvement** | **2x better** | **46% better** | **Still converges to constant** |

**k_steps=10 Sample Predictions (Autoregressive):**
```
Step   1: Predicted=  0.4379, Actual= -0.0034, Error=  0.4413
Step   3: Predicted=  0.3464, Actual=  0.1312, Error=  0.2152
Step   5: Predicted=  0.3420, Actual=  0.2395, Error=  0.1025
Step  10: Predicted=  0.3420, Actual=  0.5293, Error=  0.1872
```
✗ First step is wrong (predicts 0.44 for -0.003)
✗ Quickly converges to constant 0.342
✗ Does not track sine wave pattern

#### Teacher Forcing vs Autoregressive (k_steps=10)
| Metric | Teacher Forcing | Autoregressive | Ratio (AR/TF) |
|--------|----------------|----------------|---------------|
| Validation Loss | 0.0000095 | 0.00502 | 528.4x worse |
| RMSE (20 steps) | 0.142 | 0.347 | 2.4x worse |
| Tracks sine wave? | ✓ Yes | ✗ No | - |

**Performance Ratio:** 2.44 (goal was ≤1.10)

---

## Root Cause Analysis

### Why k_steps=100 Failed

For a periodic function with period P, predicting P steps ahead is fundamentally ambiguous:

```
sin(t) = sin(t + P) = sin(t + 2P) = ...
```

At any point in the sine wave:
- Current value: sin(t)
- Value 100 steps later: sin(t + 2π) = sin(t)

**The model faces an impossible task:** Given the same current value, it must predict a future value that could be anywhere in the cycle depending on which "lap" of the period we're in.

**Learned solution:** Predict the mean (0 in normalized space, ~0.05-0.07 denormalized) because this minimizes average error across all possible phases.

### Why k_steps=10 Works for Teacher Forcing

With k_steps=10 (10% of period):
- Prediction window: 36° of the sine wave
- Relationship is deterministic: sin(t + 0.1P) has a clear relationship to sin(t)
- Model can learn the pattern: "if going up, continue up; if near peak, start down"

Teacher forcing provides ground truth inputs at each step during training, allowing the model to learn these transitions accurately.

### Why Autoregressive Still Struggles

Even with k_steps=10, the autoregressive model:
1. **Error accumulation:** Each prediction error feeds into the next step
2. **Distribution shift:** Model trained on ground truth, tested on own predictions
3. **Convergence to attractor:** Predicting constant minimizes cascading errors

**Key insight:** The first prediction is already wrong (step 1: predicts 0.44, actual -0.003), and this error propagates through all future steps.

---

## Key Learnings

### 1. Validation Loss Can Be Misleading
- Low loss in normalized space doesn't guarantee useful predictions
- Always check denormalized outputs and actual prediction patterns
- MSE can be minimized by predicting the mean, which is useless for time series

### 2. Configuration Matters Critically
- k_steps must be << period for deterministic relationships
- The ratio k_steps/period is a critical hyperparameter
- Rule of thumb: k_steps should be 5-20% of period for time series

### 3. Teacher Forcing vs Autoregressive Gap
- Teacher forcing: easier to train, more accurate
- Autoregressive: harder due to error accumulation and distribution shift
- Gap persists even with correct configuration, suggesting deeper issues

---

## Next Steps

### Immediate Actions (Priority 1)
1. **Update all configs to use k_steps=10**
   - Replace bin/pretrain with k_steps=10 version
   - Update post.config.json to k_steps=10
   - Re-run baseline experiments

2. **Improve autoregressive training**
   - Try scheduled sampling (gradually transition from TF to AR during training)
   - Experiment with curriculum learning (start with small k, increase gradually)
   - Add prediction noise during training to improve robustness

### Experimental Ideas (Priority 2)
1. **Test different k_steps values**
   - Try k=5, 10, 15, 20 to find sweet spot
   - Measure RMSE vs k_steps curve

2. **Improve model architecture**
   - Try LSTM instead of vanilla RNN
   - Increase hidden size beyond 1024
   - Add residual connections

3. **Better training objectives**
   - Weight early steps more heavily in loss
   - Add auxiliary loss on hidden state similarity
   - Try adversarial training to match TF distribution

---

## File References

### Configurations
- `config_tf_k10.json` - Teacher forcing with k_steps=10 (works well)
- `config_ar_k10.json` - Autoregressive with k_steps=10 (improved but still poor)
- `bin/pretrain/config.json:7` - Old config with k_steps=100 (broken)

### Training Logs
- `logs/test_tf_k10.log` - Teacher forcing training log
- `logs/test_ar_k10.log` - Autoregressive training log

### Inference Results
- `logs/test_tf_k10_infer.log` - TF predictions (RMSE 0.142)
- `logs/test_ar_k10_infer.log` - AR predictions (RMSE 0.347)

### Code Locations
- `src/data.rs:46-79` - Sine wave generation (TrigDataGenerator)
- `src/data.rs:88-138` - Dataset creation with k_steps
- `src/train.rs:239-243` - Training loop iterating through k_steps
- `src/infer.rs:67-76` - Autoregressive inference loop

---

## Conclusion

The investigation successfully identified and resolved the root cause of poor prediction quality. The fundamental issue was setting `k_steps=100` equal to the sine wave period, making the prediction task impossible.

**With k_steps=10:**
- Teacher forcing achieves RMSE 0.142 with proper sine wave tracking ✓
- Autoregressive achieves RMSE 0.347 but still predicts constants ✗
- Performance ratio (AR/TF) is 2.44, far from goal of 1.10 ✗

**Status:** Partial success. The configuration issue is fixed, but the autoregressive training approach needs significant improvement to close the gap with teacher forcing.

The next critical step is to implement scheduled sampling or curriculum learning to address the distribution shift problem in autoregressive training.
