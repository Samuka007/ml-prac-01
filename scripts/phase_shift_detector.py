#!/usr/bin/env python3
"""
Detect phase shift in periodic signal predictions.
Uses cross-correlation to measure time lag between predictions and targets.
"""

import json
import argparse
from pathlib import Path
import sys

try:
    import numpy as np
    from scipy import signal
    from scipy import fft as scipy_fft
    SCIPY_AVAILABLE = True
except ImportError:
    print("Warning: scipy not available, phase shift detection disabled", file=sys.stderr)
    SCIPY_AVAILABLE = False


def detect_phase_shift(predictions, targets):
    """Detect phase shift using cross-correlation."""
    if not SCIPY_AVAILABLE:
        return {
            "status": "skipped",
            "reason": "scipy not available"
        }

    # Ensure 2D arrays [batch, time]
    if predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)
        targets = targets.reshape(1, -1)

    phase_shifts = []
    correlations = []

    for pred, target in zip(predictions, targets):
        # Cross-correlation
        corr = signal.correlate(target, pred, mode='same')
        lag = np.argmax(corr) - len(target) // 2
        max_corr = np.max(corr) / (np.linalg.norm(pred) * np.linalg.norm(target) + 1e-10)

        phase_shifts.append(lag)
        correlations.append(max_corr)

    # Convert lag to phase (assuming periodic signal)
    mean_shift = np.mean(phase_shifts)
    steps_per_period = 100  # sine wave config from data.rs
    phase_degrees = (mean_shift / steps_per_period) * 360

    return {
        "mean_lag_steps": float(mean_shift),
        "phase_shift_degrees": float(phase_degrees),
        "correlation": float(np.mean(correlations)),
        "has_phase_drift": abs(mean_shift) > 2,
        "lag_std": float(np.std(phase_shifts))
    }


def analyze_frequency_drift(predictions, targets):
    """Check if model has correct frequency."""
    if not SCIPY_AVAILABLE:
        return {
            "status": "skipped",
            "reason": "scipy not available"
        }

    # FFT to find dominant frequencies
    pred_fft = np.abs(scipy_fft.fft(predictions, axis=-1))
    target_fft = np.abs(scipy_fft.fft(targets, axis=-1))

    # Find peak frequency (excluding DC component at index 0)
    pred_peak_freq = np.argmax(np.mean(pred_fft[:, 1:], axis=0)) + 1
    target_peak_freq = np.argmax(np.mean(target_fft[:, 1:], axis=0)) + 1

    return {
        "pred_dominant_freq": int(pred_peak_freq),
        "target_dominant_freq": int(target_peak_freq),
        "freq_match": pred_peak_freq == target_peak_freq,
        "freq_error": abs(pred_peak_freq - target_peak_freq)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Detect phase shift in periodic signal predictions"
    )
    parser.add_argument("--predictions", required=True, help="Path to predictions file (.npy)")
    parser.add_argument("--targets", required=True, help="Path to targets file (.npy)")
    parser.add_argument("--output", required=True, help="Output JSON file")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    target_path = Path(args.targets)

    if not pred_path.exists() or not target_path.exists():
        print(f"Warning: Prediction/target files not found. Skipping phase analysis.", file=sys.stderr)
        results = {
            "status": "skipped",
            "reason": "prediction or target files not found"
        }
    elif not SCIPY_AVAILABLE:
        results = {
            "status": "skipped",
            "reason": "scipy not available"
        }
    else:
        try:
            # Load predictions and targets
            predictions = np.load(pred_path)
            targets = np.load(target_path)

            # Analyze phase shift
            phase_analysis = detect_phase_shift(predictions, targets)

            # Analyze frequency
            freq_analysis = analyze_frequency_drift(predictions, targets)

            # Combine results
            results = {
                "status": "completed",
                **phase_analysis,
                **freq_analysis,
                "diagnostic": {
                    "has_issues": (
                        phase_analysis.get("has_phase_drift", False) or
                        not freq_analysis.get("freq_match", True)
                    ),
                    "phase_drift_detected": phase_analysis.get("has_phase_drift", False),
                    "frequency_mismatch": not freq_analysis.get("freq_match", True)
                }
            }

        except Exception as e:
            print(f"Error during phase shift analysis: {e}", file=sys.stderr)
            results = {
                "status": "error",
                "error": str(e)
            }

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Print summary
    if results.get("status") == "completed":
        print(f"Phase Shift Analysis:")
        print(f"  Mean lag: {results.get('mean_lag_steps', 'N/A'):.2f} steps")
        print(f"  Phase shift: {results.get('phase_shift_degrees', 'N/A'):.2f}°")
        print(f"  Correlation: {results.get('correlation', 'N/A'):.4f}")
        print(f"  Has drift: {results.get('has_phase_drift', 'N/A')}")
        print(f"  Frequency match: {results.get('freq_match', 'N/A')}")
    else:
        print(f"Phase shift analysis: {results.get('status')}")
        if "reason" in results:
            print(f"  Reason: {results['reason']}")

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
