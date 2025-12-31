#!/usr/bin/env python3
"""
Compare training metrics between baseline and experiment.
Computes performance ratio and appends to investigation log.
Uses the metrics_monitor module for robust metric extraction.
"""

import json
import argparse
from pathlib import Path
import sys
import subprocess


def load_metrics(artifact_dir):
    """Load training metrics using the metrics monitoring agent."""
    artifact_path = Path(artifact_dir)

    # First, try to load from the metrics.json file if it exists
    metrics_file = artifact_path / "metrics.json"

    if metrics_file.exists():
        try:
            with open(metrics_file) as f:
                data = json.load(f)
            return {
                "train_loss": data.get("best_train_loss"),
                "valid_loss": data.get("best_valid_loss"),
                "epochs_completed": data.get("total_epochs", 0)
            }
        except Exception as e:
            print(f"Warning: Could not load metrics.json: {e}", file=sys.stderr)

    # Fallback: Use metrics_monitor to parse training logs
    log_dir = artifact_path.parent.parent / "logs"
    log_files = []

    # Find matching log file
    artifact_name = artifact_path.name
    log_pattern = f"*{artifact_name.replace('bin/', '')}*train.log"
    log_files = list(log_dir.glob(log_pattern))

    if not log_files:
        # Try generic pattern
        log_files = list(log_dir.glob("*train.log"))

    if log_files:
        # Use the most recent log file
        log_file = max(log_files, key=lambda p: p.stat().st_mtime)

        try:
            # Use metrics_monitor to parse the log
            monitor_script = Path(__file__).parent / "metrics_monitor.py"
            temp_output = artifact_path / "temp_metrics.json"

            result = subprocess.run(
                [sys.executable, str(monitor_script), "parse",
                 "--log", str(log_file),
                 "--output", str(temp_output)],
                capture_output=True,
                text=True
            )

            if result.returncode == 0 and temp_output.exists():
                with open(temp_output) as f:
                    data = json.load(f)

                # Clean up temp file
                temp_output.unlink()

                return {
                    "train_loss": data.get("best_train_loss"),
                    "valid_loss": data.get("best_valid_loss"),
                    "epochs_completed": data.get("total_epochs", 0)
                }
            else:
                print(f"Warning: metrics_monitor failed: {result.stderr}", file=sys.stderr)

        except Exception as e:
            print(f"Error using metrics_monitor: {e}", file=sys.stderr)

    # Last resort: return empty metrics
    print(f"Warning: No metrics found in {artifact_dir}", file=sys.stderr)
    return {
        "train_loss": None,
        "valid_loss": None,
        "epochs_completed": 0
    }


def compute_performance_ratio(baseline, experiment):
    """Compute relative performance."""
    if baseline["valid_loss"] is None or experiment["valid_loss"] is None:
        return None

    if baseline["valid_loss"] == 0:
        return float('inf')

    ratio = experiment["valid_loss"] / baseline["valid_loss"]
    return ratio


def diff_configs(baseline, experiment):
    """Find differences between configs."""
    changes = {}

    def compare_dict(b, e, prefix=""):
        if not isinstance(b, dict) or not isinstance(e, dict):
            return

        all_keys = set(list(b.keys()) + list(e.keys()))
        for key in all_keys:
            full_key = f"{prefix}.{key}" if prefix else key

            if key not in b:
                changes[full_key] = {"added": e[key]}
            elif key not in e:
                changes[full_key] = {"removed": b[key]}
            elif isinstance(b[key], dict) and isinstance(e[key], dict):
                compare_dict(b[key], e[key], full_key)
            elif b[key] != e[key]:
                changes[full_key] = {"from": b[key], "to": e[key]}

    compare_dict(baseline, experiment)
    return changes


def main():
    parser = argparse.ArgumentParser(
        description="Compare training metrics between baseline and experiment"
    )
    parser.add_argument("--baseline", required=True, help="Baseline artifact directory")
    parser.add_argument("--experiment", required=True, help="Experiment artifact directory")
    parser.add_argument("--cycle", type=int, required=True, help="Cycle number")
    parser.add_argument("--output", required=True, help="Output JSON file")
    args = parser.parse_args()

    # Load metrics
    baseline_metrics = load_metrics(args.baseline)
    experiment_metrics = load_metrics(args.experiment)

    # Compute performance ratio
    ratio = compute_performance_ratio(baseline_metrics, experiment_metrics)

    # Load configs for comparison
    baseline_config_path = Path(args.baseline) / "config.json"
    experiment_config_path = Path(args.experiment) / "config.json"

    baseline_config = {}
    experiment_config = {}

    if baseline_config_path.exists():
        with open(baseline_config_path) as f:
            baseline_config = json.load(f)

    if experiment_config_path.exists():
        with open(experiment_config_path) as f:
            experiment_config = json.load(f)

    # Build results
    results = {
        "cycle": args.cycle,
        "timestamp": None,  # Will be filled by autonomous_agent.sh
        "baseline": baseline_metrics,
        "experiment": experiment_metrics,
        "performance_ratio": ratio,
        "config_changes": diff_configs(baseline_config, experiment_config),
        "success": ratio is not None and ratio <= 1.10,
        "improved": ratio is not None and ratio < 1.0
    }

    # Save comparison results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Append to investigation log
    log_path = Path("results/investigation_log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, 'a') as f:
        f.write(json.dumps(results) + '\n')

    # Print summary
    print(f"Cycle {args.cycle} Results:")
    print(f"  Baseline loss: {baseline_metrics.get('valid_loss', 'N/A')}")
    print(f"  Experiment loss: {experiment_metrics.get('valid_loss', 'N/A')}")
    if ratio is not None:
        print(f"  Performance ratio: {ratio:.4f}")
        print(f"  Success: {results['success']}")
        print(f"  Improved: {results['improved']}")
    else:
        print("  Performance ratio: N/A (missing metrics)")

    print(f"\nResults saved to: {args.output}")
    print(f"Log appended to: {log_path}")

    # Exit with code indicating success/failure
    if results['success']:
        sys.exit(0)  # Success
    else:
        sys.exit(1)  # Not yet successful


if __name__ == "__main__":
    main()
