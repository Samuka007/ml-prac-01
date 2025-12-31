#!/usr/bin/env python3
"""
Metrics Monitoring Agent

This agent monitors training metrics during and after training runs.
It can parse logs, extract metrics, analyze trends, and alert on anomalies.

Usage:
    # Parse training log and extract metrics
    ./metrics_monitor.py parse --log logs/cycle_001_train.log --output results/cycle_001_metrics.json

    # Monitor a running training session
    ./metrics_monitor.py watch --log logs/cycle_001_train.log --interval 5

    # Analyze and compare metrics
    ./metrics_monitor.py analyze --baseline bin/pretrain --experiment bin/cycle_001

    # Real-time monitoring with alerts
    ./metrics_monitor.py monitor --artifact-dir bin/cycle_001 --alert-threshold 0.1
"""

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime


@dataclass
class EpochMetrics:
    """Metrics for a single epoch"""
    epoch: int
    train_loss: Optional[float] = None
    valid_loss: Optional[float] = None
    timestamp: Optional[str] = None


@dataclass
class TrainingMetrics:
    """Complete training metrics"""
    artifact_dir: str
    epochs: List[EpochMetrics]
    best_train_loss: Optional[float] = None
    best_valid_loss: Optional[float] = None
    best_epoch: Optional[int] = None
    total_epochs: int = 0
    training_time_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_dir": self.artifact_dir,
            "epochs": [asdict(e) for e in self.epochs],
            "best_train_loss": self.best_train_loss,
            "best_valid_loss": self.best_valid_loss,
            "best_epoch": self.best_epoch,
            "total_epochs": self.total_epochs,
            "training_time_seconds": self.training_time_seconds,
        }


class MetricsParser:
    """Parse training logs to extract metrics"""

    # Regex patterns for different log formats
    SUMMARY_TABLE_PATTERN = re.compile(
        r'\|\s*(\w+)\s*\|\s*(\w+)\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|'
    )

    PROGRESS_PATTERN = re.compile(
        r'epoch:\s*(\d+).*?items_processed:\s*(\d+).*?items_total:\s*(\d+)',
        re.IGNORECASE
    )

    TIMING_PATTERN = re.compile(r'Training complete \((\d+)s\)')

    def parse_log_file(self, log_path: str) -> TrainingMetrics:
        """Parse a training log file to extract all metrics"""

        metrics = TrainingMetrics(
            artifact_dir=str(Path(log_path).parent.parent / "bin"),
            epochs=[]
        )

        try:
            with open(log_path, 'r') as f:
                content = f.read()

            # Extract timing
            timing_match = self.TIMING_PATTERN.search(content)
            if timing_match:
                metrics.training_time_seconds = float(timing_match.group(1))

            # Parse summary table
            summary_metrics = self._parse_summary_table(content)
            if summary_metrics:
                metrics.epochs.extend(summary_metrics)

                # Calculate best metrics
                train_losses = [e.train_loss for e in metrics.epochs if e.train_loss is not None]
                valid_losses = [e.valid_loss for e in metrics.epochs if e.valid_loss is not None]

                if train_losses:
                    metrics.best_train_loss = min(train_losses)
                if valid_losses:
                    metrics.best_valid_loss = min(valid_losses)
                    best_idx = valid_losses.index(metrics.best_valid_loss)
                    metrics.best_epoch = metrics.epochs[best_idx].epoch

                metrics.total_epochs = len(metrics.epochs)

        except FileNotFoundError:
            print(f"Warning: Log file not found: {log_path}", file=sys.stderr)
        except Exception as e:
            print(f"Error parsing log file: {e}", file=sys.stderr)

        return metrics

    def _parse_summary_table(self, content: str) -> List[EpochMetrics]:
        """Parse the summary table at end of training"""

        metrics_by_epoch = {}

        for match in self.SUMMARY_TABLE_PATTERN.finditer(content):
            split, metric, min_val, min_epoch, max_val, max_epoch = match.groups()

            if metric == "Loss":
                epoch = int(min_epoch)
                loss = float(min_val)

                if epoch not in metrics_by_epoch:
                    metrics_by_epoch[epoch] = EpochMetrics(epoch=epoch)

                if split == "Train":
                    metrics_by_epoch[epoch].train_loss = loss
                elif split == "Valid":
                    metrics_by_epoch[epoch].valid_loss = loss

        return list(metrics_by_epoch.values())

    def parse_metrics_json(self, json_path: str) -> Optional[TrainingMetrics]:
        """Parse metrics from exported JSON file"""

        try:
            with open(json_path, 'r') as f:
                data = json.load(f)

            epochs = []
            for epoch_data in data.get("epochs", []):
                epochs.append(EpochMetrics(
                    epoch=epoch_data["epoch"],
                    train_loss=epoch_data.get("train_loss"),
                    valid_loss=epoch_data.get("valid_loss"),
                    timestamp=epoch_data.get("timestamp")
                ))

            return TrainingMetrics(
                artifact_dir=str(Path(json_path).parent),
                epochs=epochs,
                best_train_loss=data.get("best_train_loss"),
                best_valid_loss=data.get("best_valid_loss"),
                best_epoch=data.get("best_epoch"),
                total_epochs=data.get("total_epochs", len(epochs)),
                training_time_seconds=data.get("training_time_seconds")
            )

        except Exception as e:
            print(f"Error parsing metrics JSON: {e}", file=sys.stderr)
            return None


class MetricsMonitor:
    """Monitor training metrics in real-time"""

    def __init__(self, alert_threshold: float = 0.1):
        self.alert_threshold = alert_threshold
        self.parser = MetricsParser()

    def watch_log(self, log_path: str, interval: int = 5):
        """Watch a log file and report progress"""

        print(f"Monitoring: {log_path}")
        print(f"Update interval: {interval}s")
        print("-" * 60)

        last_size = 0

        try:
            while True:
                try:
                    current_size = Path(log_path).stat().st_size

                    if current_size > last_size:
                        with open(log_path, 'r') as f:
                            f.seek(last_size)
                            new_content = f.read()

                        # Print new content
                        if new_content.strip():
                            print(new_content, end='')

                        last_size = current_size

                    time.sleep(interval)

                except FileNotFoundError:
                    print(f"Waiting for log file to appear...", file=sys.stderr)
                    time.sleep(interval)

        except KeyboardInterrupt:
            print("\nMonitoring stopped.")

    def monitor_artifact_dir(self, artifact_dir: str, interval: int = 10):
        """Monitor an artifact directory for metrics updates"""

        print(f"Monitoring artifact directory: {artifact_dir}")
        print(f"Alert threshold: {self.alert_threshold}")
        print("-" * 60)

        metrics_file = Path(artifact_dir) / "metrics.json"
        last_metrics = None

        try:
            while True:
                if metrics_file.exists():
                    current_metrics = self.parser.parse_metrics_json(str(metrics_file))

                    if current_metrics and current_metrics != last_metrics:
                        self._report_metrics_update(current_metrics, last_metrics)
                        last_metrics = current_metrics

                time.sleep(interval)

        except KeyboardInterrupt:
            print("\nMonitoring stopped.")

    def _report_metrics_update(self, current: TrainingMetrics, previous: Optional[TrainingMetrics]):
        """Report metrics update with alerts"""

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Metrics Update")
        print(f"  Total Epochs: {current.total_epochs}")

        if current.best_train_loss is not None:
            print(f"  Best Train Loss: {current.best_train_loss:.6f}")

        if current.best_valid_loss is not None:
            print(f"  Best Valid Loss: {current.best_valid_loss:.6f} (epoch {current.best_epoch})")

        # Alert on loss increase
        if previous and current.best_valid_loss and previous.best_valid_loss:
            increase = current.best_valid_loss - previous.best_valid_loss
            if increase > self.alert_threshold:
                print(f"  ⚠️  ALERT: Loss increased by {increase:.6f}")


class MetricsAnalyzer:
    """Analyze and compare metrics"""

    def __init__(self):
        self.parser = MetricsParser()

    def analyze_single(self, artifact_dir: str) -> Dict[str, Any]:
        """Analyze metrics from a single training run"""

        artifact_path = Path(artifact_dir)

        # Try to load from JSON first
        metrics_json = artifact_path / "metrics.json"
        if metrics_json.exists():
            metrics = self.parser.parse_metrics_json(str(metrics_json))
        else:
            # Fallback to parsing log
            log_files = list(artifact_path.parent.parent.glob("logs/*train.log"))
            if not log_files:
                return {"error": "No metrics or log files found"}

            metrics = self.parser.parse_log_file(str(log_files[0]))

        if not metrics or not metrics.epochs:
            return {"error": "No metrics data available"}

        return {
            "artifact_dir": artifact_dir,
            "total_epochs": metrics.total_epochs,
            "best_train_loss": metrics.best_train_loss,
            "best_valid_loss": metrics.best_valid_loss,
            "best_epoch": metrics.best_epoch,
            "training_time_seconds": metrics.training_time_seconds,
            "converged": self._check_convergence(metrics),
        }

    def compare_runs(self, baseline_dir: str, experiment_dir: str) -> Dict[str, Any]:
        """Compare two training runs"""

        baseline = self.analyze_single(baseline_dir)
        experiment = self.analyze_single(experiment_dir)

        if "error" in baseline or "error" in experiment:
            return {
                "baseline": baseline,
                "experiment": experiment,
                "comparison": None,
            }

        # Calculate performance ratio
        ratio = None
        if baseline["best_valid_loss"] and experiment["best_valid_loss"]:
            ratio = experiment["best_valid_loss"] / baseline["best_valid_loss"]

        return {
            "baseline": baseline,
            "experiment": experiment,
            "comparison": {
                "performance_ratio": ratio,
                "loss_difference": (
                    experiment["best_valid_loss"] - baseline["best_valid_loss"]
                    if baseline["best_valid_loss"] and experiment["best_valid_loss"]
                    else None
                ),
                "training_time_difference": (
                    experiment["training_time_seconds"] - baseline["training_time_seconds"]
                    if baseline["training_time_seconds"] and experiment["training_time_seconds"]
                    else None
                ),
                "improved": ratio < 1.0 if ratio else False,
                "goal_achieved": ratio <= 1.10 if ratio else False,
            }
        }

    def _check_convergence(self, metrics: TrainingMetrics) -> bool:
        """Check if training has converged"""

        if len(metrics.epochs) < 3:
            return False

        # Check if last 3 epochs have similar loss
        recent = metrics.epochs[-3:]
        valid_losses = [e.valid_loss for e in recent if e.valid_loss is not None]

        if len(valid_losses) < 3:
            return False

        # If variance is low, consider converged
        mean_loss = sum(valid_losses) / len(valid_losses)
        variance = sum((x - mean_loss) ** 2 for x in valid_losses) / len(valid_losses)

        return variance < 0.0001  # Threshold for convergence


def main():
    parser = argparse.ArgumentParser(
        description="Metrics Monitoring Agent for RNN Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Parse command
    parse_parser = subparsers.add_parser('parse', help='Parse training log')
    parse_parser.add_argument('--log', required=True, help='Training log file path')
    parse_parser.add_argument('--output', required=True, help='Output JSON file path')

    # Watch command
    watch_parser = subparsers.add_parser('watch', help='Watch training log in real-time')
    watch_parser.add_argument('--log', required=True, help='Training log file path')
    watch_parser.add_argument('--interval', type=int, default=5, help='Update interval (seconds)')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze and compare metrics')
    analyze_parser.add_argument('--baseline', required=True, help='Baseline artifact directory')
    analyze_parser.add_argument('--experiment', required=True, help='Experiment artifact directory')
    analyze_parser.add_argument('--output', help='Output JSON file path')

    # Monitor command
    monitor_parser = subparsers.add_parser('monitor', help='Monitor artifact directory')
    monitor_parser.add_argument('--artifact-dir', required=True, help='Artifact directory to monitor')
    monitor_parser.add_argument('--interval', type=int, default=10, help='Update interval (seconds)')
    monitor_parser.add_argument('--alert-threshold', type=float, default=0.1, help='Loss increase alert threshold')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    metrics_parser = MetricsParser()
    monitor = MetricsMonitor(alert_threshold=getattr(args, 'alert_threshold', 0.1))
    analyzer = MetricsAnalyzer()

    try:
        if args.command == 'parse':
            metrics = metrics_parser.parse_log_file(args.log)
            with open(args.output, 'w') as f:
                json.dump(metrics.to_dict(), f, indent=2)
            print(f"Metrics saved to: {args.output}")

        elif args.command == 'watch':
            monitor.watch_log(args.log, args.interval)

        elif args.command == 'analyze':
            result = analyzer.compare_runs(args.baseline, args.experiment)

            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f"Analysis saved to: {args.output}")
            else:
                print(json.dumps(result, indent=2))

        elif args.command == 'monitor':
            monitor.monitor_artifact_dir(args.artifact_dir, args.interval)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
