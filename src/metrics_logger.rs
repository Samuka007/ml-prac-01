use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Mutex};

/// Metric entry for a single epoch
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricEntry {
    pub epoch: usize,
    pub train_loss: Option<f64>,
    pub valid_loss: Option<f64>,
}

/// Complete training metrics history
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingMetrics {
    pub epochs: Vec<MetricEntry>,
    pub best_train_loss: Option<f64>,
    pub best_valid_loss: Option<f64>,
    pub best_epoch: Option<usize>,
    pub total_epochs: usize,
}

impl TrainingMetrics {
    pub fn new() -> Self {
        Self {
            epochs: Vec::new(),
            best_train_loss: None,
            best_valid_loss: None,
            best_epoch: None,
            total_epochs: 0,
        }
    }

    pub fn add_epoch(&mut self, entry: MetricEntry) {
        // Update best metrics
        if let Some(valid_loss) = entry.valid_loss {
            if self.best_valid_loss.is_none() || valid_loss < self.best_valid_loss.unwrap() {
                self.best_valid_loss = Some(valid_loss);
                self.best_epoch = Some(entry.epoch);
            }
        }

        if let Some(train_loss) = entry.train_loss {
            if self.best_train_loss.is_none() || train_loss < self.best_train_loss.unwrap() {
                self.best_train_loss = Some(train_loss);
            }
        }

        self.epochs.push(entry);
        self.total_epochs = self.epochs.len();
    }

    pub fn save_to_file(&self, path: &str) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        let mut file = File::create(path)?;
        file.write_all(json.as_bytes())?;
        Ok(())
    }
}

/// Metrics logger that captures training metrics
pub struct MetricsLogger {
    metrics: Arc<Mutex<TrainingMetrics>>,
    artifact_dir: String,
}

impl MetricsLogger {
    pub fn new(artifact_dir: String) -> Self {
        Self {
            metrics: Arc::new(Mutex::new(TrainingMetrics::new())),
            artifact_dir,
        }
    }

    pub fn get_metrics(&self) -> TrainingMetrics {
        self.metrics.lock().unwrap().clone()
    }

    /// Save metrics to JSON file
    pub fn save(&self) -> std::io::Result<()> {
        let metrics = self.get_metrics();
        let path = format!("{}/metrics.json", self.artifact_dir);
        metrics.save_to_file(&path)?;
        log::info!("Saved training metrics to {}", path);
        Ok(())
    }

    /// Parse metrics from learner summary output
    pub fn parse_and_save_from_summary(&self, summary_text: &str) -> std::io::Result<()> {
        // This is a fallback parser for the summary table
        // Parse the summary table that looks like:
        // | Split | Metric | Min.     | Epoch    | Max.     | Epoch    |
        // |-------|--------|----------|----------|----------|----------|
        // | Train | Loss   | 0.010    | 6        | 0.026    | 1        |
        // | Valid | Loss   | 0.010    | 4        | 0.010    | 1        |

        let mut train_loss_min = None;
        let mut train_loss_epoch = None;
        let mut valid_loss_min = None;
        let mut valid_loss_epoch = None;

        for line in summary_text.lines() {
            let parts: Vec<&str> = line.split('|').map(|s| s.trim()).collect();
            if parts.len() >= 5 {
                if parts.get(1) == Some(&"Train") && parts.get(2) == Some(&"Loss") {
                    train_loss_min = parts.get(3).and_then(|s| s.parse::<f64>().ok());
                    train_loss_epoch = parts.get(4).and_then(|s| s.parse::<usize>().ok());
                } else if parts.get(1) == Some(&"Valid") && parts.get(2) == Some(&"Loss") {
                    valid_loss_min = parts.get(3).and_then(|s| s.parse::<f64>().ok());
                    valid_loss_epoch = parts.get(4).and_then(|s| s.parse::<usize>().ok());
                }
            }
        }

        let mut metrics = self.metrics.lock().unwrap();

        // Create entries for each unique epoch found
        let mut epoch_map: HashMap<usize, MetricEntry> = HashMap::new();

        if let (Some(loss), Some(epoch)) = (train_loss_min, train_loss_epoch) {
            epoch_map.entry(epoch).or_insert(MetricEntry {
                epoch,
                train_loss: None,
                valid_loss: None,
            }).train_loss = Some(loss);
        }

        if let (Some(loss), Some(epoch)) = (valid_loss_min, valid_loss_epoch) {
            epoch_map.entry(epoch).or_insert(MetricEntry {
                epoch,
                train_loss: None,
                valid_loss: None,
            }).valid_loss = Some(loss);
        }

        // Add all entries
        for entry in epoch_map.values() {
            metrics.add_epoch(entry.clone());
        }

        drop(metrics);
        self.save()
    }
}
