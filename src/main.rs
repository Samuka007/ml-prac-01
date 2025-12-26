use burn::{
    backend::{Autodiff, Cuda, cuda::CudaDevice},
    config::Config,
};
use clap::{Parser, Subcommand};
use std::fs;

use crate::{rnn::RnnConfig, train::TrainingConfig};

mod cli_viz;
mod data;
mod infer;
pub mod rnn;
pub mod train;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to configuration file (TOML format)
    #[arg(short, long, default_value = "config.toml")]
    config: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Train the model
    Train,
    /// Run inference
    Infer {
        /// Show visualization chart
        #[arg(long, default_value = "false")]
        viz: bool,
    },
}

fn main() {
    env_logger::init();
    type MyBackend = Cuda<f32, i32>;

    let args = Args::parse();
    let device = CudaDevice::default();

    match args.command {
        Commands::Train => {
            type MyAutodiffBackend = Autodiff<MyBackend>;

            // Load TOML config file
            let config = if args.config.ends_with(".toml") {
                match fs::read_to_string(&args.config) {
                    Ok(toml_str) => match toml::from_str::<TrainingConfig>(&toml_str) {
                        Ok(cfg) => cfg,
                        Err(e) => {
                            log::warn!("Failed to parse TOML config '{}': {}", args.config, e);
                            log::warn!("Using default configuration");
                            TrainingConfig::new(RnnConfig::new(1024))
                        }
                    },
                    Err(e) => {
                        log::warn!("Failed to read config file '{}': {}", args.config, e);
                        log::warn!("Using default configuration");
                        TrainingConfig::new(RnnConfig::new(1024))
                    }
                }
            } else {
                // Fall back to JSON for non-.toml files
                TrainingConfig::load(&args.config).unwrap_or_else(|e| {
                    log::warn!("Failed to load config from '{}': {}", args.config, e);
                    log::warn!("Using default configuration");
                    TrainingConfig::new(RnnConfig::new(1024))
                })
            };

            let mode_str = if config.use_autoregressive {
                "Autoregressive"
            } else {
                "Teacher Forcing"
            };
            log::info!(
                "Training with mode: {}, gamma: {}",
                mode_str,
                config.loss_decay_gamma
            );
            log::info!(
                "Epochs: {}, Batch: {}, LR: {}",
                config.epochs,
                config.batch_size,
                config.learning_rate
            );

            crate::train::train::<MyAutodiffBackend>("./bin", config, device.clone());
        }
        Commands::Infer { viz } => {
            log::info!("Running inference");
            let (pred, actual) = crate::infer::infer::<MyBackend>("./bin", device.clone(), 100);

            if viz {
                if let Err(e) = crate::cli_viz::show_chart(&pred, &actual, "Inference Result") {
                    log::error!("Error showing chart: {}", e);
                }
            }
        }
    }
}
