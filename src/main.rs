use burn::{
    backend::{Autodiff, Cuda, cuda::CudaDevice},
    config::Config,
};
use clap::{Parser, Subcommand};
use std::fs;

use crate::config::ProjectConfig;

mod cli_viz;
mod config;
mod data;
mod infer;
mod rnn;
mod train;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to configuration file (TOML format)
    #[arg(short, long, default_value = "config.toml")]
    config: String,

    /// Path to output directory
    #[arg(short, long, default_value = "./bin")]
    artifact_dir: String,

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
        /// Steps
        #[arg(long, default_value = "100")]
        steps: usize,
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
                fs::read_to_string(&args.config)
                    .map_err(|e| {
                        log::warn!("Failed to read config file '{}': {}", args.config, e);
                        log::warn!("Using default configuration");
                    })
                    .and_then(|toml_str| {
                        toml::from_str::<ProjectConfig>(&toml_str).map_err(|e| {
                            log::warn!("Failed to parse TOML config '{}': {}", args.config, e);
                            log::warn!("Using default configuration");
                        })
                    })
                    .unwrap_or_else(|_| ProjectConfig::default())
            } else {
                // Fall back to JSON for non-.toml files
                ProjectConfig::load(&args.config).unwrap_or_else(|e| {
                    log::warn!("Failed to load config from '{}': {}", args.config, e);
                    log::warn!("Using default configuration");
                    ProjectConfig::default()
                })
            };

            crate::train::train::<MyAutodiffBackend>(&args.artifact_dir, config, device.clone());
        }
        Commands::Infer { viz, steps } => {
            log::info!("Running inference");
            let (pred, actual) =
                crate::infer::infer::<MyBackend>(&args.artifact_dir, device.clone(), steps);

            if viz && let Err(e) = crate::cli_viz::show_chart(&pred, &actual, "Inference Result") {
                log::error!("Error showing chart: {}", e);
            }
        }
    }
}
