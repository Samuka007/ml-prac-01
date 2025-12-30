use burn::{
    backend::{Autodiff, Cuda, cuda::CudaDevice},
    config::Config,
};
use clap::{Parser, Subcommand};

use crate::config::TrainingConfig;

mod cli_viz;
mod config;
mod data;
mod infer;
mod rnn;
mod train;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to configuration file (JSON format)
    #[arg(short, long, default_value = "config.json")]
    config: String,

    /// Path to output directory
    #[arg(short, long, default_value = "./bin/pretrain")]
    artifact_dir: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Train the model
    Train {
        /// Optional path to pretrained model checkpoint to continue training
        #[arg(long)]
        pretrained_model: Option<String>,
    },
    /// Run inference
    Infer {
        /// Number of steps to predict
        #[arg(long, default_value = "100")]
        steps: usize,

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
        Commands::Train { pretrained_model } => {
            type MyAutodiffBackend = Autodiff<MyBackend>;

            // Load JSON config file using Burn's Config trait
            let config = TrainingConfig::load(&args.config).unwrap_or_else(|e| {
                log::warn!("Failed to load config from '{}': {}", args.config, e);
                log::warn!("Using default configuration");
                TrainingConfig::default()
            });

            if let Some(ref path) = pretrained_model {
                log::info!("Continuing training from checkpoint: {}", path);
            }

            crate::train::train::<MyAutodiffBackend>(
                &args.artifact_dir,
                config,
                device.clone(),
                pretrained_model,
            );
        }
        Commands::Infer { steps, viz } => {
            log::info!("Running inference with {} steps", steps);
            let (pred, actual) =
                crate::infer::infer::<MyBackend>(&args.artifact_dir, device.clone(), steps);

            if viz {
                if let Err(e) = crate::cli_viz::show_chart(&pred, &actual, "Inference Result") {
                    log::error!("Error showing chart: {}", e);
                }
            }
        }
    }
}
