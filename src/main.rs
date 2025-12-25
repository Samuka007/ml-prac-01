use burn::{
    backend::{Autodiff, Cuda, cuda::CudaDevice},
    optim::SgdConfig,
};
use clap::{Parser, Subcommand};
// use env_logger::Env;

use crate::{rnn::RnnConfig, train::TrainingConfig};

mod cli_viz;
mod data;
mod infer;
mod rnn;
mod train;
mod viz;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Directory for artifacts
    #[arg(short, long, default_value = "./bin")]
    artifact_dir: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Train the model
    Train {
        /// Use autoregressive mode instead of teacher forcing
        #[arg(long)]
        autoregressive: bool,
        /// Loss decay gamma for K-step loss weighting
        #[arg(long, default_value_t = 0.9)]
        gamma: f32,
    },
    /// Run inference
    Infer {
        /// Number of steps to generate
        #[arg(short, long, default_value_t = 100)]
        steps: usize,
        /// Generate PNG image instead of CLI chart
        #[arg(long)]
        png: Option<String>,
    },
}

fn main() {
    env_logger::init();
    type MyBackend = Cuda<f32, i32>;

    let args = Args::parse();
    let device = CudaDevice::default();

    match args.command {
        Commands::Train {
            autoregressive,
            gamma,
        } => {
            type MyAutodiffBackend = Autodiff<MyBackend>;
            let mode_str = if autoregressive {
                "Autoregressive"
            } else {
                "Teacher Forcing"
            };
            log::info!("Training with mode: {}, gamma: {}", mode_str, gamma);

            let mut config = TrainingConfig::new(RnnConfig::new(1024), SgdConfig::new());
            config.use_autoregressive = autoregressive;
            config.loss_decay_gamma = gamma;

            crate::train::train::<MyAutodiffBackend>(&args.artifact_dir, config, device.clone());
        }
        Commands::Infer { steps, png } => {
            log::debug!("Inference");
            let (pred, actual) =
                crate::infer::infer::<MyBackend>(&args.artifact_dir, device.clone(), steps);

            if let Some(filename) = png {
                if let Err(e) = crate::viz::plot_trig_data(&pred, &actual, &filename) {
                    log::error!("Error saving plot: {}", e);
                }
            } else {
                if let Err(e) = crate::cli_viz::show_chart(&pred, &actual, "Inference Result") {
                    log::error!("Error showing chart: {}", e);
                }
            }
        }
    }
}
