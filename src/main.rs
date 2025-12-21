use burn::{
    backend::{Autodiff, Cuda, cuda::CudaDevice},
    optim::SgdConfig,
};
use clap::{Parser, Subcommand};
use env_logger::Env;

use crate::{rnn::RnnConfig, train::TrainingConfig};

mod data;
mod infer;
mod rnn;
mod train;
mod viz;
mod cli_viz;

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
    Train,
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
    env_logger::Builder::from_env(Env::default().default_filter_or("debug")).init();
    type MyBackend = Cuda<f32, i32>;

    let args = Args::parse();
    let device = CudaDevice::default();
    log::debug!("args: {:?}", args);

    match args.command {
        Commands::Train => {
            type MyAutodiffBackend = Autodiff<MyBackend>;
            log::debug!("Training");
            crate::train::train::<MyAutodiffBackend>(
                &args.artifact_dir,
                TrainingConfig::new(RnnConfig::new(1024), SgdConfig::new()),
                device.clone(),
            );
        }
        Commands::Infer { steps, png } => {
            log::debug!("Inference");
            let (pred, actual) = crate::infer::infer::<MyBackend>(&args.artifact_dir, device.clone(), steps);
            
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
