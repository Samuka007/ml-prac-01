use burn::{
    backend::{Autodiff, Cuda},
    optim::SgdConfig,
};

use crate::{rnn::RnnConfig, train::TrainingConfig};

mod data;
mod rnn;
mod train;

fn main() {
    type MyBackend = Cuda<f32, i32>;
    type MyAutodiffBackend = Autodiff<MyBackend>;

    let device = burn::backend::cuda::CudaDevice::default();
    let artifact_dir = "./bin";
    crate::train::train::<MyAutodiffBackend>(
        artifact_dir,
        TrainingConfig::new(RnnConfig::new(1024), SgdConfig::new()),
        device.clone(),
    );
}
