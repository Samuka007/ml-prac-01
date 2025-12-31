use burn::{
    prelude::*,
    tensor::backend::AutodiffBackend,
};
use crate::{
    config::TrainingConfig,
    train::{CurriculumStage, TrainingMode},
};

/// Train a model using curriculum learning by running multiple training phases
pub fn train_curriculum<B: AutodiffBackend>(
    artifact_dir: &str,
    base_config: TrainingConfig,
    stages: Vec<CurriculumStage>,
    device: B::Device,
) {
    log::info!("=== Starting Curriculum Learning ===");
    log::info!("Total stages: {}", stages.len());

    let mut pretrained_path: Option<String> = None;

    for (stage_idx, stage) in stages.iter().enumerate() {
        log::info!("");
        log::info!("=== Curriculum Stage {} ===", stage_idx + 1);
        log::info!("  k_steps: {}", stage.k_steps);
        log::info!("  teacher_forcing_ratio: {}", stage.teacher_forcing_ratio);
        log::info!("  start_epoch: {}", stage.start_epoch);

        // Create config for this stage
        let mut stage_config = base_config.clone();

        // Update k_steps
        stage_config.hyperparameters.k_steps = stage.k_steps;

        // Update training mode to scheduled sampling with current ratio
        stage_config.training = TrainingMode::ScheduledSampling {
            loss_decay_gamma: match &base_config.training {
                TrainingMode::CurriculumLearning { loss_decay_gamma, .. } => *loss_decay_gamma,
                _ => 1.0,
            },
            teacher_forcing_ratio: stage.teacher_forcing_ratio,
        };

        // Calculate epochs for this stage
        let next_stage_start = stages
            .get(stage_idx + 1)
            .map(|s| s.start_epoch)
            .unwrap_or(stage.start_epoch + base_config.hyperparameters.epochs);

        let stage_epochs = next_stage_start - stage.start_epoch;
        stage_config.hyperparameters.epochs = stage_epochs;

        log::info!("  epochs: {}", stage_epochs);

        // Create stage-specific artifact directory
        let stage_artifact_dir = if stage_idx == stages.len() - 1 {
            // Last stage uses the main artifact dir
            artifact_dir.to_string()
        } else {
            format!("{}_stage{}", artifact_dir, stage_idx + 1)
        };

        // Train this stage
        crate::train::train::<B>(
            &stage_artifact_dir,
            stage_config,
            device.clone(),
            pretrained_path.clone(),
        );

        // For next stage, use this stage's model as pretrained
        if stage_idx < stages.len() - 1 {
            pretrained_path = Some(stage_artifact_dir.clone());
            log::info!("  Next stage will load model from: {}/model", stage_artifact_dir);
        }
    }

    log::info!("");
    log::info!("=== Curriculum Learning Complete ===");
}
