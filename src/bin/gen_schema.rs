use ml_prac_01::config::TrainingConfig;
use schemars::schema_for;

fn main() {
    let schema = schema_for!(TrainingConfig);
    println!("{}", serde_json::to_string_pretty(&schema).unwrap());
}
