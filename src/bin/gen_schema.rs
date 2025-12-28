use ml_prac_01::config::ProjectConfig;
use schemars::schema_for;

fn main() {
    let schema = schema_for!(ProjectConfig);
    println!("{}", serde_json::to_string_pretty(&schema).unwrap());
}
