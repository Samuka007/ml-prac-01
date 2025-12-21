use plotters::prelude::*;

pub fn plot_trig_data(pred: &[f32], actual: &[f32], filename: &str) -> Result<(), Box<dyn std::error::Error>> {
    let root = BitMapBackend::new(filename, (640, 480)).into_drawing_area();
    root.fill(&WHITE)?;

    let all_data = [pred, actual].concat();
    let min_val = *all_data
        .iter()
        .min_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or(&-1.0);
    let max_val = *all_data
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or(&1.0);

    // Add some padding to Y axis
    let y_padding = (max_val - min_val) * 0.1;
    let y_min = min_val - y_padding;
    let y_max = max_val + y_padding;
    let max_len = pred.len().max(actual.len());

    let mut chart = ChartBuilder::on(&root)
        .margin(5)
        .build_cartesian_2d(0..max_len, y_min..y_max)?;

    chart.configure_mesh().draw()?;

    // Plot predicted data (Red)
    chart.draw_series(LineSeries::new(
        pred.iter().enumerate().map(|(x, y)| (x, *y)),
        &RED,
    ))?;

    // Plot actual data (Blue)
    chart.draw_series(LineSeries::new(
        actual.iter().enumerate().map(|(x, y)| (x, *y)),
        &BLUE,
    ))?;

    root.present()?;

    println!("Plot saved to {}", filename);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::TrigDataGenerator;

    #[test]
    fn test_plot_trig_data() {
        let generator = TrigDataGenerator::new(100, Some(0.0));
        let pred: Vec<f32> = generator.take(200).collect();
        let actual = pred.clone(); // For testing, just use same data

        let filename = "test_trig_plot.png";
        let res = plot_trig_data(&pred, &actual, filename);

        assert!(res.is_ok());
        assert!(std::path::Path::new(filename).exists());

        // Clean up
        std::fs::remove_file(filename).ok();
    }
}
