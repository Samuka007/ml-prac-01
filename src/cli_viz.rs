use crossterm::{
    event::{self, KeyCode, KeyEventKind},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    prelude::*,
    widgets::{Axis, Block, Borders, Chart, Dataset, GraphType},
};
use std::io::{self, Stdout};

pub fn show_chart(pred: &[f32], actual: &[f32], title: &str) -> io::Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = run_app(&mut terminal, pred, actual, title);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    if let Err(err) = res {
        println!("{:?}", err)
    }

    Ok(())
}

fn run_app(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    pred: &[f32],
    actual: &[f32],
    title: &str,
) -> io::Result<()> {
    loop {
        terminal.draw(|f| ui(f, pred, actual, title))?;

        if let event::Event::Key(key) = event::read()? {
            if key.kind == KeyEventKind::Press {
                if let KeyCode::Char('q') | KeyCode::Esc = key.code {
                    return Ok(());
                }
            }
        }
    }
}

fn ui(f: &mut Frame, pred: &[f32], actual: &[f32], title: &str) {
    let size = f.area();

    // Convert data to (f64, f64) for ratatui
    let pred_data: Vec<(f64, f64)> = pred
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64, v as f64))
        .collect();

    let actual_data: Vec<(f64, f64)> = actual
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64, v as f64))
        .collect();

    let all_data = [pred, actual].concat();
    let min_y = all_data.iter().fold(f32::INFINITY, |a, &b| a.min(b)) as f64;
    let max_y = all_data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let padding = (max_y - min_y) * 0.1;
    let y_bounds = [min_y - padding, max_y + padding];
    let x_bounds = [0.0, pred.len().max(actual.len()) as f64];

    let datasets = vec![
        Dataset::default()
            .name("Predicted")
            .marker(symbols::Marker::Braille)
            .graph_type(GraphType::Line)
            .style(Style::default().fg(Color::Cyan))
            .data(&pred_data),
        Dataset::default()
            .name("Actual")
            .marker(symbols::Marker::Braille)
            .graph_type(GraphType::Line)
            .style(Style::default().fg(Color::Red))
            .data(&actual_data),
    ];

    let chart = Chart::new(datasets)
        .block(Block::default().title(title).borders(Borders::ALL))
        .x_axis(
            Axis::default()
                .title("Step")
                .style(Style::default().fg(Color::Gray))
                .bounds(x_bounds)
                .labels(vec![
                    Span::styled("0", Style::default().add_modifier(Modifier::BOLD)),
                    Span::styled(
                        format!("{}", x_bounds[1]),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                ]),
        )
        .y_axis(
            Axis::default()
                .title("Value")
                .style(Style::default().fg(Color::Gray))
                .bounds(y_bounds)
                .labels(vec![
                    Span::styled(
                        format!("{:.1}", y_bounds[0]),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{:.1}", y_bounds[1]),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                ]),
        );

    f.render_widget(chart, size);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};

    #[test]
    fn test_ui_rendering() {
        let backend = TestBackend::new(40, 10);
        let mut terminal = Terminal::new(backend).unwrap();

        let pred = vec![0.0, 1.0, 0.5, -0.5, 0.0];
        let actual = vec![0.0, 0.9, 0.6, -0.4, 0.1];

        terminal
            .draw(|f| {
                ui(f, &pred, &actual, "Test Chart");
            })
            .unwrap();

        let buffer = terminal.backend().buffer();

        // Basic assertions to ensure content is drawn
        // Check for title
        let title_found = (0..40).any(|x| {
            (0..10).any(|y| {
                let cell = &buffer[(x, y)];
                cell.symbol() == "T" // Start of "Test Chart"
            })
        });
        assert!(title_found, "Title 'Test Chart' should be rendered");

        // Check for axis labels (0 and 5 for x-axis)
        let axis_found = (0..40).any(|x| {
            (0..10).any(|y| {
                let cell = &buffer[(x, y)];
                cell.symbol() == "5" // End of x-axis
            })
        });
        assert!(axis_found, "X-axis label '5' should be rendered");

        // Print the buffer to console for visual inspection
        println!("Buffer content for test_ui_rendering:");
        print_buffer(&buffer);
    }

    #[test]
    fn test_ui_empty_data() {
        let backend = TestBackend::new(40, 10);
        let mut terminal = Terminal::new(backend).unwrap();
        let pred: Vec<f32> = vec![];
        let actual: Vec<f32> = vec![];

        // Should not panic
        let res = terminal.draw(|f| {
            ui(f, &pred, &actual, "Empty");
        });

        assert!(res.is_ok());
    }

    #[test]
    fn test_ui_single_point() {
        let backend = TestBackend::new(40, 10);
        let mut terminal = Terminal::new(backend).unwrap();
        let pred = vec![1.0];
        let actual = vec![0.9];

        // Should not panic and render reasonable bounds
        let res = terminal.draw(|f| {
            ui(f, &pred, &actual, "Single");
        });

        assert!(res.is_ok());
    }

    /// Helper to print the buffer for visual inspection in tests
    fn print_buffer(buffer: &Buffer) {
        for y in 0..buffer.area.height {
            for x in 0..buffer.area.width {
                let cell = &buffer[(x, y)];
                print!("{}", cell.symbol());
            }
            println!();
        }
    }
}
