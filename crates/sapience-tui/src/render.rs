//! Top-level frame rendering.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout};

use crate::app::App;
use crate::widgets;

/// Draws the full TUI frame.
pub fn draw(frame: &mut Frame, app: &App) {
    let area = frame.area();
    let input_height = widgets::input_box::desired_height(app);

    let layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),            // status bar
            Constraint::Min(10),              // chat view
            Constraint::Length(input_height), // input box
        ])
        .split(area);

    widgets::status_bar::render(frame, app, layout[0]);
    widgets::chat_view::render(frame, app, layout[1]);
    widgets::input_box::render(frame, app, layout[2]);
}
