//! Status bar widget -- model info, state, hints.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::app::{App, AppState};

const SPINNER: &[char] = &['|', '/', '-', '\\'];

/// Renders the status bar at the top of the screen.
pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let spinner = if matches!(app.state, AppState::Busy) {
        SPINNER[usize::try_from(app.tick_count % 4).unwrap_or(0)]
    } else {
        ' '
    };

    let state_label = match &app.state {
        AppState::Idle => "Idle",
        AppState::Busy => {
            if app.active_tool_name.is_some() {
                "Tool"
            } else {
                "Thinking"
            }
        }
    };

    let tool_info = match &app.state {
        AppState::Busy if app.active_tool_name.is_some() => {
            format!(" [{}]", app.active_tool_name.as_deref().unwrap_or(""))
        }
        _ => String::new(),
    };

    let self_update_info = if matches!(app.self_update.phase, crate::app::SelfUpdatePhase::Idle) {
        String::new()
    } else {
        format!(" | self-update {}", app.self_update.phase.label())
    };

    let left = format!(" sapience {spinner} {state_label}{tool_info}{self_update_info} ");

    let turn_count = app
        .messages
        .iter()
        .filter(|m| matches!(m.role, crate::app::MessageRole::User))
        .count();
    let right = format!(" turn {turn_count} | /help | Up/Down history | Ctrl-D quit ");

    let gap_width = area
        .width
        .saturating_sub(u16::try_from(left.len()).unwrap_or(0))
        .saturating_sub(u16::try_from(right.len()).unwrap_or(0));

    let line = Line::from(vec![
        Span::styled(
            left,
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            " ".repeat(usize::from(gap_width)),
            Style::default().bg(Color::Cyan),
        ),
        Span::styled(right, Style::default().fg(Color::Black).bg(Color::Cyan)),
    ]);

    let paragraph = Paragraph::new(line);
    frame.render_widget(paragraph, area);
}
