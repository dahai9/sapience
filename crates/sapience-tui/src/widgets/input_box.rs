//! Input box widget -- user prompt entry.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::widgets::{Block, Borders, Paragraph};
use unicode_width::UnicodeWidthStr;

use crate::app::{App, AppState};

/// Renders the user input area.
pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let is_busy = matches!(app.state, AppState::Busy);
    let border_style = if is_busy {
        Style::default().fg(Color::DarkGray)
    } else {
        Style::default().fg(Color::Cyan)
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(border_style)
        .title(" Input ");

    let hint = if app.input_buffer.is_empty() && !is_busy {
        "Type a prompt and press Enter..."
    } else if is_busy {
        "Processing... (Ctrl-C to interrupt)"
    } else {
        ""
    };

    let (text, style) = if app.input_buffer.is_empty() {
        (hint.to_string(), Style::default().fg(Color::DarkGray))
    } else {
        (app.input_buffer.clone(), Style::default())
    };

    let paragraph = Paragraph::new(text).style(style).block(block);
    frame.render_widget(paragraph, area);

    // Show cursor position when not busy.
    if !is_busy {
        let mut cursor_byte = app.input_cursor.min(app.input_buffer.len());
        while !app.input_buffer.is_char_boundary(cursor_byte) {
            cursor_byte -= 1;
        }
        let cursor_display_width = UnicodeWidthStr::width(&app.input_buffer[..cursor_byte]);
        let inner_width = area.width.saturating_sub(2);
        let cursor_col = u16::try_from(cursor_display_width)
            .unwrap_or(u16::MAX)
            .min(inner_width.saturating_sub(1));
        let cursor_x = area.x.saturating_add(1).saturating_add(cursor_col);
        let cursor_y = area.y + 1;
        if cursor_x < area.x + area.width.saturating_sub(1) {
            frame.set_cursor_position((cursor_x, cursor_y));
        }
    }
}
