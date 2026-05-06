//! Input box widget -- user prompt entry.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::widgets::{Block, Borders, Paragraph};
use unicode_width::UnicodeWidthStr;

use crate::app::{App, AppState};

const MIN_INPUT_HEIGHT: u16 = 3;
const MAX_INPUT_HEIGHT: u16 = 8;

/// Returns the preferred input box height for the current buffer.
pub fn desired_height(app: &App) -> u16 {
    input_line_count(&app.input_buffer)
        .saturating_add(2)
        .clamp(MIN_INPUT_HEIGHT, MAX_INPUT_HEIGHT)
}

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
        "Type a prompt. Enter sends, Alt-Enter adds a line..."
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

    let scroll_top = input_scroll_top(app, area);
    let paragraph = Paragraph::new(text)
        .style(style)
        .block(block)
        .scroll((scroll_top, 0));
    frame.render_widget(paragraph, area);

    // Show cursor position when not busy.
    if !is_busy
        && let Some((cursor_col, cursor_row)) = cursor_display_position(app, area, scroll_top)
    {
        let cursor_x = area.x.saturating_add(1).saturating_add(cursor_col);
        let cursor_y = area.y.saturating_add(1).saturating_add(cursor_row);
        if cursor_x < area.x + area.width.saturating_sub(1)
            && cursor_y < area.y + area.height.saturating_sub(1)
        {
            frame.set_cursor_position((cursor_x, cursor_y));
        }
    }
}

fn input_line_count(buffer: &str) -> u16 {
    u16::try_from(buffer.split('\n').count()).unwrap_or(u16::MAX)
}

fn input_scroll_top(app: &App, area: Rect) -> u16 {
    let inner_height = area.height.saturating_sub(2).max(1);
    let cursor_line = cursor_line_and_col_prefix(app).0;
    cursor_line.saturating_sub(inner_height.saturating_sub(1))
}

fn cursor_display_position(app: &App, area: Rect, scroll_top: u16) -> Option<(u16, u16)> {
    let inner_width = area.width.saturating_sub(2);
    let inner_height = area.height.saturating_sub(2);
    if inner_width == 0 || inner_height == 0 {
        return None;
    }

    let (cursor_line, line_prefix) = cursor_line_and_col_prefix(app);
    let cursor_row = cursor_line.saturating_sub(scroll_top);
    if cursor_row >= inner_height {
        return None;
    }

    let cursor_col = u16::try_from(UnicodeWidthStr::width(line_prefix))
        .unwrap_or(u16::MAX)
        .min(inner_width.saturating_sub(1));
    Some((cursor_col, cursor_row))
}

fn cursor_line_and_col_prefix(app: &App) -> (u16, &str) {
    let mut cursor_byte = app.input_cursor.min(app.input_buffer.len());
    while !app.input_buffer.is_char_boundary(cursor_byte) {
        cursor_byte -= 1;
    }
    let before_cursor = &app.input_buffer[..cursor_byte];
    let cursor_line = u16::try_from(before_cursor.bytes().filter(|byte| *byte == b'\n').count())
        .unwrap_or(u16::MAX);
    let line_prefix = before_cursor.rsplit('\n').next().unwrap_or("");
    (cursor_line, line_prefix)
}

#[cfg(test)]
mod tests {
    use ratatui::layout::Rect;
    use tokio::sync::mpsc;

    use super::{cursor_display_position, desired_height, input_scroll_top};
    use crate::app::App;

    #[test]
    fn desired_height_grows_with_multiline_input() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        assert_eq!(desired_height(&app), 3);

        app.input_buffer = "one\ntwo\nthree".to_owned();
        assert_eq!(desired_height(&app), 5);

        app.input_buffer = "1\n2\n3\n4\n5\n6\n7\n8\n9".to_owned();
        assert_eq!(desired_height(&app), 8);
    }

    #[test]
    fn cursor_position_uses_current_line_display_width() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        app.input_buffer = "hello\n你好".to_owned();
        app.input_cursor = app.input_buffer.len();
        let area = Rect::new(0, 0, 20, 5);

        assert_eq!(cursor_display_position(&app, area, 0), Some((4, 1)));
    }

    #[test]
    fn input_scroll_keeps_cursor_line_visible() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        app.input_buffer = "1\n2\n3\n4\n5".to_owned();
        app.input_cursor = app.input_buffer.len();
        let area = Rect::new(0, 0, 20, 4);

        assert_eq!(input_scroll_top(&app, area), 3);
        assert_eq!(cursor_display_position(&app, area, 3), Some((1, 1)));
    }
}
