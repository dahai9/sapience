//! Chat view widget -- scrollable conversation display.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};

use crate::app::{App, AppState, ChatMessage, MessageRole};

/// Renders the main chat conversation area.
pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(" Chat ");

    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut lines: Vec<Line<'static>> = Vec::new();

    // Render all committed messages.
    for msg in &app.messages {
        let msg_lines = render_message(msg);
        lines.extend(msg_lines);
    }

    // Render streaming text (currently being assembled).
    if !app.current_streaming_text.is_empty() {
        lines.push(Line::from(vec![Span::styled(
            "Assistant: ",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )]));
        for line_text in app.current_streaming_text.lines() {
            lines.push(Line::from(Span::styled(
                line_text.to_string(),
                Style::default().fg(Color::White),
            )));
        }
        // Blinking cursor.
        if app.tick_count % 20 < 10 {
            lines.push(Line::from(Span::styled(
                "\u{2588}",
                Style::default().fg(Color::Green),
            )));
        }
    }

    // Show active tool call indicator.
    if matches!(app.state, AppState::Busy) && !app.current_streaming_text.is_empty() {
        // Already showing streaming text above.
    } else if matches!(app.state, AppState::Busy) {
        let spinner_char = ['\u{25b1}', '\u{25b2}', '\u{25b3}', '\u{25b0}']
            [usize::try_from(app.tick_count % 4).unwrap_or(0)];
        let tool_label = app.active_tool_name.as_deref().map_or_else(
            || "Thinking...".to_string(),
            |name| format!("Running {name}..."),
        );
        lines.push(Line::from(vec![
            Span::styled(
                format!("{spinner_char} "),
                Style::default().fg(Color::Yellow),
            ),
            Span::styled(
                tool_label,
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]));
    }

    // Show error message.
    if let Some(err) = &app.error_message {
        lines.push(Line::from(Span::styled(
            format!("Error: {err}"),
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        )));
    }

    // Scroll management: compute visible window.
    let visible_height = usize::from(inner.height);
    let total_lines = lines.len();

    let scroll = if app.auto_scroll {
        0usize
    } else {
        app.scroll_offset
            .min(total_lines.saturating_sub(visible_height))
    };

    let start = total_lines.saturating_sub(visible_height + scroll);
    let end = (start + visible_height).min(total_lines);
    let visible_lines = if start < total_lines {
        lines[start..end].to_vec()
    } else {
        Vec::new()
    };

    let paragraph = Paragraph::new(visible_lines).wrap(Wrap { trim: false });
    frame.render_widget(paragraph, inner);
}

fn render_message(msg: &ChatMessage) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    match &msg.role {
        MessageRole::User => {
            lines.push(Line::from(vec![
                Span::styled(
                    "You: ",
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(msg.content.clone(), Style::default().fg(Color::White)),
            ]));
            lines.push(Line::from(""));
        }
        MessageRole::Assistant => {
            lines.push(Line::from(Span::styled(
                "Assistant: ",
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )));
            let md_lines = super::markdown::render_markdown(&msg.content);
            lines.extend(md_lines);
            lines.push(Line::from(""));
        }
        MessageRole::ToolCall { name } => {
            lines.push(Line::from(vec![
                Span::styled(
                    format!("[tool: {name}] "),
                    Style::default().fg(Color::Yellow),
                ),
                Span::styled(
                    truncate_str(&msg.content, 120),
                    Style::default().fg(Color::DarkGray),
                ),
            ]));
        }
        MessageRole::ToolResult { name, success } => {
            let status_color = if *success { Color::Green } else { Color::Red };
            let status = if *success { "success" } else { "failed" };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("[{name}: {status}] "),
                    Style::default().fg(status_color),
                ),
                Span::styled(
                    truncate_str(&msg.content, 200),
                    Style::default().fg(Color::DarkGray),
                ),
            ]));
        }
    }

    lines
}

fn truncate_str(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len])
    }
}
