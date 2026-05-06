//! Lightweight markdown renderer for ratatui.
//!
//! Handles fenced code blocks, headers, bold text, and inline code.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// Renders markdown text into styled `Line`s for ratatui.
pub fn render_markdown(text: &str) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut in_code_block = false;

    for raw_line in text.lines() {
        if raw_line.starts_with("```") {
            if in_code_block {
                // End of code block.
                in_code_block = false;
                lines.push(Line::from(Span::styled(
                    "\u{2500}".repeat(40),
                    Style::default().fg(Color::DarkGray),
                )));
            } else {
                // Start of code block.
                in_code_block = true;
                let lang = raw_line
                    .strip_prefix("```")
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let label = if lang.is_empty() {
                    String::new()
                } else {
                    format!(" {lang} ")
                };
                lines.push(Line::from(Span::styled(
                    format!("\u{2500}{label}\u{2500}"),
                    Style::default().fg(Color::DarkGray),
                )));
            }
            continue;
        }

        if in_code_block {
            // Code block content: dim background, no markdown parsing.
            lines.push(Line::from(Span::styled(
                raw_line.to_string(),
                Style::default().fg(Color::LightGreen).bg(Color::Black),
            )));
            continue;
        }

        // Regular markdown line.
        lines.push(render_inline(raw_line));
    }

    // If code block wasn't closed, end it gracefully.
    if in_code_block {
        lines.push(Line::from(Span::styled(
            "\u{2500}".repeat(40),
            Style::default().fg(Color::DarkGray),
        )));
    }

    lines
}

fn render_inline(text: &str) -> Line<'static> {
    let mut spans = Vec::new();
    let mut buf = String::new();
    let mut chars = text.chars().peekable();

    // Check for headers.
    if let Some(rest) = text.strip_prefix("#### ") {
        return Line::from(Span::styled(
            rest.to_string(),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(rest) = text.strip_prefix("### ") {
        return Line::from(Span::styled(
            rest.to_string(),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(rest) = text.strip_prefix("## ") {
        return Line::from(Span::styled(
            format!("## {rest}"),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(rest) = text.strip_prefix("# ") {
        return Line::from(Span::styled(
            format!("# {rest}"),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ));
    }

    while let Some(ch) = chars.next() {
        match ch {
            '`' => {
                // Inline code.
                if !buf.is_empty() {
                    spans.push(Span::styled(std::mem::take(&mut buf), Style::default()));
                }
                let mut code = String::new();
                for code_ch in chars.by_ref() {
                    if code_ch == '`' {
                        break;
                    }
                    code.push(code_ch);
                }
                spans.push(Span::styled(
                    code,
                    Style::default().fg(Color::LightGreen).bg(Color::Black),
                ));
            }
            '*' if chars.peek() == Some(&'*') => {
                // Bold **text**.
                chars.next(); // consume second *
                if !buf.is_empty() {
                    spans.push(Span::styled(std::mem::take(&mut buf), Style::default()));
                }
                let mut bold = String::new();
                loop {
                    match chars.next() {
                        Some('*') if chars.peek() == Some(&'*') => {
                            chars.next();
                            break;
                        }
                        Some(c) => bold.push(c),
                        None => break,
                    }
                }
                spans.push(Span::styled(
                    bold,
                    Style::default().add_modifier(Modifier::BOLD),
                ));
            }
            _ => {
                buf.push(ch);
            }
        }
    }

    if !buf.is_empty() {
        spans.push(Span::styled(buf, Style::default()));
    }

    if spans.is_empty() {
        Line::from("")
    } else {
        Line::from(spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text() {
        let lines = render_markdown("hello world");
        assert_eq!(lines.len(), 1);
    }

    #[test]
    fn header_h1() {
        let lines = render_markdown("# Title");
        assert_eq!(lines.len(), 1);
        let spans = &lines[0].spans;
        assert!(spans[0].content.contains("Title"));
    }

    #[test]
    fn fenced_code_block() {
        let md = "before\n```rust\nfn main() {}\n```\nafter";
        let lines = render_markdown(md);
        // before, separator, code, separator, after
        assert_eq!(lines.len(), 5);
    }

    #[test]
    fn inline_code() {
        let lines = render_markdown("use `foo` here");
        assert_eq!(lines.len(), 1);
        let spans = &lines[0].spans;
        assert_eq!(spans.len(), 3);
    }

    #[test]
    fn bold_text() {
        let lines = render_markdown("this is **bold** text");
        assert_eq!(lines.len(), 1);
        let spans = &lines[0].spans;
        assert_eq!(spans.len(), 3);
    }
}
