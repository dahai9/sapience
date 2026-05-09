//! Chat view widget -- scrollable conversation display.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};

use crate::app::{App, AppState, ChatMessage, MessageRole};

const COMMAND_OUTPUT_MAX_LINES: usize = 6;
const COMMAND_OUTPUT_MAX_CHARS: usize = 160;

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
        let tool_label = active_tool_label(app);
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

    // Show status messages.
    if let Some(notice) = &app.notice_message {
        lines.extend(render_notice_lines(notice));
    }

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

fn active_tool_label(app: &App) -> String {
    app.active_tool_name.as_deref().map_or_else(
        || "Thinking...".to_owned(),
        |name| {
            let elapsed = app
                .active_tool_elapsed()
                .map(|elapsed| {
                    format_elapsed_ms(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
                })
                .map_or_else(String::new, |elapsed| format!(" ({elapsed})"));
            format!("Running {name}{elapsed}...")
        },
    )
}

fn render_notice_lines(notice: &str) -> Vec<Line<'static>> {
    notice
        .lines()
        .map(|line| {
            Line::from(Span::styled(
                line.to_owned(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ))
        })
        .collect()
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
        MessageRole::ToolCall { name } => lines.extend(render_tool_call_message(name, msg)),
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

fn render_tool_call_message(name: &str, msg: &ChatMessage) -> Vec<Line<'static>> {
    if name == "exec_command" {
        return render_exec_command_message(msg);
    }

    render_generic_tool_message(name, msg)
}

fn render_generic_tool_message(name: &str, msg: &ChatMessage) -> Vec<Line<'static>> {
    let result = msg.tool_result.as_ref();
    let success = result.map(|result| result.success);
    let bullet_style = match success {
        Some(true) => Style::default()
            .fg(Color::Green)
            .add_modifier(Modifier::BOLD),
        Some(false) => Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        None => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
    };
    let verb = match success {
        Some(true) => "Finished",
        Some(false) => "Failed",
        None => "Running",
    };
    let summary = msg
        .tool_input
        .as_ref()
        .map_or_else(String::new, |input| summarize_tool_input(name, input));

    let mut header = Line::from(vec![
        Span::styled("\u{2022}", bullet_style),
        Span::from(" "),
        Span::styled(verb, Style::default().add_modifier(Modifier::BOLD)),
        Span::from(" "),
        Span::styled(name.to_owned(), Style::default().fg(Color::Yellow)),
    ]);

    if !summary.is_empty() {
        header.push_span(Span::from(" "));
        header.push_span(Span::styled(summary, Style::default().fg(Color::Cyan)));
    }

    if let Some(result) = result
        && let Some(elapsed) = result
            .metadata
            .get("elapsed_ms")
            .and_then(serde_json::Value::as_u64)
            .map(format_elapsed_ms)
    {
        header.push_span(Span::styled(
            format!(" after {elapsed}"),
            Style::default().fg(Color::DarkGray),
        ));
    }

    let mut lines = vec![header];
    if let Some(result) = result {
        lines.extend(render_command_output(&result.output_text));
    }
    lines
}

fn summarize_tool_input(name: &str, input: &serde_json::Value) -> String {
    match name {
        "list_files" => summarize_list_files_input(input),
        "read_file" | "open" => json_string_field(input, "path").unwrap_or_default(),
        "search_text" => summarize_search_input(input, "query", "path"),
        "find_file" => summarize_find_file_input(input),
        "search_file" => summarize_search_input(input, "search_term", "file"),
        "search_dir" => summarize_search_input(input, "search_term", "dir"),
        "goto" => json_usize_field(input, "line_number")
            .map(|line| format!("line {line}"))
            .unwrap_or_default(),
        "scroll_down" | "scroll_up" => String::new(),
        "edit" => summarize_edit_input(input),
        "apply_patch" => "patch".to_owned(),
        "write_stdin" => json_string_field(input, "session_id")
            .map(|session_id| format!("session {session_id}"))
            .unwrap_or_default(),
        _ => truncate_str(&compact_json(input), 120),
    }
}

fn summarize_list_files_input(input: &serde_json::Value) -> String {
    let path = json_string_field(input, "path").unwrap_or_else(|| ".".to_owned());
    let recursive = input
        .get("recursive")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    if recursive {
        format!("{path} recursively")
    } else {
        path
    }
}

fn summarize_find_file_input(input: &serde_json::Value) -> String {
    let file_name = json_string_field(input, "file_name").unwrap_or_default();
    let Some(dir) = json_string_field(input, "dir").filter(|dir| !dir.is_empty()) else {
        return file_name;
    };
    format!("{file_name} in {dir}")
}

fn summarize_search_input(input: &serde_json::Value, needle_key: &str, scope_key: &str) -> String {
    let needle = json_string_field(input, needle_key).unwrap_or_default();
    let scope = json_string_field(input, scope_key).unwrap_or_else(|| ".".to_owned());
    if needle.is_empty() {
        scope
    } else {
        format!("\"{needle}\" in {scope}")
    }
}

fn summarize_edit_input(input: &serde_json::Value) -> String {
    let path = json_string_field(input, "path").unwrap_or_else(|| "current file".to_owned());
    let start = json_usize_field(input, "start_line");
    let end = json_usize_field(input, "end_line");
    match (start, end) {
        (Some(start), Some(end)) => format!("{path} lines {start}-{end}"),
        _ => path,
    }
}

fn json_string_field(input: &serde_json::Value, key: &str) -> Option<String> {
    input
        .get(key)
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn json_usize_field(input: &serde_json::Value, key: &str) -> Option<usize> {
    input
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn compact_json(input: &serde_json::Value) -> String {
    serde_json::to_string(input).unwrap_or_default()
}

fn render_exec_command_message(msg: &ChatMessage) -> Vec<Line<'static>> {
    let command = msg
        .tool_input
        .as_ref()
        .and_then(extract_command)
        .unwrap_or_else(|| "<missing command>".to_owned());
    let result = msg.tool_result.as_ref();
    let success = result.map(|result| result.success);
    let bullet_style = match success {
        Some(true) => Style::default()
            .fg(Color::Green)
            .add_modifier(Modifier::BOLD),
        Some(false) => Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        None => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
    };
    let verb = match success {
        Some(true) => "Ran",
        Some(false) => "Failed",
        None => "Running",
    };

    let mut header = Line::from(vec![
        Span::styled("\u{2022}", bullet_style),
        Span::from(" "),
        Span::styled(verb, Style::default().add_modifier(Modifier::BOLD)),
        Span::from(" "),
        Span::styled(command, Style::default().fg(Color::Cyan)),
    ]);

    if let Some(result) = result {
        if let Some(exit_code) = result
            .metadata
            .get("exit_code")
            .and_then(serde_json::Value::as_i64)
            && exit_code != 0
        {
            header.push_span(Span::styled(
                format!(" (exit {exit_code})"),
                Style::default().fg(Color::Red),
            ));
        }
        if result
            .metadata
            .get("timed_out")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            header.push_span(Span::styled(
                " (timed out)",
                Style::default().fg(Color::Red),
            ));
        }
        if let Some(elapsed) = result
            .metadata
            .get("elapsed_ms")
            .and_then(serde_json::Value::as_u64)
            .map(format_elapsed_ms)
        {
            header.push_span(Span::styled(
                format!(" after {elapsed}"),
                Style::default().fg(Color::DarkGray),
            ));
        }
        if let Some(workdir) = result
            .metadata
            .get("workdir")
            .and_then(serde_json::Value::as_str)
            .filter(|workdir| *workdir != ".")
        {
            header.push_span(Span::styled(
                format!(" in {workdir}"),
                Style::default().fg(Color::DarkGray),
            ));
        }
    }

    let mut lines = vec![header];
    if let Some(result) = result {
        lines.extend(render_command_output(&result.output_text));
    }
    lines
}

fn format_elapsed_ms(elapsed_ms: u64) -> String {
    if elapsed_ms < 1_000 {
        return format!("{elapsed_ms}ms");
    }

    if elapsed_ms < 10_000 {
        format!("{}.{}s", elapsed_ms / 1_000, (elapsed_ms % 1_000) / 100)
    } else {
        format!("{}s", elapsed_ms / 1_000)
    }
}

fn extract_command(input: &serde_json::Value) -> Option<String> {
    input
        .get("cmd")
        .or_else(|| input.get("command"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|command| !command.is_empty())
        .map(str::to_owned)
}

fn render_command_output(output: &str) -> Vec<Line<'static>> {
    if output.trim().is_empty() {
        return vec![Line::from(vec![
            Span::styled("  \u{2514} ", Style::default().fg(Color::DarkGray)),
            Span::styled("(no output)", Style::default().fg(Color::DarkGray)),
        ])];
    }

    let raw_lines = output.lines().collect::<Vec<_>>();
    let selected = select_output_lines(&raw_lines, COMMAND_OUTPUT_MAX_LINES);
    let mut lines = Vec::new();
    for (index, item) in selected.iter().enumerate() {
        let prefix = if index == 0 { "  \u{2514} " } else { "    " };
        match item {
            OutputPreviewLine::Text(text) => lines.push(Line::from(vec![
                Span::styled(prefix, Style::default().fg(Color::DarkGray)),
                Span::styled(
                    truncate_str(text, COMMAND_OUTPUT_MAX_CHARS),
                    Style::default().fg(Color::DarkGray),
                ),
            ])),
            OutputPreviewLine::Omitted(count) => lines.push(Line::from(vec![
                Span::styled(prefix, Style::default().fg(Color::DarkGray)),
                Span::styled(
                    format!("\u{2026} +{count} lines"),
                    Style::default().fg(Color::DarkGray),
                ),
            ])),
        }
    }
    lines
}

#[derive(Debug, Eq, PartialEq)]
enum OutputPreviewLine<'a> {
    Text(&'a str),
    Omitted(usize),
}

fn select_output_lines<'a>(lines: &[&'a str], max_lines: usize) -> Vec<OutputPreviewLine<'a>> {
    if lines.len() <= max_lines {
        return lines
            .iter()
            .map(|line| OutputPreviewLine::Text(line))
            .collect();
    }

    let head = max_lines / 2;
    let tail = max_lines.saturating_sub(head + 1);
    let omitted = lines.len().saturating_sub(head + tail);
    let mut selected = lines[..head]
        .iter()
        .map(|line| OutputPreviewLine::Text(line))
        .collect::<Vec<_>>();
    selected.push(OutputPreviewLine::Omitted(omitted));
    selected.extend(
        lines[lines.len().saturating_sub(tail)..]
            .iter()
            .map(|line| OutputPreviewLine::Text(line)),
    );
    selected
}

fn truncate_str(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else {
        format!("{}...", s.chars().take(max_len).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use sapience_protocol::{ToolCallId, ToolCallResult};

    use super::{
        OutputPreviewLine, active_tool_label, format_elapsed_ms, render_message,
        render_notice_lines, select_output_lines,
    };
    use crate::app::{App, ChatMessage, MessageRole, ToolCallEntry};

    fn line_text(line: &ratatui::text::Line<'static>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>()
    }

    fn exec_message(input: serde_json::Value, result: Option<ToolCallResult>) -> ChatMessage {
        ChatMessage {
            role: MessageRole::ToolCall {
                name: "exec_command".to_owned(),
            },
            content: serde_json::to_string_pretty(&input).expect("input should serialize"),
            timestamp: Instant::now(),
            tool_call_id: Some("call-1".to_owned()),
            tool_input: Some(input),
            tool_result: result,
        }
    }

    fn tool_message(
        name: &str,
        input: serde_json::Value,
        result: Option<ToolCallResult>,
    ) -> ChatMessage {
        ChatMessage {
            role: MessageRole::ToolCall {
                name: name.to_owned(),
            },
            content: serde_json::to_string_pretty(&input).expect("input should serialize"),
            timestamp: Instant::now(),
            tool_call_id: Some("call-1".to_owned()),
            tool_input: Some(input),
            tool_result: result,
        }
    }

    #[test]
    fn exec_command_call_renders_running_command_header() {
        let rendered = render_message(&exec_message(
            serde_json::json!({ "cmd": "cargo test" }),
            None,
        ));

        assert_eq!(line_text(&rendered[0]), "\u{2022} Running cargo test");
    }

    #[test]
    fn exec_command_result_renders_command_status_and_output() {
        let rendered = render_message(&exec_message(
            serde_json::json!({ "cmd": "cargo test" }),
            Some(ToolCallResult {
                tool_call_id: ToolCallId("call-1".to_owned()),
                tool_name: "exec_command".to_owned(),
                success: true,
                output_text: "running 1 test\nok\n".to_owned(),
                metadata: serde_json::json!({
                    "exit_code": 0,
                    "workdir": ".",
                }),
            }),
        ));
        let rendered = rendered.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "\u{2022} Ran cargo test");
        assert_eq!(rendered[1], "  \u{2514} running 1 test");
        assert_eq!(rendered[2], "    ok");
    }

    #[test]
    fn exec_command_failure_renders_exit_code() {
        let rendered = render_message(&exec_message(
            serde_json::json!({ "cmd": "cargo test" }),
            Some(ToolCallResult {
                tool_call_id: ToolCallId("call-1".to_owned()),
                tool_name: "exec_command".to_owned(),
                success: false,
                output_text: "error\n".to_owned(),
                metadata: serde_json::json!({
                    "exit_code": 101,
                    "workdir": "crates/sapience-tui",
                }),
            }),
        ));

        assert_eq!(
            line_text(&rendered[0]),
            "\u{2022} Failed cargo test (exit 101) in crates/sapience-tui"
        );
    }

    #[test]
    fn exec_command_result_renders_elapsed_duration() {
        let rendered = render_message(&exec_message(
            serde_json::json!({ "cmd": "cargo test" }),
            Some(ToolCallResult {
                tool_call_id: ToolCallId("call-1".to_owned()),
                tool_name: "exec_command".to_owned(),
                success: true,
                output_text: "ok\n".to_owned(),
                metadata: serde_json::json!({
                    "elapsed_ms": 1_234,
                }),
            }),
        ));

        assert_eq!(
            line_text(&rendered[0]),
            "\u{2022} Ran cargo test after 1.2s"
        );
    }

    #[test]
    fn generic_tool_result_renders_structured_summary_and_output() {
        let rendered = render_message(&tool_message(
            "list_files",
            serde_json::json!({
                "path": "crates/sapience-runtime/src",
                "recursive": true,
            }),
            Some(ToolCallResult {
                tool_call_id: ToolCallId("call-1".to_owned()),
                tool_name: "list_files".to_owned(),
                success: true,
                output_text:
                    "crates/sapience-runtime/src/context.rs\ncrates/sapience-runtime/src/lib.rs\n"
                        .to_owned(),
                metadata: serde_json::json!({
                    "elapsed_ms": 1_234,
                }),
            }),
        ));
        let rendered = rendered.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered[0],
            "\u{2022} Finished list_files crates/sapience-runtime/src recursively after 1.2s"
        );
        assert_eq!(
            rendered[1],
            "  \u{2514} crates/sapience-runtime/src/context.rs"
        );
        assert_eq!(rendered[2], "    crates/sapience-runtime/src/lib.rs");
    }

    #[test]
    fn generic_tool_call_renders_running_summary_without_raw_json() {
        let rendered = render_message(&tool_message(
            "open",
            serde_json::json!({ "path": "crates/sapience-protocol/src/lib.rs" }),
            None,
        ));

        assert_eq!(
            line_text(&rendered[0]),
            "\u{2022} Running open crates/sapience-protocol/src/lib.rs"
        );
    }

    #[test]
    fn elapsed_duration_formats_short_and_long_values() {
        assert_eq!(format_elapsed_ms(42), "42ms");
        assert_eq!(format_elapsed_ms(1_234), "1.2s");
        assert_eq!(format_elapsed_ms(12_345), "12s");
    }

    #[test]
    fn active_tool_label_includes_running_duration() {
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let mut app = App::new(tx);
        app.active_tool_name = Some("exec_command".to_owned());
        app.active_tool_calls.push(ToolCallEntry {
            name: "exec_command".to_owned(),
            call_id: "call-1".to_owned(),
            started_at: Instant::now()
                .checked_sub(std::time::Duration::from_millis(1_234))
                .expect("test elapsed duration should be valid"),
        });

        assert!(active_tool_label(&app).starts_with("Running exec_command (1."));
    }

    #[test]
    fn notice_rendering_splits_multiline_help() {
        let rendered = render_notice_lines("one\ntwo")
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered, vec!["one", "two"]);
    }

    #[test]
    fn output_preview_keeps_head_and_tail() {
        let raw = ["1", "2", "3", "4", "5", "6", "7"];

        assert_eq!(
            select_output_lines(&raw, 5),
            vec![
                OutputPreviewLine::Text("1"),
                OutputPreviewLine::Text("2"),
                OutputPreviewLine::Omitted(3),
                OutputPreviewLine::Text("6"),
                OutputPreviewLine::Text("7"),
            ]
        );
    }
}
