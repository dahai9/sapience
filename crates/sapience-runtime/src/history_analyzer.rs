//! Analyzes conversation history to extract runtime signals for self-improvement.

use sapience_protocol::TurnEvent;

use crate::self_update::{RuntimeSignal, RuntimeSignalKind, SignalSeverity};

/// Minimum number of tool failures in history to raise a signal.
const TOOL_FAILURE_THRESHOLD: usize = 2;

/// Minimum number of turn failures in history to raise a signal.
const TURN_FAILURE_THRESHOLD: usize = 2;

/// Minimum failure rate (0.0-1.0) for a per-tool failure rate signal.
const TOOL_FAILURE_RATE_THRESHOLD: f64 = 0.4;

/// Minimum number of calls for a tool before we evaluate its failure rate.
const TOOL_MIN_CALLS_FOR_RATE: usize = 3;

/// Keywords that suggest user frustration or friction.
const FRICTION_KEYWORDS: &[&str] = &[
    "不好用",
    "broken",
    "doesn't work",
    "fail",
    "error",
    "wrong",
    "confusing",
    "slow",
    "missing",
    "frustrated",
    "annoying",
    "bug",
    "issue",
    "problem",
    "terrible",
    "awful",
    "useless",
    "incorrect",
    "bad",
    "not working",
    "crash",
    "hang",
    "timeout",
];

/// Keywords that suggest performance concerns beyond generic friction.
const PERFORMANCE_KEYWORDS: &[&str] = &[
    "latency",
    "laggy",
    "sluggish",
    "delay",
    "bottleneck",
    "throughput",
    "jank",
    "stall",
    "stuck",
    "unresponsive",
    "freezing",
    "frozen",
    "takes too long",
    "waiting",
];

/// Aggregated call/failure statistics for a single tool.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolUsageStats {
    /// Tool name.
    pub tool_name: String,
    /// Total number of calls observed.
    pub total_calls: usize,
    /// Number of calls that failed.
    pub failed_calls: usize,
}

impl ToolUsageStats {
    /// Returns the failure rate as a fraction in [0.0, 1.0].
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn failure_rate(&self) -> f64 {
        if self.total_calls == 0 {
            0.0
        } else {
            self.failed_calls as f64 / self.total_calls as f64
        }
    }
}

/// Computes per-tool usage statistics from turn events.
#[must_use]
pub fn compute_tool_usage_stats(events: &[TurnEvent]) -> Vec<ToolUsageStats> {
    use std::collections::BTreeMap;

    let mut map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for event in events {
        if let TurnEvent::ToolCallFinished { result, .. } = event {
            let entry = map.entry(result.tool_name.clone()).or_insert((0, 0));
            entry.0 += 1;
            if !result.success {
                entry.1 += 1;
            }
        }
    }
    map.into_iter()
        .map(|(tool_name, (total, failed))| ToolUsageStats {
            tool_name,
            total_calls: total,
            failed_calls: failed,
        })
        .collect()
}

/// Extracts runtime signals from a sequence of turn events.
///
/// Analyzes tool failures, turn failures, user messages for friction keywords,
/// and per-tool failure rates to produce ranked signals suitable for self-update
/// proposals.
#[must_use]
pub fn analyze_history(events: &[TurnEvent]) -> Vec<RuntimeSignal> {
    let mut signals = Vec::new();

    let tool_failures = count_tool_failures(events);
    let turn_failures = count_turn_failures(events);
    let user_friction = find_user_friction(events);
    let failed_tools = find_failed_tool_names(events);

    if tool_failures >= TOOL_FAILURE_THRESHOLD {
        let failed_names = if failed_tools.is_empty() {
            "unknown tools".to_owned()
        } else {
            failed_tools.join(", ")
        };
        signals.push(RuntimeSignal {
            module: "sapience-tools".to_owned(),
            kind: RuntimeSignalKind::ToolFailure,
            severity: if tool_failures >= TOOL_FAILURE_THRESHOLD * 2 {
                SignalSeverity::High
            } else {
                SignalSeverity::Medium
            },
            summary: format!("{tool_failures} tool failures observed ({failed_names})"),
            evidence: collect_tool_failure_evidence(events),
        });
    }

    if turn_failures >= TURN_FAILURE_THRESHOLD {
        signals.push(RuntimeSignal {
            module: "sapience-runtime".to_owned(),
            kind: RuntimeSignalKind::RuntimeLoop,
            severity: if turn_failures >= TURN_FAILURE_THRESHOLD * 2 {
                SignalSeverity::High
            } else {
                SignalSeverity::Medium
            },
            summary: format!("{turn_failures} turn failures observed"),
            evidence: collect_turn_failure_evidence(events),
        });
    }

    for friction in user_friction {
        signals.push(RuntimeSignal {
            module: "sapience-runtime".to_owned(),
            kind: RuntimeSignalKind::UserFriction,
            severity: SignalSeverity::High,
            summary: format!("user friction detected: {}", friction.keyword),
            evidence: vec![friction.context],
        });
    }

    // Per-tool failure rate analysis
    let tool_stats = compute_tool_usage_stats(events);
    for stats in &tool_stats {
        if stats.total_calls >= TOOL_MIN_CALLS_FOR_RATE
            && stats.failure_rate() >= TOOL_FAILURE_RATE_THRESHOLD
        {
            let severity = if stats.failure_rate() >= 0.8 {
                SignalSeverity::High
            } else {
                SignalSeverity::Medium
            };
            signals.push(RuntimeSignal {
                module: "sapience-tools".to_owned(),
                kind: RuntimeSignalKind::ToolFailure,
                severity,
                summary: format!(
                    "tool {} has {:.0}% failure rate ({}/{} calls)",
                    stats.tool_name,
                    stats.failure_rate() * 100.0,
                    stats.failed_calls,
                    stats.total_calls,
                ),
                evidence: vec![format!(
                    "tool={} total={} failed={} rate={:.2}",
                    stats.tool_name,
                    stats.total_calls,
                    stats.failed_calls,
                    stats.failure_rate(),
                )],
            });
        }
    }

    signals.sort_by(|a, b| b.severity.cmp(&a.severity));
    signals
}

/// Counts tool call events that failed.
fn count_tool_failures(events: &[TurnEvent]) -> usize {
    events
        .iter()
        .filter(
            |event| matches!(event, TurnEvent::ToolCallFinished { result, .. } if !result.success),
        )
        .count()
}

/// Counts turn failure events.
fn count_turn_failures(events: &[TurnEvent]) -> usize {
    events
        .iter()
        .filter(|event| matches!(event, TurnEvent::TurnFailed { .. }))
        .count()
}

/// Returns names of tools that failed.
fn find_failed_tool_names(events: &[TurnEvent]) -> Vec<String> {
    let mut names: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolCallFinished { result, .. } if !result.success => {
                Some(result.tool_name.clone())
            }
            _ => None,
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Collects evidence snippets from tool failures.
fn collect_tool_failure_evidence(events: &[TurnEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolCallFinished { result, .. } if !result.success => {
                let output = if result.output_text.len() > 200 {
                    format!("{}...", &result.output_text[..200])
                } else {
                    result.output_text.clone()
                };
                Some(format!("{}: {}", result.tool_name, output))
            }
            _ => None,
        })
        .collect()
}

/// Collects evidence snippets from turn failures.
fn collect_turn_failure_evidence(events: &[TurnEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::TurnFailed { message, .. } => {
                let msg = if message.len() > 200 {
                    format!("{}...", &message[..200])
                } else {
                    message.clone()
                };
                Some(msg)
            }
            _ => None,
        })
        .collect()
}

/// A friction point detected in user messages.
struct UserFriction {
    keyword: String,
    context: String,
}

/// Scans user messages for friction keywords and returns matches.
fn find_user_friction(events: &[TurnEvent]) -> Vec<UserFriction> {
    let mut frictions = Vec::new();
    let mut seen_keywords = std::collections::HashSet::new();

    for event in events {
        let TurnEvent::TurnStarted { input, .. } = event else {
            continue;
        };
        let lower = input.prompt.to_lowercase();
        for &keyword in FRICTION_KEYWORDS {
            if lower.contains(keyword) && seen_keywords.insert(keyword.to_owned()) {
                let context = if input.prompt.len() > 200 {
                    format!("{}...", &input.prompt[..200])
                } else {
                    input.prompt.clone()
                };
                frictions.push(UserFriction {
                    keyword: keyword.to_owned(),
                    context,
                });
            }
        }
    }

    frictions
}

/// Analyzes raw conversation history text for weak-module signals.
///
/// This is a convenience wrapper used by the idle scheduler when only
/// textual history is available rather than structured `TurnEvent`s.
#[must_use]
pub fn analyze_history_text(text: &str) -> Vec<RuntimeSignal> {
    let mut signals = Vec::new();
    let lower = text.to_lowercase();

    // Check for tool failure patterns
    if lower.contains("tool failed") || lower.contains("tool failure") {
        signals.push(RuntimeSignal {
            module: "sapience-tools".to_owned(),
            kind: RuntimeSignalKind::ToolFailure,
            severity: SignalSeverity::High,
            summary: "tool failure mentioned in history text".to_owned(),
            evidence: vec![truncate_text(text, 200)],
        });
    }

    // Check for prompt or history issues
    if lower.contains("prompt")
        && (lower.contains("不好用") || lower.contains("bad") || lower.contains("wrong"))
    {
        signals.push(RuntimeSignal {
            module: "sapience-runtime".to_owned(),
            kind: RuntimeSignalKind::UserFriction,
            severity: SignalSeverity::High,
            summary: "user indicated prompt issues".to_owned(),
            evidence: vec![truncate_text(text, 200)],
        });
    }

    // Check for friction keywords in text
    for &keyword in FRICTION_KEYWORDS {
        if lower.contains(keyword) {
            signals.push(RuntimeSignal {
                module: "sapience-runtime".to_owned(),
                kind: RuntimeSignalKind::UserFriction,
                severity: SignalSeverity::Medium,
                summary: format!("friction keyword detected: {keyword}"),
                evidence: vec![truncate_text(text, 200)],
            });
            break; // one friction signal is enough from text
        }
    }

    // Check for sandbox issues
    if lower.contains("sandbox")
        && (lower.contains("fail") || lower.contains("error") || lower.contains("denied"))
    {
        signals.push(RuntimeSignal {
            module: "sapience-tools".to_owned(),
            kind: RuntimeSignalKind::TestFailure,
            severity: SignalSeverity::High,
            summary: "sandbox failure mentioned in history text".to_owned(),
            evidence: vec![truncate_text(text, 200)],
        });
    }

    // Check for performance issues
    for &keyword in PERFORMANCE_KEYWORDS {
        if lower.contains(keyword) {
            signals.push(RuntimeSignal {
                module: "sapience-runtime".to_owned(),
                kind: RuntimeSignalKind::RuntimeLoop,
                severity: SignalSeverity::Medium,
                summary: format!("performance issue detected: {keyword}"),
                evidence: vec![truncate_text(text, 200)],
            });
            break; // one performance signal is enough
        }
    }

    signals.sort_by(|a, b| b.severity.cmp(&a.severity));
    signals
}

fn truncate_text(text: &str, max_len: usize) -> String {
    if text.len() <= max_len {
        text.to_owned()
    } else {
        format!("{}...", &text[..max_len])
    }
}

#[cfg(test)]
mod tests {
    use sapience_protocol::{SessionId, ToolCallId, ToolCallResult, TurnEvent, TurnId, UserInput};

    use super::{ToolUsageStats, analyze_history, analyze_history_text, compute_tool_usage_stats};

    fn tool_failure_event(tool_name: &str) -> TurnEvent {
        TurnEvent::ToolCallFinished {
            turn_id: TurnId("turn-1".to_owned()),
            result: ToolCallResult {
                tool_call_id: ToolCallId("call-1".to_owned()),
                tool_name: tool_name.to_owned(),
                success: false,
                output_text: format!("{tool_name} failed: file not found"),
                metadata: serde_json::json!({}),
            },
        }
    }

    fn tool_success_event(tool_name: &str) -> TurnEvent {
        TurnEvent::ToolCallFinished {
            turn_id: TurnId("turn-1".to_owned()),
            result: ToolCallResult {
                tool_call_id: ToolCallId("call-1".to_owned()),
                tool_name: tool_name.to_owned(),
                success: true,
                output_text: format!("{tool_name} succeeded"),
                metadata: serde_json::json!({}),
            },
        }
    }

    fn turn_failure_event(message: &str) -> TurnEvent {
        TurnEvent::TurnFailed {
            turn_id: TurnId("turn-1".to_owned()),
            message: message.to_owned(),
        }
    }

    fn user_event(prompt: &str) -> TurnEvent {
        TurnEvent::TurnStarted {
            session_id: SessionId("session-1".to_owned()),
            turn_id: TurnId("turn-1".to_owned()),
            input: UserInput {
                prompt: prompt.to_owned(),
            },
        }
    }

    #[test]
    fn empty_history_yields_no_signals() {
        let signals = analyze_history(&[]);
        assert!(signals.is_empty());
    }

    #[test]
    fn single_tool_failure_is_below_threshold() {
        let events = vec![tool_failure_event("read_file")];
        let signals = analyze_history(&events);
        assert!(signals.is_empty());
    }

    #[test]
    fn multiple_tool_failures_raise_signal() {
        let events = vec![
            tool_failure_event("read_file"),
            tool_failure_event("search_text"),
        ];
        let signals = analyze_history(&events);
        assert_eq!(signals.len(), 1);
        assert_eq!(signals[0].kind, super::RuntimeSignalKind::ToolFailure);
        assert_eq!(signals[0].severity, super::SignalSeverity::Medium);
        assert!(signals[0].summary.contains("2 tool failures"));
    }

    #[test]
    fn many_tool_failures_raise_high_severity() {
        let events = vec![
            tool_failure_event("read_file"),
            tool_failure_event("read_file"),
            tool_failure_event("search_text"),
            tool_failure_event("apply_patch"),
            tool_failure_event("exec_command"),
        ];
        let signals = analyze_history(&events);
        assert!(!signals.is_empty());
        assert_eq!(signals[0].severity, super::SignalSeverity::High);
    }

    #[test]
    fn turn_failures_raise_runtime_signal() {
        let events = vec![
            turn_failure_event("model stream ended"),
            turn_failure_event("maximum iterations exceeded"),
        ];
        let signals = analyze_history(&events);
        assert!(
            signals
                .iter()
                .any(|s| s.kind == super::RuntimeSignalKind::RuntimeLoop)
        );
    }

    #[test]
    fn user_friction_keywords_raise_signal() {
        let events = vec![user_event("this tool is broken and doesn't work")];
        let signals = analyze_history(&events);
        assert!(
            signals
                .iter()
                .any(|s| s.kind == super::RuntimeSignalKind::UserFriction)
        );
    }

    #[test]
    fn signals_are_sorted_by_severity() {
        let events = vec![
            user_event("this is confusing"),
            tool_failure_event("read_file"),
            tool_failure_event("search_text"),
            turn_failure_event("model error"),
            turn_failure_event("timeout"),
        ];
        let signals = analyze_history(&events);
        for window in signals.windows(2) {
            assert!(window[0].severity >= window[1].severity);
        }
    }

    #[test]
    fn history_text_detects_tool_failure() {
        let signals = analyze_history_text("tool failed while running sandbox command");
        assert!(!signals.is_empty());
        assert!(
            signals
                .iter()
                .any(|s| s.kind == super::RuntimeSignalKind::ToolFailure)
        );
    }

    #[test]
    fn history_text_detects_user_friction() {
        let signals = analyze_history_text("用户说 prompt history 不好用");
        assert!(!signals.is_empty());
        assert!(
            signals
                .iter()
                .any(|s| s.kind == super::RuntimeSignalKind::UserFriction)
        );
    }

    #[test]
    fn history_text_detects_sandbox_failure() {
        let signals = analyze_history_text("sandbox error: permission denied");
        assert!(!signals.is_empty());
        assert!(
            signals
                .iter()
                .any(|s| s.kind == super::RuntimeSignalKind::TestFailure)
        );
    }

    #[test]
    fn plain_text_yields_no_signals() {
        let signals = analyze_history_text("hello world");
        assert!(signals.is_empty());
    }

    // === New tests for per-tool failure rate analysis ===

    #[test]
    fn compute_tool_usage_stats_returns_correct_counts() {
        let events = vec![
            tool_success_event("read_file"),
            tool_success_event("read_file"),
            tool_failure_event("read_file"),
            tool_failure_event("search_text"),
            tool_failure_event("search_text"),
            tool_success_event("apply_patch"),
        ];
        let stats = compute_tool_usage_stats(&events);
        assert_eq!(stats.len(), 3);

        let apply_patch = stats.iter().find(|s| s.tool_name == "apply_patch").unwrap();
        assert_eq!(apply_patch.total_calls, 1);
        assert_eq!(apply_patch.failed_calls, 0);

        let read_file = stats.iter().find(|s| s.tool_name == "read_file").unwrap();
        assert_eq!(read_file.total_calls, 3);
        assert_eq!(read_file.failed_calls, 1);

        let search_text = stats.iter().find(|s| s.tool_name == "search_text").unwrap();
        assert_eq!(search_text.total_calls, 2);
        assert_eq!(search_text.failed_calls, 2);
    }

    #[test]
    fn tool_usage_stats_failure_rate_calculation() {
        let stats = ToolUsageStats {
            tool_name: "test_tool".to_owned(),
            total_calls: 5,
            failed_calls: 2,
        };
        assert!((stats.failure_rate() - 0.4).abs() < f64::EPSILON);

        let zero_stats = ToolUsageStats {
            tool_name: "no_calls".to_owned(),
            total_calls: 0,
            failed_calls: 0,
        };
        assert!((zero_stats.failure_rate()).abs() < f64::EPSILON);

        let all_fail = ToolUsageStats {
            tool_name: "always_fail".to_owned(),
            total_calls: 4,
            failed_calls: 4,
        };
        assert!((all_fail.failure_rate() - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn high_failure_rate_tool_raises_signal() {
        // 4 calls, 3 failures => 75% rate, above threshold with >= 3 calls
        let events = vec![
            tool_failure_event("exec_command"),
            tool_failure_event("exec_command"),
            tool_failure_event("exec_command"),
            tool_success_event("exec_command"),
        ];
        let signals = analyze_history(&events);
        assert!(signals.iter().any(|s| s.summary.contains("exec_command")
            && s.summary.contains("75%")
            && s.kind == super::RuntimeSignalKind::ToolFailure));
    }

    #[test]
    fn low_call_count_tool_no_signal() {
        // Only 2 calls with failures -- below TOOL_MIN_CALLS_FOR_RATE (3)
        let events = vec![
            tool_failure_event("rare_tool"),
            tool_failure_event("rare_tool"),
        ];
        let signals = analyze_history(&events);
        // Should have the aggregate signal but NOT a per-tool rate signal for rare_tool
        let per_tool = signals
            .iter()
            .find(|s| s.summary.contains("rare_tool") && s.summary.contains('%'));
        assert!(per_tool.is_none());
    }

    #[test]
    fn history_text_detects_performance_issue() {
        let signals = analyze_history_text("the tool is very slow and takes too long");
        assert!(!signals.is_empty());
        assert!(
            signals
                .iter()
                .any(|s| s.kind == super::RuntimeSignalKind::RuntimeLoop
                    && s.summary.contains("performance"))
        );
    }

    #[test]
    fn mixed_signals_sorted_by_severity() {
        // Build events that produce multiple signal types
        let events = vec![
            user_event("this is confusing"),
            tool_failure_event("exec_command"),
            tool_failure_event("exec_command"),
            tool_failure_event("exec_command"),
            tool_success_event("exec_command"),
            turn_failure_event("model error"),
            turn_failure_event("timeout"),
            turn_failure_event("hang"),
        ];
        let signals = analyze_history(&events);
        for window in signals.windows(2) {
            assert!(
                window[0].severity >= window[1].severity,
                "signals not sorted: {:?} before {:?}",
                window[0],
                window[1],
            );
        }
    }
}
