use crate::config::Toolset;
use crate::{
    EventPrinter, ReplAction, binary_from_override_or_name, build_tool_registry,
    char_display_width, git_sandbox_command_with_binaries, parse_repl_action,
};
use sapience_protocol::{TurnEvent, TurnId};

#[test]
fn parse_repl_action_recognizes_commands() {
    assert_eq!(parse_repl_action(""), ReplAction::Empty);
    assert_eq!(parse_repl_action("  /clear  "), ReplAction::Clear);
    assert_eq!(parse_repl_action("/quit"), ReplAction::Exit);
    assert_eq!(
        parse_repl_action("clear"),
        ReplAction::Prompt("clear".to_owned())
    );
    assert_eq!(
        parse_repl_action("quit"),
        ReplAction::Prompt("quit".to_owned())
    );
    assert_eq!(
        parse_repl_action("explain this repo"),
        ReplAction::Prompt("explain this repo".to_owned())
    );
}

#[test]
fn char_display_width_handles_ascii_and_cjk() {
    assert_eq!(char_display_width('a'), 1);
    assert_eq!(char_display_width('你'), 2);
}

#[test]
fn event_printer_tracks_failed_turns_for_batch_exit_status() {
    let mut printer = EventPrinter::default();

    printer
        .print(TurnEvent::TurnFailed {
            turn_id: TurnId("turn-1".to_owned()),
            message: "model exhausted iteration budget".to_owned(),
        })
        .expect("failure event should print");

    assert_eq!(
        printer.failure_message(),
        Some("model exhausted iteration budget")
    );
}

#[test]
fn tool_registry_uses_codex_toolset_when_configured() {
    let registry = build_tool_registry(Toolset::Codex);
    let names = registry
        .specs()
        .into_iter()
        .map(|spec| spec.name)
        .collect::<Vec<_>>();

    assert_eq!(
        names,
        vec![
            "list_files",
            "read_file",
            "search_text",
            "apply_patch",
            "exec_command",
            "self_modify"
        ]
    );
}

#[test]
fn tool_registry_uses_swe_toolset_when_configured() {
    let registry = build_tool_registry(Toolset::Swe);
    let names = registry
        .specs()
        .into_iter()
        .map(|spec| spec.name)
        .collect::<Vec<_>>();

    assert_eq!(
        names,
        vec![
            "find_file",
            "search_file",
            "search_dir",
            "open",
            "goto",
            "scroll_down",
            "scroll_up",
            "list_files",
            "edit",
            "exec_command",
            "self_modify"
        ]
    );
}

#[test]
fn sandbox_binary_helpers_accept_env_style_overrides() {
    assert_eq!(
        binary_from_override_or_name(Some("/nix/store/git/bin/git"), "git"),
        "/nix/store/git/bin/git"
    );
    assert_eq!(binary_from_override_or_name(Some("  "), "git"), "git");
    assert_eq!(binary_from_override_or_name(None, "env"), "env");
}

#[test]
fn git_sandbox_command_uses_pinned_env_and_git_binaries() {
    let command = git_sandbox_command_with_binaries(
        &["status", "--short"],
        Some(&[("GIT_INDEX_FILE", "/tmp/index")]),
        Some("/nix/store/coreutils/bin/env"),
        Some("/nix/store/git/bin/git"),
    );

    assert_eq!(
        command,
        vec![
            "/nix/store/coreutils/bin/env",
            "GIT_INDEX_FILE=/tmp/index",
            "/nix/store/git/bin/git",
            "status",
            "--short"
        ]
    );
}
