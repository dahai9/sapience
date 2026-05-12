use super::super::{
    FeatureRequest, GoalPriority, RuntimeSignal, RuntimeSignalKind, SelfUpdatePlanner,
    SignalSeverity,
};

#[test]
fn feature_request_becomes_traceable_update_proposal() {
    let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience");
    let proposal = planner.propose_feature(FeatureRequest {
        request: "Add a CLI command that plans self updates from user feature requests".to_owned(),
        acceptance_criteria: vec!["CLI prints JSON when --json is set".to_owned()],
        target_modules: vec!["crates/sapience-cli".to_owned()],
    });

    assert_eq!(
        proposal.id,
        "feature-implement-add-a-cli-command-that-plans-self-updates-from"
    );
    assert!(
        proposal
            .target_modules
            .contains(&"crates/sapience-cli".to_owned())
    );
    assert_eq!(
        proposal.verification.swe_smoke_command.cmd,
        "just swe-smoke"
    );
    assert!(proposal.verification.swe_smoke_command.sandbox_required);
    assert!(
        proposal
            .rollback
            .commands
            .iter()
            .all(|command| command.tool_name == "exec_command")
    );
    assert!(
        proposal
            .git
            .candidate_branch
            .starts_with("sapience-self-update/")
    );
    assert!(proposal.changelog.contains("Baseline Verification"));
    assert!(proposal.implementation_prompt.contains("Use `self_modify`"));
    assert!(proposal.implementation_prompt.contains("SWE smoke"));
    assert!(
        proposal
            .implementation_prompt
            .contains("CLI prints JSON when --json is set")
    );
    assert!(
        proposal
            .goal_plan
            .active_goals
            .iter()
            .any(|goal| goal.priority == GoalPriority::Required)
    );
}

#[test]
fn runtime_signals_prioritize_high_severity_modules() {
    let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience")
        .with_swe_smoke_command("scripts/swe-smoke.sh");
    let proposal = planner.propose_from_signals(&[
        RuntimeSignal {
            module: "crates/sapience-tui".to_owned(),
            kind: RuntimeSignalKind::UserFriction,
            severity: SignalSeverity::Medium,
            summary: "input history is confusing".to_owned(),
            evidence: vec!["user said confusing".to_owned()],
        },
        RuntimeSignal {
            module: "crates/sapience-tools".to_owned(),
            kind: RuntimeSignalKind::ToolFailure,
            severity: SignalSeverity::High,
            summary: "exec command failed to preserve sandbox behavior".to_owned(),
            evidence: vec!["exec_command returned workspace escape".to_owned()],
        },
    ]);

    assert_eq!(proposal.title, "Improve crates/sapience-tools");
    assert_eq!(
        proposal.verification.swe_smoke_command.cmd,
        "scripts/swe-smoke.sh"
    );
    assert!(proposal.rationale.contains("workspace escape"));
}

#[test]
fn history_lines_are_mined_into_improvement_proposals() {
    let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience");
    let proposal = planner.propose_from_history([
        "用户说 prompt history 不好用",
        "tool failed while running sandbox command",
    ]);

    assert_eq!(proposal.kind, super::super::UpdateProposalKind::Improvement);
    assert!(!proposal.target_modules.is_empty());
    assert!(
        proposal
            .goal_plan
            .active_goals
            .iter()
            .any(|goal| goal.id.starts_with("signal-"))
    );
}
