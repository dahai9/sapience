use std::fs;

use tempfile::tempdir;

use super::super::{
    CommandPlan, IdleSelfUpdateMode, IdleSelfUpdatePolicy, IdleSelfUpdateScheduler,
    IdleSelfUpdateSkipReason, IdleSelfUpdateTick, IdleSelfUpdateTickStatus,
    SelfUpdateRollbackPolicy, SelfUpdateRunOptions, SelfUpdateRunStatus,
};
use super::common::{idle_history_tick, setup_self_update_repo, test_pipeline, write_script};

#[test]
fn idle_scheduler_skips_when_disabled() {
    let tempdir = tempdir().expect("tempdir should be created");
    let scheduler = IdleSelfUpdateScheduler::for_workspace(
        tempdir.path(),
        IdleSelfUpdatePolicy {
            enabled: false,
            ..IdleSelfUpdatePolicy::default()
        },
    )
    .expect("scheduler should be created");

    let report = scheduler
        .tick(idle_history_tick(
            "tool failed while running sandbox command",
            IdleSelfUpdateMode::ProposalOnly,
        ))
        .expect("tick should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
    assert!(
        report
            .skipped_reasons
            .contains(&IdleSelfUpdateSkipReason::Disabled)
    );
    assert!(report.proposal.is_none());
}

#[test]
fn idle_scheduler_skips_when_not_idle_long_enough() {
    let tempdir = tempdir().expect("tempdir should be created");
    let scheduler = IdleSelfUpdateScheduler::for_workspace(
        tempdir.path(),
        IdleSelfUpdatePolicy {
            min_idle_seconds: 60,
            ..IdleSelfUpdatePolicy::default()
        },
    )
    .expect("scheduler should be created");

    let report = scheduler
        .tick(IdleSelfUpdateTick {
            idle_seconds: 5,
            ..idle_history_tick(
                "tool failed while running sandbox command",
                IdleSelfUpdateMode::ProposalOnly,
            )
        })
        .expect("tick should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
    assert!(
        report
            .skipped_reasons
            .contains(&IdleSelfUpdateSkipReason::NotIdleLongEnough {
                idle_seconds: 5,
                min_idle_seconds: 60,
            })
    );
}

#[test]
fn idle_scheduler_skips_when_run_window_is_exhausted() {
    let tempdir = tempdir().expect("tempdir should be created");
    let scheduler = IdleSelfUpdateScheduler::for_workspace(
        tempdir.path(),
        IdleSelfUpdatePolicy {
            max_runs_per_window: 1,
            ..IdleSelfUpdatePolicy::default()
        },
    )
    .expect("scheduler should be created");

    let report = scheduler
        .tick(IdleSelfUpdateTick {
            runs_started_in_window: 1,
            ..idle_history_tick(
                "tool failed while running sandbox command",
                IdleSelfUpdateMode::ProposalOnly,
            )
        })
        .expect("tick should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
    assert!(
        report
            .skipped_reasons
            .contains(&IdleSelfUpdateSkipReason::RunLimitReached {
                runs_started_in_window: 1,
                max_runs_per_window: 1,
            })
    );
}

#[test]
fn idle_scheduler_skips_dirty_worktree_when_clean_required() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    fs::write(tempdir.path().join("app.txt"), "dirty\n").expect("tracked file should be dirtied");
    let scheduler = IdleSelfUpdateScheduler::for_workspace(
        tempdir.path(),
        IdleSelfUpdatePolicy {
            require_clean_worktree: true,
            ..IdleSelfUpdatePolicy::default()
        },
    )
    .expect("scheduler should be created");

    let report = scheduler
        .tick(idle_history_tick(
            "tool failed while running sandbox command",
            IdleSelfUpdateMode::ProposalOnly,
        ))
        .expect("tick should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
    assert!(
        report
            .skipped_reasons
            .iter()
            .any(|reason| matches!(reason, IdleSelfUpdateSkipReason::DirtyWorktree { status } if status.contains("app.txt")))
    );
}

#[test]
fn idle_scheduler_skips_when_history_has_no_actionable_signals() {
    let tempdir = tempdir().expect("tempdir should be created");
    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
            .expect("scheduler should be created");

    let report = scheduler
        .tick(idle_history_tick(
            "hello world",
            IdleSelfUpdateMode::ProposalOnly,
        ))
        .expect("tick should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
    assert!(
        report
            .skipped_reasons
            .contains(&IdleSelfUpdateSkipReason::NoActionableHistorySignals)
    );
    assert!(report.goal_plan.is_none());
}

#[test]
fn idle_scheduler_proposal_only_reports_adapted_goal_plan() {
    let tempdir = tempdir().expect("tempdir should be created");
    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
            .expect("scheduler should be created");

    let report = scheduler
        .tick(idle_history_tick(
            "用户说 prompt history 不好用",
            IdleSelfUpdateMode::ProposalOnly,
        ))
        .expect("tick should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Proposed);
    let goal_plan = report.goal_plan.expect("goal plan should be surfaced");
    assert!(
        goal_plan
            .active_goals
            .iter()
            .any(|goal| goal.id.starts_with("signal-"))
    );
    assert!(goal_plan.rationale.contains("weak modules"));
    assert!(report.run_report.is_none());
}

#[test]
fn idle_scheduler_run_path_executes_harmless_candidate_in_temp_git_repo() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
            .expect("scheduler should be created");

    let report = scheduler
        .tick(idle_history_tick(
            "tool failed while running sandbox command",
            IdleSelfUpdateMode::Run(Box::new(SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
                    CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                )],
                verification_override: Some(test_pipeline(true)),
                changelog_path: "docs/idle-run.md".into(),
                ..SelfUpdateRunOptions::default()
            })),
        ))
        .expect("tick should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Ran);
    assert_eq!(
        report
            .run_report
            .as_ref()
            .expect("run report should be present")
            .status,
        SelfUpdateRunStatus::Accepted
    );
    assert!(tempdir.path().join("docs/idle-run.md").exists());
    assert!(report.goal_plan.is_some());
}

#[test]
fn idle_scheduler_retries_rejected_candidates_until_attempt_limit() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let attempt_state = tempdir.path().join(".git/sapience-idle-attempt-count");
    write_script(
        tempdir.path().join("apply_idle_retry.sh"),
        &format!(
            "state='{}'\n\
                 attempt=$(cat \"$state\" 2>/dev/null || printf 0)\n\
                 attempt=$((attempt + 1))\n\
                 printf '%s\\n' \"$attempt\" > \"$state\"\n\
                 if [ \"$attempt\" -lt 2 ]; then\n\
                   printf 'after idle rejected\\n' > app.txt\n\
                   exit 7\n\
                 else\n\
                   printf 'after idle accepted\\n' > app.txt\n\
                 fi\n",
            attempt_state.display()
        ),
    );
    super::common::run_git(tempdir.path(), &["add", "apply_idle_retry.sh"]);
    super::common::run_git(
        tempdir.path(),
        &["commit", "-m", "add idle retry candidate script"],
    );
    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
            .expect("scheduler should be created");

    let report = scheduler
        .tick(idle_history_tick(
            "tool failed while running sandbox command",
            IdleSelfUpdateMode::Run(Box::new(SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
                    CommandPlan::exec(
                        "apply idle retrying candidate",
                        "sh apply_idle_retry.sh",
                        30_000,
                    ),
                )],
                verification_override: Some(test_pipeline(true)),
                rollback_policy: SelfUpdateRollbackPolicy::Execute,
                max_candidate_attempts: 2,
                changelog_path: "docs/idle-retry.md".into(),
                ..SelfUpdateRunOptions::default()
            })),
        ))
        .expect("idle tick should retry and accept");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Ran);
    assert!(report.summary.contains("attempt 2/2"));
    let run_report = report.run_report.expect("run report should be present");
    assert_eq!(run_report.status, SelfUpdateRunStatus::Accepted);
    assert_eq!(
        fs::read_to_string(tempdir.path().join("app.txt"))
            .expect("second idle candidate should update tracked file"),
        "after idle accepted\n"
    );
    assert_eq!(
        fs::read_to_string(attempt_state).expect("idle attempt counter should survive rollback"),
        "2\n"
    );
}
