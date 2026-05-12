use std::fs;

use sapience_model::ModelEvent;
use sapience_protocol::{SessionId, TurnEvent};
use sapience_tools::ToolRegistry;
use tempfile::tempdir;

use super::common::{ScriptedModelClient, collect_session_events};
use crate::{
    Runtime,
    self_update::{GoalItem, GoalPlan, GoalPriority, GoalStatus},
};

#[tokio::test]
async fn runtime_session_preserves_history_between_turns() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![
            vec![ModelEvent::Completed("first answer".to_owned())],
            vec![ModelEvent::Completed("second answer".to_owned())],
        ]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );
    let session = runtime.start_session(SessionId("local-session".to_owned()));

    let first_events = collect_session_events(&session, "first question").await;
    let second_events = collect_session_events(&session, "second question").await;

    assert!(matches!(
        first_events.last(),
        Some(TurnEvent::TurnCompleted { output, .. }) if output == "first answer"
    ));
    assert!(matches!(
        second_events.last(),
        Some(TurnEvent::TurnCompleted { output, .. }) if output == "second answer"
    ));

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 2);
    assert!(matches!(
        requests[0].messages.as_slice(),
        [sapience_model::ModelMessage::System(_), sapience_model::ModelMessage::User(prompt)] if prompt == "first question"
    ));
    assert!(matches!(
        requests[1].messages.as_slice(),
        [
            sapience_model::ModelMessage::System(_),
            sapience_model::ModelMessage::User(first_prompt),
            sapience_model::ModelMessage::Assistant(first_answer),
            sapience_model::ModelMessage::User(second_prompt),
        ] if first_prompt == "first question"
            && first_answer == "first answer"
            && second_prompt == "second question"
    ));
}

#[tokio::test]
async fn runtime_session_clear_drops_persisted_history() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![
            vec![ModelEvent::Completed("first answer".to_owned())],
            vec![ModelEvent::Completed("second answer".to_owned())],
        ]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );
    let session = runtime.start_session(SessionId("local-session".to_owned()));

    let _ = collect_session_events(&session, "first question").await;
    session.clear().expect("session should clear");
    let _ = collect_session_events(&session, "second question").await;

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 2);
    assert!(matches!(
        requests[1].messages.as_slice(),
        [sapience_model::ModelMessage::System(_), sapience_model::ModelMessage::User(prompt)] if prompt == "second question"
    ));
}

#[tokio::test]
async fn runtime_session_injects_goal_plan_into_future_prompts() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![vec![ModelEvent::Completed("done".to_owned())]]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );
    let session = runtime.start_session(SessionId("local-session".to_owned()));
    session
        .set_goal_plan(Some(GoalPlan {
            active_goals: vec![GoalItem {
                id: "goal-1".to_owned(),
                description: "Reduce flaky tool handling".to_owned(),
                priority: GoalPriority::Required,
                status: GoalStatus::Active,
            }],
            retained_goals: Vec::new(),
            retired_goals: Vec::new(),
            rationale: "focus the next turn on the current self-update plan".to_owned(),
            next_steps: vec!["inspect the flaky tool path".to_owned()],
        }))
        .expect("goal plan should be set");

    let _ = collect_session_events(&session, "inspect the repo").await;

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 1);
    match &requests[0].messages[0] {
        sapience_model::ModelMessage::System(text) => {
            assert!(text.contains("Active goals from the current self-update plan:"));
            assert!(text.contains("Reduce flaky tool handling"));
            assert!(text.contains("Self-update execution guidance:"));
            assert!(text.contains("use the `self_modify` tool"));
            assert!(text.contains("SWE smoke non-regression"));
            assert!(text.contains("Next steps:"));
            assert!(text.contains("inspect the flaky tool path"));
            assert!(text.contains("Goal rationale:"));
        }
        other => panic!("expected system message, got {other:?}"),
    }
}

#[tokio::test]
async fn runtime_session_clear_drops_goal_plan_context() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![vec![ModelEvent::Completed("done".to_owned())]]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );
    let session = runtime.start_session(SessionId("local-session".to_owned()));
    session
        .set_goal_plan(Some(GoalPlan {
            active_goals: vec![GoalItem {
                id: "goal-1".to_owned(),
                description: "Reduce flaky tool handling".to_owned(),
                priority: GoalPriority::Required,
                status: GoalStatus::Active,
            }],
            retained_goals: Vec::new(),
            retired_goals: Vec::new(),
            rationale: "focus the next turn on the current self-update plan".to_owned(),
            next_steps: Vec::new(),
        }))
        .expect("goal plan should be set");
    session.clear().expect("session should clear");

    let _ = collect_session_events(&session, "inspect the repo").await;

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 1);
    match &requests[0].messages[0] {
        sapience_model::ModelMessage::System(text) => {
            assert!(!text.contains("Active goals from the current self-update plan:"));
            assert!(!text.contains("Reduce flaky tool handling"));
        }
        other => panic!("expected system message, got {other:?}"),
    }
}

#[tokio::test]
async fn runtime_session_injects_self_update_prompt_into_future_prompts() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![vec![ModelEvent::Completed("done".to_owned())]]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );
    let session = runtime.start_session(SessionId("local-session".to_owned()));
    session
        .set_self_update_prompt(Some(
            "# Execute Sapience Self Update\nUse `self_modify` to patch runtime.".to_owned(),
        ))
        .expect("implementation prompt should be set");

    let _ = collect_session_events(&session, "continue the update").await;

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 1);
    match &requests[0].messages[0] {
        sapience_model::ModelMessage::System(text) => {
            assert!(text.contains("Active self-update implementation task:"));
            assert!(text.contains("# Execute Sapience Self Update"));
            assert!(text.contains("Use `self_modify` to patch runtime."));
        }
        other => panic!("expected system message, got {other:?}"),
    }
}

#[tokio::test]
async fn runtime_session_clear_drops_self_update_prompt_context() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![vec![ModelEvent::Completed("done".to_owned())]]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );
    let session = runtime.start_session(SessionId("local-session".to_owned()));
    session
        .set_self_update_prompt(Some(
            "# Execute Sapience Self Update\nUse `self_modify` to patch runtime.".to_owned(),
        ))
        .expect("implementation prompt should be set");
    session.clear().expect("session should clear");

    let _ = collect_session_events(&session, "continue the update").await;

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 1);
    match &requests[0].messages[0] {
        sapience_model::ModelMessage::System(text) => {
            assert!(!text.contains("Active self-update implementation task:"));
            assert!(!text.contains("# Execute Sapience Self Update"));
        }
        other => panic!("expected system message, got {other:?}"),
    }
}

#[tokio::test]
async fn runtime_emits_prompt_built_with_workspace_instructions() {
    let tempdir = tempdir().expect("tempdir should be created");
    fs::write(
        tempdir.path().join("AGENTS.md"),
        "# Repo Rules\nPrefer tests before edits.\n",
    )
    .expect("agents file should be written");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![vec![ModelEvent::Completed("done".to_owned())]]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );

    let events = super::common::collect_events(&runtime).await;

    assert!(matches!(events[0], TurnEvent::TurnStarted { .. }));
    assert_eq!(
        events[1],
        TurnEvent::PromptBuilt {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message_count: 2,
            available_tool_count: 0,
            project_instruction_path: Some("AGENTS.md".to_owned()),
        }
    );

    let requests = runtime.model_client.requests();
    match &requests[0].messages[0] {
        sapience_model::ModelMessage::System(text) => {
            assert!(text.contains("Repository instructions from AGENTS.md"));
            assert!(text.contains("Prefer tests before edits."));
        }
        other => panic!("expected system message, got {other:?}"),
    }
}
