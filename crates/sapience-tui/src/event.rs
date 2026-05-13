//! Bridge between async runtime events and synchronous TUI event loop.

use sapience_protocol::TurnEvent;
use sapience_runtime::self_update::{
    IdleSelfUpdateTickReport, SelfUpdateExecutionReport, SelfUpdateOrchestratorReport,
    UpdateProposal,
};
use tokio::sync::mpsc;
use tokio::task::{AbortHandle, JoinHandle};
use tokio_stream::StreamExt;

/// Result payload from a background self-update task.
pub enum SelfUpdateTaskOutcome {
    /// Verification-only task completed.
    Verification {
        /// Proposal that was verified.
        proposal: Box<UpdateProposal>,
        /// Verification report.
        report: Box<SelfUpdateExecutionReport>,
    },
    /// Full self-update run completed.
    Run(Box<SelfUpdateOrchestratorReport>),
    /// Idle watch stopped without an error.
    IdleWatchStopped,
}

/// Events consumed by the TUI event loop.
pub enum TuiEvent {
    /// A crossterm terminal input event (key press, resize, etc.).
    Input(crossterm::event::Event),
    /// A `TurnEvent` forwarded from the runtime stream.
    TurnEvent {
        /// Forwarder id that produced this event.
        forwarder_id: u64,
        /// Runtime event payload.
        event: TurnEvent,
    },
    /// Periodic tick for animations (spinner, cursor blink).
    Tick,
    /// The runtime turn stream has ended.
    TurnStreamClosed {
        /// Forwarder id that closed.
        forwarder_id: u64,
    },
    /// A background self-update task finished.
    SelfUpdateTaskFinished {
        /// Task id that produced this event.
        task_id: u64,
        /// Task result or formatted error message.
        outcome: Box<Result<SelfUpdateTaskOutcome, String>>,
    },
    /// A background idle watch tick completed.
    SelfUpdateIdleTick {
        /// Task id that produced this event.
        task_id: u64,
        /// Tick ordinal within the watch.
        tick: u32,
        /// Idle scheduler report.
        report: Box<IdleSelfUpdateTickReport>,
    },
}

/// Handle for an in-flight runtime turn forwarder.
pub struct TurnForwarder {
    id: u64,
    abort_handle: AbortHandle,
    _join_handle: JoinHandle<()>,
}

impl TurnForwarder {
    /// Returns the forwarder id.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Aborts the runtime turn.
    pub fn abort(&self) {
        self.abort_handle.abort();
    }
}

/// Spawns a tokio task that forwards `TurnEvent`s from a `RunningTurn` to the TUI channel.
pub fn spawn_turn_forwarder(
    forwarder_id: u64,
    mut turn: sapience_runtime::RunningTurn,
    tx: mpsc::Sender<TuiEvent>,
) -> TurnForwarder {
    let abort_handle = turn.abort_handle();
    let join_handle = tokio::spawn(async move {
        while let Some(event) = turn.events_mut().next().await {
            if tx
                .send(TuiEvent::TurnEvent {
                    forwarder_id,
                    event,
                })
                .await
                .is_err()
            {
                break;
            }
        }
        let _ = tx.send(TuiEvent::TurnStreamClosed { forwarder_id }).await;
    });

    TurnForwarder {
        id: forwarder_id,
        abort_handle,
        _join_handle: join_handle,
    }
}
