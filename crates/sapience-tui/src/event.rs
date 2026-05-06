//! Bridge between async runtime events and synchronous TUI event loop.

use sapience_protocol::TurnEvent;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;

/// Events consumed by the TUI event loop.
pub enum TuiEvent {
    /// A crossterm terminal input event (key press, resize, etc.).
    Input(crossterm::event::Event),
    /// A `TurnEvent` forwarded from the runtime stream.
    TurnEvent(TurnEvent),
    /// Periodic tick for animations (spinner, cursor blink).
    Tick,
    /// The runtime turn stream has ended.
    TurnStreamClosed,
}

/// Spawns a tokio task that forwards `TurnEvent`s from a `RunningTurn` to the TUI channel.
pub fn spawn_turn_forwarder(
    mut turn: sapience_runtime::RunningTurn,
    tx: mpsc::Sender<TuiEvent>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(event) = turn.events_mut().next().await {
            if tx.send(TuiEvent::TurnEvent(event)).await.is_err() {
                break;
            }
        }
        let _ = tx.send(TuiEvent::TurnStreamClosed).await;
    })
}
