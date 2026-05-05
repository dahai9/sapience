use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Result, anyhow};
use portable_pty::{ChildKiller, CommandBuilder, PtySize, native_pty_system};

const MAX_PROCESSES: usize = 64;
const BUFFER_CAP: usize = 1_048_576; // 1 MB internal buffer
const HALF_CAP: usize = BUFFER_CAP / 2;
const READ_CHUNK: usize = 8192;
/// Max bytes returned per read (head+tail). ~3000 tokens each at ~3 bytes/token.
const MAX_RETURN_BYTES: usize = 20_000;

/// A capped output buffer that preserves head and tail when full.
#[derive(Debug)]
pub struct HeadTailBuffer {
    head: Vec<u8>,
    tail: Vec<u8>,
    total_bytes: usize,
}

impl HeadTailBuffer {
    fn new() -> Self {
        Self {
            head: Vec::with_capacity(HALF_CAP),
            tail: Vec::with_capacity(HALF_CAP),
            total_bytes: 0,
        }
    }

    fn append(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }

        if self.total_bytes < HALF_CAP {
            let space = HALF_CAP - self.total_bytes;
            let take = data.len().min(space);
            self.head.extend_from_slice(&data[..take]);
            self.total_bytes += take;
            if take < data.len() {
                self.tail.extend_from_slice(&data[take..]);
                self.total_bytes += data.len() - take;
            }
        } else {
            self.tail.extend_from_slice(data);
            self.total_bytes += data.len();
            if self.tail.len() > HALF_CAP {
                let excess = self.tail.len() - HALF_CAP;
                self.tail.drain(..excess);
            }
        }
    }

    fn get_since(&self, offset: usize) -> (Vec<u8>, bool) {
        let full = self.to_bytes();
        if offset >= full.len() {
            return (Vec::new(), false);
        }
        let tail = &full[offset..];
        if tail.len() <= MAX_RETURN_BYTES {
            let truncated = self.total_bytes > BUFFER_CAP;
            (tail.to_vec(), truncated)
        } else {
            // Keep head and tail of the new bytes, drop the middle.
            let head_budget = MAX_RETURN_BYTES / 2;
            let tail_budget = MAX_RETURN_BYTES - head_budget;
            let head_end = floor_char_boundary_bytes(tail, head_budget);
            let tail_start = ceil_char_boundary_bytes(tail, tail.len().saturating_sub(tail_budget));
            let mut out = Vec::with_capacity(MAX_RETURN_BYTES + 64);
            out.extend_from_slice(&tail[..head_end]);
            let omitted = tail_start.saturating_sub(head_end);
            out.extend_from_slice(
                format!("\n[output truncated: omitted {omitted} bytes]\n").as_bytes(),
            );
            out.extend_from_slice(&tail[tail_start..]);
            (out, true)
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.head.len() + self.tail.len());
        out.extend_from_slice(&self.head);
        if self.total_bytes > HALF_CAP && !self.tail.is_empty() {
            let omitted = self.total_bytes.saturating_sub(BUFFER_CAP);
            if omitted > 0 {
                out.extend_from_slice(
                    format!("\n[output truncated: omitted {omitted} bytes]\n").as_bytes(),
                );
            }
            out.extend_from_slice(&self.tail);
        }
        out
    }
}

struct ProcessEntry {
    killer: Box<dyn ChildKiller + Send + Sync>,
    writer: Box<dyn Write + Send>,
    output: Arc<Mutex<HeadTailBuffer>>,
    exit_code: Arc<Mutex<Option<i32>>>,
    bytes_reported: usize,
    created_at: Instant,
    cmd: String,
    workdir: String,
}

impl std::fmt::Debug for ProcessEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProcessEntry")
            .field("cmd", &self.cmd)
            .field("workdir", &self.workdir)
            .field("exit_code", &self.exit_code)
            .finish_non_exhaustive()
    }
}

/// Manages PTY-backed interactive shell sessions.
#[derive(Debug)]
pub struct ProcessStore {
    processes: HashMap<String, ProcessEntry>,
    next_id: u64,
}

impl ProcessStore {
    /// Creates an empty process store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            processes: HashMap::new(),
            next_id: 1,
        }
    }

    /// Spawns a command in a PTY session. Returns the session ID.
    pub fn spawn(&mut self, cmd: &str, workdir: &str) -> Result<String> {
        self.evict_if_needed();

        let pty_system = native_pty_system();
        let pty_pair = pty_system
            .openpty(PtySize {
                rows: 24,
                cols: 80,
                ..Default::default()
            })
            .map_err(|e| anyhow!("failed to open PTY: {e}"))?;

        let mut cmd_builder = CommandBuilder::new("/bin/sh");
        cmd_builder.args(["-lc", cmd]);
        cmd_builder.cwd(std::path::Path::new(workdir));

        let child = pty_pair
            .slave
            .spawn_command(cmd_builder)
            .map_err(|e| anyhow!("failed to spawn PTY process: {e}"))?;

        let killer = child.clone_killer();
        let writer = pty_pair
            .master
            .take_writer()
            .map_err(|e| anyhow!("failed to take PTY writer: {e}"))?;
        let reader = pty_pair
            .master
            .try_clone_reader()
            .map_err(|e| anyhow!("failed to clone PTY reader: {e}"))?;

        let output = Arc::new(Mutex::new(HeadTailBuffer::new()));
        let exit_code = Arc::new(Mutex::new(None));

        // Background thread: read PTY output into buffer.
        let output_clone = Arc::clone(&output);
        std::thread::Builder::new()
            .name("pty-reader".into())
            .spawn(move || {
                let mut reader = reader;
                let mut buf = [0u8; READ_CHUNK];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if let Ok(mut out) = output_clone.lock() {
                                out.append(&buf[..n]);
                            }
                        }
                    }
                }
            })
            .ok();

        // Background thread: watch for process exit.
        let exit_code_clone = Arc::clone(&exit_code);
        std::thread::Builder::new()
            .name("pty-exit-watcher".into())
            .spawn(move || {
                let mut child = child;
                let status = child.wait();
                let code = status.ok().map(|s| s.exit_code().cast_signed());
                if let Ok(mut ec) = exit_code_clone.lock() {
                    *ec = code;
                }
            })
            .ok();

        let id = format!("proc-{}", self.next_id);
        self.next_id += 1;

        self.processes.insert(
            id.clone(),
            ProcessEntry {
                killer,
                writer,
                output,
                exit_code,
                bytes_reported: 0,
                created_at: Instant::now(),
                cmd: cmd.to_owned(),
                workdir: workdir.to_owned(),
            },
        );

        Ok(id)
    }

    /// Reads new output from a session since the last read.
    pub fn read_output(&mut self, session_id: &str) -> Result<(String, bool, Option<i32>)> {
        let entry = self
            .processes
            .get(session_id)
            .ok_or_else(|| anyhow!("unknown session: {session_id}"))?;

        let output = entry
            .output
            .lock()
            .map_err(|_| anyhow!("output buffer poisoned"))?;
        let (bytes, truncated) = output.get_since(entry.bytes_reported);
        let text = String::from_utf8_lossy(&bytes).to_string();
        drop(output);

        let exit_code = *entry
            .exit_code
            .lock()
            .map_err(|_| anyhow!("exit_code poisoned"))?;
        let still_running = exit_code.is_none();

        let entry = self
            .processes
            .get_mut(session_id)
            .ok_or_else(|| anyhow!("unknown session: {session_id}"))?;
        entry.bytes_reported += bytes.len();

        let text = super::shell::strip_osc_sequences(&text);
        let text = super::shell::strip_ansi_sequences(&text);

        let display = if truncated {
            format!("{text}\n[output may be truncated]")
        } else {
            text
        };

        Ok((display, still_running, exit_code))
    }

    /// Writes input to a session's stdin.
    pub fn write_input(&mut self, session_id: &str, input: &str) -> Result<()> {
        let entry = self
            .processes
            .get_mut(session_id)
            .ok_or_else(|| anyhow!("unknown session: {session_id}"))?;

        let data = if input.ends_with('\n') {
            input.as_bytes().to_vec()
        } else {
            let mut buf = Vec::with_capacity(input.len() + 1);
            buf.extend_from_slice(input.as_bytes());
            buf.push(b'\n');
            buf
        };

        entry
            .writer
            .write_all(&data)
            .map_err(|e| anyhow!("failed to write to session {session_id}: {e}"))?;

        Ok(())
    }

    fn evict_if_needed(&mut self) {
        if self.processes.len() < MAX_PROCESSES {
            return;
        }

        let mut oldest_exited: Option<String> = None;
        let mut oldest_any: Option<(String, Instant)> = None;

        for (id, entry) in &self.processes {
            let is_exited = entry.exit_code.lock().ok().and_then(|ec| *ec).is_some();

            if is_exited
                && oldest_exited
                    .as_ref()
                    .and_then(|oid| self.processes.get(oid))
                    .is_none_or(|prev| entry.created_at < prev.created_at)
            {
                oldest_exited = Some(id.clone());
            }

            if oldest_any
                .as_ref()
                .is_none_or(|(_, t)| entry.created_at < *t)
            {
                oldest_any = Some((id.clone(), entry.created_at));
            }
        }

        let victim = oldest_exited.or_else(|| oldest_any.map(|(id, _)| id));
        if let Some(id) = victim
            && let Some(mut entry) = self.processes.remove(&id)
        {
            let _ = entry.killer.kill();
        }
    }
}

impl Default for ProcessStore {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ProcessStore {
    fn drop(&mut self) {
        for (_, mut entry) in self.processes.drain() {
            let _ = entry.killer.kill();
        }
    }
}

fn floor_char_boundary_bytes(bytes: &[u8], mut index: usize) -> usize {
    index = index.min(bytes.len());
    while index > 0 && std::str::from_utf8(&bytes[..index]).is_err() {
        index -= 1;
    }
    index
}

fn ceil_char_boundary_bytes(bytes: &[u8], mut index: usize) -> usize {
    index = index.min(bytes.len());
    while index < bytes.len() && std::str::from_utf8(&bytes[..=index]).is_err() {
        index += 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_tail_buffer_append_within_cap() {
        let mut buf = HeadTailBuffer::new();
        buf.append(b"hello ");
        buf.append(b"world");
        let (data, truncated) = buf.get_since(0);
        assert_eq!(String::from_utf8_lossy(&data), "hello world");
        assert!(!truncated);
    }

    #[test]
    fn head_tail_buffer_get_since_offset() {
        let mut buf = HeadTailBuffer::new();
        buf.append(b"aaa");
        let _ = buf.get_since(0); // consume
        buf.append(b"bbb");
        let (data, _) = buf.get_since(3);
        assert_eq!(String::from_utf8_lossy(&data), "bbb");
    }

    #[test]
    fn process_store_spawn_and_read() {
        let mut store = ProcessStore::new();
        let id = store.spawn("echo hello", "/tmp").expect("should spawn");
        std::thread::sleep(std::time::Duration::from_millis(500));
        let (text, running, exit_code) = store.read_output(&id).expect("should read");
        assert!(text.contains("hello"), "output was: {text}");
        assert!(!running);
        assert_eq!(exit_code, Some(0));
    }

    #[test]
    fn process_store_write_input() {
        let mut store = ProcessStore::new();
        let id = store.spawn("cat", "/tmp").expect("should spawn cat");
        std::thread::sleep(std::time::Duration::from_millis(300));
        store.write_input(&id, "ping").expect("should write");
        std::thread::sleep(std::time::Duration::from_millis(300));
        let (text, running, _) = store.read_output(&id).expect("should read");
        assert!(text.contains("ping"), "output was: {text}");
        assert!(running);
    }

    #[test]
    fn process_store_eviction() {
        let mut store = ProcessStore::new();
        for i in 0..64 {
            let id = store
                .spawn(&format!("echo {i}"), "/tmp")
                .expect("should spawn");
            std::thread::sleep(std::time::Duration::from_millis(50));
            let _ = store.read_output(&id);
        }
        assert_eq!(store.processes.len(), 64);
        let _ = store.spawn("echo overflow", "/tmp").expect("should spawn");
        assert_eq!(store.processes.len(), 64);
    }
}
