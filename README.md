# sapience

`sapience` is a local-first Rust coding agent workspace. The initial goal is to build a
small, inspectable runtime that can accept a user task, operate inside a controlled
workspace, and expose its progress as a stream of events.

## Development baseline

This repository treats these tools as part of the baseline environment:

- Latest stable Rust via `rust-toolchain.toml`
- `rustfmt`
- `clippy`
- `cargo-deny`
- `just`

We keep these tools explicit so the runtime is not forced to guess which commands are
available on each machine.

## NixOS and flake workflow

If you are on NixOS, the intended entrypoint is:

```bash
nix develop
```

That shell provides:

- Latest stable Rust toolchain
- `just`
- `cargo-deny`
- `pkg-config`
- `openssl`

Then use:

```bash
just fmt
just clippy
just test
just deny
```

If you want the flake to pick up a newer stable toolchain, update the lockfile:

```bash
nix flake update
```

## Non-Nix setup

If you are not using Nix, install the baseline tools explicitly:

```bash
rustup toolchain install stable --component rustfmt --component clippy
cargo install just cargo-deny
rustup default stable
```

After that, the normal workflow is:

```bash
just fmt
just check
just clippy
just test
just deny
```

## Workspace layout

```text
crates/
  sapience-cli/
  sapience-model/
  sapience-protocol/
  sapience-runtime/
  sapience-tools/
  sapience-tui/
scripts/
  swe-smoke.sh
```

### Crate responsibilities

- `sapience-protocol`: shared types and event definitions
- `sapience-model`: model client abstraction
- `sapience-tools`: tool traits and registry
- `sapience-runtime`: session and turn orchestration
- `sapience-cli`: local command-line host
- `sapience-tui`: terminal UI host for interactive local sessions

## Design notes

- [Turn loop MVP design](docs/turn-loop-mvp-design.md)

## Runtime config

The CLI looks for `config.toml` at `~/.minicodex/config.toml`.

`EchoModelClient` is no longer used by the CLI. You must configure a model provider
(`openai` or `anthropic`).

Example (OpenAI):

```toml
[model]
provider = "openai"

[tools]
toolset = "swe"

[runtime]
base_instruction = "/path/to/custom/base-instruction.md"
log_request = false
max_model_iterations = 256

[openai]
api_key = "sk-..."
model = "gpt-5.4-mini"
base_url = "https://api.openai.com/v1"
reasoning_effort = "xhigh"
text_verbosity = "low"
```

Example (Anthropic):

```toml
[model]
provider = "anthropic"

[anthropic]
api_key = "sk-ant-..."
model = "claude-sonnet-4-20250514"
base_url = "https://api.anthropic.com"
```

`tools.toolset` selects one built-in edit/navigation interface:

- `"swe"`: exposes SWE-agent-style navigation and edit tools: `find_file`, `search_file`, `search_dir`, `open`, `goto`, `scroll_down`, `scroll_up`, and `edit`.
- `"codex"`: exposes Codex-style workspace tools: `list_files`, `read_file`, `search_text`, and `apply_patch`.

Both toolsets also expose `exec_command` for non-interactive shell commands in the workspace.
It defaults to a 30 second timeout and accepts `timeout_ms` up to 600000 for full
test suites. Large stdout/stderr values keep both the beginning and end of the output
so failure summaries near the tail remain visible.

For automation, pass `--json` or `--output jsonl` before the prompt to stream
`TurnEvent` values as JSON lines. Batch mode returns a non-zero exit status if the
turn emits `TurnFailed`. Long benchmark prompts can be supplied with
`--prompt-file /path/to/task.md`; per-run model-loop budgets can be overridden with
`--max-model-iterations 256`.

For a SWE-bench-style instance JSON object, pass it directly:

```bash
cargo run -p sapience-cli -- --workspace /path/to/checkout --json --require-clean-worktree --max-model-iterations 256 --swe-bench-instance instance.json --swe-bench-prediction predictions.jsonl
```

For a batch of prepared instance checkouts, use a JSONL file or a JSON array. The
workspace root should contain one checkout directory per `instance_id`; an instance
can also set a string `workspace` field to override that relative path.

```bash
cargo run -p sapience-cli -- --json --require-clean-worktree --max-model-iterations 256 --swe-bench-instances verified.jsonl --swe-bench-workspace-root /path/to/checkouts --swe-bench-prediction predictions.jsonl --swe-bench-report report.jsonl
```

`--swe-bench-prediction` appends a JSONL prediction containing `instance_id`,
`model_name_or_path`, and the current workspace patch. It uses a temporary git index
so newly created files are included without mutating the repository index.
`--swe-bench-report` appends per-instance `completed` / `failed` status records for
batch runs.
`--require-clean-worktree` fails before the run if the checkout already has tracked
or untracked changes, which helps keep predictions from mixing multiple attempts.

If omitted, `tools.toolset` defaults to `"swe"`.

To run a small end-to-end SWE smoke test against the configured model provider:

```bash
just swe-smoke
```

The smoke creates a temporary Rust fixture, confirms the initial `cargo test`
failure, runs `sapience-cli` with the default `"swe"` toolset, writes JSONL events
and a SWE-bench-style prediction file, then verifies the fixture tests pass. It
requires a working `~/.minicodex/config.toml` model configuration and network
access to the configured provider.

`runtime.base_instruction` points to the Markdown file used as the base system prompt.
If omitted, the runtime uses the default prompt compiled from
`crates/sapience-runtime/prompt/prompt5.5.md`. Relative paths are resolved under
`~/.minicodex`; absolute paths are used as-is.

`runtime.max_model_iterations` bounds the number of model requests inside one turn.
It defaults to 128. Raise it for SWE-bench-style repair runs that need many inspect,
edit, and test cycles; setting it to 0 is rejected.

Set `runtime.log_request = true` to append each model API request to
`~/.minicodex/requests.jsonl` as a pretty-printed JSON object. Relative
`runtime.request_log_path` values are resolved under `~/.minicodex`; absolute paths are
used as-is.

Environment variables still override file-backed settings:

OpenAI:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `OPENAI_BASE_URL`
- `OPENAI_REASONING_EFFORT`: one of `none`, `low`, `medium`, `high`, or `xhigh`
- `OPENAI_TEXT_VERBOSITY`: one of `low`, `medium`, or `high`

Anthropic:

- `ANTHROPIC_API_KEY`
- `ANTHROPIC_MODEL`
- `ANTHROPIC_BASE_URL`

If `model.provider` is omitted, the CLI infers the provider from whichever API key is
present (`OPENAI_API_KEY` → `openai`, `ANTHROPIC_API_KEY` → `anthropic`).

## Self-update CLI

The CLI includes a traceable self-update flow for planning, verifying, and running
code changes from either a feature request or runtime/history signals. It can build a
goal-driven proposal, run baseline-vs-candidate verification, enforce the SWE smoke
gate in the update cycle, write a changelog, and roll back or commit according to
explicit flags.

```bash
cargo run -p sapience-cli -- --self-update-plan --json "improve flaky tool handling"
cargo run -p sapience-cli -- --self-update-idle-check --self-update-idle-seconds 120 "tool failed in sandbox"
cargo run -p sapience-cli -- --self-update-run --self-update-candidate-command "just ci" --self-update-include-swe-smoke --self-update-rollback-on-reject "validate current self-update gates"
```

- `--self-update-plan "<request>"` builds a proposal from a feature request.
- `--self-update-from-history --self-update-execute-verification "<history>"` turns
  history into a proposal and runs verification without a full candidate cycle.
- `--self-update-run --self-update-candidate-command "<cmd>" ... "<request>"` runs a
  full candidate cycle, with optional `--self-update-rollback-on-reject`,
  `--self-update-commit-on-accept`, and `--self-update-changelog`. The run path
  always enforces the baseline-vs-candidate SWE smoke gate before accepting an
  update.
- `--self-update-include-swe-smoke` keeps the smoke result in the report output for
  standalone verification and idle modes.
- In interactive mode, `/self-update` triggers the same proposal flow, and idle
  history checks can propose or run updates after `--self-update-idle-*` thresholds.
- Candidate commands are executed through the same sandbox-aware command plan used by
  Sapience tools. `--self-update-commit-on-accept` is opt-in; without it, accepted
  updates write the configured changelog but do not create a git commit.

## Project quality gates

- Formatting is enforced with `cargo fmt`
- Lints are enforced with `cargo clippy -- -D warnings`
- Dependency policy is checked with `cargo deny check`
- Project commands are exposed through `justfile`
