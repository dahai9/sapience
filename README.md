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
```

### Crate responsibilities

- `sapience-protocol`: shared types and event definitions
- `sapience-model`: model client abstraction
- `sapience-tools`: tool traits and registry
- `sapience-runtime`: session and turn orchestration
- `sapience-cli`: local command-line host

## Design notes

- [Turn loop MVP design](docs/turn-loop-mvp-design.md)

## Runtime config

The CLI looks for `config.toml` at `~/.minicodex/config.toml`.

`EchoModelClient` is no longer used by the CLI. You must configure `OpenAI`.

Example:

```toml
[model]
provider = "openai"

[tools]
toolset = "swe"

[runtime]
base_instruction = "/home/dahai003/repo/codex_learn/codex/prompt/prompt5.5.md"
log_request = false

[openai]
api_key = "sk-..."
model = "gpt-5.4-mini"
base_url = "https://api.openai.com/v1"
```

`tools.toolset` selects one built-in edit/navigation interface:

- `"swe"`: exposes SWE-agent-style navigation and edit tools: `find_file`, `search_file`, `search_dir`, `open`, `goto`, `scroll_down`, `scroll_up`, and `edit`.
- `"codex"`: exposes Codex-style workspace tools: `list_files`, `read_file`, `search_text`, and `apply_patch`.

Both toolsets also expose `exec_command` for non-interactive shell commands in the workspace.

If omitted, `tools.toolset` defaults to `"swe"`.

`runtime.base_instruction` points to the Markdown file used as the base system prompt.
If omitted, the CLI defaults to the sibling checkout's
`codex/prompt/prompt5.5.md`. Relative paths are resolved under `~/.minicodex`;
absolute paths are used as-is.

Set `runtime.log_request = true` to append each model API request to
`~/.minicodex/requests.jsonl` as a pretty-printed JSON object. Relative
`runtime.request_log_path` values are resolved under `~/.minicodex`; absolute paths are
used as-is.

Environment variables still override file-backed OpenAI settings:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `OPENAI_BASE_URL`

If `model.provider` is omitted but an `api_key` is present after env overrides, the CLI infers `openai`.

## Project quality gates

- Formatting is enforced with `cargo fmt`
- Lints are enforced with `cargo clippy -- -D warnings`
- Dependency policy is checked with `cargo deny check`
- Project commands are exposed through `justfile`
