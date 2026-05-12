# Repository Guidelines

## Project Structure & Module Organization

This repository is a Rust workspace for the `sapience` coding agent.

- `crates/sapience-protocol`: shared runtime types such as session IDs, user input, and turn events.
- `crates/sapience-model`: model client abstractions and bootstrap model implementations.
- `crates/sapience-tools`: tool traits, specs, registry, and tool execution boundaries.
- `crates/sapience-runtime`: turn orchestration and runtime coordination.
- `crates/sapience-cli`: local CLI host for running the agent.
- `.cargo/config.toml`: local Cargo configuration.
- `flake.nix`: optional NixOS development shell.

Keep crate boundaries intentional. Shared types belong in `sapience-protocol`; orchestration logic belongs in `sapience-runtime`.

## Build, Test, and Development Commands

Use `just` as the primary command entrypoint:

- `just fmt`: format all Rust code with `cargo fmt --all`.
- `just check`: run `cargo check --workspace --all-targets`.
- `just clippy`: run Clippy with `-D warnings`.
- `just test`: run `cargo test --workspace`.
- `just deny`: run dependency and license checks with `cargo deny check`.
- `just ci`: run the full local verification pipeline.
- `just run -- "describe the task"`: start the CLI crate.

On NixOS, prefer `nix develop` first so `just`, `cargo-deny`, `clippy`, and `rustfmt` are always available.

## Coding Style & Naming Conventions

- Follow the latest stable Rust toolchain from `rust-toolchain.toml`.
- Use `cargo fmt` and do not hand-format around rustfmt.
- Keep Clippy clean; warnings are treated as failures.
- Use snake_case for functions and modules, PascalCase for types, and kebab-case for crate names.
- Keep modules focused. Add new crates or modules instead of growing one file into a catch-all.

## Testing Guidelines

Prefer test-driven development for new behavior and bug fixes:

- Write or update a failing test first.
- Make the smallest code change that turns the test green.
- Refactor only after the test passes and keep the behavior covered.

Add unit tests close to the code they validate. Prefer whole-object assertions over field-by-field checks when practical, and use `pretty_assertions::assert_eq` when clearer diffs help.

Run tests in layers:

- Start with the crate you changed, for example `cargo test -p sapience-runtime`.
- Run `just test` when a change touches shared crates or cross-crate behavior.
- Run `just ci` before opening a PR or merging larger changes.

For self-update work, keep the runtime, CLI, tools, and README in sync. Verify the
full loop with the smallest relevant crate tests first, then `just ci`; when the
change affects self-update planning or rollback behavior, also check the changelog
and scorecard paths in `crates/sapience-runtime/src/self_update.rs`.
When the gate semantics change, keep baseline verification and SWE smoke separate:
the candidate verification path should not reuse the smoke command as a regular
verification step, and tests should cover both ordinary score regression and SWE
smoke regression.
When documenting self-update flags, state clearly whether a flag affects reporting
only or affects accept/reject behavior, and keep README examples aligned with that
split.
Keep `crates/sapience-runtime/src/self_update.rs` focused on implementation and
move broad self-update coverage into `crates/sapience-runtime/src/self_update_test.rs`
when the test surface grows. The `self_modify` tool must stay sandboxed, validate
patches before apply, and require tests after apply; do not rely on interactive
PTY shell flows for self-update paths.
If an external SWE-bench harness is configured, prefer official aggregate report
paths for the gate and record the harness artifacts, changelog, and attempt ledger
alongside the run.

Avoid mutating global process environment in tests when you can pass dependencies explicitly. Be patient with Rust builds and test runs; a slow compile is normal and not a reason to interrupt the command.

## Commit & Pull Request Guidelines

Write concise, imperative commit messages, for example `Add tool registry bootstrap`. Keep each commit atomic and scoped to one logical change. If a task spans distinct change types, split them into separate commits when each piece can stand on its own, for example docs vs. code. PRs should explain the user-visible goal, list verification steps, and note any follow-up work or known gaps.

For self-update changes, include the audit trail in the review: baseline vs. candidate
verification results, any rollback decision, and the path to the written changelog or
scorecard artifact.

## Environment & Configuration Notes

Do not assume tools are globally installed. Document any new dependency in `README.md`, `justfile`, and `flake.nix` if it should be part of the standard workflow.
