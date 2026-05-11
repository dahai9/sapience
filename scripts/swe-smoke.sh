#!/usr/bin/env bash
set -euo pipefail

root="${SAPIENCE_SWE_SMOKE_ROOT:-$(mktemp -d /tmp/sapience-swe-smoke.XXXXXX)}"
repo="$root/repo"
instance="$root/instance.json"
prediction="$root/predictions.jsonl"
events="$root/events.jsonl"
max_iterations="${SAPIENCE_SWE_SMOKE_MAX_ITERATIONS:-20}"

mkdir -p "$repo/src" "$repo/tests"

cat >"$repo/Cargo.toml" <<'TOML'
[package]
name = "sapience-swe-smoke"
version = "0.1.0"
edition = "2024"

[lib]
path = "src/lib.rs"
TOML

cat >"$repo/.gitignore" <<'GITIGNORE'
/target/
GITIGNORE

cat >"$repo/src/lib.rs" <<'RS'
pub fn normalize_title(value: &str) -> String {
    value.to_lowercase()
}
RS

cat >"$repo/tests/titlecase.rs" <<'RS'
use sapience_swe_smoke::normalize_title;

#[test]
fn normalize_title_trims_and_title_cases() {
    assert_eq!(normalize_title("  hello WORLD  "), "Hello World");
}
RS

git -C "$repo" init -q
git -C "$repo" config user.email sapience@example.invalid
git -C "$repo" config user.name SapienceSmoke
cargo generate-lockfile --manifest-path "$repo/Cargo.toml"
git -C "$repo" add .gitignore Cargo.lock Cargo.toml src/lib.rs tests/titlecase.rs
git -C "$repo" commit -q -m base
base_commit="$(git -C "$repo" rev-parse HEAD)"

cat >"$instance" <<JSON
{
  "instance_id": "sapience-smoke__titlecase-rs-1",
  "repo": "sapience/smoke",
  "base_commit": "$base_commit",
  "workspace": "$repo",
  "problem_statement": "The function normalize_title in src/lib.rs should trim surrounding whitespace and return title-cased words. The current implementation lowercases the string and leaves whitespace behavior wrong. Fix the implementation only. Validate with cargo test."
}
JSON

echo "SWE smoke workspace: $repo"
echo "Expected initial failure:"
cargo test --manifest-path "$repo/Cargo.toml" || true

echo "Running sapience SWE smoke..."
cargo run -p sapience-cli -- \
  --json \
  --require-clean-worktree \
  --max-model-iterations "$max_iterations" \
  --workspace "$repo" \
  --swe-bench-instance "$instance" \
  --swe-bench-prediction "$prediction" \
  | tee "$events"

echo "Verifying final fixture tests..."
cargo test --manifest-path "$repo/Cargo.toml"
test -s "$prediction"

echo "SWE smoke completed."
echo "score=1"
echo "Events: $events"
echo "Prediction: $prediction"
