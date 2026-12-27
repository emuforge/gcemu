#!/usr/bin/env bash
# Runs every check that CI runs, and stops at the first that fails.
# With names, runs only those parts: tools/check.sh format clippy.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo "check: $*" >&2; "$@"; }
format() { step cargo fmt --all --check; }
clippy() { step cargo clippy --workspace --all-targets -- -D warnings; }
tests() { step cargo test --workspace; }
licenses() { step cargo deny check; }
markdown() { step forge-docs check .; }

parts=(format clippy tests licenses markdown)
if (($# == 0)); then set -- "${parts[@]}"; fi
for part in "$@"; do
  [[ " ${parts[*]} " == *" $part "* ]] || { echo "check: '$part' is not one of: ${parts[*]}" >&2; exit 2; }
done
for part in "$@"; do "$part"; done
echo "check: all passed ($*)" >&2
