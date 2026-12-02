#!/usr/bin/env bash
# Run a command in a worktree against that worktree's own venv and extension
# build, so it can't rebuild factorion_rs under another tree's running tests.
#   bash .claude/skills/experiment-loop/wt.sh <worktree> python -m pytest tests/test_rl.py -q
# Full output of the last run: <worktree>/.wt-last.log
set -euo pipefail
tree=$(cd "$1" && pwd); shift
export UV_PROJECT_ENVIRONMENT="$tree/.venv"
cd "$tree"
[ -x .venv/bin/python ] || uv sync --frozen -q
# Importing factorion rebuilds a stale extension; denoise imports
# factorion_rs first and would load the stale one.
uv run --frozen python -c "import factorion" >/dev/null
# The full output also lands in .wt-last.log, so a failure piped through
# `tail` can still be read.
uv run --frozen "$@" 2>&1 | tee "$tree/.wt-last.log"
exit "${PIPESTATUS[0]}"
