#!/usr/bin/env bash
# Run a command in a worktree against that worktree's own venv and extension
# build, so it can't rebuild factorion_rs under another tree's running tests.
#   bash .claude/skills/experiment-loop/wt.sh <worktree> python -m pytest tests/test_rl.py -q
set -euo pipefail
tree=$(cd "$1" && pwd); shift
export UV_PROJECT_ENVIRONMENT="$tree/.venv"
cd "$tree"
[ -x .venv/bin/python ] || uv sync --frozen -q
# Importing factorion rebuilds a stale extension; denoise imports
# factorion_rs first and would load the stale one.
uv run --frozen python -c "import factorion" >/dev/null
exec uv run --frozen "$@"
