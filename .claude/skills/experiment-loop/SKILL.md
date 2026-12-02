---
name: experiment-loop
description: Protocol and tools for running many /ci training experiments autonomously — launching each with a baseline and a pre-declared kill rule, checking every running run against its baseline at matched samples/steps, catching data-bound or tunnelled experiments, and posting result tables pasted from W&B. Use for any multi-experiment research session, before the first `/ci sft` or `/ci rl` launch, and whenever reporting or closing an experiment.
---

# Running experiments without wasting the day

Each rule below exists because skipping it cost real GPU-hours in an earlier
session. `runs.py` enforces the mechanical ones; the rest are a checklist.

## 0. Before the first experiment

Write the **absolute** target into the session's remit (a number on a metric
that measures the goal itself) and confirm it with the user. A generator's
reference factories are minimal, so "beats the reference" is never the bar.
Lead every report with the absolute metric (for density: `val/active@N`, the
share of buildable tiles a build's throughput needs).

## 1. Before each launch

- **Data cost.** For a change to the training stream, time `sft.build_lesson`
  per factory for the new mix against the plain mix. Anything over ~2× the
  plain cost risks starving the GPU (a 4× mix ran at 715 samples/s instead
  of 1,600). Fix that before launching, or launch knowing it will be slow.
- **Exposure.** For a change that widens the data (more recipes, more kinds),
  compute how often training sees each pattern at the sample budget, against
  the baseline. Seven times more patterns at the same budget means seven times
  fewer views of each; expect the old kinds to fall before the new ones rise.
- **The ladder.** Default to 5M with a kill rule that bites at 1–2M, so a bad
  idea costs about 20 minutes. Anything that could exceed 2 GPU-hours (a 10M+
  SFT, an RL run on a slow GPU) needs the user's sign-off first.
- **Family.** If the idea family already has two runs without a win, the next
  run must test a different hypothesis, not a variant of the last one.

## 2. Launch through `runs.py`

```bash
R=.claude/skills/experiment-loop/runs.py
uv run python $R launch 532 "sft --num-samples 5M" \
    --baseline 62oja044 --metric val/thput@8 --kill=-0.05@2M --family tight-data --note "why this run"
```

Before posting, it refuses if the PR head differs from your local worktree or
holds conflict markers. It also pins the GPU type to an RTX 6000 Ada
(otherwise a run can land on a GPU 3× slower and cross 2 GPU-hours). It
reposts once if the comment gets no 👀, waits for the launch comment, and
records the run with its baseline, metric, kill rule and family in
`.git/experiment-runs.json`. Register a run launched another way with
`runs.py track`.

## 3. While runs train

An arm and its control usually share a command, but an SFT run names its
checkpoint artifact by config alone, and each upload deletes the artifact's
older versions. So twins launched together can delete each other's
checkpoint (it happened). Give the arm's branch a distinct
`sft._artifact_name`; `launch` warns when a running run has the same command.

Run `uv run python $R check` at every poll. For each running run it prints
the metric against the baseline at matched x, and it flags:

- **KILL RULE HIT**: kill the pod (`/ci kill <pod>`) unless the run's note
  explains why not;
- **SLOW**: under 80% of the baseline's samples/s or steps/s;
- **FAMILY WARNING**: two or more runs in a family without a win;
- **SELF-CHECK OVERDUE**: an hour since the last self-check. Scheduled
  reminders only arrive when a turn ends, so a long turn never sees them.
  This check fires inside the turn. Answer it in the idea log, then run
  `runs.py selfcheck --done`.

## 4. Reporting and closing

- **Paste numbers, never type them.** Every number in a PR comment, issue or
  digest comes from `runs.py table label:run ... metric ...` (or another tool's
  output) in the same turn:

  ```bash
  uv run python $R table base:62oja044 pr:797g6b2w val/thput@8 val/active@8
  ```

  Twice in one day, numbers quoted from memory into a closing comment were
  wrong.
- **Trace every number in the prose.** Then run `runs.py lint <comment.md>`.
  It lists each number in the prose that no pasted table or code block
  contains: a rounding, a percentage, or a misreading. Trace each one before
  posting. A correctly pasted table was once followed by prose claiming 3%
  where it showed 0.00. Lint and post in separate steps: read the lint output
  before posting. Lint exits 1 when it flags anything, so a chained
  `lint && post` refuses to post.
- **Build comment bodies without the shell expanding them.** Write the body
  with a file tool, or use a quoted heredoc (`<<'EOF'`). In an unquoted heredoc,
  a markdown code span such as `` `active` `` runs as a command and silently
  posts a blank.
- **Judge on the difference curve** (see CLAUDE.md, "Reading a compare"), not
  on the endpoint.
- **Close the record** with `runs.py close <run> win|flat|loss|killed`, close
  a mediocre PR, and add its line to `docs/EXPERIMENTS.md`.

## 5. Worktrees and sub-agents

Every worktree shares the main `.venv`, and importing `factorion` from a tree
whose Rust sources differ from the installed extension rebuilds it for
everyone. Tests running in another tree then fail spuriously. Run anything in
a worktree through the wrapper, which gives it its own venv (built in about
30 s, hardlinked from uv's cache):

```bash
bash .claude/skills/experiment-loop/wt.sh <worktree> python -m pytest tests/test_rl.py -q
```

Put that line in every sub-agent brief that runs code in its own worktree.

## Staying on the rules in a long session

Rules read once at the start get forgotten. Every slip below was already a
written rule when it happened.

- **Install the reminder hook.** `remind.py` injects `DIGEST.md` into the
  transcript every 30 minutes or 60 tool calls. Enable it in
  `.claude/settings.local.json` (PostToolUse, matcher `*`, command
  `python3 "$CLAUDE_PROJECT_DIR/.claude/skills/experiment-loop/remind.py"`).
  Keep `DIGEST.md` to the rules that were actually broken.
- **Wait with `runs.py wait`** (in the background). It returns at the first
  finish, kill-rule hit or stuck launch. Hand-written polling loops missed
  events twice: one waited for two finishes in a single poll, and one was
  detached so it could never notify.
- **Post with `runs.py post PR file`.** It refuses while lint flags numbers
  you haven't marked `--traced`. Linting and posting in one shell command
  once posted an imprecise number.
- **Report in plain words.** Define every term the first time you use it in
  a message to the user. Internal labels such as "open packed grids" meant
  nothing to them.
- **Keep merge PRs and launch pads apart.** A PR meant for merging branches
  from main with only its change. Run launches go on separate branches, so
  a result never turns a mergeable PR into an experiment log.

## One change per PR (hard rule)

A PR holds exactly one change, branched from main. If it truly needs another
open PR, branch it from that PR's branch, set that branch as its base, and
make its first body line `Depends on #N`. Nothing else is allowed:

- no merging a harness or experiment branch into a PR;
- no stacking a PR on another one without declaring it;
- no adding a second change to a PR because a run needs both. Give the run a
  launch branch of its own, and keep the changes in their own PRs.

Why: one day of runs stacked on a shared harness branch left every PR carrying
every other PR's commits. None could be merged, and no result could be
attributed to one change.

**Launch pads.** When a run needs a combination, such as a PR under test plus a
setting from another PR (a grid size, say), open a launch pad: a PR whose
body starts with `Launch pad: <PRs> — not for merging`. Its branch only
combines open PRs' commits, cherry-picked onto main. Arm and control pads
differ by exactly the change under test. Close the pads when the runs end.

`runs.py audit` lists every violation (including a launch pad holding a
commit no open PR holds), `check` prints them as PR HYGIENE lines
at every poll, and `launch` refuses a PR that fails it. Fix a violation before
anything else.
