EXPERIMENT-LOOP DIGEST (injected every 30 min / 60 tool calls; re-read guidance.md if it exists)
- Launch only via `runs.py launch` (baseline + kill rule). Before an SFT data change: draws per example (exposure)
  and samples/s (data cost). Arm and control need distinct artifact names.
- Wait with `runs.py wait` (run_in_background), never a hand-written polling loop.
- Post with `runs.py post PR file`, never `gh api` + a separate lint. Table numbers come from `runs.py table`.
- Report in plain words: define every term the first time. No internal labels for the user.
- Timestamps in logs come from `date`, never guessed.
- A PR meant for merging branches from main with only its change. Launch pads for runs are separate PRs.
- Relabelling or rewriting the model's own outputs (RL targets): check it on partial/failed builds first.
- When a cheaper or more direct implementation is known, build that one first.
- Project scope (guidance.md): judge the network alone; no inference tricks or crutches.
