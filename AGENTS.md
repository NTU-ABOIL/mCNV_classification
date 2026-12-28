---
description: Persistent DGX Spark training workflow using detached tmux sessions with side-by-side GPU/RAM/temperature monitoring panes
---

# DGX Spark Training Rules

1. **Always run training / long jobs (> 5 minutes) inside a detached `tmux` session** on the DGX Spark (`NVIDIA GB10`) — never as an ephemeral foreground/background agent task that can be canceled when the user closes their laptop or the server restarts. **Jobs shorter than 5 minutes can run directly without `tmux`.**
2. **Always open monitoring panes in the preferred layout** (use `tmux new-session -d -s <name> -x 220 -y 55 ...` and `split-window -l ...%`, not `-p`):
   - **Top pane (100% width, 75% height)**: `nvitop` (live GPU utilization, temperature, power, processes, CPU/RAM).
   - **Bottom-left pane (65% width, 25% height)**: training command piped through `tee <logfile>` ending with `; exec bash` so final output stays visible after completion.
   - **Bottom-right pane (35% width, 25% height)**: `watch -n 2 'free -h; echo; nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv'` (monitors GB10 unified RAM `available` alongside GPU temp/util/power).
3. **Python interpreter**: Use `/srv/mCNV_ML/Swin_Meta/.venv_Swin/bin/python` directly in training scripts so runs do not depend on an activated shell environment.
4. **Large directories**: Do not index or copy `checkpoints/` or `Multimodal_outputs/`.
