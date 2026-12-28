---
description: Team workspace layout, shared paths, and persistent DGX Spark training workflow
---

# Team Workspace & Shared Paths (`/srv/mCNV_ML`)

Members: **CBChueh** (`cbchueh`), **Ricky** (`ricky`), **Webbie** (`Webbie`) — shared Linux group `ABOIL`.

- **Dataset (read-only)**: `/srv/mCNV_ML/data/Correct_Preprocessed_delete` (compat symlink at `/srv/mCNV_ML/Correct_Preprocessed_delete`). Never modify or delete files under `/srv/mCNV_ML/data/`.
- **Shared heavy artifacts** (group `ABOIL`, setgid + default ACL):
  - Checkpoints: `/srv/mCNV_ML/shared/checkpoints`
  - Outputs: `/srv/mCNV_ML/shared/outputs`
  - Python venv: `/srv/mCNV_ML/shared/envs/.venv_Swin`
- **Isolated member workspaces** (separate Git clones & branches — open only your own folder):
  - CBChueh: `/srv/mCNV_ML/workspaces/cbchueh/Swin_Meta`
  - Ricky: `/srv/mCNV_ML/workspaces/ricky/Swin_Meta`
  - Webbie: `/srv/mCNV_ML/workspaces/webbie/Swin_Meta`
  - Each workspace symlinks `checkpoints`, `outputs`, and `.venv_Swin` to `/srv/mCNV_ML/shared/...` (all ignored by `.gitignore`).
- **Portable paths in scripts**:
  - Never hardcode `/srv/mCNV_ML/Swin_Meta`, `/data/Irene/...`, or `/home/<user>/...` in new scripts.
  - Derive the repo root dynamically (`os.environ.get("MCNV_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))` in Python; `ROOT="${MCNV_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"` in Bash).
  - Prefix new experiment names and `tmux` sessions with member initials (`cb_...`, `rk_...`, `wb_...`) to avoid overwriting each other's runs in `shared/`.

# DGX Spark Training Rules

1. **Check GPU availability first**: Run `nvitop` / `nvidia-smi` and `tmux ls` before launching training so you do not collide with another member's active run.
2. **Always run training / long jobs (> 5 minutes) inside a detached `tmux` session** on the DGX Spark (`NVIDIA GB10`) — never as an ephemeral foreground/background agent task that can be canceled when the user closes their laptop or the server restarts. **Jobs shorter than 5 minutes can run directly without `tmux`.**
3. **Always open monitoring panes in the preferred layout** (use `tmux new-session -d -s <member>_<name> -x 220 -y 55 ...` and `split-window -l ...%`, not `-p`):
   - **Top pane (100% width, 75% height)**: `nvitop` (live GPU utilization, temperature, power, processes, CPU/RAM).
   - **Bottom-left pane (65% width, 25% height)**: training command piped through `tee <logfile>` ending with `; exec bash` so final output stays visible after completion.
   - **Bottom-right pane (35% width, 25% height)**: `watch -n 2 'free -h; echo; nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv'` (monitors GB10 unified RAM `available` alongside GPU temp/util/power).
4. **Python interpreter**: Use `/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python` (or `"${MCNV_PYTHON:-/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python}"` in shell scripts) directly so runs do not depend on an activated shell environment.
5. **Large directories**: Do not index or copy `checkpoints/`, `outputs/`, or `Multimodal_outputs/`.

