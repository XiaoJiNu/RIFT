# Repository Guidelines

## 环境配置与数据：

- 本电脑配置：5090 显卡，Ubuntu 24.04 + CUDA 12.8
- 运行环境：torch270cu128py311（/home/yr/anaconda3/envs/torch270cu128py311）。
- 数据集：nuplan-mini（/home/yr/yr/data/automonous/nuplan）。

## Project Structure & Module Organization

- `rift/` is the main Python package, split into `cbv/` (traffic-agent policy), `ego/` (AV side), `gym_carla/`, `scenario/`, and shared `util/` helpers.
- `scripts/` contains primary entry points (`run.py`, `run_multi.sh`, `run_eval.sh`) for training, evaluation, and retry workflows.
- `data/config/` stores YAML experiment configs; `data/map_data/` and `data/speed_limits/` hold runtime assets.
- `tools/plot/` contains post-processing and visualization scripts; `tools/test/` contains simulator-facing validation scripts.
- `nuplan_plugin/` provides planning/map utilities used by the simulation stack, and `docs/` stores project documentation.

## Build, Test, and Development Commands

- `conda create -n rift python=3.8 && conda activate rift`: create the recommended environment.
- `pip install -r requirements.txt && pip install -e .`: install dependencies and the editable package.
- `CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg pdm_lite.yaml --cbv_cfg rift_pluto.yaml --mode train_cbv`: start CBV fine-tuning.
- `CUDA_VISIBLE_DEVICES=0 python scripts/run.py --ego_cfg pdm_lite.yaml --cbv_cfg rift_pluto.yaml --mode eval -rep 1`: run a quick evaluation pass.
- `bash scripts/run_multi.sh -t 3 -e pdm_lite.yaml -c rift_pluto.yaml -m train_cbv -g 0`: resume-friendly multi-run wrapper.

## Coding Style & Naming Conventions

- Follow existing Python style: 4-space indentation, `snake_case` for functions/variables, `PascalCase` for classes, and lowercase module names.
- Keep configuration files descriptive and lowercase (for example, `rift_pluto.yaml`, `pdm_lite.yaml`).
- Prefer small, focused utility functions in `rift/util/` and keep script logic in `scripts/` thin.
- No repo-wide formatter/linter is enforced in root config; match surrounding style before submitting.

## Testing Guidelines

- Run targeted checks directly from `tools/test/`, for example: `python tools/test/test_min_distance.py`.
- Route/planning validations are available in `tools/test/test_global_route_planner/` and `tools/test/test_traj_evaluator/`.
- Many tests require a running CARLA instance and proper map assets; document your runtime assumptions in PR notes.
- For behavior changes, include at least one reproducible `scripts/run.py --mode eval` smoke command.

## Commit & Pull Request Guidelines

- Match project history: short, imperative commit messages (e.g., `fix datamodule and cbv buffer`, `update readme`).
- Keep commits scoped to one logical change and reference modified config names when relevant.
- PRs should include: purpose, key files changed, exact run/eval commands, and environment details (CARLA version, GPU/CUDA).
- Attach logs or screenshots/GIFs for visualization or metrics-impacting changes.

## Security & Configuration Tips

- Set `CARLA_ROOT` and `PYTHONPATH` before running scripts; avoid hardcoding machine-specific paths.
- Do not commit large checkpoints, generated logs, or private dataset artifacts.

## 用中文和我交流
