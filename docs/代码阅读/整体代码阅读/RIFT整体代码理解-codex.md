# RIFT整体代码理解（整体架构 / 推理与训练流程 / 论文映射）

## 1. 阅读范围

- 论文：
  - `docs/论文/202509_ICLR_RIFT: Group-Relative RL Fine-Tuning for Realistic and Controllable Traffic Simulation.pdf`
  - `docs/论文/RIFT翻译.md`
- 代码：当前仓库核心运行链路与RIFT相关模块，重点覆盖：
  - 入口与调度：`scripts/run.py`、`rift/carla_runner.py`
  - 环境与场景：`rift/gym_carla/envs/*`、`rift/scenario/*`
  - CBV识别与路线交互：`rift/cbv/recognition/*`、`rift/cbv/planning/route_planner/*`
  - Pluto模型与特征：`rift/cbv/planning/pluto/*`
  - RIFT/GRPO/PPO/SFT微调：`rift/cbv/planning/fine_tuner/*`

---

## 2. 一句话总览

RIFT代码可以理解为一个“**CARLA闭环仿真外壳 + Pluto多模态轨迹生成器 + 可插拔微调算法层**”的三层系统：

- 外壳层负责场景调度、车辆生命周期、回合循环、日志统计；
- Pluto负责给每个CBV生成多候选轨迹并打分；
- RIFT/GRPO等算法只在闭环采样后更新评分头（`pi_head`），实现风格可控与鲁棒微调。

---

## 3. 源码整体架构（按职责分层）

### 3.1 运行入口与调度层

- `scripts/run.py`
  - 解析参数、启动CARLA server、加载多份yaml配置、创建 `CarlaRunner` 并调用 `runner.run()`。
- `rift/carla_runner.py`
  - 统一调度4种模式：`train_cbv / train_ego / eval / collect_data`。
  - 负责：world初始化、env创建、policy加载与模式切换、主循环、buffer训练触发、checkpoint与统计。

### 3.2 环境与场景层（闭环仿真执行）

- `rift/gym_carla/envs/env_wrapper.py`（`VectorWrapper`）
  - 管理多场景并行 reset/step，统一拼装 transition 数据字典。
- `rift/gym_carla/envs/carla_env.py`（`CarlaEnv`）
  - 单场景生命周期；CBV识别、动作施加、tick后状态更新、奖励/终止判定、数据导出。
- `rift/scenario/scenario_manager/*`
  - route scenario、背景车激活、树状criteria判定、统计采样。

### 3.3 策略层

- Ego策略注册：`rift/ego/__init__.py`
  - 常用为 `pdm_lite`（规则型ego驾驶）
- CBV策略注册：`rift/cbv/planning/__init__.py`
  - 包含 `pluto / rift_pluto / grpo_pluto / ppo_pluto / reinforce_pluto / sft_pluto / rtr_pluto / rs_pluto / ppo / frea / standard`
- CBV识别注册：`rift/cbv/recognition/__init__.py`
  - `rule` 与 `attention` 两类

### 3.4 数据与训练层

- rollout缓存：`rift/gym_carla/buffer/*`
  - `CBVRolloutBuffer`、`EgoRolloutBuffer`、`CollectBuffer`
- 微调训练组装：`rift/cbv/planning/fine_tuner/training_builder.py`
  - Hydra配置选择 datamodule + trainer，创建 Lightning `Trainer` 并启动训练。

---

## 4. 主程序执行流程（从命令行到闭环）

### 4.1 初始化阶段

1. 命令行调用 `python scripts/run.py ...`
2. `run.py` 启动CARLA并设置同步模式、Traffic Manager。
3. 读取并合并配置：
   - ego配置：`rift/ego/config/*.yaml`
   - cbv配置：`rift/cbv/planning/config/*.yaml`
   - cbv识别配置：`rift/cbv/recognition/config/*.yaml`
4. 构造 `CarlaRunner(client, traffic_manager, configs)`。

### 4.2 进入 `CarlaRunner.run()`

1. `ScenarioDataParser.scenario_parse` 解析routes并按town分组。
2. 根据 mode 分支：
   - `train_cbv`：训练CBV策略
   - `eval`：评估
   - `collect_data`：离线采样
3. 每个episode都会：
   - `build_env(...)`（必要时切换地图并重建 `VectorWrapper`）
   - `env.reset(...)`
   - 循环 `get_action -> env.step -> buffer.store`

---

## 5. 推理流程（Inference）

这里以最典型的 `--mode eval --cbv_cfg rift_pluto.yaml` 为例。

1. `CarlaRunner.run()` 中：
   - 加载ego/cbv/cbv_recog模型
   - 全部切到 `eval`
2. 进入 `CarlaRunner.eval(...)`：
   - `ego_policy.get_action(..., deterministic=True)`
   - `cbv_policy.get_action(..., deterministic=True)`
3. `RIFTPluto.get_action()` / `PLUTO.get_action()` 内部：
   - 用 `PlutoFeature.collate(...)` 打包特征
   - `pluto_model(feature)` 前向得到：
     - `candidate_trajectories`（多条候选轨迹）
     - `probability`（每条候选分数）
   - `_trim_candidates` 展开/排序候选，取best候选
   - 用PID将best轨迹转为 `throttle/steer/brake`
4. `env.step` 推进world tick并更新状态、done、统计。
5. 全部route跑完后 `StatisticsManager` 输出评估结果。

---

## 6. 训练流程（Train-CBV）

这里以论文对应方法 `--mode train_cbv --cbv_cfg rift_pluto.yaml` 为主。

1. `CarlaRunner.run()` 进入 `train_cbv` 分支：
   - `TrainDataLoader`
   - `CBVRolloutBuffer`
   - `cbv_policy.set_mode('train')`
2. 每个episode内：
   - 先闭环rollout收集 transition
   - `CBVRolloutBuffer.store(data_dict)` 按CBV轨迹完成度入库
3. buffer满后触发 `cbv_policy.train(...)`。

### 6.1 RIFT训练函数主链

`RIFTPluto` 继承 `RLFTPluto`，训练发生在 `RLFTPluto.train`：

1. 用 `build_training_engine(...)` 构建：
   - datamodule（`RIFTDataModule`）
   - LightningTrainer（`rift_trainer.LightningTrainer`）
2. 从当前checkpoint加载模型参数
3. `datamodule.preprocess_buffer()`（RIFT当前实现中为空，主要依赖 rollout 时已写好的组信息）
4. `trainer.fit(model, datamodule)`
5. 更新最佳ckpt并回写到推理模型 `pluto_model`
6. 清理显存并 `buffer.reset_buffer()`

---

## 7. 论文模块与源码映射

### 7.1 论文：两阶段框架（IL预训练 + 物理仿真RL微调）

- 阶段1（IL预训练）在本仓库中以“加载预训练Pluto ckpt”体现：
  - 例如 `rift/cbv/planning/config/rift_pluto.yaml` 中 `ckpt_path`。
- 阶段2（闭环微调）在 `train_cbv` + `fine_tuner` 子系统实现：
  - `RLFTPluto.train` + 各种 `*_trainer.py`。

### 7.2 论文：路线级交互分析（选CBV）

对应实现：

- CBV候选筛选：`rift/cbv/recognition/base_cbv.py`
  - `get_CBV_candidates`
  - `find_interaction_waypoint`（寻找与ego路径的交互点）
- 路线与参考线维护：`rift/cbv/planning/route_planner/route_planner.py`
  - `init_CBV_route / update_CBV_route / build_reference_line`

这部分就是论文里“先通过路线交互挑出关键背景车，再基于参考线控制其行为”的代码落点。

### 7.3 论文：多模态轨迹生成（N_ref × N_lon候选）

对应实现：

- 特征构建：`rift/cbv/planning/pluto/feature_builder/pluto_feature_builder.py`
- 主模型：`rift/cbv/planning/pluto/model/pluto_model.py`
- 解码器：`rift/cbv/planning/pluto/model/modules/planning_decoder.py`
  - 输出 `(R, M)` 结构的多候选轨迹与概率
- 推理选择：`rift/cbv/planning/pluto/pluto.py` 中 `_trim_candidates`

### 7.4 论文：Group-Relative优势（评估所有候选）

对应实现：

- 在 `RIFTPluto._get_action` 内，不只保留“被执行轨迹”，还会：
  - 抽取所有 valid `(R, M)` 轨迹
  - 调用 `TrajEvaluator.get_grpo_advantage(...)` 计算组优势
- `TrajEvaluator` 实现了论文中的“rollout后按组归一化”：
  - 前向传播轨迹（中心车 + 周车）
  - 计算碰撞/off-road/风格回报
  - `adv = (return - mean) / std`

### 7.5 论文：RIFT目标（Dual-Clip + 去KL）

对应实现：`rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_trainer.py`

- `get_rift_loss(...)` 里：
  - ratio + PPO clip（0.8~1.2）
  - 负优势分支使用 `max(min_obj, c * adv)`，这里 `c=3.0`（dual-clip）
- **没有** KL 正则项（与GRPO trainer不同）

对比：`grpo_trainer.py` 保留了 reference logits 的 KL 项。

### 7.6 论文：不对称协变量偏移（冻结生成头，仅调评分头）

对应实现：几乎所有fine-tune trainer的 `freeze_parameters(...)`。

- 默认冻结全模型，仅解冻：`planning_decoder.pi_head`
- `rift_training.yaml` / `grpo_training.yaml` 的 `trainable_layers` 都是该层

这与论文“冻结生成头、优化评分头”一致。

---

## 8. 各微调算法在同一框架下的关系

统一骨架：

- 入口都通过 `--cbv_cfg xxx_pluto.yaml` 切换
- 都复用 Pluto 特征、CARLA闭环采样、CBV buffer、Hydra+Lightning训练框架
- 主要差别在：
  - rollout时写入buffer的字段
  - datamodule如何拼batch/预处理
  - trainer里的损失函数

典型对应关系：

- `rift_pluto.yaml` -> `RIFTPluto` -> `RIFTDataModule` + `rift_trainer`
- `grpo_pluto.yaml` -> `GRPOPluto` -> `GRPODataModule` + `grpo_trainer`
- `ppo_pluto.yaml` -> `PPOPluto` -> `PPODataModule` + `ppo_trainer`
- `reinforce_pluto.yaml` -> `ReinforcePluto` -> `ReinforceDataModule` + `reinforce_trainer`
- `sft_pluto.yaml` -> `SFTPluto` -> `SFTDataModule` + `sft_trainer`
- `rtr_pluto.yaml` -> `RTRPluto`（SFT+PPO混合）
- `rs_pluto.yaml` -> `RewardShapingPluto`

---

## 9. 建议的阅读顺序（先整体后细节）

1. `scripts/run.py`
2. `rift/carla_runner.py`
3. `rift/gym_carla/envs/env_wrapper.py` + `rift/gym_carla/envs/carla_env.py`
4. `rift/cbv/recognition/base_cbv.py` + `rift/cbv/planning/route_planner/route_planner.py`
5. `rift/cbv/planning/pluto/model/pluto_model.py` + `planning_decoder.py`
6. `rift/cbv/planning/fine_tuner/rlft/rift_pluto/*`
7. 再横向看 `grpo/ppo/reinforce/sft/rtr/rs` 的 trainer/datamodule 差异

---

## 10. 小结

从工程实现看，RIFT并不是单独重写一套planner，而是：

- 把 Pluto 当作“多候选生成器 + 打分器”；
- 在 CARLA 闭环里对候选组做相对回报评估；
- 用只更新 `pi_head` 的稳定策略目标（RIFT dual-clip）来做微调。

因此理解源码的关键不是“单个网络结构”，而是“**闭环采样数据如何被组织成组信号并反向更新评分头**”。
