# rollout 是什么？在 RIFT 中如何实现

## 1. 先说结论
在 RIFT 里，`rollout` 不是单一概念，而是两条链路：

1. `RL rollout`：在 CARLA 环境中按时间步采样 `(obs, action, reward, next_obs, done)`，写入 `RolloutBuffer`，满了就训练。  
对应代码主链：`rift/carla_runner.py:249`、`rift/gym_carla/envs/env_wrapper.py:127`、`rift/gym_carla/buffer/*.py`、`rift/ego/rl/ppo.py:153`、`rift/cbv/planning/rl/ppo.py:195`。

2. `Trajectory rollout`：对候选轨迹做前向传播仿真（roll forward），计算碰撞/离路/回报，再得到组优势（group advantage）。  
对应代码主链：`rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py:131`、`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:422`、`rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py:616`。

下面分开说明实现方法和步骤。

---

## 2. RL rollout（采样到 RolloutBuffer）

### 2.1 作用
给 on-policy 训练（PPO / RLFT）提供“新鲜样本”。样本达到 `buffer_capacity` 后触发一次训练，然后清空 buffer 再采样。

### 2.2 实现方法

1. 训练入口创建 buffer 并挂到策略  
`CarlaRunner.run()` 在 `train_ego`/`train_cbv` 模式下分别创建 `EgoRolloutBuffer` 和 `CBVRolloutBuffer`，并通过 `policy.set_buffer(...)` 绑定：  
`rift/carla_runner.py:440`、`rift/carla_runner.py:457`。

2. 每个仿真步收集 transition  
训练循环中，策略先出动作，再 `env.step(...)`，然后 `buffer.store(data_dict)`：  
`rift/carla_runner.py:267` 到 `rift/carla_runner.py:277`（ego），  
`rift/carla_runner.py:204` 到 `rift/carla_runner.py:214`（cbv）。

3. `env.step` 把训练字段拼成统一 `data_dict`  
`VectorWrapper.step()` 会在一次 tick 后把环境返回、动作、transition 信息拼好：  
`rift/gym_carla/envs/env_wrapper.py:167` 到 `rift/gym_carla/envs/env_wrapper.py:214`。  
底层字段由 `CarlaEnv.step_after_tick()` 产生：  
`rift/gym_carla/envs/carla_env.py:349` 到 `rift/gym_carla/envs/carla_env.py:370`。

4. Buffer 按“完整轨迹”回收样本  
- `EgoRolloutBuffer.process_data_dict()` 用 `ego_id` 把同一轨迹拼在 `temp_buffer`，遇到 `ego_terminal=True` 才一次性吐出：`rift/gym_carla/buffer/ego_rollout_buffer.py:46`。  
- `CBVRolloutBuffer.process_data_dict()` 对每个 `CBV_id` 做同样处理，遇到 `CBVs_done[CBV_id]=True` 回收：`rift/gym_carla/buffer/cbv_rollout_buffer.py:48`。  
- 过短轨迹（长度 `<=5`）直接忽略：`rift/gym_carla/buffer/ego_rollout_buffer.py:76`、`rift/gym_carla/buffer/cbv_rollout_buffer.py:80`。

5. Buffer 满了触发训练  
训练循环里条件是 `if buffer.buffer_full: policy.train(...)`：  
`rift/carla_runner.py:297`、`rift/carla_runner.py:235`。

6. PPO 消费 rollout 并更新  
- 读取完整 buffer：`batch = self.buffer.get_all_np_data()`  
  `rift/ego/rl/ppo.py:161`、`rift/cbv/planning/rl/ppo.py:204`。  
- 用 GAE 算优势：  
  `rift/ego/rl/ppo.py:136`、`rift/cbv/planning/rl/ppo.py:178`。  
- 进行 value/policy 多轮更新（clip objective）：  
  `rift/ego/rl/ppo.py:186`、`rift/cbv/planning/rl/ppo.py:229`。  
- 更新后清空 buffer：  
  `rift/ego/rl/ppo.py:223`、`rift/cbv/planning/rl/ppo.py:266`。

### 2.3 关键细节

1. CBV 区分 `done` 和 `terminated`  
`CBVs_done = terminated or truncated`（`rift/gym_carla/done/cbv_done.py:50`），PPO 中：  
- `undones = 1 - done`（是否继续累积优势）  
- `unterminated = 1 - terminated`（bootstrap 是否允许）  
见 `rift/cbv/planning/rl/ppo.py:211` 到 `rift/cbv/planning/rl/ppo.py:213`。

2. Ego 版本更简单  
ego 用一个 `ego_terminal` 同时承担 done/terminated 语义：  
`rift/ego/rl/ppo.py:168` 到 `rift/ego/rl/ppo.py:169`。

3. rollout 的真实采样字段由配置控制  
`data_keys` 在配置里定义：  
`rift/ego/config/ppo.yaml:19`、`rift/cbv/planning/config/ppo.yaml:14`。

---

## 3. Trajectory rollout（候选轨迹前向传播）

### 3.1 作用
RIFT/GRPO 不只依赖单步 reward，而是对一组候选轨迹做“前向仿真评分”，得到每组轨迹的相对优势，再用于策略更新。

### 3.2 实现方法

1. 入口在 `RIFTPluto._get_action()`  
训练模式下会调用 `self.traj_evaluator.get_grpo_advantage(...)`：  
`rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py:112` 到 `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py:137`。

2. `TrajEvaluator.get_grpo_advantage()` 的完整步骤  
见 `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:422`：

1. 计算候选轨迹相对参考线的 `delta_dis/delta_angle`：`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:440`。  
2. 对中心车候选轨迹做 rollout：`get_center_rollout(...)`，`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:443`。  
3. 对周围车辆做 rollout 预测：`get_other_vehicle_rollout(...)`，`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:446`。  
4. 计算碰撞矩阵：`get_collision_matrix(...)`，`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:449`。  
5. 计算离路矩阵：`get_off_road_matrix(...)`，`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:452`。  
6. 用 reward model 累积折扣回报 `rollout_return`：`get_rollout_return(...)`，`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:455`。  
7. 归一化得到 group advantage：`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:467` 到 `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:470`。

3. 中心车 rollout 的核心是 `TrackPropagate.propagate()`  
`rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py:616`：

1. 初始化状态（位置、朝向、速度）`rollout_center/angle/speed`。  
2. 每个虚拟时间步：  
- 用局部参考轨迹做 PID 控制：`control_pid(...)`（`rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py:646`）；  
- 用运动学自行车模型前推下一状态：`forward(...)`（`rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py:652`）；  
- 更新最近参考点索引继续迭代。  
3. 结束后计算速度/加速度/角速度/角加速度：`derive_kinematics(...)`（`rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py:674`）。  
4. 计算包围盒顶点用于碰撞检测并返回。

4. rollout 结果如何进入训练  
`RIFTPluto.get_action()` 会把 `CBVs_group_advantage` 和 `CBVs_actions_old_group_logits` 放进 step 数据：  
`rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py:66` 到 `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py:70`。  
这些字段进入 `CBVRolloutBuffer`，之后在 `RIFTDataModule` 的 `collate` 里变成训练张量：  
`rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_datamodule.py:33` 到 `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_datamodule.py:49`。

---

## 4. 两种 rollout 的关系

1. `RL rollout` 负责“采样存储管线”：从 CARLA 交互拿到训练样本。  
2. `Trajectory rollout` 负责“样本内评估”：对候选轨迹做虚拟前推和打分，生成更强监督信号（group advantage）。  
3. 二者在 RIFT 里串起来形成闭环：  
`环境采样 -> buffer ->（轨迹 rollout 生成优势）-> 模型更新 -> 再采样`。

---

## 5. 最小时序（便于快速定位）

```text
CarlaRunner.train_cbv/train_ego
  -> policy.get_action()
  -> VectorWrapper.step()
  -> buffer.store(data_dict)
  -> if buffer_full: policy.train()

RIFTPluto(train mode) in policy.get_action()
  -> TrajEvaluator.get_grpo_advantage()
     -> center rollout + other rollout + collision/offroad + return
  -> group_advantage 写入 buffer
  -> datamodule collate -> trainer.fit()
```
