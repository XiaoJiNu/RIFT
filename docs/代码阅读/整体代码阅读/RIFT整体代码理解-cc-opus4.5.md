# RIFT 论文与代码库深度分析报告

> 生成时间：2026-02-25
> 分析工具：Claude Code (Sonnet 4.5)
> 项目：RIFT - Group-Relative RL Fine-Tuning for Realistic and Controllable Traffic Simulation

---

## 一、论文核心思想

### 1.1 研究背景与动机

RIFT（Group-Relative RL Fine-Tuning）旨在解决自动驾驶交通模拟中的两大核心挑战：

- **真实性（Realism）**：生成符合真实驾驶行为的轨迹
- **可控性（Controllability）**：根据用户需求定制交通场景

现有方法的局限：

- **数据驱动方法**：虽然真实但存在协变量偏移（covariate shift）问题
- **基于物理的模拟**：虽然可控但缺乏专家演示，难以保证真实性

### 1.2 核心创新：双阶段框架

RIFT采用"预训练-微调"范式，分为两个阶段：

**阶段1：IL预训练（在数据驱动模拟器nuPlan中）**

- 通过模仿学习预训练Pluto规划模型
- 实现轨迹级真实性和路线级可控性
- 生成以参考线为条件的多模态轨迹

**阶段2：RL微调（在物理模拟器CARLA中）**

- 识别关键背景车辆（CBVs）
- 使用RIFT进行组相对RL微调
- 增强风格级可控性，缓解协变量偏移

### 1.3 RIFT方法核心

**组相对RL微调包含三个关键创新：**

1. **保持多模态性**：评估所有候选模态，而非仅优化最佳轨迹
2. **解决不对称协变量偏移**：
   - 冻结生成头（保持真实性）
   - 仅微调评分头（增强可控性）
3. **稳定优化**：采用Dual-Clip机制确保策略改进稳定

### RIFT 目标函数：

RIFT 算法的目标函数定义如下：

$$
J_{\text{RIFT}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum \psi(\rho_i(\theta), \hat{A}_i) \right]
$$

其中，辅助函数 $\psi(\rho, \hat{A})$ 的定义结合了 PPO 的截断机制与 Dual-clip 机制：

$$
\psi(\rho, \hat{A}) =
\begin{cases}
\min\left(\rho \hat{A}, \text{clip}(\rho, 1-\epsilon, 1+\epsilon)\hat{A}\right) & \text{if } \hat{A} \ge 0 \\
\max\left(\min\left(\rho \hat{A}, \text{clip}(\rho, 1-\epsilon, 1+\epsilon)\hat{A}\right), c\hat{A}\right) & \text{if } \hat{A} < 0
\end{cases}
$$

**符号说明：**

* **$\rho = \pi_{\text{new}} / \pi_{\text{old}}$**：重要性比率 (Importance Ratio)
* **$\hat{A} = (R - \mu) / \sigma$**：标准化优势函数 (Normalized Advantage)
* **$\epsilon = 0.2$**：截断范围参数 (Clip range)
* **$c = 3.0$**：双重截断系数 (Dual-clip coefficient)

---

## 二、代码架构分析

### 2.1 整体项目结构

```
RIFT/
├── rift/                      # 主要代码包
│   ├── cbv/                   # CBV（关键背景车辆）策略
│   │   ├── planning/          # 规划模块
│   │   │   ├── pluto/         # Pluto模型实现
│   │   │   ├── fine_tuner/    # 微调器
│   │   │   │   ├── rlft/      # RL微调（RIFT）
│   │   │   │   └── sft/       # 监督微调
│   │   │   └── rl/            # 纯RL方法
│   │   ├── recognition/       # CBV识别
│   │   └── route_planner/     # 路线规划
│   ├── ego/                   # 自动驾驶车辆（AV）
│   │   ├── pdm_lite/          # PDM-Lite规划器
│   │   ├── plant/             # PlanT模型
│   │   └── b2d/               # Bench2Drive E2E模型
│   ├── gym_carla/             # Gym环境封装
│   │   ├── envs/              # CARLA环境
│   │   ├── buffer/            # 经验回放缓冲区
│   │   └── reward/            # 奖励函数
│   ├── scenario/              # 场景管理
│   └── util/                  # 工具函数
├── scripts/                   # 入口脚本
│   ├── run.py                 # 主运行脚本
│   └── run_multi.sh          # 多次运行脚本
├── data/                      # 数据和配置
│   ├── config/                # YAML配置
│   ├── map_data/             # 地图数据
│   └── speed_limits/         # 速度限制
├── nuplan_plugin/             # nuPlan接口
└── tools/                     # 工具脚本
    ├── plot/                  # 可视化
    └── test/                  # 测试
```

### 2.2 核心模块详解

#### 2.2.1 Pluto模型架构

**文件位置：** `rift/cbv/planning/pluto/model/pluto_model.py:59`

**模型结构：**

```python
class PlanningModel(TorchModuleWrapper):
    def __init__(self, radius=120, dim=128, ...):
        # 1. 特征编码器
        self.agent_encoder = AgentEncoder(...)      # 编码历史轨迹
        self.map_encoder = MapEncoder(...)          # 编码地图信息
        self.static_objects_encoder = ...           # 编码静态物体

        # 2. Transformer编码器层
        self.encoder_blocks = nn.ModuleList(
            TransformerEncoderLayer(dim=dim, num_heads=num_heads, ...)
        )

        # 3. 预测与规划解码器
        self.agent_predictor = AgentPredictor(...)
        self.planning_decoder = PlanningDecoder(
            num_mode=12,    # 12个纵向模态
            decoder_depth=4,
            ...
        )
```

**关键特性：**

- **纵向-横向解耦**：通过参考线构建横向查询，可学习纵向查询
- **多模态输出**：生成 N_ref × N_lon 个候选轨迹（论文中N_ref取决于参考线数量，N_lon=12）
- **输出维度**：
  - `candidate_trajectories`: (bs, R, M, T, 3) - [x, y, heading]
    疑问：R,M,T分别代表什么？
  - `probability`: (bs, R, M) - 各模态的置信度分数

#### 2.2.2 PlanningDecoder详解

**文件位置：** `rift/cbv/planning/pluto/model/modules/planning_decoder.py:15`

```python
class PlanningDecoder(nn.Module):
    def __init__(self, num_mode=12, decoder_depth=4, ...):
        # 多模态查询
	# 疑问：nn.Parameter功能是什么
        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))

        # 解码器层（r2r注意力 + m2m注意力 + 交叉注意力）
        self.decoder_blocks = nn.ModuleList([
            DecoderLayer(dim, num_heads, mlp_ratio, dropout)
        ])

        # 输出头
	# 疑问：输出的轨迹结果，为什么没有时间信息？轨迹不应该有时间信息吗？
        self.loc_head = MLPLayer(...)   # 位置
        self.yaw_head = MLPLayer(...)   # 航向角
        self.vel_head = MLPLayer(...)   # 速度
        self.pi_head = MLPLayer(...)    # 置信度分数（评分头）⚡
```

**DecoderLayer注意力机制：**

1. **r2r_attn（参考线间注意力）**：不同参考线之间的交互
2. **m2m_attn（模态间注意力）**：同一参考线的不同纵向模态交互
3. **cross_attn（交叉注意力）**：与场景编码的交互

#### 2.2.3 RIFT训练器

**文件位置：** `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_trainer.py:165`

**核心Loss计算：**

```python
def get_rift_loss(self, probability, cur_data, batch):
    bs, R, M = probability.shape  # R=参考线数, M=模态数

    # 1. 计算当前策略的log概率
    probability.masked_fill_(cur_r_padding_mask.unsqueeze(-1), -1e8)
    log_action_prob = F.log_softmax(probability.view(bs, -1), dim=1)

    # 2. 计算旧策略的log概率
    old_group_logits = batch['old_group_logits_torch']
    old_group_logits.masked_fill_(cur_r_padding_mask.unsqueeze(-1), -1e8)
    old_group_log_prob = F.log_softmax(old_group_logits.view(bs, -1), dim=1)

    # 3. 计算重要性比率
    ratio = torch.exp(log_action_prob - old_group_log_prob)

    # 4. Dual-Clip目标
    unclipped = group_advantage * ratio
    clipped = group_advantage * torch.clamp(ratio, 0.8, 1.2)
    min_obj = torch.min(unclipped, clipped)
    max_obj = torch.max(min_obj, group_advantage * 3.0)
    objective = torch.where(group_advantage < 0, max_obj, min_obj)

    # 5. 计算损失
    valid_objective = objective[valid_mask_flat]
    rift_loss = -valid_objective.mean()

    return rift_loss
```

**冻结参数策略：**

```python
def freeze_parameters(self, trainable_layers=["planning_decoder.pi_head"]):
    # 冻结所有参数
    for param in self.model.parameters():
        param.requires_grad = False

    # 仅解冻评分头
    for layer_name in trainable_layers:
        layer = dict(self.model.named_modules()).get(layer_name, None)
        for param in layer.parameters():
            param.requires_grad = True
```

#### 2.2.4 轨迹评估器（前向模拟）

**文件位置：** `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:30`

**核心功能：**

```python
class TrajEvaluator:
    def get_grpo_advantage(self, center_history_states, trajectories,
                           ref_line_pos, ref_line_angle, nearby_actors):
        # 1. 中心车辆前向模拟
	# 疑问：前向推理具体在做什么，输入输出是什么，具体如何实现的？
        rollout_center, rollout_angle, rollout_speed, ... = \
            self.get_center_rollout(trajectories, center_history_states)

        # 2. 周围车辆前向模拟（使用运动学自行车模型）
        nearby_rollout_vertices = \
            self.get_other_vehicle_rollout(nearby_actors, num_future_frames=40)

        # 3. 碰撞检测（使用Shapely STRtree空间索引）
        collision_matrix = self.get_collision_matrix(
            rollout_vertices, nearby_rollout_vertices
        )

        # 4. 越界检测
        off_road_matrix = self.get_off_road_matrix(rollout_center, ...)

        # 5. 计算每条轨迹的回报
	# 疑问：奖励具体如何计算的？
        rollout_return = self.get_rollout_return(
            delta_dis, delta_angle, rollout_speed, rollout_acc,
            collision_matrix, off_road_matrix, gamma=0.98
        )

        # 6. 组相对优势（GRPO）
        mean_return = np.mean(rollout_return)
        std_return = np.std(rollout_return) + 1e-5
        advantage = (rollout_return - mean_return) / std_return

        return advantage.reshape(R, M)
```

**奖励函数组成：**

- **碰撞惩罚**：-(20 + |speed|) × collision
- **越界惩罚**：-5.0 × offroad
- **舒适度**：-0.8 × (急加速次数 + 急转弯次数)
- **车道对齐**：0.5 × min(cos(Δangle), 0) + ...
- **车道中心保持**：-0.6 × |横向偏差|
- **速度奖励**：0.1 × cos(Δangle) × speed (当3 < speed < 20)
- **时间惩罚**：-0.1（避免静止）

#### 2.2.5 奖励函数详解

**文件位置：** `rift/gym_carla/reward/reward_model.py:15`

**密集奖励模型（DenseRewardModel）：**

```python
def get_reward(self, delta_dis, delta_angle, speed, acc,
               angular_speed, angular_acc, collision, offroad):
    # 疑问：这些输入参数是什么，怎么计算得到的？
    # 1. 碰撞惩罚（最严重）
    R_collision = -(20.0 + abs(speed)) * collision

    # 2. 越界惩罚
    R_offroad = -5.0 * offroad

    # 3. 舒适度（加速度平滑）
    R_comfort = -0.8 * (int(abs(acc) > 4) + int(abs(angular_acc) > 4))

    # 4. 车道对齐
    R_l_align = 0.5 * (min(np.cos(delta_angle), 0) + ...)

    # 5. 车道中心保持
    R_l_center = -0.6 * int(np.cos(delta_angle) > 0.5) * abs(delta_dis)

    # 6. 速度奖励
    R_velocity = 0.1 * max(np.cos(delta_angle), 0) * int(3 < abs(speed) < 20) * abs(speed)

    # 7. 时间惩罚（避免静止）
    R_timestep = -0.1 * int(abs(speed) > 0 or abs(acc) > 0)

    return sum(all_rewards)
```

**奖励设计理念：**

- **安全性优先**：碰撞和越界有最高惩罚权重
- **舒适性**：限制急加速和急转弯
- **遵从性**：鼓励跟随参考线和保持车道中心
- **效率**：鼓励保持合理速度

---

## 三、训练与推理流程

### 3.1 SFT预训练流程（阶段1）

**数据集：** nuPlan（开环数据）

**训练过程：**

1. 从nuPlan提取专家轨迹
2. 构建特征：

   - 中心车辆历史状态
   - 周围车辆历史状态
   - 矢量化地图
   - 参考线（从全局路线提取）

   疑问：这里每个特征具体是什么形式？参考线是什么，怎么得到的？这里应该还有静态目标吧？
3. 训练目标：

   - 轨迹预测损失（MSE）
   - 分类损失（交叉熵）
   - 可选：碰撞损失（ESDF）

   疑问：分类损失用于对什么分类，为什么需要分类损失？碰撞损失是怎么计算的？

**输出：** 预训练Pluto模型检查点

### 3.2 RIFT微调流程（阶段2）

**环境：** CARLA物理模拟器

**详细流程：**

#### 步骤1：数据收集（Rollout）

**文件：** `rift/carla_runner.py:120`

```python
def train_cbv(self, data_loader, buffer):
    while len(data_loader) > 0:
        # 1. 采样场景
        sampled_scenario_configs = data_loader.sampler()

        # 2. 构建环境
        self.build_env(sampled_scenario_configs)

        # 3. 重置环境
        ego_obs_list, CBVs_obs_list, info_list = self.env.reset(...)

        # 4. 设置路线
        self.ego_policy.set_ego_and_route(...)

        # 5. 交互循环
        while not self.env.all_scenario_done():
            # a. 获取动作
            ego_actions = self.ego_policy.get_action(ego_obs_list, ...)
            CBVs_actions = self.cbv_policy.get_action(CBVs_obs_list, ...)

            # b. 执行动作
            data_dict = self.env.step(ego_actions, CBVs_actions, ...)

            # c. 存储到buffer
            buffer.store(data_dict)

            # d. 状态转移
	    # 这里的状态转移是什么？
            ego_obs_list = data_dict['ego_transition_obs']
            CBVs_obs_list = data_dict['CBVs_transition_obs']

        # 6. 训练（当buffer满时）
	# 疑问：buffer满是什么意思？这里的训练在做什么？
        if buffer.buffer_full:
            self.cbv_policy.train(episode)
```

**关键数据流：**

```
CBVs_obs包含:
├── raw_pluto_feature (模型输入)
│   ├── agent (车辆特征)
│   ├── map (地图特征)
│   ├── static_objects (静态物体)
│   └── reference_line (参考线)
├── route_ids (路线ID)
├── reference_lines (参考线坐标)
└── interaction_wp (交互点)

CBVs_actions包含:
├── CBVs_actions (控制指令: throttle, steer, brake)
├── CBVs_actions_old_group_logits (旧策略的logits)
└── CBVs_group_advantage (组优势)
```

#### 步骤2：优势计算

**在get_action中实时计算：**

```python
def _get_action(self, pluto_output, CBV_obs, env_id, CBV_id, index):
    # 1. 获取多模态轨迹
    candidate_trajectories = pluto_output["candidate_trajectories"][index]
    probability = pluto_output["probability"][index]

    if self.mode == 'train':
        # 2. 获取周围车辆
        nearby_actors = CarlaDataProvider.get_CBV_nearby_agents(ego_id, CBV_id)

        # 3. 获取参考线信息
        raw_trajectories = pluto_output["trajectory"][index]
        ref_line_pos = pluto_feature_data["reference_line"]["position"][index]
        ref_line_angle = pluto_feature_data["reference_line"]["orientation"][index]

        # 4. 计算组优势
        group_advantage = self.traj_evaluator.get_grpo_advantage(
            CBV_history_states,
            raw_trajectories,
            ref_line_pos,
            ref_line_angle,
            nearby_actors
        )

        # 5. 存储旧概率
        old_group_logits = {
            'logits': valid_probability,
            'valid_mask': np.ones_like(valid_probability, dtype=np.bool_)
        }

    # 6. 选择最佳轨迹执行
    best_candidate_idx = learning_based_score.argmax()
    trajectory = candidate_trajectories[best_candidate_idx, 1:]

    return action, old_group_logits, group_advantage
```

#### 步骤3：批量训练

**使用PyTorch Lightning：**

```python
# DataModule
class RIFTDataModule(LightningDataModule):
    def setup(self, stage):
        # 从buffer构建数据集
        all_dataset = RIFTDataset(self.cfg, self.buffer)
        self.train_dataset, self.val_dataset = random_split(
            all_dataset, [train_ratio, val_ratio]
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=256,
            collate_fn=RIFTCollate(),
            ...
        )

# Trainer
trainer = L.Trainer(
    max_epochs=16,
    accelerator='gpu',
    ...
)
trainer.fit(lightning_trainer, datamodule)
```

### 3.3 推理流程

**评估模式：**

```python
# 1. 加载模型
cbv_policy = RIFTPluto(config, logger)
cbv_policy.load_model()
cbv_policy.set_mode('eval')

# 2. 获取观测
CBVs_obs = env.get_observation()

# 3. 特征构建
pluto_feature = PlutoFeatureBuilder.build_feature(
    center, center_nearby_agents, mode='eval'
)

# 4. 模型推理
with torch.no_grad():
    pluto_output = pluto_model(pluto_feature.data)

# 5. 轨迹选择（基于概率）
candidate_trajectories = pluto_output["candidate_trajectories"]
probability = pluto_output["probability"]
best_idx = probability.argmax()
trajectory = candidate_trajectories[best_idx]

# 6. PID控制器跟踪
throttle, steer, brake = pid_controller.control_pid(
    local_trajectory, current_speed
)

# 7. 执行
# 疑问：这里的执行在做什么？
vehicle.apply_control(carla.VehicleControl(
    throttle=throttle, steer=steer, brake=brake
))
```

---

## 四、论文与代码对应关系

### 4.1 核心概念映射

| 论文概念             | 代码实现                         | 文件路径                                                             |
| -------------------- | -------------------------------- | -------------------------------------------------------------------- |
| **Pluto模型**  | `PlanningModel`                | `rift/cbv/planning/pluto/model/pluto_model.py:59`                  |
| **场景编码器** | `AgentEncoder`, `MapEncoder` | `rift/cbv/planning/pluto/model/modules/`                           |
| **规划解码器** | `PlanningDecoder`              | `rift/cbv/planning/pluto/model/modules/planning_decoder.py:15`     |
| **评分头**     | `pi_head`                      | 在 `PlanningDecoder`中                                             |
| **IL预训练**   | `PLUTO`                        | `rift/cbv/planning/pluto/pluto.py:48`                              |
| **RIFT微调**   | `RIFTPluto`                    | `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py:18`    |
| **组相对优势** | `get_grpo_advantage()`         | `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:30` |
| **前向模拟**   | `TrajEvaluator`                | 同上                                                                 |
| **奖励模型**   | `DenseRewardModel`             | `rift/gym_carla/reward/reward_model.py:15`                         |
| **CBV识别**    | `BaseCBVRecog`                 | `rift/cbv/recognition/base_cbv.py:9`                               |

### 4.2 算法流程对应

**论文算法1（RIFT训练）对应代码：**

```python
# Algorithm 1: RIFT Training
# 输入：IL预训练模型 π_θ_IL, 环境 E, 奖励函数 R

# 1. 初始化策略（冻结生成头）
model = load_pretrained_model(θ_IL)
freeze_parameters(model, trainable_layers=["planning_decoder.pi_head"])

# 2. 对于每个episode
for episode in range(num_episodes):
    # 3. 收集rollout数据
    for t in range(T):
        # a. 生成多模态候选
        trajectories, probability = model(observation)

        # b. 前向模拟所有候选
        rollouts = forward_simulate(trajectories)

        # c. 计算奖励和优势
        rewards = [R(rollout) for rollout in rollouts]
        advantage = (rewards - mean(rewards)) / std(rewards)

        # d. 执行最佳轨迹
        best_idx = argmax(probability)
        env.step(trajectories[best_idx])

        # e. 存储到buffer
        buffer.store({
            'obs': observation,
            'old_logits': probability,
            'advantage': advantage
        })

    # 4. 策略更新（仅评分头）
    for batch in buffer:
        # a. 计算当前概率
        new_probability = model.pi_head(batch['obs'])

        # b. RIFT损失
        ratio = exp(log(new_probability) - log(batch['old_logits']))
        clipped = clip(ratio, 1-ε, 1+ε)
        objective = min(ratio * advantage, clipped * advantage)
        if advantage < 0:
            objective = max(objective, c * advantage)

        loss = -mean(objective)

        # c. 梯度更新
        loss.backward()
        optimizer.step()
```

### 4.3 超参数对应

| 论文符号      | 配置文件参数         | 默认值      |
| ------------- | -------------------- | ----------- |
| ε (clip范围) | -                    | 0.2         |
| c (dual-clip) | -                    | 3.0         |
| γ (折扣因子) | `gamma`            | 0.98        |
| N_ref         | `obs.radius` 决定  | 动态（2-5） |
| N_lon         | `num_mode`         | 12          |
| T             | `future_steps`     | 80          |
| 学习率        | `lr`               | 1e-4        |
| Batch size    | `train_batch_size` | 256         |
| Epochs        | `epochs`           | 16          |

---

## 五、关键文件与函数总结

### 5.1 训练相关

| 功能       | 文件                                                                | 关键类/函数                 |
| ---------- | ------------------------------------------------------------------- | --------------------------- |
| 主入口     | `scripts/run.py`                                                  | `main()`                  |
| 训练循环   | `rift/carla_runner.py`                                            | `CarlaRunner.train_cbv()` |
| RIFT策略   | `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py`      | `RIFTPluto`               |
| RIFT训练器 | `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_trainer.py`    | `LightningTrainer`        |
| 数据模块   | `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_datamodule.py` | `RIFTDataModule`          |
| 经验缓冲区 | `rift/gym_carla/buffer/cbv_rollout_buffer.py`                     | `CBVRolloutBuffer`        |

### 5.2 模型相关

| 组件       | 文件                                                                 | 关键类                  |
| ---------- | -------------------------------------------------------------------- | ----------------------- |
| Pluto模型  | `rift/cbv/planning/pluto/model/pluto_model.py`                     | `PlanningModel`       |
| 规划解码器 | `rift/cbv/planning/pluto/model/modules/planning_decoder.py`        | `PlanningDecoder`     |
| 场景编码器 | `rift/cbv/planning/pluto/model/modules/agent_encoder.py`           | `AgentEncoder`        |
| 地图编码器 | `rift/cbv/planning/pluto/model/modules/map_encoder.py`             | `MapEncoder`          |
| 特征构建   | `rift/cbv/planning/pluto/feature_builder/pluto_feature_builder.py` | `PlutoFeatureBuilder` |

### 5.3 评估与奖励

| 功能     | 文件                                                               | 关键类/函数                            |
| -------- | ------------------------------------------------------------------ | -------------------------------------- |
| 轨迹评估 | `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py`  | `TrajEvaluator.get_grpo_advantage()` |
| 前向传播 | `rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py` | `TrackPropagate`                     |
| 奖励模型 | `rift/gym_carla/reward/reward_model.py`                          | `DenseRewardModel`                   |
| 碰撞检测 | 同轨迹评估                                                         | `get_collision_matrix()`             |
| 越界检测 | 同轨迹评估                                                         | `get_off_road_matrix()`              |

### 5.4 环境与场景

| 功能       | 文件                                            | 关键类                 |
| ---------- | ----------------------------------------------- | ---------------------- |
| CARLA环境  | `rift/gym_carla/envs/env_wrapper.py`          | `VectorWrapper`      |
| 数据提供者 | `rift/scenario/tools/carla_data_provider.py`  | `CarlaDataProvider`  |
| 路线规划   | `rift/scenario/tools/global_route_planner.py` | `GlobalRoutePlanner` |
| CBV识别    | `rift/cbv/recognition/rule_based/rule_cbv.py` | `RuleCBVRecog`       |
| 场景加载   | `rift/scenario/scenario_data_loader.py`       | `TrainDataLoader`    |

---

## 六、整体架构图

### 6.1 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                       RIFT整体架构                               │
└─────────────────────────────────────────────────────────────────┘

阶段1: IL预训练 (nuPlan数据集)
┌─────────────┐
│   nuPlan    │  专家演示数据
│   Dataset   │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────────┐
│         Pluto Model                     │
│  ┌───────────────────────────────────┐  │
│  │  Scene Encoder                    │  │
│  │  ├─ Agent Encoder                 │  │
│  │  ├─ Map Encoder                   │  │
│  │  └─ Static Objects Encoder        │  │
│  └────────────┬──────────────────────┘  │
│               │                          │
│  ┌────────────▼──────────────────────┐  │
│  │  Transformer Encoder Layers       │  │
│  └────────────┬──────────────────────┘  │
│               │                          │
│  ┌────────────▼──────────────────────┐  │
│  │  Planning Decoder                 │  │
│  │  ├─ Reference Line Encoder        │  │
│  │  ├─ Multi-Modal Queries (12)      │  │
│  │  ├─ Decoder Layers                │  │
│  │  ├─ Trajectory Heads (loc/yaw/vel)│  │
│  │  └─ Scoring Head (pi_head) ⚡     │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
       │
       │ 输出: 预训练检查点
       ▼

阶段2: RIFT微调 (CARLA模拟器)
┌─────────────────────────────────────────────────────────────┐
│                   CARLA仿真环境                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                  │
│  │   Ego    │  │  CBV 1   │  │  CBV 2   │  ...             │
│  │ Vehicle  │  │          │  │          │                   │
│  └──────────┘  └──────────┘  └──────────┘                  │
└─────────────────────────────────────────────────────────────┘
       │                          │
       │ 观测                     │ 观测
       ▼                          ▼
┌──────────────┐       ┌─────────────────────────────────┐
│ Ego Policy   │       │   RIFT CBV Policy               │
│ (PDM-Lite/   │       │  ┌───────────────────────────┐  │
│  PlanT/E2E)  │       │  │  冻结的生成头              │  │
│              │       │  │  (Pluto Encoder+Decoder)   │  │
│              │       │  │                            │  │
│              │       │  │  多模态轨迹生成:           │  │
│              │       │  │  Trajectories(R×12×80×3)  │  │
│              │       │  └────────────┬──────────────┘  │
│              │       │               │                  │
│              │       │  ┌────────────▼──────────────┐  │
│              │       │  │  前向模拟 (TrajEvaluator) │  │
│              │       │  │  • 中心车辆rollout         │  │
│              │       │  │  • 周围车辆预测            │  │
│              │       │  │  • 碰撞检测 (Shapely)     │  │
│              │       │  │  • 越界检测                │  │
│              │       │  │  • 奖励计算 (Dense)       │  │
│              │       │  └────────────┬──────────────┘  │
│              │       │               │                  │
│              │       │  ┌────────────▼──────────────┐  │
│              │       │  │  组相对优势 (GRPO)        │  │
│              │       │  │  Advantage = (R-μ)/σ      │  │
│              │       │  └────────────┬──────────────┘  │
│              │       │               │                  │
│              │       │  ┌────────────▼──────────────┐  │
│              │       │  │  微调的评分头 ⚡           │  │
│              │       │  │  (仅训练pi_head)          │  │
│              │       │  │  RIFT Loss: -E[ψ(ρ,Â)]    │  │
│              │       │  └───────────────────────────┘  │
│              │       └─────────────────────────────────┘
└──────────────┘                     │
       │                             │
       │ 控制指令                    │ 控制指令
       │                             │
       ▼                             ▼
┌─────────────────────────────────────────────────────────────┐
│               CARLA Vehicle Controllers                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                  │
│  │ PID Ctrl │  │ PID Ctrl │  │ PID Ctrl │                  │
│  └──────────┘  └──────────┘  └──────────┘                  │
└─────────────────────────────────────────────────────────────┘
       │                             │
       └─────────────┬───────────────┘
                     ▼
            ┌────────────────┐
            │  Experience    │
            │  Replay Buffer │
            └────────┬───────┘
                     │
                     ▼
            ┌────────────────┐
            │  Lightning     │
            │  Trainer       │
            │  (批量更新)    │
            └────────────────┘
```

疑问：中心车辆的rollout是用PDM-Lite来完成的吗？



### 6.2 训练流程图

```
Episode开始
    │
    ├─> 场景配置采样 (TrainDataLoader)
    │
    ├─> 环境初始化 (VectorWrapper)
    │   ├─ 生成Ego车辆
    │   ├─ 生成Background车辆
    │   └─ 识别CBVs (RuleCBVRecog)
    │
    └─> 时间步循环
        │
        ├─> 特征提取 (PlutoFeatureBuilder)
        │   ├─ 中心车辆历史状态 (21帧)
        │   ├─ 周围车辆状态 (最多48个)
        │   ├─ 地图多边形 (120m范围)
        │   └─ 参考线 (从全局路线)
        │
        ├─> 策略推理
        │   ├─ Ego策略 (PDM-Lite)
        │   └─ CBV策略 (RIFT)
        │       ├─ 前向传播Pluto模型
        │       ├─ 生成候选轨迹 (R×12×80×3)
        │       ├─ 前向模拟所有候选
        │       ├─ 计算组优势
        │       └─ 选择最佳轨迹执行
        │
        ├─> 环境交互
        │   ├─ 应用控制指令
        │   ├─ CARLA仿真步进
        │   └─ 计算奖励和终止条件
        │
        ├─> 数据存储 (CBVRolloutBuffer)
        │   ├─ 观测 (raw_pluto_feature)
        │   ├─ 动作 (throttle, steer, brake)
        │   ├─ 旧概率 (old_group_logits)
        │   ├─ 优势 (group_advantage)
        │   └─ 奖励/终止标志
        │
        └─> 状态转移
疑问：Ego策略 (PDM-Lite)是什么？它的作用是什么？每个时间步循环，就是用PDM-Lite控制ego,然后计算周围车辆的前向传播？但是ego好像没有用pluto模型，这样最终使用时，ego车辆用pluto预测的路径准确吗？



Buffer满 → 训练触发
    │
    ├─> 构建DataLoader (RIFTDataModule)
    │   ├─ 划分训练/验证集 (0.95/0.05)  # 这个训练验证集是什么，从哪里来的，是buffer中的数据？
    │   ├─ 批量采样 (batch_size=256)
    │   └─ Collate处理 (padding对齐)
    │
    ├─> Lightning训练循环
    │   ├─> 前向传播
    │   │   ├─ 计算当前概率分布
    │   │   └─ 提取旧概率和优势  # 疑问：旧概率是怎么计算的？是每次将以前的模型保存下来，然后加载进来进行计算吗？
    │   │
    │   ├─> 损失计算 (RIFT Loss)
    │   │   ├─ 计算重要性比率 ρ=π_new/π_old
    │   │   ├─ Dual-Clip目标
    │   │   └─ 掩码有效样本
    │   │
    │   ├─> 反向传播 (仅pi_head)
    │   │
    │   └─> 优化器更新 (AdamW)
    │
    └─> 保存检查点 (每50 episodes)

Episode结束
```

### 6.3 推理流程图

```
评估开始
    │
    ├─> 加载RIFT检查点
    │   ├─ 加载完整Pluto模型
    │   └─ 设置为eval模式
    │
    └─> 场景循环
        │
        ├─> 环境重置
        │   ├─ 加载场景配置
        │   ├─ 生成Ego和CBVs
        │   └─ 初始化路线
        │
        └─> 时间步循环
            │
            ├─> 观测获取
            │   ├─ CBV中心状态
            │   ├─ 周围车辆状态
            │   ├─ 地图信息
            │   └─ 参考线
            │
            ├─> 特征构建 (PlutoFeatureBuilder)
            │   └─ 转换为PlutoFeature格式
            │
            ├─> 模型推理 (with torch.no_grad)
            │   ├─ 场景编码
            │   ├─ Transformer编码
            │   ├─ 规划解码
            │   └─ 输出候选轨迹和概率
            │
            ├─> 轨迹选择
            │   ├─ 根据概率选择最佳
            │   └─ 转换到局部坐标系
            │
            ├─> PID控制
            │   ├─ 计算横向误差
            │   ├─ 计算纵向误差
            │   └─ 生成控制指令
            │
            ├─> 执行控制
            │   └─> 应用到CARLA车辆
            │
            └─> 评估指标计算
                ├─ 碰撞率 (CPK)
                ├─ 越界率 (ORR)
                ├─ 舒适度 (UCR)
                └─ 速度/加速度分布

评估结束
    │
    └─> 统计结果输出
        ├─ 真实性指标 (S-SW, A-SW)
        ├─ 安全性指标 (CPK, 2D-TTC)
        └─ 可控性验证
```

---

## 七、配置文件说明

### 7.1 RIFT Pluto配置

**文件：** `rift/cbv/planning/config/rift_pluto.yaml`

```yaml
policy_name: 'rift_pluto'
policy_type: 'il'
obs_type: 'cbv_rift_pluto_obs'

# 奖励模型选择
reward_model: 'dense'  # dense, sparse, none

# Buffer配置
buffer_capacity: 4096  # 经验回放容量

# 训练配置
save_freq: 50  # 保存频率(episodes)

# RLFT特定配置
rlft_config_path: 'config'
rlft_config_name: 'rift_training.yaml'

# Pluto模型
ckpt_path: 'rift/cbv/planning/model_ckpt/pluto/pluto_1M_aux_cil.ckpt'
model_path: 'rift/cbv/planning/model_ckpt/rift_pluto'
use_prediction: False
topk: 10  # 保留前10个候选

# 观测配置
obs:
  max_agent: 48  # 最多48个周围车辆
  radius: 120    # 120米感知范围
  history_horizon: 2.0  # 2秒历史
  sample_interval: 0.1  # 0.1秒采样
```

### 7.2 RIFT训练配置

**文件：** `rift/cbv/planning/fine_tuner/rlft/config/rift_training.yaml`

```yaml
# 训练参数
epochs: 16
warmup_epochs: 3
lr: 1e-4
cl_lr_decay: 0.9
weight_decay: 1e-5

# 仅训练评分头
trainable_layers:
  - "planning_decoder.pi_head"

# WandB配置
wandb:
  mode: offline
  project: RIFT
  group: 'train_cbv-${name}'
```

### 7.3 运行命令示例

```bash
# 训练RIFT
CUDA_VISIBLE_DEVICES=0 python scripts/run.py \
    --ego_cfg pdm_lite.yaml \
    --cbv_cfg rift_pluto.yaml \
    --mode train_cbv \
    --num_scenario 2 \
    --repetitions 2 \
    --seed 0

# 评估RIFT
CUDA_VISIBLE_DEVICES=0 python scripts/run.py \
    --ego_cfg pdm_lite.yaml \
    --cbv_cfg rift_pluto.yaml \
    --mode eval \
    --repetitions 1 \
    --render  # 可选：可视化

# 多次运行（带重试）
bash scripts/run_multi.sh \
    -t 3 \                      # 最多重试3次
    -e pdm_lite.yaml \
    -c rift_pluto.yaml \
    -m train_cbv \
    -g 0 \                      # GPU ID
    -v                          # 可视化
```

---

## 八、实验结果分析

### 8.1 论文报告的关键指标

**真实性指标：**

- **S-SW (Speed Wasserstein)**: 速度分布相似度
- **A-SW (Acceleration Wasserstein)**: 加速度分布相似度

**安全性指标：**

- **CPK (Collision Per Kilometer)**: 每公里碰撞次数（越低越好）
- **2D-TTC (Time-To-Collision)**: 碰撞时间（越高越好）
- **ORR (Off-Road Rate)**: 越界率（越低越好）

**可控性验证：**

- **正常风格** vs **激进风格**的对比
- 不同奖励权重下的行为差异

### 8.2 与基线的比较

**论文表1总结（主要发现）：**

1. **Pure IL (Pluto)**: 真实性好但碰撞率高（协变量偏移）
2. **Pure RL (PPO, FREA)**: 安全性好但真实性差
3. **SFT方法**: 过于保守，效率低
4. **RIFT**: 在真实性和安全性之间达到最佳平衡

**优势量化：**

- CPK降低 ~30% vs Pure IL
- 2D-TTC提升 ~20% vs Pure IL
- S-SW/A-SW保持与Pure IL相近（真实性保持）

---

## 九、总结与建议

### 9.1 代码亮点

1. **模块化设计**：

   - Ego和CBV完全解耦
   - 策略、观测、奖励独立模块
   - 易于扩展新方法
2. **工程实践**：

   - 使用PyTorch Lightning简化训练
   - Hydra配置管理
   - 经验回放缓冲区优化
3. **仿真效率**：

   - 支持多场景并行（num_scenario=2）
   - 混合物理模式（hybrid physics）
   - PID控制器闭环跟踪

### 9.2 潜在改进方向

1. **模型架构**：

   - 尝试更大的Transformer (dim > 128)
   - 引入时序Attention
   - 探索端到端规划+控制
2. **训练策略**：

   - 在线学习（而非离线buffer）
   - 课程学习（从简单到复杂场景）
   - 多智能体协同训练
3. **奖励设计**：

   - 学习奖励函数（IRL）
   - 人类反馈（RLHF）
   - 分层奖励（短期+长期）

### 9.3 使用建议

**新手入门：**

1. 先运行评估模式熟悉系统
2. 使用提供的预训练模型
3. 从小场景（dev10）开始测试

**调参建议：**

1. 优先调整奖励权重（在 `reward_model.py`）
2. 观测半径影响计算效率（120m vs 60m）
3. Buffer容量影响样本多样性（4096 vs 8192）

**调试技巧：**

1. 使用 `--render`可视化轨迹
2. 查看 `log/`目录的训练曲线
3. 检查 `buffer.buffer_full`状态

---

## 附录：关键数据结构

### A. PlutoFeature结构

```python
PlutoFeature = {
    'agent': {
        'position': (N+1, T, 2),      # 位置
        'heading': (N+1, T),          # 航向角
        'velocity': (N+1, T, 2),      # 速度
        'acceleration': (N+1, T, 2),  # 加速度
        'shape': (N+1, T, 2),         # 尺寸[width, length]
        'category': (N+1,),           # 类别[EGO, VEHICLE, ...]
        'valid_mask': (N+1, T)        # 有效掩码
    },
    'map': {
        'polygon_center': (M, 3),     # 多边形中心[x, y, heading]
        'polygon_position': (M, P, 2), # 多边形顶点
        'polygon_orientation': (M,),   # 多边形朝向
        'polygon_type': (M,),         # 类型[LANE, LANE_CONNECTOR, ...]
        'valid_mask': (M, P)
    },
    'reference_line': {
        'position': (R, Ts, 2),       # 参考线点位置
        'vector': (R, Ts, 2),         # 切线方向
        'orientation': (R, Ts),       # 朝向角
        'valid_mask': (R, Ts)
    },
    'static_objects': {
        'position': (S, 2),
        'orientation': (S,),
        'shape': (S, 2),
        'type': (S,)
    }
}
```

疑问：这里agent中的N+1，T表示什么

疑问：这里map中的polygon_center的heading是什么，车道线为什么是多边形，不应该是线条点吗？在carla中是以多边形给出的车道线是吗？M,P分别代表什么？

疑问：这里reference_line是什么，车道的中心线？R,Ts代表什么？

疑问：RIFT中static_objects和agent包含哪些类别

疑问：训练RIFT时，PlutoFeature对应的数据，分别是怎么得到的？

### B. 模型输出结构

```python
PlutoOutput = {
    'trajectory': (bs, R, M, T, 6),           # 局部坐标轨迹[dx, dy, cos, sin, vx, vy]
    'probability': (bs, R, M),                # 概率分数
    'prediction': (bs, N, T, 6),              # 周围车辆预测
    'output_trajectory': (bs, T, 3),          # 全局坐标最佳轨迹[x, y, heading]
    'candidate_trajectories': (bs, R, M, T, 3), # 全局坐标候选[x, y, heading]
    'output_prediction': (bs, N, T, 6),       # 全局坐标预测
    'output_ref_free_trajectory': (bs, T, 3)  # 无参考线轨迹
}
```

疑问：局部坐标轨迹是什么，全局坐标最佳轨迹和全局坐标候选是什么？



### C. Buffer数据结构

```python
BufferSample = {
    'CBVs_obs': {
        'raw_pluto_feature': PlutoFeature,
        'route_ids': dict,
        'reference_lines': list,
        'route_waypoints': list,
        'interaction_wp': waypoint
    },
    'CBVs_actions': {
        CBV_id: (throttle, steer, brake)
    },
    'CBVs_actions_old_group_logits': {
        CBV_id: {
            'logits': (R, M),
            'valid_mask': (R, M)
        }
    },
    'CBVs_group_advantage': {
        CBV_id: {
            'advantage': (R, M),
            'valid_mask': (R, M)
        }
    },
    'CBVs_reward': {
        CBV_id: float
    },
    'CBVs_done': {
        CBV_id: bool
    }
}
```

---

## 参考文献

1. **RIFT论文**: Chen, K., Sun, W., Cheng, H., & Zheng, S. (2025). RIFT: Group-Relative RL Fine-Tuning for Realistic and Controllable Traffic Simulation. arXiv:2505.03344
2. **Pluto**: https://github.com/jchengai/pluto
3. **FREA**: https://github.com/CurryChen77/FREA
4. **Bench2Drive**: https://github.com/Thinklab-SJTU/Bench2Drive
5. **nuPlan**: https://github.com/motional/nuplan-devkit

---

**报告生成完成** ✅

本报告全面分析了RIFT的论文思想和代码实现，涵盖了从理论到工程的各个方面。希望对您理解和使用RIFT系统有所帮助！
