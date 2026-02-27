# RIFT 在 AV-centric 闭环仿真框架中的流程与实现细节

> 基于 RIFT 论文（arXiv:2505.3344）及代码库（/home/yr/yr/code/AD/PDP/RIFT）整理
> 模型：claude-sonnet-4-6  日期：2026-02-27

---

## 第1章：整体框架概述

### 1.1 核心思想：预训练 + 微调

RIFT 借鉴大语言模型的"预训练 + 微调"范式，将两类仿真平台的优势结合：

| 阶段          | 平台                     | 方法           | 目标                          |
| ------------- | ------------------------ | -------------- | ----------------------------- |
| 阶段1：预训练 | 数据驱动仿真器（nuPlan） | 模仿学习（IL） | 轨迹级真实性 + 路线级可控性   |
| 阶段2：微调   | 基于物理仿真器（CARLA）  | 强化学习（RL） | 风格级可控性 + 缓解协变量偏移 |

关键洞见在于：开环IL预训练的轨迹生成头（generation head）在路线级先验下仍然鲁棒，而评分头（scoring head）对分布偏移更脆弱。因此RIFT **冻结生成头、只微调评分头**，以最小代价获得最大收益。

### 1.2 AV-centric 仿真中的三类角色

```
┌─────────────────────────────────────────────────────────┐
│                    CARLA 仿真环境                         │
│                                                           │
│  ┌─────────┐   沿预定路线行驶   ┌─────────────────────┐  │
│  │   AV    │◄──────────────────►│   CBV（1~3辆）      │  │
│  │ PDM-Lite│   (关键交互)       │  RIFT-Pluto 控制     │  │
│  └─────────┘                   └─────────────────────┘  │
│       │                                │                  │
│       │ 非关键交互                      │                  │
│       ▼                                ▼                  │
│  ┌─────────────────────────────────────────────────────┐ │
│  │              BV（背景车，多辆）                       │ │
│  │              规则驱动（IDM等），不被RL控制             │ │
│  └─────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

- **AV（Ego）**：沿预定全局路线行驶的自动驾驶车，评估时用 PDM-Lite（特权规划器），训练CBV时为固定对手
  疑问：一个场景中，ego车辆的路径是一直不变的吗？还是会发生改变？我理解一个场景中，此次场景的rollout时，模型参数不改变，则ego车辆路线不会改变，CBV和路径也不会改变，是这样吗？
- **BV（Background Vehicle）**：场景中的普通背景车，使用基于规则的驾驶策略（IDM等），不参与RL训练
- **CBV（Critical Background Vehicle）**：经路线级交互分析筛选出的、最可能与AV发生交互的关键车辆；由RIFT-Pluto策略控制，是RL训练的主体

### 1.3 算法1伪代码与代码映射（鸟瞰）

论文算法1：

```
输入：IL预训练模型 π_θinit，buffer D
π_θ ← π_θinit
对迭代 = 1,...,I：          ← [代码] while len(data_loader) > 0 (buffer_full时触发)
  更新旧策略 π_θold ← π_θ  ← [代码] 训练完成后 _load_infer_model_state() 同步推理模型
  while buffer D 未填满：   ← [代码] buffer.buffer_full == False 时持续收集
    对 step = 1,...,T：     ← [代码] while not self.env.all_scenario_done()
      获得G条候选轨迹        ← [代码] pluto_model(pluto_feature_data)
      对每条候选执行前向模拟  ← [代码] traj_evaluator.get_grpo_advantage()
      计算奖励与优势          ← [代码] get_rollout_return()
      将转移存入buffer D     ← [代码] buffer.store(data_dict)
  对RIFT迭代 =1,...,μ：    ← [代码] trainer.fit()，epochs=16
    采样mini-batch          ← [代码] DataLoader(shuffle=True, batch_size=256)
    最大化RIFT目标更新 π_θ  ← [代码] get_rift_loss() → optimizer.step()
输出：RL微调后的规划模型
```

### 1.4 疑问解答：I 是什么？

**I 不是场景数量，而是"buffer填满并触发一次完整训练"的次数。**

具体地：

- 每个 I-迭代 = "收集若干场景直到buffer填满" + "对buffer做μ=16轮梯度更新"
- 代码中没有显式的I循环变量，而是隐含在 `while len(data_loader) > 0` 中：
  - `data_loader.total`（Bench2Drive训练集共440条路线）决定了最多处理多少场景
  - `buffer.buffer_full` 判断决定何时触发训练
  - 每次训练完成后buffer被重置，之后继续收集新数据，直到所有路线被处理完

以数值估算：buffer_capacity=4096步，每个场景平均贡献约100~300步（取决于CBV数量和场景时长），则大约每15~40个场景触发一次训练，440条路线总共触发约11~29次训练（即I≈11~29次）。

---

## 第2章：代码架构与模块分工

### 2.1 关键文件索引

| 文件路径                                                            | 功能                              |
| ------------------------------------------------------------------- | --------------------------------- |
| `scripts/run.py`                                                  | 程序入口，CARLA连接，配置加载     |
| `rift/carla_runner.py`                                            | 训练/评估主循环编排               |
| `rift/gym_carla/envs/carla_env.py`                                | OpenAI Gym风格的CARLA环境接口     |
| `rift/gym_carla/buffer/cbv_rollout_buffer.py`                     | On-policy滚动缓冲区               |
| `rift/cbv/planning/pluto/pluto.py`                                | Pluto策略基类（推理）             |
| `rift/cbv/planning/fine_tuner/rlft/rlft_pluto.py`                 | RLFT训练基类（含train()方法）     |
| `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py`      | RIFT推理+优势计算                 |
| `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_trainer.py`    | RIFT Lightning训练器（损失函数）  |
| `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_datamodule.py` | 数据模块（Dataset/DataLoader）    |
| `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py`   | Rollout核心：前向模拟、碰撞、奖励 |
| `rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py`  | PID控制器 + 自行车动力学模型      |
| `rift/gym_carla/reward/reward_model.py`                           | 密集奖励模型                      |
| `rift/cbv/planning/fine_tuner/training_builder.py`                | Lightning训练引擎构建             |
| `rift/cbv/planning/fine_tuner/rlft/config/rift_training.yaml`     | 训练超参数配置                    |

### 2.2 类层次关系

```
PLUTO (pluto.py)                    ← IL推理基类
  └─ RLFTPluto (rlft_pluto.py)     ← RL微调基类，含 train() 方法
       └─ RIFTPluto (rift_pluto.py) ← RIFT特有：get_action() 时计算group_advantage
```

**关键设计：推理模型（inference model）与训练模型（train model）分离**

```python
# rlft_pluto.py::set_mode('train')
self.train_model = CUDA(PlanningModel(...))  # 训练用，train模式
self.pluto_model.eval()                       # 推理用，eval模式（旧策略）
```

`pluto_model`（eval）在仿真中生成动作，完成一轮训练后，`train_model`的权重同步回 `pluto_model`，实现旧→新策略的更新。

---

## 第3章：外层训练循环（I迭代的代码实现）

`carla_runner.py::train_cbv()` 是训练主循环，结构如下：

```python
# rift/carla_runner.py:185-247
def train_cbv(self, data_loader, buffer):
    while len(data_loader) > 0:  # 遍历所有路线
        # 1. 采样并行场景（通常2个，无路线重叠）
        sampled_scenario_configs = data_loader.sampler()

        # 2. 构建CARLA环境
        self.build_env(sampled_scenario_configs)

        # 3. 重置环境，获得初始观测
        ego_obs_list, CBVs_obs_list, info_list = self.env.reset(sampled_scenario_configs)

        # 4. 设置AV的路线（AV固定，不训练）
        self.ego_policy.set_ego_and_route(...)

        # 5. 仿真循环（算法1中的 step=1,...,T）
        while not self.env.all_scenario_done():
            ego_actions_dict = self.ego_policy.get_action(...)       # AV决策
            CBVs_actions_dict = self.cbv_policy.get_action(...)      # CBV决策 + rollout计算
            data_dict = self.env.step(...)                           # 执行一步
            buffer.store(data_dict)                                  # 存入buffer
            # 更新obs和info...

        # 6. 清理CARLA环境
        self.env.clean_up()

        # 7. 若buffer已满，触发训练（算法1中的 μ迭代）
        self.cbv_policy.train(data_loader.index) if buffer.buffer_full else None

        # 8. 定期保存checkpoint
        if data_loader.index % save_freq == 0:
            self.cbv_policy.save_model(data_loader.index)
```

**旧策略何时更新**：每次 `cbv_policy.train()` 完成后，`rlft_pluto.py::train()` 的最后调用 `self._load_infer_model_state(self.checkpoint)` 将训练好的权重加载回 `pluto_model`（推理模型）。下一次仿真采样时，`pluto_model` 就是新策略，旧策略的logits已在上次采样时记录到buffer中。

---

## 第4章：场景加载与T的含义

### 4.1 场景如何加载

`TrainDataLoader` 管理路线配置文件（XML格式），每次调用 `sampler()` 采样若干条路线（通常2条，对应2个并行场景）。采样时会检查路线之间无重叠（基于KD-tree的空间查询），避免两个场景相互干扰。

训练集：Bench2Drive 的 `2×Bench2Drive220`，即两套各220条路线，共440条路线（`data_loader.total = 440`）。

### 4.2 疑问解答：T 是什么？

**T 不是固定值（不是8秒），而是由场景本身决定的CARLA仿真步数。**

代码中：

```python
while not self.env.all_scenario_done():
    # 每一次循环 = 一个CARLA时间步（0.1s）
    # 直到所有并行场景都结束（AV到达终点 or 发生严重碰撞 or 超时）
```

场景结束条件（来自Bench2Drive/CARLA Leaderboard标准）：

- AV成功到达目标点（正常完成）
- AV发生严重碰撞（提前终止）
- 超过最大时间限制（通常60~120秒 = 600~1200个CARLA时间步）

因此 T 是变长的，典型场景约为200~600步（20~60秒）。

**注意区分两个"T"**：

- 算法1中 `step=1,...,T`：CARLA仿真步数，决定一个场景持续多长
- rollout中的 `rollout_length=80`：前向模拟步数（8秒），是每步决策时做的轻量模拟

---

## 第5章：CBV识别机制（路线级交互分析）

在每个CARLA时间步，系统通过以下方式识别CBV：

### 5.1 判断标准

核心判据是 AV 与背景车在某个路点 $p_k$ 处的"到达目标距离差"：

$$
|\hat{D}_{\text{global}}(p_k, \mathcal{V}_i) - \hat{D}_{\text{global}}(p_k, \mathcal{V}_{\text{AV}})| < \delta
$$

- $\hat{D}_{\text{global}}$ 用 A* 算法计算从当前位置到路点的全局路径距离
- $\delta = 15\,\text{m}$：允许的最大距离差（可调节）
- 满足条件 → 该背景车与AV具有"路线级冲突"，被纳入CBV集合 $\mathcal{C}$

### 5.2 CBV 的参考线

识别出CBV后，A*规划的路径直接作为该CBV的全局导航路径，并进一步转换为Pluto模型的**参考线**（reference lines）。这些参考线对应"该CBV大致应走哪条路"的先验信息，是多模态轨迹生成的横向条件。

### 5.3 非CBV背景车的处理

非CBV的背景车继续使用规则驱动策略（如IDM跟车模型），不接受Pluto模型的控制，也不存储训练数据。这是"稀有性诅咒"的应对策略：只对少数关键车辆进行精细干预，避免计算量爆炸。

---

## 第6章：Pluto模型推理与候选轨迹生成

### 6.1 模型架构简览

```
输入：当前CBV状态 + 邻居历史 + 高精地图 + 参考线
         │
    ┌────▼────────────┐
    │  场景编码器       │  Agent Encoder + Map Encoder + Transformer(×4层)
    │  E_enc           │  输出统一的场景嵌入
    └────┬─────────────┘
         │
    ┌────▼────────────┐
    │  多模态解码器    │  横向查询(N_ref条参考线) × 纵向查询(N_lon=12个锚点)
    │  N_ref × N_lon  │  = G = N_ref × 12 条候选轨迹
    └────┬─────────────┘
         │
    ┌────▼─────────────────────────────────┐
    │  两个输出头（MLP）                    │
    │  生成头（冻结）：轨迹坐标 [G, T, 6]  │  T=80步(8秒)，6维=[x,y,cos θ,sin θ,vx,vy]
    │  评分头（可训练）：概率分布 [G]       │  softmax后表示每条候选的选择概率
    └──────────────────────────────────────┘
```

- **G = N_ref × N_lon**：候选轨迹总数。`N_ref` 是当前CBV处有效参考线数量（因位置而异，最多 `padded_R`条），`N_lon=12`（纵向锚点数=`num_modes`）
- 执行动作：选概率最高的候选轨迹，通过PID控制器转换为油门/方向盘/刹车

### 6.2 为何只微调评分头

**生成头** 在路线级先验（参考线）条件下，借助IL预训练的丰富知识，持续生成多样且合理的候选轨迹——它在闭环环境下没有明显退化，无需微调。

**评分头** 在开环训练中只见过专家数据的分布，闭环部署时面临协变量偏移——它对新状态的排序能力较弱，需要RL信号来调整选择偏好。

冻结生成头、只训练评分头，等价于：**保持"提供什么轨迹方案"不变，只改变"在这些方案中优先选哪个"**。

---

## 第7章：Rollout机制详解（最核心）

这是理解RIFT的最关键部分。Rollout在**每一个CARLA时间步、针对每一辆CBV**都会执行，而不是等场景结束后再做。

### 7.1 Rollout 的本质定义

**Rollout ≠ 跑完整个CARLA场景。**

Rollout是一种**离线的、轻量的前向模拟**，在单个CARLA时间步（0.1s）内：

1. Pluto 生成 G 条候选轨迹（仅是几何路径，不考虑动力学）
2. 对每条候选，用 PID + 自行车模型模拟80步（8秒）的执行结果
3. 在模拟轨迹上计算奖励、检测碰撞、检测出路
4. 归一化为 G 个优势值

整个过程在GPU上向量化并行完成（对G条候选同时计算），不需要重启CARLA，不影响当前正在执行的CARLA仿真。

### 7.2 Rollout 的调用位置

```
carla_runner.train_cbv()
  └─ cbv_policy.get_action()
       └─ rift_pluto.RIFTPluto.get_action()
            └─ rift_pluto.RIFTPluto._get_action()
                 └─ traj_evaluator.get_grpo_advantage()  ← Rollout 入口
                      ├─ get_ref_line_info()              步骤1：参考线偏差
                      ├─ get_center_rollout()             步骤2：中心车前向模拟
                      ├─ get_other_vehicle_rollout()      步骤3：周围车预测
                      ├─ get_collision_matrix()           步骤4：碰撞检测
                      ├─ get_off_road_matrix()            步骤5：出路检测
                      └─ get_rollout_return()             步骤6：奖励→优势
```

### 7.3 步骤1：参考线偏差计算

**文件**：`traj_evaluator.py::get_ref_line_info()`

对每条候选轨迹的每个时间步，计算：

- **横向偏差 `delta_dis`**：候选轨迹点与参考线最近点之间的有符号横向距离（利用叉积求有向距离）
- **航向偏差 `delta_angle`**：候选轨迹的航向角与参考线切线方向之差

这两个偏差后续用于奖励计算（车道对齐奖励和车道中心惩罚）。

> 叉积在这里的用法：给定参考线切向量 $\vec{t}$ 和候选点相对参考线最近点的向量 $\vec{d}$，叉积 $\vec{t} \times \vec{d}$ 的z分量符号表示候选点在参考线左侧（正）还是右侧（负），模值等于平行四边形面积除以底边长即得横向距离。

### 7.4 步骤2：中心车前向模拟（Rollout核心）

**文件**：`traj_evaluator.py::get_center_rollout()` → `track_propogate.py::TrackPropagate.propagate()`

#### 第一层：坐标变换（`get_center_rollout`）

Pluto 输出的轨迹是以**当前CBV为原点的局部坐标系**，需要先转换到全局坐标系：

```python
# 旋转矩阵基于CBV当前航向角
ref_traj_pos = torch.matmul(local_traj_pos, rot_mat) + center_cur_pos
ref_traj_heading = local_traj_angle + center_cur_heading
# 调用物理仿真
rollout = self.center_rollout_model.propagate(ref_traj_pos, ref_traj_heading, history_states)
```

#### 第二层：逐步物理仿真（`TrackPropagate.propagate`）

```python
# 初始化：从CBV当前状态开始
rollout_center = [初始位置]   # [G, 2]
rollout_angle  = [初始航向]   # [G]
rollout_speed  = [初始速度]   # [G]

while forward_step < rollout_length - 1:  # 循环79步（rollout_length=80）

    # ① 获取局部参考轨迹（前30个路点，转到车辆坐标系）
    local_traj_pos = get_local_traj_pos(ref_traj, closest_index, cur_pos, cur_angle)

    # ② PID控制器计算控制量
    actions = batch_pid_controller.control_pid(local_pos=local_traj_pos, speed=cur_speed)
    # 输出 [G, 3]：(throttle, steer, brake)

    # ③ 运动学自行车模型前向传播
    next_pos, next_heading, next_speed = kinematic_bicycle_model.forward(
        locations=cur_pos, headings=cur_angle, speeds=cur_speed, actions=actions
    )

    # ④ 存储新状态
    rollout_center.append(next_pos)
    forward_step += 1

# 后处理：有限差分推导加速度、角速度
rollout_acc, rollout_angular_vel, ... = derive_kinematics(rollout_angle, rollout_speed)
# 计算车辆边界框顶点（用于碰撞检测）
vertices = compute_agents_vertices_torch(rollout_center, rollout_angle, shape)
```

**每一步内部流程可视化**：

```
参考轨迹 ref_traj_pos [G, 80, 2]
        │
        ▼
get_local_traj_pos()       截取前方30个路点，转到当前车辆坐标系
        │  [G, 30, 2]
        ▼
BatchPIDController          基于路点计算控制量
  速度PID(K_P=5.0, K_I=0.5, K_D=1.0)  → 期望速度 → 油门/刹车
  转向PID(K_P=1.25, K_I=0.75, K_D=0.3) → 瞄准点角度 → 方向盘
        │  [G, 3] (throttle, steer, brake)
        ▼
BatchKinematicBicycleModel  运动学自行车模型
  滑移角 β = atan(Lr/(Lf+Lr) * tan(轮转角))
  dx = v*cos(θ+β)*dt,  dy = v*sin(θ+β)*dt
  dθ = (v/Lr)*sin(β)*dt
  速度更新用多项式拟合（World on Rails参数）
        │  (next_pos, next_heading, next_speed)
        ▼
存储到 rollout 列表
```

**自行车模型关键参数**（调自 World on Rails）：

- `Lf = -0.0908`（前轴到质心）
- `Lr = 1.4178`（后轴到质心）
- `steering_gain = 0.3685`
- `dt = 0.1s`

### 7.5 步骤3：周围车辆前向预测

**文件**：`traj_evaluator.py::get_other_vehicle_rollout()`

**关键假设**：周围车辆在预测时域内**保持当前控制量不变**。

```python
# 获取周围车辆当前的控制量（来自CARLA API）
previous_controls = [actor.get_control() for actor in nearby_actors]

# 用同样的自行车模型，假设控制量不变，预测80步
for i in range(num_future_frames=80):
    locations, headings, velocities = other_vehicle_model.forecast_other_vehicles(
        locations, headings, velocities, previous_controls  # 控制量固定
    )
```

**不确定性处理**：边界框随预测步数增加而膨胀：

- 膨胀系数与速度和预测步数成正比
- 越远的预测，边界框越大，碰撞检测越保守

这使得奖励计算能反映与真实环境的交互效果，而不仅仅是CBV自身的运动学。

### 7.6 步骤4：碰撞检测

**文件**：`traj_evaluator.py::get_collision_matrix()`

```python
# center_rollout_vertices: [G, Ts, 4, 2]  CBV的边界框
# other_vehicle_vertices:  [N, Ts, 4, 2]  周围车的边界框

for j in range(Ts):  # 遍历每个时间步
    # 用STRtree空间索引加速多边形相交查询（Shapely库）
    tree = STRtree(other_polygons_at_step_j)
    for i in range(G):
        if tree.query(ego_polygon_i_at_step_j) 有相交:
            collision_matrix[i, j] = True

# 输出 collision_matrix: [G, Ts]  布尔矩阵
```

使用 Shapely 的 STRtree（空间索引树）提高多边形相交查询效率，对 G×N×Ts 次查询尤为重要。

### 7.7 步骤5：出路检测

**文件**：`traj_evaluator.py::get_off_road_matrix()`

方法：将HD地图的可行驶区域栅格化为400×400像素的掩码（分辨率0.5m/pixel），然后查询每个rollout点的像素坐标是否在可行驶区域外。

### 7.8 步骤6：奖励计算与GRPO优势归一化

**文件**：`traj_evaluator.py::get_rollout_return()`

```python
def get_rollout_return(self, ..., gamma=0.98):
    for i in range(G):         # 对每条候选轨迹
        for j in range(Ts):    # 对每个时间步
            r_t = reward_model.get_reward(
                delta_dis[i,j], delta_angle[i,j],
                speed[i,j], acc[i,j],
                angular_vel[i,j], angular_acc[i,j],
                collision[i,j], off_road[i,j]
            )
            rollout_return[i] += r_t * (gamma ** j)

            if collision[i,j]:
                break  # 碰撞后立即停止评估该候选

    # GRPO组内归一化
    mean_return = np.mean(rollout_return)      # 组内平均
    std_return  = np.std(rollout_return) + 1e-5
    advantage = (rollout_return - mean_return) / std_return  # [G]
    advantage = advantage.reshape(R, M)        # [R, M]
```

**GRPO优势的含义**：不使用全局基线，而是用**同一组G条候选的平均回报**作为基线。$\hat{A}_i > 0$ 表示该候选比组内平均更好，$\hat{A}_i < 0$ 表示更差。这使得优势值只反映相对排名，而非绝对奖励大小，训练更稳定。

---

## 第8章：奖励模型

**文件**：`rift/gym_carla/reward/reward_model.py`

RIFT使用**状态级密集奖励**（State-Wise Reward Model），在每个时间步都给出一个标量奖励：

$$
R = R_{\text{collision}} + R_{\text{off-road}} + R_{\text{comfort}} + R_{\text{l-align}} + R_{\text{l-center}} + R_{\text{velocity}} + R_{\text{timestep}}
$$

| 奖励分量                                                                              | 默认权重       | 含义                                               |
| ------------------------------------------------------------------------------------- | -------------- | -------------------------------------------------- |
| $R_{\text{collision}} = -(\alpha + |v|) \cdot \mathbb{1}_{\text{collision}}$        | $\alpha=20$  | 碰撞惩罚，速度越高惩罚越大（鼓励低速碰撞也要避免） |
| $R_{\text{off-road}} = -\alpha \cdot \mathbb{1}_{\text{boundary}}$                  | $\alpha=5$   | 驶出可行驶区域                                     |
| $R_{\text{comfort}} = -\alpha \cdot (\mathbb{1}_{|a|>4} + \mathbb{1}_{|\omega|>4})$ | $\alpha=0.8$ | 加速度/角加速度过大的惩罚                          |
| $R_{\text{l-align}}$（航向对齐）                                                    | $\alpha=0.5$ | 鼓励沿参考线方向行驶，且速度方向与车道平行         |
| $R_{\text{l-center}}$（车道中心）                                                   | $\alpha=0.6$ | 惩罚偏离车道中心线过大                             |
| $R_{\text{velocity}}$（速度奖励）                                                   | $\alpha=0.1$ | 鼓励在$3\sim20$ m/s 范围内向前运动               |
| $R_{\text{timestep}}$（时间步惩罚）                                                 | $\alpha=0.1$ | 对非静止时间步施加小惩罚，鼓励效率                 |

**Normal vs Aggressive 风格**：通过调整各分量权重实现。激进风格（Aggressive）降低碰撞惩罚权重、提高速度奖励权重，使CBV倾向于快速超车行为。

---

## 第9章：转移的含义与Buffer存储

### 9.1 疑问解答：转移是什么？

**在RIFT中，"转移"（transition）指一个CARLA时间步内一辆CBV的完整数据记录**，对应RL中的 $(s_t, a_t, r_t, s_{t+1})$ 加上RIFT特有的组信息：

| 数据键                              | 内容                              | 维度说明                 |
| ----------------------------------- | --------------------------------- | ------------------------ |
| `CBVs_obs`                        | 当前观测（pluto特征）             | 场景编码特征             |
| `CBVs_actions`                    | 执行的控制量                      | (throttle, steer, brake) |
| `CBVs_actions_old_group_logits`   | **所有G条候选的旧策略概率** | [R, M]                   |
| `CBVs_group_advantage`            | **所有G条候选的GRPO优势**   | [R, M]                   |
| `CBVs_reward`                     | 当前步的即时奖励                  | scalar                   |
| `CBVs_next_obs`                   | 下一时刻的观测                    | 同obs                    |
| `CBVs_terminated` / `CBVs_done` | 是否终止                          | bool                     |

**重要区别**：RIFT的转移不只记录了被执行的那条轨迹的信息，而是记录了**全部G条候选**的优势和旧策略概率，这正是实现组相对优化的关键。

### 9.2 CBVRolloutBuffer 工作机制

**文件**：`rift/gym_carla/buffer/cbv_rollout_buffer.py`

Buffer设计为 `deque(maxlen=4096)`，关键流程：

```
CARLA仿真每一步
  └─ env.step() 返回 data_dict（包含所有并行场景的所有CBV数据）
       └─ buffer.store(data_dict)
            └─ process_data_dict(data_dict)  ← 关键：轨迹级整理
                 ├─ 遍历每个并行场景 i
                 │   └─ 遍历场景i的每辆CBV
                 │        ├─ 将当前步数据追加到 temp_buffer[CBV_id]
                 │        └─ 若 CBVs_done[CBV_id] == True：
                 │             └─ 将 temp_buffer[CBV_id] 的整条轨迹
                 │                pop出，加入 processed_data_dict
                 └─ 返回 processed_data_dict（只含完整轨迹的步级数据）
```

**为何等轨迹结束才存入**：`temp_buffer` 是中间暂存区，等CBV完成整个episode（达到目的地、碰撞、或被重新识别）后，才将其轨迹的每个时间步作为独立的训练样本存入正式buffer。这保证了buffer中没有截断的不完整轨迹片段，且过短的轨迹（`<5步`）会被丢弃，避免质量差的数据污染训练。

**Buffer容量**：`buffer_capacity = 4096`（步数，每步=一辆CBV的一个时间步）。当 `buffer_pos >= 4096` 时，`buffer_full = True`，触发训练。

### 9.3 Buffer满时的数据状态

一个满buffer = 4096条 "CBV单步样本"，每条样本包含：该时间步的场景特征、动作、奖励，以及**提前计算好**的 G 个候选的优势值和旧策略logits。这些数据来自若干个场景的若干辆CBV的若干步，是真正的"on-policy"数据（都来自当前策略的轨迹）。

---

## 第10章：策略微调（μ迭代的实现）

### 10.1 疑问解答：μ 是什么？

**μ = `epochs = 16`**，即每次buffer满后，对整个buffer做**16轮**完整遍历（每轮 = 一个epoch），每轮内用mini-batch梯度更新。

来源：`rift/cbv/planning/fine_tuner/rlft/config/rift_training.yaml`

```yaml
epochs: 16          # μ = 16
warmup_epochs: 3    # 前3个epoch做学习率预热
lr: 1e-4
```

### 10.2 疑问解答：mini-batch 采样

**随机采样**，有以下设计：

来源：`rift/cbv/planning/fine_tuner/rlft/config/datamodule/rift_datamodule.yaml`

```yaml
train_batch_size: 256    # 每个mini-batch含256个样本
shuffle: true            # 随机打乱
train_ratio: 0.9         # 90%用于训练，10%用于验证
```

- `random_split` 将4096个样本随机划分为 3686个训练 + 410个验证
- 训练时 `shuffle=True`，每个epoch重新随机打乱
- 每个epoch约 $\lceil 3686/256 \rceil = 15$ 个mini-batch

### 10.3 疑问解答：如何最大化RIFT目标（式9）

**通过 PyTorch Lightning 的 `trainer.fit()` 实现，优化方式是"最大化RIFT目标 = 最小化负RIFT目标"。**

训练链路：

```
rlft_pluto.train()
  └─ build_training_engine()          构建Lightning训练引擎
  └─ training_engine.trainer.fit()    启动训练
       └─ LightningTrainer.training_step()   每个mini-batch调用
            └─ _step()
                 └─ forward()         模型前向（只有评分头在更新）
                 └─ _compute_objectives()
                      └─ get_rift_loss()     计算RIFT损失
                 └─ optimizer.step()  AdamW梯度更新
```

**`get_rift_loss()` 实现**（`rift_trainer.py:140-182`）：

```python
def get_rift_loss(self, probability, cur_data, batch):
    bs, R, M = probability.shape

    # 1. 当前策略的log概率（新策略π_θ）
    log_action_prob = F.log_softmax(probability.view(bs, -1), dim=1)  # [bs, G]

    # 2. 旧策略的log概率（旧策略π_θold，来自buffer）
    old_group_logits = batch['old_group_logits_torch']
    old_group_log_prob = F.log_softmax(old_group_logits.view(bs, -1), dim=1)  # [bs, G]

    # 3. 重要性比率
    ratio = torch.exp(log_action_prob - old_group_log_prob)  # ρ_i = π_θ / π_θold

    # 4. Dual-Clip PPO 目标（实现论文式9）
    group_advantage = batch['group_advantage_torch'].view(bs, -1)  # [bs, G]
    unclipped  = group_advantage * ratio                           # ρ·Â
    clipped    = group_advantage * torch.clamp(ratio, 0.8, 1.2)   # clip(ρ,1-ε,1+ε)·Â
    min_obj    = torch.min(unclipped, clipped)                     # PPO裁剪
    max_obj    = torch.max(min_obj, group_advantage * 3.0)         # dual-clip下界 c=3.0
    objective  = torch.where(group_advantage < 0, max_obj, min_obj)
    # 等价于：Â≥0用min_obj，Â<0用max_obj

    # 5. 只对有效候选取均值（等权重）
    valid_objective = objective[valid_mask_flat]
    surrogate = valid_objective.mean()

    # 6. 损失 = 负目标（最大化目标 = 最小化损失）
    rift_loss = -surrogate
    return rift_loss
```

**双重裁剪的参数**：`ε=0.2`（clip范围 [0.8, 1.2]），`c=3.0`（负优势下界）

**优化器**：AdamW，学习率 `lr=1e-4`（随训练轮次指数衰减，`cl_lr_decay=0.9`，最小 `min_lr=1e-6`）；梯度裁剪 `gradient_clip_val=0.5`

### 10.4 可训练参数范围

```yaml
trainable_layers:
  - "planning_decoder.pi_head"  # 只有这一个模块的参数有梯度
```

`planning_decoder.pi_head` 是评分头，是一个小型MLP，参数量远小于整个Pluto模型。生成头（`planning_decoder.traj_head`）和编码器全部冻结。

### 10.5 训练完成后的收尾

`rlft_pluto.py::train()` 末尾：

```python
# 1. 更新最新checkpoint路径
self.update_training_ckpt()

# 2. 将train_model权重同步回推理模型（pluto_model）
self._load_infer_model_state(self.checkpoint)

# 3. 释放GPU内存
del training_engine
torch.cuda.empty_cache()

# 4. 重置buffer，准备下一轮数据收集
self.buffer.reset_buffer()
```

---

## 第11章：旧策略与新策略

### 11.1 两个模型的对应关系

|              | 旧策略$\pi_{\theta_{\text{old}}}$                                     | 新策略$\pi_\theta$              |
| ------------ | ----------------------------------------------------------------------- | --------------------------------- |
| 代码中的模型 | `self.pluto_model`（eval模式）                                        | `self.train_model`（train模式） |
| 参数状态     | 上一次训练完成后的权重（或初始IL预训练权重）                            | 当前正在被梯度更新的权重          |
| 用途         | 采样数据、计算old_logits、作为重要性采样参考                            | 被Lightning训练，最大化RIFT目标   |
| 更新时机     | 每次训练完成后，`_load_infer_model_state()` 将train_model权重同步过来 | 每个mini-batch的optimizer.step()  |

### 11.2 重要性比率的计算流程

```
采样阶段（用旧策略）：
  pluto_model(scene) → probability [R, M]
  → 记录 old_group_logits = probability  ← 存入buffer

训练阶段（用新策略）：
  train_model(scene) → probability_new [R, M]
  → log_action_prob = log_softmax(probability_new.view(bs, -1))
  → old_log_prob    = log_softmax(old_group_logits.view(bs, -1))
  → ratio = exp(log_action_prob - old_log_prob) = π_θ / π_θold
```

**注意**：old_logits是在仿真时记录的raw logits（softmax前的分数），训练时统一做log_softmax后相减取exp，等价于概率之比。

---

## 第12章：关键参数汇总

### 12.1 训练超参数

| 参数                  | 值   | 含义                        |
| --------------------- | ---- | --------------------------- |
| `buffer_capacity`   | 4096 | buffer中存储的CBV单步样本数 |
| `epochs` (μ)       | 16   | 每次buffer满后的训练epoch数 |
| `train_batch_size`  | 256  | mini-batch大小              |
| `train_ratio`       | 0.9  | 训练集比例                  |
| `shuffle`           | True | mini-batch随机采样          |
| `lr`                | 1e-4 | 初始学习率（AdamW）         |
| `cl_lr_decay`       | 0.9  | 每轮训练后学习率衰减系数    |
| `gamma`             | 0.98 | 折扣因子                    |
| `epsilon` (clip)    | 0.2  | PPO裁剪范围 [0.8, 1.2]      |
| `c` (dual-clip)     | 3.0  | 负优势下界倍数              |
| `gradient_clip_val` | 0.5  | 梯度裁剪阈值                |

### 12.2 Rollout 参数

| 参数                    | 值                | 含义                |
| ----------------------- | ----------------- | ------------------- |
| `rollout_length`      | 80                | 前向模拟步数（8秒） |
| `dt`                  | 0.1s              | 仿真时间步长        |
| `num_modes` (M/N_lon) | 12                | 纵向候选数          |
| `radius`              | 120m              | 场景观测半径        |
| `future_steps`        | 80                | 轨迹预测时域        |
| `history_steps`       | 21                | 历史帧数（2.1秒）   |
| `bbox_inflation`      | 1.1×             | 边界框膨胀系数      |
| 速度PID                 | (5.0, 0.5, 1.0)   | K_P, K_I, K_D       |
| 转向PID                 | (1.25, 0.75, 0.3) | K_P, K_I, K_D       |

### 12.3 训练规模

| 项目            | 值                                         |
| --------------- | ------------------------------------------ |
| 训练数据集      | Bench2Drive 2×Bench2Drive220（440条路线） |
| 评估数据集      | Bench2Drive dev10                          |
| 硬件            | 单卡 NVIDIA GeForce RTX 4090D              |
| 总训练时间      | 约8小时                                    |
| CARLA并行场景数 | 2                                          |
| 约训练轮次(I)   | ~11~29次（每次填满4096步buffer）          |
| 可训练参数      | `planning_decoder.pi_head`               |

---

## 第13章：完整流程图（综合总结）

```
scripts/run.py
    ↓ 加载配置，连接CARLA
CarlaRunner.run() [mode='train_cbv']
    ↓ 构建 TrainDataLoader(440条路线), CBVRolloutBuffer(cap=4096)
    ↓ 加载 IL预训练 pluto checkpoint
    ↓ AV策略(PDM-Lite)设为eval模式

CarlaRunner.train_cbv(data_loader, buffer)
┌──────────────────────────────────────────────────────┐
│ while len(data_loader) > 0:  [遍历440条路线]          │
│                                                        │
│   sampled_configs = data_loader.sampler()             │
│   [采样2条无重叠路线]                                   │
│                                                        │
│   build_env() → env.reset()                           │
│   [CARLA中生成AV、CBV、BV]                             │
│                                                        │
│   ┌──────────────────────────────────────────────┐   │
│   │ while not env.all_scenario_done():  [T步]    │   │
│   │                                              │   │
│   │   ego_policy.get_action()                    │   │
│   │   [PDM-Lite决策，不训练]                      │   │
│   │                                              │   │
│   │   cbv_policy.get_action()  ◄── 核心步骤      │   │
│   │   ├─ pluto_model 前向推理                     │   │
│   │   │   输出 G=R×12 条候选轨迹 + 概率           │   │
│   │   ├─ 选最高分候选 → PID → 控制量              │   │
│   │   └─ traj_evaluator.get_grpo_advantage()     │   │
│   │       [对所有G条候选做80步轻量前向仿真]         │   │
│   │       [计算折扣奖励 → 组内归一化 → Â[R,M]]    │   │
│   │                                              │   │
│   │   env.step(ego_action, cbv_action)           │   │
│   │   [CARLA执行一步，返回新状态]                  │   │
│   │                                              │   │
│   │   buffer.store(data_dict)                    │   │
│   │   [存入：obs, action, reward, Â, old_logits] │   │
│   └──────────────────────────────────────────────┘   │
│                                                        │
│   env.clean_up()                                       │
│                                                        │
│   if buffer.buffer_full:  [4096步已满]                 │
│   ┌──────────────────────────────────────────────┐   │
│   │ cbv_policy.train()  [μ=16 epochs]            │   │
│   │ ├─ 构建 RIFTDataModule(buffer, bs=256)        │   │
│   │ ├─ random_split: 3686训练 / 410验证           │   │
│   │ └─ for epoch in range(16):                   │   │
│   │     for mini_batch in DataLoader(shuffle=T): │   │
│   │       train_model 前向（只评分头有梯度）        │   │
│   │       get_rift_loss(): dual-clip PPO 损失     │   │
│   │       AdamW.step() + 梯度裁剪                │   │
│   │ ├─ 保存 checkpoint                           │   │
│   │ ├─ pluto_model.load(train_model_ckpt)        │   │
│   │ │  [新策略 → 推理模型，下轮用作旧策略]          │   │
│   │ └─ buffer.reset()  [清空，准备下一轮]          │   │
│   └──────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────┘

输出：微调后的 planning_decoder.pi_head（评分头）
```

---

## 附录：各疑问索引

| 疑问                              | 对应章节          | 简要答案                                                                         |
| --------------------------------- | ----------------- | -------------------------------------------------------------------------------- |
| I是什么？是场景数量吗？           | 第1.4节, 第3章    | 不是场景数量，是buffer填满并触发训练的次数（约11~29次）                          |
| 转移是什么？                      | 第9.1节           | 一个时间步内一辆CBV的完整数据：(obs, action, reward, G条候选的Â, π_old_logits) |
| μ是什么？                        | 第10.1节          | epochs=16，即对buffer做16轮遍历更新                                              |
| mini-batch随机采样？有要求吗？    | 第10.2节          | 随机shuffle，batch_size=256，train_ratio=0.9，无特殊约束                         |
| 如何最大化RIFT目标（式9）？       | 第10.3节          | 计算dual-clip PPO损失（负目标），用AdamW最小化                                   |
| T是什么？时间步长8s？             | 第4.2节           | CARLA仿真步数直到场景结束，非固定值（约200~600步）；rollout用的80步才是8s        |
| 前向模拟怎么做？是否跑完整场景？  | 第7章             | 不跑完整场景，而是每步用PID+自行车模型对G条候选各做80帧离线仿真                  |
| rollout按场景训练？训练多少数据？ | 第9.3节, 第12.3节 | 按步（不按场景），buffer=4096步；训练集440条路线，单卡~8小时                     |
