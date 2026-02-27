# RIFT 中的 Rollout 机制详解

## 1. 什么是 Rollout

在强化学习和自动驾驶规划领域，**rollout** 指的是将候选轨迹通过物理仿真模型进行**前向模拟执行**的过程。

在 RIFT 中，IL（模仿学习）模型 Pluto 会生成多条候选轨迹（candidate trajectories），这些轨迹只是几何/运动学意义上的规划路径。Rollout 的作用是：将这些候选轨迹通过 **PID 控制器 + 运动学自行车模型（Kinematic Bicycle Model）** 进行前向模拟，产生**实际执行后的轨迹**，从而：

1. 考虑控制误差和车辆动力学约束
2. 检测与周围车辆的碰撞
3. 检测是否驶出可行驶区域（off-road）
4. 基于模拟结果计算奖励（reward）和优势值（advantage）

**核心区别：**

- **Trajectory（原始轨迹）**：Pluto 模型直接输出的规划路径，不考虑实际控制
- **Rollout（执行轨迹）**：经过车辆模型和控制器仿真后的轨迹，包含真实动力学效果

---

## 2. Rollout 在整体训练流程中的位置

```
训练主循环 (CarlaRunner.train_cbv)
  │
  ├─ 环境重置 → env.reset()
  │
  ├─ 交互循环 (while not all_scenario_done)
  │   │
  │   ├─ Ego 策略推理 → ego_policy.get_action()
  │   │
  │   ├─ CBV 策略推理 → cbv_policy.get_action()  ← 内部触发 Rollout
  │   │   └─ RIFTPluto._get_action()
  │   │       └─ TrajEvaluator.get_grpo_advantage()  ← Rollout 核心
  │   │
  │   ├─ 环境执行 → env.step()
  │   │
  │   └─ 数据存储 → buffer.store(data_dict)  ← 包含 rollout 计算的 advantage
  │
  └─ 训练 → cbv_policy.train() (PPO 更新，使用 buffer 中的数据)
```

对应代码位置：`rift/carla_runner.py:185-247`

疑问：rollout是按照场景来训练的吗？训练了多少个场景，或者说训练了多少数据，我不太理解

---

## 3. Rollout 的实现步骤

### 3.1 入口：GRPO Advantage 计算

**文件**：`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py:422-475`

`get_grpo_advantage()` 是 rollout 的总入口，它依次执行以下 6 个步骤：

```python
def get_grpo_advantage(self,
        center_history_states,   # 中心车辆历史状态
        trajectories,            # 原始候选轨迹 [R, M, T, 6]
        ref_line_pos,            # 参考线位置
        ref_line_angle,          # 参考线角度
        nearby_actors):          # 周围车辆 (CARLA actor 对象)
```

**步骤概览：**

| 步骤 | 方法                            | 说明                             |
| ---- | ------------------------------- | -------------------------------- |
| 1    | `get_ref_line_info()`         | 计算候选轨迹与参考线的偏差       |
| 2    | `get_center_rollout()`        | 中心车辆前向模拟 (核心 rollout)  |
| 3    | `get_other_vehicle_rollout()` | 周围车辆前向预测                 |
| 4    | `get_collision_matrix()`      | 碰撞检测                         |
| 5    | `get_off_road_matrix()`       | 驶出道路检测                     |
| 6    | `get_rollout_return()`        | 计算折扣回报并归一化为 advantage |

---

### 3.2 步骤 1：参考线偏差计算

**文件**：`traj_evaluator.py:372-420`

```python
def get_ref_line_info(self, trajectories, ref_line_pos, ref_line_angle):
    # 输入: trajectories [R, M, Ts, C], ref_line_pos [Ts_r, 2], ref_line_angle [Ts_r]
    # 输出: delta_dis [R*M, Ts], delta_angle [R*M, Ts]
```

对于每条候选轨迹的每个时间步：

1. 找到参考线上最近的点（`argmin` 距离）
2. 计算候选轨迹点与最近参考线点的**横向偏差** `delta_dis`（通过叉积得到有符号距离）
   疑问：我理解叉积是一个向量，模是两个向量围成的平行四边形的面积，方向遵守右手原则，是这样吗？叉积在这里表示什么，为什么用它来表示横向偏差？
3. 计算**航向角偏差** `delta_angle`（候选轨迹航向与参考线切线方向之差）

---

### 3.3 步骤 2：中心车辆前向模拟（核心 Rollout）

这是整个 rollout 机制最核心的部分，分为两层：

#### 第一层：坐标变换（`get_center_rollout`）

**文件**：`traj_evaluator.py:115-158`

```python
def get_center_rollout(self, trajectories, center_history_states):
    # 1. 从轨迹中提取 (x, y, heading)
    # 疑问：这里的trajectories是从哪里得到的，它是什么？所以每个场景，ego车辆会先有一个导航级别的参考线，然后，pluto会同时预测出候选轨迹，最好的轨迹不应该偏离导航参考线过大，同时保证ego不会与其它车辆碰撞，保证舒适等要求，最终到达目的地，这就是每个场景进行强化学习仿真测试的主要过程是吗
    heading = torch.atan2(trajectories[..., 3], trajectories[..., 2])
    out_trajectory = torch.cat([trajectories[..., :2], heading[..., np.newaxis]], axis=-1)
    # shape: [R, M, T, 3]

    # 2. 合并 R 和 M 维度 → [R*M, T, 3] = [G, T, 3]
    out_trajectory = out_trajectory.reshape(-1, T, C)

    # 3. 将局部坐标系下的轨迹转换到全局坐标系
    # 局部坐标是车辆坐标系吗？
    #    旋转矩阵基于当前车辆朝向
    ref_traj_pos = torch.matmul(out_trajectory[..., :2], rot_mat) + center_cur_pos
    ref_traj_heading = out_trajectory[..., 2] + center_cur_heading

    # 4. 调用 TrackPropagate.propagate() 执行物理仿真
    rollout_center, rollout_angle, rollout_speed, rollout_acc, \
        rollout_angular_vel, rollout_angular_acc, vertices = \
        self.center_rollout_model.propagate(ref_traj_pos, ref_traj_heading, center_history_states)
```

#### 第二层：物理仿真循环（`TrackPropagate.propagate`）

**文件**：`rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py:616-699`

这是 rollout 的核心仿真循环，模拟车辆在每个时间步的实际行为：

```python
def propagate(self, ref_traj_pos, ref_traj_heading, center_history_states):
    # 初始化
    rollout_center = [ref_traj_pos[:, 0, :]]    # 起始位置 [G, 2]
    rollout_angle  = [ref_traj_heading[:, 0]]    # 起始朝向 [G]
    rollout_speed  = [torch.full((G,), center_cur_speed)]  # 起始速度 [G]

    while forward_step < self.rollout_length - 1:  # 循环 79 步

        # ① 获取局部参考轨迹（未来 30 个路点，转换到车辆坐标系）
        local_traj_pos = self.get_local_traj_pos(
            ref_traj_pos, closest_index,
            rollout_center[-1], rollout_angle[-1]
        )  # [G, 30, 2]

        # ② PID 控制器计算控制量（油门、方向盘、刹车）
        actions = self.batch_pid_controller.control_pid(
            local_pos=local_traj_pos,
            speed=rollout_speed[-1]
        )  # [G, 3] (throttle, steer, brake)

        # ③ 运动学自行车模型前向传播
        next_pos, next_headings, next_speeds = \
            self.batch_kinematic_bicycle_model.forward(
                locations=rollout_center[-1],  # [G, 2]
                headings=rollout_angle[-1],    # [G]
                speeds=rollout_speed[-1],      # [G]
                actions=actions                # [G, 3]
            )

        # ④ 存储新状态
        rollout_center.append(next_pos)
        rollout_angle.append(next_headings)
        rollout_speed.append(next_speeds)

        # ⑤ 更新最近参考点索引（用于下一步的轨迹跟踪）
        closest_index = self.find_closest_ref_pos(ref_traj_pos, next_pos)

        forward_step += 1

    # 堆叠所有时间步
    rollout_center = torch.stack(rollout_center, dim=1)  # [G, Tr, 2]

    # 通过有限差分推导加速度、角速度、角加速度
    rollout_speed, rollout_acc, rollout_angular_vel, rollout_angular_acc = \
        derive_kinematics(headings=rollout_angle, speed=rollout_speed, ...)

    # 计算车辆边界框顶点（用于碰撞检测）
    vertices = compute_agents_vertices_torch(
        center=rollout_center, heading=rollout_angle, shape=center_shape
    )  # [G, Tr, 4, 2]
```

**每一步仿真的内部流程：**

```
参考轨迹 (ref_traj_pos)
        │
        ▼
┌─────────────────────┐
│ get_local_traj_pos() │  从当前位置前方截取 30 个路点，转到局部坐标系
└─────────┬───────────┘
          │ local_traj_pos [G, 30, 2]
          ▼
┌─────────────────────┐
│ BatchPIDController   │  基于路点计算期望速度和转向角
│ .control_pid()       │  - 速度 PID: K_P=5.0, K_I=0.5, K_D=1.0
└─────────┬───────────┘  - 转向 PID: K_P=1.25, K_I=0.75, K_D=0.3
          │ actions [G, 3] (throttle, steer, brake)
          ▼
┌──────────────────────────┐
│ BatchKinematicBicycleModel│  基于自行车模型计算下一状态
│ .forward()                │  - 滑移角 → 位置更新
└─────────┬────────────────┘  - 多项式速度模型 → 速度更新
          │ (next_pos, next_heading, next_speed)
          ▼
      存储到 rollout 列表
```

---

### 3.4 步骤 3：周围车辆前向预测

**文件**：`traj_evaluator.py:160-239`

```python
def get_other_vehicle_rollout(self, nearby_actors, num_future_frames=80):
    # 获取周围车辆当前的控制量、速度、位置、朝向
    previous_controls = [actor.get_control() for actor in nearby_actors]
    velocities = [actor.get_velocity().length() for actor in nearby_actors]
    ...

    # 假设周围车辆保持当前控制量不变，用同一个自行车模型前向预测
    for i in range(num_future_frames):
        locations, headings, velocities = \
            self.other_vehicle_model.forecast_other_vehicles(
                locations, headings, velocities, previous_actions
            )

    # 计算带有不确定性膨胀的边界框
    # 速度越快、预测越远，边界框越大
    actor_shape[i, actor_idx] = [width * factor, length * factor]

    # 计算四角顶点坐标
    vertices = compute_agents_vertices(...)  # [N, Ts, 4, 2]
```

关键设计：周围车辆的边界框会随预测步数增加而膨胀，以反映预测不确定性。

---

### 3.5 步骤 4：碰撞检测

**文件**：`traj_evaluator.py:241-271`

```python
def get_collision_matrix(self, center_rollout_vertices, other_vehicle_rollout_vertices):
    # center_rollout_vertices: [G, Ts, 4, 2] - G 条 rollout 轨迹的边界框
    # other_vehicle_rollout_vertices: [N, Ts, 4, 2] - N 辆周围车的边界框

    for j in range(Ts):  # 遍历每个时间步
        # 使用 STRtree 空间索引加速碰撞查询
        other_polygons = [Polygon(other_vehicle_rollout_vertices[n, j]) for n in range(N)]
        tree = STRtree(other_polygons)

        for i in range(G):  # 遍历每条候选轨迹
            ego_polygon = Polygon(center_rollout_vertices[i, j])
            intersect_indexs = tree.query(ego_polygon)
            if intersect_indexs.size > 0:
                collision_indices[i, j] = True

    return collision_indices  # [G, Ts] 布尔矩阵
```

使用 Shapely 库的 STRtree 进行高效的多边形相交查询。

---

### 3.6 步骤 5：驶出道路检测

**文件**：`traj_evaluator.py:273-322`

```python
def get_off_road_matrix(self, rollout_center, center_state):
    # 1. 构建可行驶区域掩码（400x400 像素，分辨率 0.5m/pixel）
    off_road_mask = np.ones((map_height, map_width), dtype=np.uint8)

    # 2. 查询地图 API 获取车道和车道连接线多边形
    objects_dict = map_api.query_proximal_map_data(Point(*origin), radius)

    # 3. 在掩码上填充可行驶区域（标记为 0）
    for obj in da_objects:
        self.fill_polygon(off_road_mask, obj.polygon, origin, rot_mat, value=0)

    # 4. 将 rollout 位置转换为像素坐标，查询掩码
    pixel_indices = self.global_to_pixel(rollout_center.reshape(-1, 2), origin, rot_mat)
    off_road_flags[valid] = off_road_mask[pixel_y, pixel_x] == 1

    return off_road_matrix  # [G, Ts] 布尔矩阵
```

通过栅格化地图的方式高效判断每个 rollout 点是否在道路外。

---

### 3.7 步骤 6：奖励计算与 GRPO Advantage

#### 奖励模型

**文件**：`rift/gym_carla/reward/reward_model.py:11-50`

`DenseRewardModel` 在每个时间步计算以下奖励分量：

| 奖励分量    | 公式含义                             | 权重  |
| ----------- | ------------------------------------ | ----- |
| R_collision | 碰撞惩罚（与速度成正比）             | -20.0 |
| R_offroad   | 驶出道路惩罚                         | -5.0  |
| R_comfort   | 舒适度（加速度/角加速度 > 4 时惩罚） | -0.8  |
| R_l_align   | 航向对齐奖励                         | +0.5  |
| R_l_center  | 车道中心偏差惩罚                     | -0.6  |
| R_velocity  | 速度奖励（沿参考线方向）             | +0.1  |
| R_timestep  | 时间步惩罚（鼓励尽早停车）           | -0.1  |

#### 折扣回报计算

**文件**：`traj_evaluator.py:333-370`

```python
def get_rollout_return(self, ..., gamma=0.98):
    for i in range(G):         # 对每条候选轨迹
        for j in range(Ts):    # 对每个时间步
            r_t = self.reward_model.get_reward(
                delta_dis, delta_angle, speed, acc,
                angular_vel, angular_acc, collision, off_road
            )
            rollout_return[i] += r_t * gamma ** j  # 折扣累加

            if collision:
                break  # 碰撞后立即终止该轨迹的评估
```

#### GRPO Advantage 归一化

**文件**：`traj_evaluator.py:466-474`

```python
# 组内归一化：所有候选轨迹的回报归一化为 advantage
mean_return = np.mean(rollout_return)
std_return = np.std(rollout_return) + 1e-5
advantage = (rollout_return - mean_return) / std_return
advantage = advantage.reshape(R, M)  # [R, M] 每条参考线下每个候选的 advantage
```

这是 GRPO（Group Relative Policy Optimization）的核心：不使用单一基线，而是用同组候选轨迹的平均回报作为基线。

---

## 4. 关键子模块详解

### 4.1 BatchKinematicBicycleModel（运动学自行车模型）

**文件**：`track_propogate.py:160-279`

运动学自行车模型是 rollout 的物理基础，它将控制量（油门、方向盘、刹车）映射为车辆状态变化。

```python
def forward(self, locations, headings, speeds, actions):
    throttle, steer, brake = actions.unbind(dim=1)

    # 自行车运动学
    wheel_angle = steering_gain * steer                           # 前轮转角
    slip_angle = atan(Lr / (Lf + Lr) * tan(wheel_angle))         # 滑移角

    dx = speed * cos(heading + slip_angle) * dt                   # x 方向位移
    dy = speed * sin(heading + slip_angle) * dt                   # y 方向位移
    next_heading = heading + (speed / Lr) * sin(slip_angle) * dt  # 航向更新

    # 速度更新（多项式拟合，参数来自 World on Rails）
    # 刹车：7 阶多项式 v^1 ... v^7
    # 油门：二维多项式 f(v, throttle)
    next_speed = polynomial_speed_update(speed, throttle, brake)

    return next_locations, next_headings, next_speeds
```

关键参数（调优自 World on Rails）：

- `Lf = -0.0908`（前轴到质心距离）
- `Lr = 1.4178`（后轴到质心距离）
- `steering_gain = 0.3685`（方向盘增益）

### 4.2 BatchPIDController（PID 控制器）

**文件**：`track_propogate.py:403-491`

PID 控制器将参考轨迹转换为实际控制量：

```python
def control_pid(self, local_pos, speed):
    # 1. 对路点进行下采样（每 sample_interval 取一个）
    local_pos_rs = local_pos[:, sample_interval-1::sample_interval]

    # 2. 计算期望速度（基于路点间距的平均值）
    desired_v = seg_len.mean(dim=1)

    # 3. 确定瞄准点（在 [5m, 8m] 范围内选择最近路点）
    aim_dist = clamp(0.5 * speed + 2.5, min=5.0, max=8.0)

    # 4. 速度控制 → 油门/刹车
    delta = clamp(desired_v - speed, min=0, max=0.25)
    throttle = speed_pid.step(delta)  # PID(5.0, 0.5, 1.0)

    # 5. 转向控制
    angle = atan2(aim_y, aim_x) / 90°  # 归一化到 [-1, 1]
    steer = turn_pid.step(angle)        # PID(1.25, 0.75, 0.3)

    return [throttle, steer, brake]  # [G, 3]
```

### 4.3 derive_kinematics（运动学量推导）

**文件**：`track_propogate.py:500-596`

从 rollout 得到的位置和速度序列中，通过数值微分推导出加速度、角速度和角加速度：

```python
def derive_kinematics(headings, speed, time_step):
    # 可选：Savitzky-Golay 平滑（窗口大小 5，2 阶多项式）
    speed = sg_smooth(speed, window=5, order=2)

    # 加速度 = d(speed)/dt（中心差分）
    acceleration = central_diff(speed, dt)

    # 角速度 = d(heading)/dt（中心差分，带角度包裹）
    yaw_rate = central_diff(heading, dt)

    # 角加速度 = d(yaw_rate)/dt
    yaw_acceleration = central_diff(yaw_rate, dt)

    return speed, acceleration, yaw_rate, yaw_acceleration
```

---

## 5. 数据流向与 Buffer 存储

### 5.1 Rollout 数据如何进入训练

Rollout 的输出（`group_advantage`）在 `RIFTPluto._get_action()` 中计算，随 action 一起返回：

**文件**：`rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py:112-137`

```python
if self.mode == 'train':
    group_advantage = self.traj_evaluator.get_grpo_advantage(
        CBV_history_states, raw_trajectories,
        ref_line_pos, ref_line_angle, nearby_actors
    )
```

返回的数据通过 `env.step()` 后存入 `CBVRolloutBuffer`。

### 5.2 CBVRolloutBuffer

**文件**：`rift/gym_carla/buffer/cbv_rollout_buffer.py:16-139`

```python
class CBVRolloutBuffer(BaseBuffer):
    def __init__(self, num_scenario, mode, cbv_config):
        self.buffer_capacity = cbv_config['buffer_capacity']
        # 使用 deque 实现固定容量的滚动缓冲区
        self.buffer_data = {key: deque(maxlen=self.buffer_capacity) for key in self.data_keys}

    def store(self, data_dict):
        # 处理数据（提取完整轨迹，忽略过短轨迹 < 5 步）
        processed_data_dict, data_length = self.process_data_dict(data_dict)
        # 添加到 buffer，满后设置 buffer_full = True

    def get_all_np_data(self):
        # buffer 满后，将所有数据转为 numpy 数组用于 PPO 训练
        batch_dict[key] = np.stack(deque_data).reshape(buffer_capacity, -1)
```

Buffer 中存储的关键数据包括：

- `CBVs_obs` / `CBVs_next_obs`：观测
- `CBVs_actions` / `CBVs_actions_log_prob`：动作和对数概率
- `CBVs_reward`：奖励
- `CBVs_group_advantage`：**rollout 计算的 GRPO advantage**
- `CBVs_actions_old_group_logits`：旧策略 logits

---

## 6. Rollout 的输入输出总结

### 输入

| 输入                      | 形状                       | 说明                                          |
| ------------------------- | -------------------------- | --------------------------------------------- |
| `trajectories`          | `[R, M, T, 6]`           | R 条参考线 x M 个候选 x T 个时间步 x 6 维状态 |
| `center_history_states` | `List[CarlaAgentState]`  | 中心车辆的历史状态序列                        |
| `ref_line_pos`          | `List[Tensor [Ts_r, 2]]` | 每条参考线的位置点                            |
| `ref_line_angle`        | `List[Tensor [Ts_r]]`    | 每条参考线的角度                              |
| `nearby_actors`         | `List[carla.Actor]`      | CARLA 中的周围车辆对象                        |

### 输出

| 输出                    | 形状                 | 说明                                              |
| ----------------------- | -------------------- | ------------------------------------------------- |
| `rollout_center`      | `[G, Ts, 2]`       | 执行轨迹的位置序列                                |
| `rollout_angle`       | `[G, Ts]`          | 执行轨迹的航向序列                                |
| `rollout_speed`       | `[G, Ts]`          | 速度序列                                          |
| `rollout_acc`         | `[G, Ts]`          | 加速度序列                                        |
| `rollout_angular_vel` | `[G, Ts]`          | 角速度序列                                        |
| `rollout_angular_acc` | `[G, Ts]`          | 角加速度序列                                      |
| `vertices`            | `[G, Ts, 4, 2]`    | 车辆边界框四角顶点                                |
| `collision_matrix`    | `[G, Ts]`          | 碰撞标记（布尔）                                  |
| `off_road_matrix`     | `[G, Ts]`          | 驶出道路标记（布尔）                              |
| **`advantage`** | **`[R, M]`** | **最终输出：每个候选轨迹的 GRPO advantage** |

其中 `G = R x M` 是候选轨迹的总数，`Ts` 是 rollout 时间步数（默认 40 帧，对应 4 秒）。

---

## 7. 关键配置参数

| 参数                       | 默认值            | 说明                          |
| -------------------------- | ----------------- | ----------------------------- |
| `dt`                     | 0.1 s             | 仿真时间步长                  |
| `rollout_length`         | 80                | 前向仿真步数                  |
| `num_frames`             | 40                | 用于评估的帧数                |
| `gamma`                  | 0.98              | 折扣因子                      |
| `buffer_capacity`        | 由配置决定        | rollout buffer 容量           |
| `bbox_inflation_ratio`   | 1.1               | 边界框膨胀系数                |
| `map_width / map_height` | 400               | off-road 检测地图大小（像素） |
| `resolution`             | 0.5 m/pixel       | 地图分辨率                    |
| PID 转向                   | (1.25, 0.75, 0.3) | 转向 PID 参数 (K_P, K_I, K_D) |
| PID 速度                   | (5.0, 0.5, 1.0)   | 速度 PID 参数 (K_P, K_I, K_D) |

---

## 8. 文件索引

| 文件路径                                                           | 核心内容                                                    |
| ------------------------------------------------------------------ | ----------------------------------------------------------- |
| `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py`  | Rollout 主流程、碰撞检测、off-road 检测、奖励计算           |
| `rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py` | TrackPropagate 前向仿真、PID 控制器、自行车模型、运动学推导 |
| `rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py`     | Rollout 调用入口（`_get_action` 中触发）                  |
| `rift/gym_carla/reward/reward_model.py`                          | 密集奖励模型 `DenseRewardModel`                           |
| `rift/gym_carla/buffer/cbv_rollout_buffer.py`                    | CBV Rollout Buffer（存储训练数据）                          |
| `rift/carla_runner.py`                                           | 训练主循环（`train_cbv`）                                 |
