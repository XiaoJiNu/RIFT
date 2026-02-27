# Rollout 机制详解 (RIFT)

## 1. 核心概念
在 RIFT 项目中，`rollout` 并非指单一过程，而是包含两个不同层面但相互配合的机制：

1.  **RL Rollout (环境交互采样)**：
    *   **定义**：Agent 在 CARLA 仿真环境中实际运行，收集 `(obs, action, reward, next_obs, done)` 等数据序列。
    *   **目的**：为 PPO 等强化学习算法提供经验数据（On-policy）。
    *   **核心组件**：`EgoRolloutBuffer`, `CBVRolloutBuffer`。

2.  **Trajectory Rollout (轨迹前向推演)**：
    *   **定义**：在规划器内部，对神经网络生成的**多条候选轨迹**进行虚拟的“未来推演”。
    *   **目的**：评估轨迹质量，计算回报（Reward）并生成组优势（Group Advantage），服务于 GRPO (Group Relative Policy Optimization) 训练。
    *   **核心组件**：`TrajEvaluator`, `TrackPropagate`, `BatchKinematicBicycleModel`.

---

## 2. RL Rollout：环境采样与 Buffer 管理

这是标准的强化学习采样流程，负责从 CARLA 环境中获取数据。

### 2.1 Buffer 结构
*   **类定义**：`rift/gym_carla/buffer/ego_rollout_buffer.py` (Ego), `cbv_rollout_buffer.py` (CBV)。
*   **配置**：如 `rift/ego/config/ppo.yaml` 中定义 `buffer_capacity` (e.g., 1024) 和 `data_keys` (e.g., `ego_actions`, `ego_obs`, `ego_reward`)。

### 2.2 数据收集流程
1.  **单步存储 (`store`)**：
    *   环境返回 `data_dict`，包含当前帧所有 Agent 的数据。
    *   调用 `process_data_dict` 将数据按 `ego_id` 或 `CBV_id` 分组存入 `temp_buffer`。
2.  **轨迹拼接与提交**：
    *   Buffer 内部维护一个 `temp_buffer` (defaultdict)。
    *   当检测到 `terminal` (Ego) 或 `done` (CBV) 信号时，认为一条完整轨迹结束。
    *   **过滤**：长度 `<= 5` 的过短轨迹会被丢弃。
    *   有效轨迹被移动到主存储区 (`self.buffer_data`)。
3.  **触发训练**：
    *   当主存储区长度达到 `buffer_capacity` 时，`buffer_full` 标志置为 True。
    *   PPO 算法调用 `get_all_np_data()` 获取所有数据进行梯度更新。
    *   更新后调用 `reset_buffer()` 清空。

---

## 3. Trajectory Rollout：候选轨迹评估 (GRPO 核心)

这是 RIFT/GRPO 算法的核心部分，用于在**训练阶段**为生成的候选轨迹打分。

### 3.1 触发入口
*   **代码位置**：`rift/cbv/planning/fine_tuner/rlft/rift_pluto/rift_pluto.py`
*   **逻辑**：在 `get_action` 中，如果是训练模式 (`self.mode == 'train'`)，则调用 `self.traj_evaluator.get_grpo_advantage(...)`。

### 3.2 评估流程详解 (`TrajEvaluator`)
`TrajEvaluator` (`rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py`) 协调整个推演过程：

#### 步骤 1: 准备参考线数据
*   从 `pluto_feature_data` 中提取参考线位置和角度。
*   计算候选轨迹相对于参考线的 `delta_dis` (横向误差) 和 `delta_angle` (航向误差)。

#### 步骤 2: 自车轨迹推演 (Center Vehicle Rollout)
*   **调用**：`get_center_rollout` -> `center_rollout_model.propagate`。
*   **实现**：`TrackPropagate` (`rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py`)。
*   **推演循环**：
    1.  **PID 控制**：`BatchPIDController` 根据当前状态和参考轨迹点，计算油门、刹车、转向。
    2.  **动力学更新**：`BatchKinematicBicycleModel` 根据控制量更新车辆位置、航向、速度。
    3.  **状态记录**：记录每一步的状态，形成 rollout 轨迹。
*   **后处理**：使用 `derive_kinematics` 计算平滑的速度、加速度、角速度、角加速度。

#### 步骤 3: 他车轨迹预测 (Other Vehicle Rollout)
*   **调用**：`get_other_vehicle_rollout`。
*   **模型**：同样使用 `BatchKinematicBicycleModel`。
*   **逻辑**：基于他车当前的速度、航向和上一帧的动作 (throttle/steer/brake)，预测未来的状态序列。
*   **包围盒生成**：根据预测状态生成未来每一帧的 Oriented Bounding Box (OBB)，并根据速度进行膨胀处理 (Inflation)。

#### 步骤 4: 碰撞与离路检测
*   **碰撞检测 (`get_collision_matrix`)**：
    *   使用 `shapely.STRtree` 构建他车多边形的索引树。
    *   查询自车在每一帧的多边形是否与他车重叠。
*   **离路检测 (`get_off_road_matrix`)**：
    *   利用 `cv2.fillPoly` 将路网数据（Lane, LaneConnector）绘制成可行驶区域掩码 (Mask)。
    *   将自车 Rollout 轨迹点映射到像素坐标，检查是否落在掩码外。

#### 步骤 5: 回报计算与优势估计
*   **Reward Model**：`DenseRewardModel` (`rift/gym_carla/reward/reward_model.py`)。
    *   **奖励项**：
        *   `collision`: 碰撞惩罚 (强惩罚)。
        *   `offroad`: 离路惩罚。
        *   `comfort`: 舒适性惩罚 (急加减速、急转弯)。
        *   `l_align`: 航向对齐奖励。
        *   `l_center`: 车道居中奖励。
        *   `velocity`: 速度奖励 (鼓励在限速范围内行驶)。
*   **Advantage Calculation**：
    *   计算每条候选轨迹的累计折扣回报 (Discounted Return)。
    *   对同一组 (Group) 内的候选轨迹回报进行归一化 (Normalize)，得到 **Group Advantage**。

---

## 4. 总结：两者的协作关系

1.  **RL Rollout (外循环)**：
    *   负责与 CARLA 环境交互，生成真实的训练样本 (Observation, Action, Group Advantage)。
    *   这里的 "Action" 是规划器选择的最佳轨迹对应的控制量。
    *   这里的 "Group Advantage" 是由 Trajectory Rollout 计算得出的元数据。

2.  **Trajectory Rollout (内循环)**：
    *   在 RL Rollout 的每一步中运行。
    *   它不改变 CARLA 的真实状态，而是在“脑海”中模拟未来。
    *   它的产出 (Advantage) 作为 Critic 的替代或补充，指导 Policy (Planner) 选择更好的轨迹。

**代码映射速查**：
*   **RL Buffer**: `rift/gym_carla/buffer/*.py`
*   **Evaluator**: `rift/cbv/planning/fine_tuner/rlft/traj_eval/traj_evaluator.py`
*   **Dynamics**: `rift/cbv/planning/fine_tuner/rlft/traj_eval/track_propogate.py` (PID + Bicycle Model)
*   **Reward**: `rift/gym_carla/reward/reward_model.py`