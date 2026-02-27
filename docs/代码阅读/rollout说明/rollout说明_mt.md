
# RIFT 中的 Rollout 实现详解（对齐开源源码）

## 一、Rollout 是什么？

在 RIFT 里，“rollout”指的是：

**对每条候选轨迹，在物理仿真环境中用控制器和动力学模型执行一遍，得到真实的状态序列（包含与环境交互），再用这个执行序列来算 reward、优势等 RL 信号。**

**对比一下：**

* **Trajectory（计划轨迹）** ：IL 模型（比如 Pluto）直接输出的“未来轨迹点序列”，没考虑控制误差、车辆动力学等，只是“几何/运动学计划”。
* **Rollout（执行轨迹）** ：把这条计划轨迹交给控制器和动力学模型，在模拟环境里真的“跑一遍”，得到车辆实际走出的轨迹，加上周围车的运动，这才是 RL 里用来算奖励的那条轨迹。

**RIFT 明确强调：**

> 用 rollout 而不是原始轨迹来算奖励，可以减小“plan–rollout 偏差”，得到更可靠的评估。

---

## 二、RIFT 中 Rollout 是怎么实现的？

结合论文里的描述，RIFT 中 rollout 的实现分为三个核心步骤：

1. **从规划模型获取候选轨迹** （IL 预训练模型输出）
2. **对每条候选轨迹做前向模拟（forward simulation）** → 得到 rollout
3. **在 rollout 上用 State‑Wise Reward Model 计算回报和优势**

### 2.1 候选轨迹生成（由 IL 模型 Pluto 给出）

对于每个 CBV（关键背景车辆），IL 预训练好的规划模型（比如 Pluto）在当前状态 **$(s)$** 下输出一组候选轨迹：

* 候选数 **$G = N_{ref} \times N_{lon}$**；
* 每条候选是一个未来 **$T$** 步的轨迹 **$\tau_i = \{\tau_i^t\}_{t=0}^{T-1}$**。

在算法 1 里，对应这一行：

> `Obtain (G) candidate trajectories` **$\{\tau_i\}_{i=1}^G$** `from` **$\pi_{\theta_{old}}$** `for each CBV`

### 2.2 前向模拟：轨迹 → rollout

对每条候选轨迹 **$\tau_i$**，RIFT 执行一次前向模拟，得到 rollout **$\tilde{\tau}_i$**：

* 使用 **PID 控制器** 做轨迹跟踪；
* 使用 **运动学自行车模型（kinematic bicycle model）** 做状态传播；
* 同时更新周围参与者（background actors）的状态，使其与 CBV 交互。

**论文里的关键点：**

* PID 控制器的实现与闭环执行时完全一致，保证训练和部署时的行为风格一致；
* 自行车模型近似 CARLA 的一步动力学；
* **第一个 step 是闭环** ：
* 使用当前真实观测的周围车动作 + PID 控制 + 自行车模型；
* **后续 step 是开环** ：
* 使用记录好的 background actions（假设在预测时域内保持不变）推进其他车，结合 CBV 的执行状态继续滚动。

疑问：这里的step是什么？我不理解这里的开环闭环具体是怎么做的

**一句话概括：**

> **rollout = PID + 自行车模型 + 周围车预测**
>
> 在物理仿真近似里，把一条“理想几何轨迹”变成“真实执行轨迹”。

### 2.3 在 rollout 上计算 reward 与组内优势

对每个 rollout **$\tilde{\tau}_i$**：

1. 用  **状态级奖励模型 StateWiseRM** ，对每个时间步的 rollout 点 **$\tilde{\tau}_i^t$** 计算即时奖励：

   $$
   r_i^t = \text{StateWiseRM}(\phi(\tilde{\tau}_i^t), s)
   $$

   这里 **$\phi(\cdot)$** 会提取诸如：是否碰撞、是否越界、纵向/横向加速度、相对车道中心的横向偏移、航向偏差、速度等。

   疑问：这里的奖励具体是怎么计算的？
2. 折扣求和得到该 rollout 的总回报：

   $$
   R_i(s) = \sum_t \gamma^t \text{StateWiseRM}(\tilde{\tau}_i^t, s)
   $$
3. 对这一组 **$\{R_i\}_{i=1}^G$** 做组内归一化，得到组相对优势（论文式 (6)）：

   $$
   \hat{A}_i(s) = \frac{R_i(s) - \text{mean}(R)}{\sqrt{\text{Var}(R) + \epsilon}}
   $$

   实际工程中可以按照你之前问的 VD‑GRPO 思路改成：

   $$
   \hat{A}_i(s) = \frac{R_i(s) - \text{mean}(R)}{c}
   $$

   用固定常数 **$(c)$** 缩放，保留不同场景间 reward 尺度差异。

这些 **$\hat{A}_i$** 就是 RIFT 在 PPO‑style 损失里使用的群体相对优势，后续通过 Equation (9) 的 dual‑clip 目标来更新评分头。

---

## 三、结合伪代码说明 rollout 在 RIFT 里的实现步骤（对齐开源实现）

下面用更贴近 RIFT 源码结构的方式重写第 3 部分：把“rollout”拆成几个清晰的模块，与你在 GitHub 仓库里看到的逻辑对应起来（类名/流程风格一致，便于你直接移植进工程）。

### 3.1 单条候选轨迹的前向模拟：`RolloutExecutor.rollout_single`

在 RIFT 代码里，可以抽象成一个 `RolloutExecutor` 类，对“单条候选 + 当前场景”做一次前向模拟：

**Python**

```
class RolloutExecutor:
    """
    RIFT 中的 rollout 执行器：
    - 和实际闭环执行共用 PID 控制器与车辆动力学模型
    - 支持对单条候选轨迹或一组候选轨迹做 rollout
    """
    def __init__(self, dt: float, horizon_T: int, pid_cfg: dict, car_cfg: dict):
        self.dt = dt
        self.horizon_T = horizon_T
        self.pid = PIDController(**pid_cfg)           # 与实际控制保持一致
        self.model = KinematicBicycleModel(**car_cfg) # 近似 CARLA 的动力学

    def rollout_single(self, 
                       init_state: VehicleState, 
                       candidate_traj: np.ndarray, 
                       bg_states: List[VehicleState],
                       bg_actions: List[BackgroundAction]) -> np.ndarray:
        """
        对一条候选轨迹做前向模拟，返回执行轨迹 (rollout)。
        init_state   : 当前 CBV 状态 (x, y, yaw, v, ...)
        candidate_traj: [T, state_dim]，规划轨迹 τ_i
        bg_states    : 当前背景车状态列表
        bg_actions   : 当前背景车动作列表（预测时域内假定不变）
        return       : exec_states [T, state_dim] CBV 执行轨迹
        """
        # 深拷贝状态，保证不污染外部
        cbv_state = VehicleState(**vars(init_state))
        exec_states = []
      
        # 背景车状态副本
        cur_bg_states = [VehicleState(**vars(s)) for s in bg_states]

        for t in range(self.horizon_T):
            # 1) 取规划轨迹上的目标点（轨迹长度不足时取最后一个点）
            target = candidate_traj[min(t, candidate_traj.shape[0] - 1)]
            target_state = VehicleState(*target)

            # 2) 用 PID 控制器计算控制量 (转向 + 油门/制动)
            control = self.pid.compute_control(cbv_state, target_state)

            # 3) 自行车模型推进 CBV 状态
            cbv_state = self.model.step(cbv_state.as_array(), control, self.dt)

            # 4) 用 bg_actions 推进背景车状态（规则策略 / 恒定动作）
            cur_bg_states = self._advance_background(cur_bg_states, bg_actions)

            # 5) 记录 rollout 中当前时刻的 CBV 状态
            exec_states.append(cbv_state.as_array())

        return np.array(exec_states)

    def _advance_background(self, 
                            bg_states: List[VehicleState],
                            bg_actions: List[BackgroundAction]) -> List[VehicleState]:
        """
        按照 RIFT/论文附录 B.6 的策略，用恒定动作推进背景车。
        在实际代码里这里通常会调用 CARLA 的 API 或包装好的 env.step_background(...)
        """
        if not bg_states:
            return []
      
        new_states = []
        for s, a in zip(bg_states, bg_actions):
            new_s = self.model.step(
                s.as_array(), (a.steer, a.throttle), self.dt
            )
            new_states.append(new_s)
        return new_states
```

这部分对应论文 Algorithm 1 第 8 行的：

> `Compute simulated rollouts` **$\{\tilde{\tau}_i\}_{i=1}^G$** `from` **$\{\tau_i\}_{i=1}^G$** `▷ Forward simulation`

### 3.2 一组候选轨迹的 rollout + 回报 + 组内优势：`RIFTCollector._process_candidates`

在源码结构上，你会看到一个“数据收集器”（类似 `RIFTCollector`）负责：

1. 调用旧策略生成候选；
2. 对每条候选做 rollout；
3. 在 rollout 上算 reward；
4. 再在组内算优势。

这一段可以写成：

**Python**

```
class StateWiseReward:
    """
    对应论文附录 B.7 的 StateWiseRM
    在工程里通常是一个纯函数/小类：输入 state + 额外信息，输出标量 r_t
    """
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def step_reward(self, state: np.ndarray, extra: dict) -> float:
        r = 0.0
        # 1) 碰撞惩罚
        if extra.get("collision", False):
            r -= self.cfg["alpha_collision_base"] + abs(state[3])
        # 2) 出界惩罚
        if extra.get("off_road", False):
            r -= self.cfg["alpha_boundary"]
        # 3) 舒适性惩罚
        if abs(extra.get("acc_long", 0.0)) > 4 or abs(extra.get("acc_lat", 0.0)) > 4:
            r -= self.cfg["alpha_comfort"]
        # 4) 车道对齐 / 中心线 / 速度 等等按论文实现...
        # ...
        return r

    def rollout_return(self, rollout: np.ndarray, gamma: float) -> float:
        R, disc = 0.0, 1.0
        for t in range(rollout.shape[0]):
            extra = extract_extra_info_from_sim(rollout[t])  # 碰撞/越界/加速度等，从仿真环境提取
            r_t = self.step_reward(rollout[t], extra)
            R += disc * r_t
            disc *= gamma
        return R

class AdvantageCalculator:
    """组内相对优势计算 (VD-GRPO 风格，减均值 + 固定缩放 c)"""
    def __init__(self, scale_c: float):
        self.scale_c = scale_c

    def group_advantages(self, rewards: List[float]) -> np.ndarray:
        rewards = np.asarray(rewards, dtype=np.float32)
        mean_r = rewards.mean()
        return (rewards - mean_r) / self.scale_c

class RIFTCollector:
    """
    数据收集器：对某个 CBV 的所有候选轨迹做 rollout，并计算组内回报/优势。
    """
    def __init__(self, 
                 rollout_executor: RolloutExecutor,
                 reward_model: StateWiseReward,
                 adv_calc: AdvantageCalculator,
                 gamma: float):
        self.exec = rollout_executor
        self.rm = reward_model
        self.adv_calc = adv_calc
        self.gamma = gamma

    def process_candidates_for_cbv(self, 
                                   cbv_state: VehicleState,
                                   candidate_trajs: np.ndarray,
                                   bg_states: List[VehicleState],
                                   bg_actions: List[BackgroundAction]
                                   ) -> Tuple[np.ndarray, List[float], np.ndarray]:
        """
        对单个 CBV 的 G 条候选轨迹做 rollout + R + A 计算。
        返回:
            rollouts: [G, T, state_dim]
            rewards : [G]
            advs    : [G]
        """
        G = candidate_trajs.shape[0]
        rollouts, rewards = [], []

        for i in range(G):
            traj = candidate_trajs[i]                  # [T, state_dim]
          
            # 1) rollout
            exec_states = self.exec.rollout_single(cbv_state, traj, bg_states, bg_actions)
            rollouts.append(exec_states)
          
            # 2) 计算状态级奖励 + 折扣回报
            R_i = self.rm.rollout_return(exec_states, self.gamma)
            rewards.append(R_i)

        # 3) 组内相对优势 (减均值 + 固定缩放 c)
        advantages = self.adv_calc.group_advantages(rewards)
      
        return np.stack(rollouts, 0), rewards, advantages
```

这部分就是论文 Algorithm 1 第 9 行：

> `Compute reward` **$\{R_i\}_{i=1}^G$**, `advantage` **$\{\hat{A}_i\}_{i=1}^G$** `for each` **$\tilde{\tau}_i$** `with Equation (6)`

### 3.3 在 Algorithm 1 整体流程中的位置：`collect_rollout_data`

把上面几个模块嵌入到整体 RIFT 训练循环中，可以还原论文的 Algorithm 1：

**Python**

```
buffer = ReplayBuffer()
collector = RIFTCollector(rollout_executor, statewise_rm, adv_calc, gamma=0.98)

for iter_idx in range(num_rl_iters):
    # 1) 备份旧策略 (生成候选 + 打分用)
    old_planner = planner.clone()  # 含生成头 + 评分头，但只会更新评分头

    # ========= 收集 rollout 数据 =========
    while not buffer.full():
        scene = env.get_current_scene()
        # 当前 CARLA 场景
        bg_states, bg_actions = scene.bg_states, scene.bg_actions
      
        for cbv in scene.cbv_list:
            cbv_state = cbv.state
          
            # (1) 用旧策略生成 G 条候选轨迹 (生成头前向 + 评分头打分)
            with torch.no_grad():
                candidate_trajs, cand_features = old_planner.generate_candidates(cbv_state, scene.map)
                old_logits, old_log_probs = old_planner.score_candidates(cand_features)
          
            # (2) rollout + reward + advantage
            rollouts, rewards, advantages = collector.process_candidates_for_cbv(
                cbv_state, candidate_trajs, bg_states, bg_actions
            )
          
            # (3) 存 group 级别的数据到 buffer，后续做 group-relative RL
            buffer.add({
                "features": cand_features,       # 评分头输入特征
                "old_log_probs": old_log_probs,  # 旧策略 log π_old(τ_i|s)
                "advantages": advantages,        # 组内相对优势 Â_i
            })
      
        env.step()  # 推进环境一步 (CARLA step)

    # ========= 用 RIFT 目标更新评分头 =========
    for _ in range(num_rift_updates):
        batch = buffer.sample(batch_size)
      
        # RIFT dual-clip 损失：等权重 + dual-clip PPO
        logits = planner.scoring_head(batch["features"])
        log_probs = torch.log_softmax(logits, dim=-1)
        ratios = torch.exp(log_probs - batch["old_log_probs"])
      
        eps = ppo_eps
        c_neg = dual_clip_c
        A = batch["advantages"]
      
        loss1 = ratios * A
        loss2 = torch.clamp(ratios, 1-eps, 1+eps) * A
      
        clipped = torch.where(
            A >= 0.0,
            torch.min(loss1, loss2),
            torch.max(torch.min(loss1, loss2), c_neg * A)
        )
      
        loss = -clipped.mean()  # group 内等权平均
      
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

这一整体流程与 RIFT 论文 Algorithm 1 是一一对齐的，只是展开了“前向模拟 + reward + advantage”的具体实现，并显式地把 rollout 模块抽象成了 `RolloutExecutor`。

---

## 四、总结：一句话把 rollout 在 RIFT 里的作用说透（结合源码视角）

1. **概念上** ：rollout 是“拿候选轨迹在物理仿真里真实跑一遍”的过程，用“同一套 PID 控制 + 运动学自行车模型 + 背景车预测”把 IL 生成的几何轨迹变成带动力学和交互的执行轨迹；
2. **实现上** ：RIFT 用 `RolloutExecutor` 对每条候选轨迹 rollout，再用 `StateWiseReward` 在这些 rollout 上计算折扣回报 **$R_i$** 和组内优势 **$\hat{A}_i$**，把结果塞进 replay buffer；
3. **优化上** ：RIFT 的 group‑relative dual‑clip PPO 损失只作用在评分头，以 rollout 为依据学习“在当前场景下，从这组候选里选哪条更好”，从而在不破坏生成头（多模态轨迹空间）的前提下，生成出真实、可控、带风格的交通场景。

**你在工程里可以直接沿用上述拆分方式：**

* 把「PLUTO 生成候选」和「RIFT rollout+RL」解耦成不同模块；
* 保证 rollout 使用与你实际闭环控制同一套控制器和动力学；
* 在 rollout 上做 reward/advantage，再用 RIFT 损失更新评分头，就能对齐论文和开源实现。
