说明：对于文中标注的疑问，可以参考docs/代码阅读/rollout说明/疑问总结.md

## 一、整体框架：双阶段 AV-centric 闭环仿真 + RIFT 微调

### 1. 双阶段设计

RIFT 所在的是一个“双阶段、AV-centric”的仿真/训练框架：

- **阶段 1：数据驱动仿真器中的 IL 预训练**

  - 在 nuPlan 等真实数据驱动仿真器上，用模仿学习（IL）训练规划模型 Pluto：
    - 在给定“路线级参考线（route-level reference lines）”条件下，
    - 为每个关键背景车（CBV）生成**真实、多模态**的轨迹。
  - 这一阶段的目标：
    - 学到 **轨迹级真实性**（生成轨迹像真人车那样走）；
    - 学到 **路线级可控性**（能遵循给定的参考线/车道走）。
- **阶段 2：基于物理仿真器（CARLA）的 RL 微调**

  - 把阶段 1 预训练好的 Pluto 迁移到 CARLA + Bench2Drive 搭建的闭环仿真环境中。
    疑问：Bench2Drive是什么，在RIFT中有什么作用？
  - 用强化学习微调，只微调**轨迹评分头（scoring head）**，冻结**轨迹生成头（generation head）**：
    - 生成头继续负责“保证轨迹真实、多模态、路线对齐”；
    - 评分头通过 RL 学会“在这些候选中挑哪一条”，以体现风格、安全性等偏好。
  - 在这个阶段，引入 RIFT（Group-Relative RL Fine-Tuning），用**组相对形式 + Dual-Clip 智能体目标**来做稳定的策略更新。

### 2. AV-centric 闭环仿真环境

- 环境中有：
  - 一辆 AV（自动驾驶车）：由 PDM-Lite 之类的规划器控制，沿预定义全局路径行驶；
  - 大量 BVs（普通背景车）：主要由**规则策略**控制；
  - 从 BVs 中识别出一小部分 **CBVs（关键背景车）**：
    - 这些车更有可能与 AV 发生交互，RIFT 就是专门为这些 CBV 规划轨迹。
- 与传统“预定义固定场景”不同，这里采用**动态生成的交通流**：
  - 沿 AV 的全局路径不断随机生成与更新背景车，
  - 通过路线级分析自动识别 CBV，
  - 因此你可以把训练过程理解为：AV 在一条很长的路线持续前进，周围交通不断演化，系统在这个连续流上持续产生和微调 CBV 轨迹。

疑问：RIFT仿真学习时，RIFT/pluto在输出谁的轨迹？

备注：1. Ego 的“全局路线”是固定的（reset 后设置一次）,由场景路由文件（XML）预先给定。 2. 但 CBV 及其路径不是全程不变。每个 tick 都会重新识别/更新 CBV

---

## 二、RIFT 在 AV-centric 闭环仿真中的整体流程（算法 1）

文中算法 1 给出了 RIFT 的主流程（略化重写一下便于理解）：

**Algorithm 1** Procedure for *RIFT* in the AV-Centric Closed-Loop Simulation Framework.

1: **Input:** IL pre-trained planning model $\pi_{\theta_{\text{init}}}$, buffer $\mathcal{D}$ $\quad \triangleright$ IL pre-training (nuPlan [15])
2: planning model $\pi_\theta \leftarrow \pi_{\theta_{\text{init}}}$
3: **for** iteration $= 1, \dots, I$ **do** $\quad \triangleright$ RL fine-tuning (CARLA [64])
4: $\quad$ Update the old planning model $\pi_{\theta_{old}} \leftarrow \pi_\theta$
5: $\quad$ **while** $\mathcal{D}$ not full **do** $\quad \triangleright$ Collect rollout data
6: $\quad\quad$ **for** step $= 1, \dots, T$ **do**
7: $\quad\quad\quad$ Obtain $G$ candidate trajectories $\{\tau_i\}_{i=1}^G$ from $\pi_{\theta_{old}}$ for each CBV $\triangleright$ Policy inference
8: $\quad\quad\quad$ Compute simulated rollouts $\{\widetilde{\tau}_i\}_{i=1}^G$ from $\{\tau_i\}_{i=1}^G$ $\quad \triangleright$ Forward simulation
9: $\quad\quad\quad$ Compute reward $\{R_i\}_{i=1}^G$, advantage $\{\hat{A}_i\}_{i=1}^G$ for each $\widetilde{\tau}_i$ with Equation (6)
10: $\quad\quad\quad$ Store transition into buffer $\mathcal{D}$
11: $\quad\quad$ **end for**
12: $\quad$ **end while**
13: $\quad$ **for** *RIFT* iteration $= 1, \dots, \mu$ **do** $\quad \triangleright$ Policy fine-tuning
14: $\quad\quad$ Sample mini-batches transition from the buffer $\mathcal{D}$
15: $\quad\quad$ Update model $\pi_\theta$ by maximizing the *RIFT* objective (Equation (9))
16: $\quad$ **end for**
17: **end for**
18: **Output:** RL fine-tuned planning model

**输入**

- IL 预训练规划模型 $\pi_{\theta_{\text{init}}}$（Pluto checkpoint）；
- 一个经验缓冲区 buffer $\mathcal{D}$（初始可来自 nuPlan 上 IL 的数据，也可视为将要被 RL 数据填满的 replay buffer）。

**初始化**

$$
\pi_\theta \leftarrow \pi_{\theta_{\text{init}}}
$$

**对迭代 $= 1, \dots, I$**：在 CARLA 上进行 RL 微调

> ### 回答：I 是什么？
>
> I 是**外层 RL 训练的总迭代轮数 / epoch 数**，每一轮包括：
>
> - 一次“用当前策略收集 rollout 填充 buffer”；
> - 多次“在 buffer 上用 RIFT 目标做策略更新”。
>
> 它不是“场景数量”，而是训练循环的次数。

3.1. 更新旧策略：

$$
\pi_{\theta_{\text{old}}} \leftarrow \pi_\theta
$$

旧策略用于后面产生候选 + rollout，并作为重要性采样基准。
疑问：为什么用旧策略用于后面产生候选 + rollout，为什么不用更新的策略？

3.2. **当 buffer $\mathcal{D}$ 未填满时**：收集 rollout 数据

- 这一步在 CARLA 中跑仿真、生成大量“状态–候选–rollout–奖励–优势”的数据，直到 $\mathcal{D}$ 达到预设容量。
  疑问：**while** $\mathcal{D}$ not full **do**，这个循环中，一次是得到一个选择一个场景来仿真吗？

3.3. **对 step $= 1, \dots, T$**：

> ### 回答：T 是什么？
>
> T 是**一个 rollout（或一个短视预测时域）内的“时间步数”**。
> 结合文中的式子，奖励是：
>
> $$
> R_i(s) = \sum_{t=0}^{T} \gamma^t \text{StateWiseRM}(\tilde{\tau}_i^t, s)
> $$
>
> 这里的 $T$ 就是每条 rollout 的长度（多少个仿真步）。
> 在 CARLA 里一个仿真步常用 0.1s，因此例如 $T=80$ 就对应 8s 的轨迹。文中没有给出具体数值，但含义就是**固定长度的预测/仿真时间窗**，通常在几秒量级。

在每个 step，对**每个 CBV**做以下几件事：

1）**从旧策略 $\pi_{\theta_{\text{old}}}$ 获得 G 条候选轨迹 $\{\tau_i\}_{i=1}^G$**（“策略推理”）

- 对每个 CBV，规划模型在其参考线条件下生成 $N_{\text{ref}} \times N_{\text{lon}}$ 条多模态候选轨迹，记作 $G = N_{\text{ref}} \times N_{\text{lon}}$。
- 轨迹生成头负责解码出**完整未来轨迹**：每条轨迹是一个长度为 T 的序列 $(x,y,\theta, v_x, v_y,\dots)$。

2）**对每条候选执行前向模拟，得到 rollout $\{\tilde{\tau}_i\}_{i=1}^G$**

> 这是你最关心的部分，后面第四节会专门展开。

3）**根据式 (6) 对每条 $\tilde{\tau}_i$ 计算奖励 $R_i$ 与优势 $\hat{A}_i$**

使用状态级奖励模型 StateWiseRM：对 rollout 中每个时刻提取特征（碰撞标志、越界标志、加速度、与车道的相对位置、速度/加速度模长等），输出一个标量奖励 $r_i^t$；

折扣累计得奖励：

$$
R_i(s) = \sum_{t=0}^T \gamma^t \text{StateWiseRM}(\tilde{\tau}_i^t, s)
$$

在组内做标准化：

$$
\mu_{\text{uni}}(s) = \frac{1}{G}\sum_j R_j(s),\quad
\sigma_{\text{uni}}^2(s) = \frac{1}{G} \sum_j (R_j(s)-\mu_{\text{uni}})^2
$$

$$
\hat{A}_i(s) = \frac{R_i(s) - \mu_{\text{uni}}(s)}{\sqrt{\sigma_{\text{uni}}^2(s)+\epsilon}},\quad \frac1G \sum_i \hat{A}_i(s) = 0
$$

* 这就是所谓的**组相对优势**，衡量每条候选相对“同一状态下其它候选”的好坏，而不是绝对好坏。

疑问：GRPO的优势，就是认为奖励大于均值更有优势，小于均值没有优势，是吗。为什么它能优化模型呢？

4）**将转移存入 buffer $\mathcal{D}$**

> ### 回答：这里的“转移”是什么？
>
> 在本文语境下，一个“转移”不是经典 RL 的单步 $(s,a,r,s')$，而是**围绕某个状态 s 下的一整组候选的离线训练样本**，它至少包含：
>
> - 状态 $s$：对某个 CBV 的场景编码（含自身、邻车、地图、AV 状态等）；
> - 候选轨迹集合 $\{\tau_i\}_{i=1}^G$；
> - 旧策略概率 $\pi_{\theta_{\text{old}}}(\tau_i|s)$；
>   疑问：旧策略概率 $\pi_{\theta_{\text{old}}}(\tau_i|s)$是什么？为什么是概率？
> - rollout 结果 $\{\tilde{\tau}_i\}_{i=1}^G$；
> - 各自的奖励 $\{R_i\}$ 和组相对优势 $\{\hat{A}_i\}$。
>
> 训练 RIFT 时，用到的是这些 $(s, \{\tau_i\}, \pi_{\theta_{\text{old}}}(\tau_i|s), \hat{A}_i)$ 来构造目标函数和梯度。

- 持续重复 step，直到 buffer $\mathcal{D}$ 填满。

**对 RIFT 迭代 $= 1, \dots, \mu$**：策略微调阶段

> ### 回答：μ 是什么？
>
> μ 是**内层“策略更新 epoch 数”**：
>
> - 一轮外层迭代（第 k 轮）中，先用旧策略收集一批数据填满 buffer $\mathcal{D}$；
> - 然后做 μ 轮在这批固定数据上的参数更新（相当于 PPO 里对一个 batch 做多次 epoch）。
>   μ 典型地是一个中等整数（比如 5–10），决定每批数据被利用多少次。

4.1. **从 buffer $\mathcal{D}$ 采样 mini-batch 转移**

> ### 回答：这里的采样是随机的吗，有要求吗？
>
> 是的，通常采用**随机 mini-batch 采样**，逻辑与 PPO/GRPO 等一致：
>
> - 从 $\mathcal{D}$ 中随机打乱，分成若干 mini-batch；
> - 每次取一个 mini-batch 的若干状态 s，每个 s 下的一组候选 $\{\tau_i\}_{i=1}^G$ 及其 $\pi_{\theta_{\text{old}}}(\tau_i|s)$、$\hat{A}_i(s)$；
> - 在这些样本上计算目标函数并更新参数。
>
> 关键要求：
>
> - 采样要**近似均匀**地覆盖 buffer 中的各种场景与 CBV；
> - 同一个状态 s 的组内候选必须一起拿出来，因为 RIFT 的目标是组相对的，少了某些候选就会破坏优势归一化结构。

4.2. **通过最大化 RIFT 目标（式 (9)）更新模型 $\pi_\theta$**

> ### 回答：如何具体“最大化 RIFT 目标”？
>
> RIFT 目标定义为：
>
> $$
> \mathcal{J}_{\text{RIFT}}(\theta)
> = \mathbb{E}_{s \sim \mathcal{D}} \Big[ \frac1G \sum_{i=1}^G \psi(\rho_i(\theta), \hat{A}_i(s)) \Big]
> $$
>
> 其中
>
> $$
> \rho_i(\theta) = \frac{\pi_\theta(\tau_i|s)}{\pi_{\theta_{\text{old}}}(\tau_i|s)}
> $$
>
> $$
> \psi(\rho,\hat{A}) =
> \begin{cases}
> \min\big(\rho\hat{A}, \text{clip}(\rho,1-\epsilon,1+\epsilon)\hat{A}\big), & \hat{A} \ge 0\\
> \max\big(\min(\rho\hat{A}, \text{clip}(\rho,1-\epsilon,1+\epsilon)\hat{A}), c\hat{A}\big), & \hat{A} < 0
> \end{cases}
> $$
>
> 这里 clip 是标准 PPO 裁剪，$\epsilon>0, c>1$，即**Dual-Clip**：
>
> - 正优势：和 PPO-Clip 一样，用 $\min(\rho\hat{A}, \text{clip}(\rho)\hat{A})$，防止过大正向更新；
> - 负优势：再加一个下界 $c\hat{A}$（注意 $\hat{A}<0$，$c>1$ 使下界更“保守”），避免极端负更新把概率直接打到很小甚至崩掉。
>
> **实现上就是：**
>
> 1. 在 mini-batch 中，对每个 $(s, \{\tau_i\})$ 和 i：
>    - 前向算 $\pi_\theta(\tau_i|s)$，得到 $\rho_i(\theta)$；
>    - 用上式算出 $\psi(\rho_i(\theta), \hat{A}_i)$；
> 2. 对整个 mini-batch 求平均，得到估计的 $\mathcal{J}_{\text{RIFT}}(\theta)$；
> 3. 定义 loss = $-\mathcal{J}_{\text{RIFT}}(\theta)$；
> 4. 反向传播，对评分头参数 $\theta$ 做梯度上升（实现上是对 loss 做梯度下降）。
>
> 这与 PPO/GRPO 的实现方式完全类似，只是：
>
> - 用的是组相对优势 $\hat{A}_i(s)$；
> - 策略仅在候选集合上产生分布；
> - 使用 Dual-Clip 替代纯 PPO-Clip。

外层 for 结束，输出微调后的规划模型 $\pi_\theta$。

---

## 三、关键模块解析（按子系统）

### 1. CBV 识别（Route-level Analysis）

- 设 AV 的全局路线为 $\mathcal{P} = \{p_k\}_{k=1}^M$，每个 $p_k$ 为一个路点（waypoint）。
- 对每个背景车 $\mathcal{V}_i$ 与 AV，利用 A* 全局路径规划估计它们从当前位置到路点 $p_k$ 的**距离-至-目标**：
  疑问：利用 A* 全局路径规划估计它们从当前位置到路点 $p_k$ 的**距离-至-目标**，具体是怎么实现的？是直接计算当前位置到路点的距离？A*的作用是什么？

  $$
  \hat{D}_{\text{global}}(p_k, \mathcal{V}_i), \quad
  \hat{D}_{\text{global}}(p_k, \mathcal{V}_{\text{AV}})
  $$
- 判据：

  $$
  |\hat{D}_{\text{global}}(p_k, \mathcal{V}_i) - \hat{D}_{\text{global}}(p_k, \mathcal{V}_{\text{AV}})| < \delta
  $$

  若对某个 $p_k$ 成立，则把这辆车视为 CBV 加入集合 $\mathcal{C}$。
- 这里 $\delta = 15$m，用来控制“目的地与 AV 足够近 + 预计行程接近”的车被选出来，从而在路线级实现合理交互。

### 2. 候选轨迹生成与多模态解码

- 对每个 CBV，模型提取：
  - 自身特征 $F_{\text{cbv}}$；
  - 邻车特征 $F_{\text{neighbor}}$；
  - 地图特征 $F_{\text{map}}$；
- 经过若干 Transformer encoder 块，得到 CBV-中心场景嵌入 $E_{\text{enc}}$。
- **多模态解码**：
  - 横向参考线查询 $Q_{\text{lat}} \in \mathbb{R}^{N_{\text{ref}} \times D}$：来源于参考线（不同车道/路径）；
  - 纵向查询 $Q_{\text{lon}} \in \mathbb{R}^{N_{\text{lon}} \times D}$：可学习的“纵向行为模式”（激进/保守、早刹车/晚刹车等）；
  - 拼接后投影得到 $Q_{\text{nav}}$，经过多层 decoder，与 $E_{\text{enc}}$ 做自注意力 + 交叉注意力；
  - 最终用两个 MLP 头输出：
    - 轨迹张量 $\mathcal{T} \in \mathbb{R}^{N_{\text{ref}} \times N_{\text{lon}} \times T \times 6}$；
    - 置信度分数 $\mathcal{S} \in \mathbb{R}^{N_{\text{ref}} \times N_{\text{lon}}}$。
- 所以，对于单个 CBV，**候选数 G = $N_{\text{ref}} \times N_{\text{lon}}$**，每条轨迹是一个长度为 T 的完整未来轨迹（含位置、朝向、速度等）。

### 3. 只微调评分头、不动生成头的原因（简要）

- 生成头已经在大规模现实数据上 IL 预训练，负责：
  - 保证**轨迹级真实性**；
  - 保证**路线级可控性**（跟参考线对齐）。
- 问题在于协变量偏移主要打在**评分头**：
  - 生成头在给定参考线的条件下仍能生成合理多模态候选；
  - 评分头在新分布下可能“挑错轨迹”，导致风格/安全性退化。
- 若在 RL 中同时更新生成头，容易破坏预训练的轨迹真实性与路线对齐；论文的消融也表明“全头微调（All-Head）在真实性指标上略差”。
- 因此 RIFT 仅微调评分头，在**不牺牲轨迹真实性**前提下，提升风格可控性、交互性等。

---

## 四、rollout 机制全链路说明（重点）

现在单独把你最关心的“每条候选执行前向模拟”“rollout 怎么做”完整说一遍。

### 1. 为什么要做前向模拟，而不是直接用轨迹本身？

- IL 生成的是**理想轨迹**，但在 CARLA 中真正执行时，还要经过：
  - 低层 PID 控制器（把目标位置/速度转成油门、转向、刹车）；
  - 车辆动力学/运动学（kinematic bicycle model）；
  - 周围参与者反应等。
- 规划与执行之间存在“plan-rollout deviation”：一条看起来很平滑的轨迹，执行时可能因为 PID 饱和、量化控制等导致实际车的加速度抖动、越界等。
- 为减小这个差距，RIFT 不直接对“理想轨迹 $\tau_i$”打分，而是：
  - 对每条候选 $\tau_i$，在 CARLA 的动力学 + PID + 周围车运动下做小时域**前向模拟**，得到**更真实的执行轨迹 $\tilde{\tau}_i$**；
  - 再用 $\tilde{\tau}_i$ 计算奖励和优势。

### 2. rollout 的具体实现流程

对每个状态 s、每个 CBV、每条候选 $\tau_i$：

1. **初始闭环一步**文中提到：“虽然后续 rollout 为开环，但第一个转移为闭环：这一转移融合了(i) 与真实执行相同的 PID 策略，(ii) 周围参与者当前观测到的动作 $a^{bg}$，(iii) 近似 CARLA 单步动力学的自行车模型。由此，$(s, a, a^{bg}) \to s'$ 的转移在奖励上与标准 RL 结构 $(s, a) \to s' \to r$ 一致。”

   含义是：

   - 在 rollout 起点处，CBV 的动作（由 PID 追踪候选轨迹的第一段）和周围车的**当前真实动作**一起推进环境一步；
   - 这一小步是真正“闭环”的：用和在线执行相同的 PID 控制器 + CARLA 动力学；
   - 得到的下一状态 $s'$ 用来保证在 rollin 边界处的动力学与真实闭环一致。
2. **后续 T-1 步为“开环模拟”**

   - 接下来的若干步中：
     - 对 CBV：继续用 PID 控制器去追踪候选轨迹 $\tau_i$ 的各个 waypoint；
     - 对其他参与者：使用参考文献 [65] 的**基于规则的预测方案**：
       - 在数据收集时记录周围参与者的当前动作 $a^{bg}$；
       - 假设这些动作在预测时域内保持不变，用自行车模型等推进它们的状态；
     - 使用近似 CARLA 的运动学模型（kinematic bicycle model）进行状态传播。
   - 因为不再每一步都真正调用 CARLA 完整闭环执行，所以称为“开环 rollout”：只是用模型预测未来若干步的状态，但是：
     - 起点是与真实执行一致的；
     - 动力学模型与控制逻辑与真实闭环尽可能一致；
     - 能在成本可控的前提下，给出对候选轨迹“长期后果”的估计。
3. **得到 rollout 轨迹 $\tilde{\tau}_i$**

   - 上述 T 步模拟下来，对每条候选 $\tau_i$ 得到一条长度为 T 的 rollout 轨迹 $\tilde{\tau}_i = \{\tilde{\tau}_i^t\}_{t=0}^T$；
   - 对 $\tilde{\tau}_i$ 中每个时刻提取特征 $\phi(\tilde{\tau}_i^t)$（碰撞、出界、加速度、速度、与车道中心距离、航向偏差等）；
   - 用状态级奖励模型 StateWiseRM 输出奖励 $r_i^t$，再折扣累计得到奖励 $R_i(s)$。

> ### 回答：“每条候选执行前向模拟，是不是跑完整个场景？”
>
> 不是完整场景，而是**从当前状态往前看一个固定预测时域（T 个 time-step）的“小片段仿真”**：
>
> - T 通常对应几秒钟（比如 80 步 × 0.1s = 8s）；
> - 它只关心 CBV 在这一小段时间里如何运动、会不会撞车/越界、风格如何等；
> - 全局场景本身在大时间尺度上是由 AV 连续行驶 + 背景流生成所提供的。
>
> 所以“场景”是一个长时间连续流；而“rollout”是在某一时刻、某个 CBV 和一条候选轨迹下，向前看的局部仿真。

### 3. rollout 是如何“按场景训练”的？

> ### 回答：“rollout 是按照场景来训练的吗？训练了多少个场景？”

可以这样理解：

- **训练过程中没有固定且有限的“场景列表”**，而是：
  - 在 Bench2Drive 的路线集上（2×Bench2Drive220），让 AV 多次跑通全局路径；
  - 沿途不断随机生成 BVs，通过 CBV 识别机制选出 CBVs；
  - 对每个 CBV 的每次出现，都在当前状态 s 下生成 G 条候选并做一次 rollout。
- 因此，从数据角度看，你其实训练的是：
  - 很多不同时间、不同位置、不同交通配置下的**局部交互片段**（每个片段就是一个状态 s + 一组 rollout），
  - 这些片段共同构成了一个大规模、多样化的“连续场景流”。

训练多少“场景”不如说是：

- 沿若干条路线（Bench2Drive 的 2×Bench2Drive220），反复跑很多轮（I 轮），
- 持续地在整个训练过程中采集上万、甚至更多状态 s 下的组相对 rollout。
  具体数字文中未直接给出，但可以肯定训练数据量是“连续流”，不是“有限场景列表”。

---

## 五、对你列出的每个具体疑问的集中回答

为了方便回顾，这里再逐条、简要地回答你提到的点。

### 1. “对迭代 $=1,\dots,I$，I 是什么，是场景数量吗？”

- **I 是外层 RL 训练迭代轮数 / epoch 数**。
- 每一轮包括：
  - 用当前策略收集一批 rollout 填充 buffer；
  - 在这批数据上做 μ 轮 RIFT 更新。
- 它不是“场景数量”，而是训练过程的重复次数。

### 2. “将转移存入 buffer $\mathcal{D}$，这里的转移是什么？”

- 不是单步 $(s,a,r,s')$ 的经典 transition，而是：
  - 对某个状态 s 下的一整组候选 $\{\tau_i\}$ 及其：
    - 旧策略概率 $\pi_{\theta_{\text{old}}}(\tau_i|s)$；
    - rollout 结果 $\tilde{\tau}_i$；
    - 奖励 $R_i(s)$；
    - 组相对优势 $\hat{A}_i(s)$。
- 后面做 RIFT 更新时，需要用到这些信息来构造 Dual-Clip 目标。

### 3. “对 RIFT 迭代 $=1,\dots,\mu$：这里的 μ 是什么？”

- μ 是**内层策略更新轮数**，相当于 PPO 里的 epoch 数。
- 每轮外层迭代中：
  - 先用旧策略采样数据填满 buffer；
  - 然后在这批固定数据上做 μ 次 mini-batch 梯度更新。

### 4. “从 buffer $\mathcal{D}$ 采样 mini-batch 转移，是随机采样吗？有要求吗？”

- 是的，采用**随机 mini-batch 采样**：
  - 对 buffer 打乱，分成 mini-batch；
  - 每个 mini-batch 中，取若干状态 s，每个 s 关联的一整组候选；
- 要求：
  -必须保证对同一状态 s，其组内所有候选一起被拿出来，否则组相对优势结构会被破坏；
  - 采样在 buffer 上近似均匀，避免只训练某类场景。

### 5. “通过最大化 RIFT 目标（式 (9)）更新模型 $\pi_\theta$，具体怎么做？”

- 按 PPO/GRPO 风格实现：
  1. 对每个样本计算 $\rho_i(\theta) = \pi_\theta(\tau_i|s)/\pi_{\theta_{\text{old}}}(\tau_i|s)$；
  2. 根据 Dual-Clip 定义计算 $\psi(\rho_i(\theta),\hat{A}_i)$；
  3. 对同一状态下的组内候选取平均，再对 mini-batch 取平均，得到 $\mathcal{J}_{\text{RIFT}}(\theta)$ 的估计；
  4. 定义 loss = $-\mathcal{J}_{\text{RIFT}}(\theta)$，对评分头参数做梯度下降（即对 $\mathcal{J}$ 梯度上升）。

### 6. “step $=1,\dots,T$，T 是什么，时间步长 8s 吗？”

- T 是**rollout 长度（时间步数）**。
- 若 CARLA 步长为 0.1s，那么 $T=80$ 对应 8s，这是一个合理典型设置，文章本身没写死，但语义是：
  - 从当前时刻往前看 T 步（T×Δt 秒）的轨迹；
  - 在这个小窗口中评估轨迹的安全性、舒适性、效率等。

### 7. “每条候选执行前向模拟，是跑完整个场景吗？”

- 不是完整场景，而是：
  - 在当前状态 s（某一刻、某位置的 CBV 场景）下，
  - 对每条候选轨迹进行一个长为 T 的“小段时间窗”的前向模拟；
  - 起点用真实闭环一步，后续用 PID + 自行车模型 + 规则预测做开环 rollout。
- 全局场景是 AV 一直向前走 + 动态生成交通流构成的连续时间序列；rollout 是在这个流上的局部片段预测。

### 8. “rollout 是按照场景来训练的吗？训练了多少个场景？”

- 不是“若干固定场景 * N 次”，而是：
  - 在 Bench2Drive 提供的路线集上，AV 连续行驶；
  - 沿途持续生成背景车，自动识别 CBV；
  - 对每个 CBV 在每个时间点都产生候选并 rollout。
- 可以理解为训练的是“一个长时间连续仿真中的无数局部交互片段”，数量远大于传统“若干静态场景”。

---
