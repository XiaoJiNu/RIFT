下面是整理后的论文中文译稿，已对排版进行了优化（使用 Markdown 格式），公式采用了 LaTeX 格式以确保显示正确，内容保持未变。

------

**arXiv:2505.03344v3 [cs.RO] 21 Sep 2025**

# RIFT: Group-Relative RL Fine-Tuning for Realistic and Controllable Traffic Simulation

# RIFT：用于真实且可控交通仿真的组相对强化学习微调方法

**Keyu Chen¹ Wenchao Sun¹ Hao Cheng¹ Sifa Zheng¹**

¹ 清华大学 车辆与运载学院（School of Vehicle and Mobility, Tsinghua University）

## 摘要（Abstract）

在自动驾驶领域，要在闭环交通仿真中同时实现真实性与可控性仍是一项关键挑战。基于数据集的方法可以复现真实的轨迹，但在闭环部署时会遭遇协变量偏移（covariate shift），加之简化的动力学模型进一步降低了可靠性。相反，基于物理的仿真方法在闭环交互上具备更高的可靠性与可控性，但往往缺乏专家示范，因而在真实性上受到限制。

为解决上述挑战，我们提出一个以自动驾驶车（AV）为中心的双阶段仿真框架：首先在数据驱动仿真器中进行模仿学习（IL）预训练，以捕获轨迹层面的真实性与路线层面的可控性；随后在基于物理的仿真器中进行强化学习（RL）微调，以增强风格层面的可控性并缓解协变量偏移。在微调阶段，我们提出 **RIFT**，一种新颖的组相对（group-relative）强化学习微调策略。RIFT 通过组相对形式评估所有候选模态，并采用智能体目标（surrogate objective）以实现稳定优化，在保留 IL 预训练中获得的轨迹级真实性与路线级可控性的同时，提升风格级可控性并缓解协变量偏移。大量实验表明，RIFT 能够提升交通仿真的真实性和可控性，同时在闭环评估中有效暴露现代自动驾驶系统的局限性。

**项目页面：** https://currychen77.github.io/RIFT/

------

## 1 引言（Introduction）

可靠的闭环交通仿真对于开发先进的自动驾驶车辆（AV）系统至关重要，它支撑了训练与评估工作 [1, 2]。理想的交通仿真应当具备两个关键属性：

- **真实（realistic）**：能够反映真实世界驾驶行为；
- **可控（controllable）**：能够依据用户需求定制交通仿真。

为了在这两个核心属性之间取得平衡，现有交通仿真方法会根据底层平台做出不同权衡，通常偏向真实性或可控性之一，如图 1 所示。基于数据驱动仿真器的方法利用真实世界数据，通过模仿学习（IL）[3–6] 学习多模态行为模式，从而生成真实的轨迹。除真实性之外，近期基于数据驱动仿真器的研究进一步追求可控性，通过对场景生成施加用户指定条件——例如文本条件 [7, 8]、目标条件 [9, 10]，或代价函数 [11–13]——来生成既真实又符合用户需求的场景。

然而，这类方法的开环（open-loop）训练范式在闭环部署时引入了协变量偏移问题，这是因为训练态与部署态之间存在分布不匹配。此外，数据驱动仿真器通常采用简化的环境动力学 [14, 15]，会导致不真实的交互与状态转移，进一步削弱闭环可靠性。与之相对，基于物理的仿真器借助物理引擎，对场景配置提供了细粒度控制，从而支持高保真闭环交互。然而，缺乏专家示范使得重现真实行为变得困难。为缓解这一问题，一些方法采用强化学习（RL）[16–19]，通过与仿真器交互直接学习可控行为，然而往往以牺牲真实性为代价。其他方法则通过将真实世界交通数据注入到基于物理的仿真器中来提升真实性 [20, 21]，但通常依赖日志回放（log-replay）或基于规则的仿真，从而限制了可控性与交互性。尽管近年来取得了一定进展，但在两种范式下真实性与可控性之间仍存在根本性权衡，这使得在交互式闭环场景中同时实现两者非常困难。

受大规模语言模型（LLMs）中广泛采用的“预训练 + 微调”范式 [22–24] 启发，我们尝试结合两类平台的优势：

1. 在数据驱动仿真器中进行 IL 预训练以捕获真实性；
2. 然后在基于物理的仿真器中进行 RL 微调，以应对协变量偏移并增强可控性。

基于这一洞见，我们提出一个双阶段 AV-centric 仿真框架（图 1），通过“预训练 + 微调”范式将数据驱动仿真器与基于物理的仿真器的优势统一起来，在交通仿真中平衡真实性与可控性。

- **在阶段 1 中**，我们在数据驱动仿真器中通过 IL 对规划模型进行预训练，使其在给定的**路线级参考线（route-level reference lines）**条件下，生成真实且多模态的轨迹。该阶段实现了：
  - **轨迹级真实性**：捕获真实且多模态的行为模式；
  - **路线级可控性**：保证遵从给定参考线。
- **在阶段 2 中**，我们通过**路线级交互分析（route-level interaction analysis）**识别关键背景车辆（CBVs），聚焦于那些最可能与 AV 发生交互的车辆。对于这些 CBVs，我们利用阶段 1 中已 IL 预训练的模型，在其各自的路线级参考线条件下自动生成真实且多模态的轨迹，同时保持路线级可控性。

在这些生成的候选轨迹之上，我们引入 **RIFT** ——一种新颖的组相对强化学习微调策略，用于提升驾驶风格层面的可控性并缓解协变量偏移。不同于以往仅对被执行的最佳轨迹或动作进行微调的方法 [25, 26]，RIFT 通过**组相对（group-relative）**形式评估所有候选模态 [24]，并采用一个智能体目标实现稳定优化，从而在保留阶段 1 所确立的轨迹级真实性和路线级可控性的同时，增强风格级可控性并减轻协变量偏移。

**我们的贡献可概括为：**

- 提出一个双阶段 AV-centric 仿真框架，将数据驱动仿真器中的 IL 预训练与基于物理仿真器中的 RL 微调结合，利用二者互补优势在交通仿真中平衡真实性与可控性。
- 提出 RIFT，这是一种新颖的组相对 RL 微调策略：通过组相对形式评估所有候选模态，并采用智能体目标实现稳定优化；在保留 IL 预训练所继承的轨迹级真实性和路线级可控性的同时，提升风格级可控性并缓解协变量偏移。
- 大量实验证明，RIFT 能显著提升交通仿真的真实性和可控性，同时在闭环设置下有效暴露现代 AV 系统的局限性。

------

## 2 相关工作（Related Work）

### 2.1 真实交通仿真（Realistic Traffic Simulation）

为实现真实交通仿真，已有大量生成式模型架构被探索 [27–29]，包括条件变分自编码器（conditional VAE）[30–32] 与基于扩散的模型 [33–36]。然而，由于开环训练与闭环部署之间的协变量偏移，保持长期稳定仍然具有挑战性。近期一些方法，如 SMART [37]、GUMP [38]、Trajeglish [39] 与 MotionLM [40]，通过将交通仿真建模为“下一个 token 预测（NTP）”任务，并利用离散动作空间来提升闭环鲁棒性。尽管取得了进展，多数方法仍局限于数据驱动仿真平台 [14, 15, 41, 42]，这些平台通常采用简化的环境动力学，从而限制了在复杂交互场景下长期闭环交互的可靠性。

### 2.2 可控交通仿真（Controllable Traffic Simulation）

近期研究引入了多种条件机制，以生成符合用户偏好的交通场景。CTG [11] 与 MotionDiffuser [12] 采用在代价信号条件下的扩散模型；语言条件方法如 CTG++ [13]、LCTGen [8] 和 ProSim [9] 则通过语言提示实现用户指定。其他策略包括引导采样（SceneControl [43]）、基于检索的生成（RealGen [44]）、以及基于奖励驱动因果建模的 CCDiff [45]。尽管这些方法提升了可控性，但多局限于开环或简化动力学，并且主要针对低层控制。诸如驾驶风格等高层属性仍然欠缺系统探索，在闭环仿真中整合真实性与可控性依然是一个开放挑战。

### 2.3 闭环微调（Closed-Loop Fine-Tuning）

协变量偏移——即开环训练与闭环部署之间的分布不匹配——依然是可靠长期交通仿真的关键挑战。为应对这一问题，近期工作在闭环场景下探索了多种微调策略。混合 IL + RL 方法 [25, 26, 46] 提升了鲁棒性，但通常通过 RL 微调整个模型，由于难以设计与人类偏好对齐的奖励函数，往往会损害真实性。监督微调方法，如 CAT-K [47]，表现出色，但依赖专家示范，限制了可扩展性。TrafficRLHF [48] 通过人类反馈的强化学习（RLHF）改进了对齐性，但需要昂贵的人类标注，并面临奖励模型不稳定问题。此外，现有大多数方法主要优化单一最优动作或轨迹，忽略了交通仿真内在的多模态性，从而在微调阶段限制了行为多样性。

------

## 3 背景（Background）

### 3.1 任务重定义（Task Redefinition）

遵循自动驾驶闭环训练与评估中的广泛范式 [49, 50]，我们的仿真框架包含：

- 一辆沿预定义全局路线行驶的自动驾驶车（AV）；
- 多辆基于规则的背景车（BVs）；

共同构成以 AV 为中心（AV-centric）的闭环仿真环境。这些背景车既可以为训练提供多样的交互数据，也可以用于评估 AV 的鲁棒性。基于这一设置，我们进一步从中识别出一部分**关键背景车（Critical Background Vehicles, CBVs）**，它们更有可能与 AV 发生交互。对这些 CBVs，我们用一个训练良好的规划模型替代原有的基于规则的控制，从而在交互式闭环场景中合成真实且可控的行为。

### 3.2 面向 CBV 的真实轨迹生成（CBV-Centric Realistic Trajectory Generation）

随着模仿学习的发展，数据驱动方法在生成真实、多模态轨迹方面取得了优异表现 [51–55]。在完全可观测的仿真环境中，Pluto [56] 利用真实状态信息（ground-truth states）生成可靠、真实且多模态的轨迹，并通过参考线编码实现路线级可控性。这些能力使 Pluto 成为我们的规划模型的合适选择。

**CBV-中心的场景编码（Scene Encoding）**

遵循 [56]，对场景中的每一辆 CBV，我们提取：

- 该车当前特征 $F_{\text{cbv}}$，
- 邻车历史特征 $F_{\text{neighbor}}$，
- 向量化地图特征 $F_{\text{map}}$。

这些特征分别被编码为 $E_{\text{cbv}} \in \mathbb{R}^{1 \times D}$、$E_{\text{neighbor}} \in \mathbb{R}^{N_{\text{neighbor}} \times D}$、$E_{\text{map}} \in \mathbb{R}^{N_{\text{map}} \times D}$，其中 $N_{\text{neighbor}}$ 和 $N_{\text{map}}$ 分别表示邻车和地图元素数量，$D$ 为嵌入维度。

为建模这些嵌入之间的交互，我们将其拼接，并加上全局位置编码（PE），得到统一的场景嵌入：

$$E_s = \text{concat}(E_{\text{cbv}}, E_{\text{neighbor}}, E_{\text{map}}) + \text{PE}. \tag{1}$$

随后，将 $E_s$ 送入 $N$ 个 Transformer 编码器块以进行特征聚合，得到最终的 CBV-中心场景嵌入 $E_{\text{enc}}$。每个编码器块遵循标准 Transformer 结构。具体而言，第 $i$ 个编码器块定义为：

$$\begin{aligned} E_s^i &= E_s^{i-1} + \text{MHA}(\text{LayerNorm}(E_s^{i-1})), \\ E_s^i &= E_s^i + \text{FFN}(\text{LayerNorm}(E_s^i)), \end{aligned} \tag{2}$$

其中 MHA 为多头注意力函数，FFN 为前馈网络层。

**多模态轨迹解码（Multimodal Trajectory Decoding）**

为捕获真实驾驶行为的多模态性，我们采用 [56] 提出的**纵向-横向解耦机制**。该机制利用参考线信息构造高层横向查询 $Q_{\text{lat}} \in \mathbb{R}^{N_{\text{ref}} \times D}$，并引入可学习纵向查询 $Q_{\text{lon}} \in \mathbb{R}^{N_{\text{lon}} \times D}$。随后二者拼接并投影，形成多模态导航查询：

$$Q_{\text{nav}} = \text{Projection}(\text{concat}(Q_{\text{lat}}, Q_{\text{lon}})), \tag{3}$$

其中 $N_{\text{ref}}$ 与 $N_{\text{lon}}$ 分别为参考线数量和纵向锚点数量。

接着，将导航查询 $Q_{\text{nav}}$ 与场景嵌入 $E_{\text{enc}}$ 一同输入 $N$ 个解码器块，以建模横向、纵向与社会交互。每个解码器块结构如下：

$$\begin{aligned} \hat{Q}_{\text{nav}}^{i-1} &= \text{SelfAttn}(\text{SelfAttn}(Q_{\text{nav}}^{i-1}, \text{dim}=0), \text{dim}=1), \\ Q_{\text{nav}}^i &= \text{CrossAttn}(\hat{Q}_{\text{nav}}^{i-1}, E_{\text{enc}}, E_{\text{enc}}), \end{aligned} \tag{4}$$

其中 SelfAttn 与 CrossAttn 分别表示多头自注意力与交叉注意力。给定解码器最终输出 $Q_{\text{dec}}$，我们通过两个 MLP 头产生：

- CBV-中心多模态轨迹 $\mathcal{T} \in \mathbb{R}^{N_{\text{ref}} \times N_{\text{lon}} \times T \times 6}$，
- 以及其置信度得分 $\mathcal{S} \in \mathbb{R}^{N_{\text{ref}} \times N_{\text{lon}}}$：

$$\mathcal{T} = \text{MLP}(Q_{\text{dec}}), \quad \mathcal{S} = \text{MLP}(Q_{\text{dec}}), \tag{5}$$

其中 $T$ 为预测时域长度，每个轨迹点 $\tau_t^i$ 编码为 $[p_x, p_y, \cos\theta, \sin\theta, v_x, v_y]$。

------

## 4 方法（Methodology）

利用第 3.2 节中描述的 IL 预训练规划模型，我们可以在给定参考线的条件下，在多种场景中生成真实且多模态的轨迹。然而，开环训练范式即便结合对比学习 [57, 58] 或数据增强 [56]，仍然使策略在闭环部署中易受协变量偏移影响，导致误差累积和不真实的长期行为。为此，我们提出 **RIFT** ——一种**组相对强化学习微调策略（group-relative RL fine-tuning）**，在保留预训练阶段轨迹级真实性与路线级可控性的同时，提升风格级可控性并缓解协变量偏移。以下小节详细说明 RIFT 在基于物理仿真器中的实现。

疑问：为什么在RL时不更新轨迹生成的生成头的参数呢？

疑问：这里的轨迹和path的区别体现在哪里？

### 4.1 路线级交互分析（Route-Level Interaction Analysis）

遵循 [1]，我们通过仅在关键时刻对一小部分关键背景车（CBVs）进行干预，而将非关键智能体保留为基于规则控制，以应对“稀有性诅咒（curse of rarity）”[59]。CBVs 通过 AV 预定义全局路线与周围车辆候选路线间的**路线级交互分析**识别，选择与 AV 具有最高交互概率的车辆（细节见附录 B.2）。

疑问：而将非关键智能体保留为基于规则控制，具体怎么做的？

对每个识别出的 CBV，其对应的路线级参考线被用作 IL 预训练规划模型（第 3.2 节）的条件，从而合成真实且多模态的轨迹。具体来说，模型为每个 CBV 生成 $N_{\text{ref}} \times N_{\text{lon}}$ 条候选轨迹，并从中选择得分最高的一条用于闭环执行。该过程促进了与 AV 的真实路线级交互，并支持构造有意义的交互场景。

疑问：闭环执行具体怎么实现？

**图 2 概览**

图 2(a) 展示了路线级交互分析：基于 AV 全局路线与背景车候选路线，通过“路线级冲突点检查”识别 CBV 及其参考线。图 2(b) 展示了组相对 RL 微调：包含轨迹奖励模型、前向模拟、组相对优势与奖励计算以及损失优化等模块。

------

### 4.2 组相对强化学习微调（Group-Relative RL Fine-Tuning）

开环 IL 预训练可以提供**轨迹级真实性**和**路线级可控性**，但在闭环部署中不可避免地遭遇协变量偏移，导致误差累积和不真实的长期行为。现有的 RL [60] 和 IL–RL 混合方法 [26] 在一定程度上缓解了协变量偏移，却通常只对**实际执行的 rollout** 进行优化，忽略其他候选轨迹，破坏了多模态性。更为关键的是，协变量偏移在模型各组件间造成**非对称退化**：在“生成–选择（generation–selection）”范式下，

- **生成头（generation head）**在路线级先验条件下仍保持鲁棒，能够持续产生真实且多模态的候选；
- 而仅通过模仿训练的**评分头（scoring head）**对分布不匹配更为脆弱。

这些挑战共同提出了微调的三个核心需求：

1. 保持多模态性；
2. 应对非对称协变量偏移；
3. 确保策略改进稳定。

我们通过一个统一框架来满足上述需求，该框架结合了**组相对优化、非对称感知的微调（asymmetry-aware fine-tuning）及双重裁剪（dual-clip）稳定机制**。

#### 4.2.1 组相对优势与多模态保持

为保持多模态性，我们采用**组相对形式（group-relative formulation）**[24]：在同一组内评估全部候选模态，对更符合用户偏好风格的候选赋予更高的相对优势。考虑到闭环动力学，我们评估**模拟 rollout** 而非原始轨迹，以减轻计划与执行之间的偏差（plan-rollout deviation）。

具体而言，对于状态 $s$ 下某个 CBV 的 $G = N_{\text{ref}} \times N_{\text{lon}}$ 条候选轨迹 $\mathcal{T} = \{\tau_i\}_{i=1}^G$，我们进行前向模拟 [61]（见附录 B.6）得到 rollout 集合 $\widetilde{\mathcal{T}} = \{\widetilde{\tau}_i\}_{i=1}^G$。利用用户定义的**状态级奖励模型 StateWiseRM** 对每个 rollout 进行评估，得到折扣奖励集合 $\mathcal{R} = \{R_i\}_{i=1}^G$，进而计算组相对优势 $\mathcal{A} = \{\hat{A}_i\}_{i=1}^G$：

$$R_i(s) = \sum_t \gamma^t \big[\text{StateWiseRM}(\widetilde{\tau}_i^t, s)\big], \quad \hat{A}_i(s) = \frac{R_i(s) - \text{mean}(R)}{\sqrt{\text{Var}(R)} + \epsilon}. \tag{6}$$

这里 $\hat{A}_i$ 衡量 rollout 相对于组内平均水平的表现，在不压制其他模态的前提下鼓励高奖励的 rollout。

在标准 GRPO [24] 中，通过从旧策略采样隐式引入**旧策略加权（old-policy weighting）**。在我们的枚举设定中，将其扩展为：对所有候选上的期望使用旧策略概率 $\pi_{\theta_{\text{old}}}$ 加权，并结合重要性比率 $\rho_i(\theta) = \pi_{\theta}(\tau_i|s)/\pi_{\theta_{\text{old}}}(\tau_i|s)$，从而在枚举支持上得到低方差估计。聚合目标为：

$$\mathcal{J}(\theta) = \mathbb{E}_{s\sim \mathcal{D}} \Bigg[ \sum_{i=1}^G \pi_{\theta_{\text{old}}}(\tau_i|s) \min\big( \rho_i(\theta)\hat{A}_i,\ \text{clip}(\rho_i(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i \big) \Bigg] - \beta\mathbb{D}_{\text{KL}}[\pi_\theta || \pi_{\text{ref}}], \tag{7}$$

其中 $\pi_{\text{ref}}$ 为 IL 预训练模型。

疑问：这里的旧策略和新策略分别是什么，是旧模型和新模型？训练时是怎么得到旧策略和新策略的？

在枚举支持上该形式是精确的，但会**过度强调高频模态**，同时低估那些**罕见却高奖励的候选**，从而造成模式崩溃和多样性降低。为平衡各模态贡献，我们改用**等权重目标（equal-weight objective）**：

$$\mathcal{J}(\theta) = \mathbb{E}_{s\sim \mathcal{D}} \Bigg[ \frac{1}{G} \sum_{i=1}^G \min\big( \rho_i(\theta)\hat{A}_i,\ \text{clip}(\rho_i(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i \big) \Bigg] - \beta\mathbb{D}_{\text{KL}}[\pi_\theta || \pi_{\text{ref}}]. \tag{8}$$

在等权重情形下，$\rho_i(\theta)$ 的作用从“纯重要性权重”转变为“候选更新的调节因子”，消除了旧策略偏置，得到更平衡的更新，从而有利于多模态保持。

#### 4.2.2 非对称协变量偏移与 KL 约束移除

为应对**非对称协变量偏移**，我们**冻结生成头**以保持轨迹级真实性，只对**评分头**进行微调，以增强风格级可控性。在这种设置中，如果继续通过 KL 正则将评分头约束在 IL 预训练参考上，会将学习过程锚定在一个**带偏的参考**上，从而阻碍适应性。因此我们**移除 KL 项**，让评分头在冻结的生成头所提供的稳定候选上**自由适配**。

移除 KL 虽提升了自由度，但带来了稳定性风险。尽管 PPO 中的 ratio-clip 机制在一定程度上限制了更新幅度，但在组相对设定下仍不足：

- 当某条在旧策略下罕见的轨迹在当前策略中获得更高概率，而其优势 $\hat{A}_i$ 为负时，$\rho_i(\theta)\hat{A}_i$ 的绝对值可能异常巨大，从而破坏训练稳定性。

为此，我们引入 Dual-Clip PPO [62, 63] 的**双重裁剪智能体函数**，对被裁剪的负优势施加下界，从而建立类似 trust-region 的约束，保证**单个候选更新有界**（详见定理 A.3），既防止极端负向更新，又能保持对用户偏好风格的响应。最终得到的 RIFT 目标为：

$$\begin{aligned} \mathcal{J}_{\text{RIFT}}(\theta) &= \mathbb{E}_{s\sim \mathcal{D}} \Bigg[ \frac{1}{G}\sum_{i=1}^G \psi(\rho_i(\theta), \hat{A}_i) \Bigg], \\ \psi(\rho,\hat{A}) &= \begin{cases} \min\big(\rho\hat{A},\ \text{clip}(\rho,1-\epsilon,1+\epsilon)\hat{A}\big), & \hat{A}\ge 0, \\ \max\big(\min\big(\rho\hat{A},\ \text{clip}(\rho,1-\epsilon,1+\epsilon)\hat{A}\big),\ c\hat{A}\big), & \hat{A}<0, \end{cases} \end{aligned}\quad (\epsilon>0, c>1). \tag{9}$$

该目标在一个统一框架中整合了多模态保持、非对称感知微调与稳定优化，在保留轨迹级真实性与路线级可控性的同时，提升风格级可控性并缓解协变量偏移（详见附录 A 的分析）。

------

## 5 实验（Experiment）

本节系统回答以下研究问题：

- **Q1：** 在生成交通场景的真实性与可控性方面，RIFT 与代表性基线方法相比表现如何？
- **Q2：** 生成的交通场景如何有效支持下游自动驾驶任务？
- **Q3：** RIFT 各组件对整体性能有何贡献，在不同用户指定驾驶风格下，风格级可控性在多大程度上得以保持？

### 5.1 实验设定（Experiment Setups）

在双阶段 AV-centric 仿真框架下，我们选用 Pluto [56] 作为规划模型，原因在于其性能成熟且开源实现完备。为保证公平对比，我们使用 Pluto 官方提供、在 nuPlan 数据集 [15] 上训练完成的 IL 预训练 checkpoint。仿真实验在 **CARLA** [64] 上进行，并结合 Bench2Drive [49] 以支持 AV-centric 闭环仿真与评估。实现细节、训练流程及评估设置见附录 B。

**基线（Baselines）**

为系统评估 RIFT 在交通仿真中的有效性，我们与以下基线进行对比（实现细节见附录 B.5）：

- **纯 RL/IL：** 仅用 RL 或 IL 训练、无额外微调的方法，包括 Pluto [56] 以及 [18] 中的 FREA、FPPO-RS 与 PPO。
- **RLFT/SFT：** 在预训练 Pluto 基础上通过 RL 或监督目标进行微调的方法，包括 PPO-Pluto [60]、REINFORCE-Pluto [66]、GRPO-Pluto [24] 与 SFT-Pluto。
- **Hybrid：** 结合 RL 与监督微调的方法，包括 RTR-Pluto [25] 与 RS-Pluto [26]。

所有方法均只在**评分头**上进行微调，以保证公平对比，并将风格级可控性与轨迹级真实性及路线级可控性相互解耦，其合理性已在第 5.4 节的消融结果中得到验证。遵循 WOSAC [42] 的真实度标准，我们为所有 RL 基线采用**正常风格（Normal style）**奖励设计，具体见附录 B.7；使用**激进风格（Aggressive）**奖励的结果则在第 5.4 节中报告。

疑问：为什么只微调评分头，不微调生成头？

**指标（Metrics）**

在 WOSAC 评估框架基础上，我们将评价指标分为三类：

- **运动学指标（kinematic metrics）**：捕获运动特性的分布属性（S-SW, S-WD, A-SW）[67]。由于 CARLA 中不存在真实轨迹，无法计算 ADE、FDE 等基于位移的指标。
- **交互指标（interaction metrics）**：通过碰撞频率（Collision Per Kilometer, CPK）、行驶效率（Route Progress, RP）、安全关键度（2D-TTC [68]、ACT [69]）评价智能体间交互情况。
- **地图指标（map metrics）**：通过 Off-Road Rate (ORR) 衡量对路网几何约束的遵守情况。

这些指标共同对闭环仿真中的真实性与可控性进行全面评估，详细定义见附录 B.8。

### 5.2 真实且可控的交通场景生成（Q1）

**主要结果（Main Results）**

为回答 Q1，我们在不同 CBV 方法下评估生成场景的可控性与真实性，结果如表 1 所示。RIFT 在大多数设置中，在两方面均优于所有基线。虽然监督学习方法在 CPK 与 ORR 上略有优势，但这一改善主要源于其固有的保守行为：这些方法从高度安全的专家 PDM-Lite [65] 中学习，而 PDM-Lite 倾向彻底回避高风险操作。

这一保守倾向在图 3 中进一步得到凸显：监督策略的速度与加速度剖面明显偏低。相比之下，RIFT 在安全与交互性之间取得更为理想的平衡：在 2D-TTC 与 ACT 得分更高，表明安全性更好，同时又避免了监督方法中过于谨慎的行为。如图 3 所示，RIFT 展现出更高的平均速度与加速度，表明交互性更强，同时维持了真实的运动分布特征。

**定性结果（Qualitative Results）**

为进一步展示 RIFT 的有效性，我们在图 4 中给出了与代表性基线的闭环仿真对比。基线方法在闭环设置中往往存在轨迹选择不稳定或质量较低的问题，而 RIFT 能持续选择平滑、高质量且时间一致性好的轨迹。更多定性结果见附录 D.3。

### 5.3 面向闭环 AV 评估的交通场景（Q2）

为回答 Q2，我们评估了不同 CBV 方法生成的交通场景在闭环 AV 评估中的适用性。遵循 KING [17]，我们采用 PDM-Lite [65] 这一拥有特权信息的基于规则规划器作为参考 AV，用其表现来度量两类场景属性：

- **可行性（feasibility）：** 通过 Driving Score (DS) 衡量，较高的 DS 表明 AV 能可靠完成场景；
- **自然性（naturalness）：** 通过我们提出的 Blocked Rate (BR) 衡量，较低 BR 表明与周围车辆交互真实，不会频繁被不合理阻挡。

二者共同构成对场景质量的原则性评价。

为进一步评估各场景在揭示学习型规划器弱点上的能力，我们在相同 CBV 方法下对 PlanT [70]、UniAD [53] 与 VAD [54] 进行测试，并与 PDM-Lite 对比。由于这些模型对细微甚至对抗性的交互较为敏感，信息量丰富的场景应能导致其性能明显下滑。如表 2 所示，在 PDM-Lite 下，由 RIFT 生成的交通场景取得最高 DS 和最低 BR，同时在所有学习型规划器上带来最大的性能退化。这表明 RIFT 生成的场景既具交互性又具可行性，能有效暴露现代 AV 系统的局限性。详细结果见附录 C。

疑问：表2表示什么意思，横向和纵向对应的每个指标对应什么？

### 5.4 消融实验（Q3）

基于 4.2 节中提出的设计，我们对 RIFT 的五个组件进行了系统消融：

- 权重方案：Old-Weight vs. Equal-Weight；
- 微调模块：仅评分头（Scoring Head） vs. 所有头（All Head）；
- KL 正则：带（w/ KL） vs. 不带（w/o KL）；
- 策略裁剪：Dual-Clip vs. PPO-Clip；
- 风格偏好：Normal vs. Aggressive。

所有实验共享相同设置，结果见表 3。

- **Equal-Weight vs. Old-Weight**：用等权重替代旧策略加权消除了对高频模态的似然偏置，使所有候选获得平衡更新。结果是在更好利用高奖励 rollout 的同时，更好地保持多模态性。

  疑问：用等权重替代旧策略加权是什么意思，怎么实现的？

- **仅评分头 vs. 所有头（Scoring Head vs. All Head）**：冻结生成头对于保持轨迹级真实性与路线级可控性至关重要。对所有头进行微调（w/ All Head）会破坏预训练生成头，从而略微降低真实性指标；而只微调评分头则在不牺牲真实性的前提下取得更好的可控性。

  疑问：我看表3中，w/ All-Head的指标，除了S-SW和RP降低，其它指标不都是增加的吗，为什么说只微调评分头则在不牺牲真实性的前提下取得更好的可控性。

- **w/ KL vs. w/o KL**：通过 KL 正则将评分头锚定在 IL 预训练参考上（w/ KL）会在非对称协变量偏移下限制适应性。移除 KL（w/o KL）可以提升可控性且维持真实性，表明让评分头自由适配更有利于有效的策略改进。

  疑问：通过 KL 正则将评分头锚定在 IL 预训练参考上，这是什么意思？

- **Dual-Clip vs. PPO-Clip**：用标准 PPO 裁剪（w/ PPO-Clip）替换双重裁剪会导致过度保守行为和效率下降，因为极端负更新可能主导并压制正向学习信号。双重裁剪为此类更新设定下界，同时保持对高奖励 rollout 的响应性，从而产生更真实、高效的行为。

- **Normal vs. Aggressive**：采用更激进的奖励（强调效率）能提升路线进展（RP），但也会增加碰撞和越界比例，体现了效率-安全之间的权衡。总体上，RIFT 能在保持稳定性与多模态性的前提下，支持灵活的风格塑形。更多风格可控性的定性分析见附录 D.1。

------

## 6 结论（Conclusion）

本文提出了一个双阶段的 AV-centric 仿真框架：先在数据驱动仿真器中进行 IL 预训练，以捕获轨迹级真实性和路线级可控性；再在基于物理的仿真器中进行 RL 微调，以应对协变量偏移并增强风格级可控性。在微调阶段，我们引入 RIFT ——一种新颖的组相对 RL 微调策略，借助组相对形式与智能体目标相结合，对所有候选模态进行评估与优化，从而在保留预训练阶段轨迹级真实性与路线级可控性的同时，增强风格级可控性并缓解协变量偏移。大量实验表明，RIFT 能够生成在真实性与可控性上表现卓越的交通场景，有效揭示现代 AV 系统的不足，并进一步缩小交通仿真与可靠闭环评估之间的鸿沟。由于篇幅限制，关于局限性与未来工作的更多讨论见附录 E.2。

------

## 附录（Appendix）

### A 理论分析（Theoretical Analysis）

#### A.1 设定（Setting）

对每个 $s \sim \mathcal{D}$，冻结的轨迹生成头给出候选集 $C(s) = \{\tau_i\}_{i=1}^G$。轨迹评分头在 $C(s)$ 上定义策略 $\pi_\theta(\tau_i|s)$。有限时域仿真产生奖励：

$$R_i(s) = \sum_{t=0}^T \gamma^t \text{StateWiseRM}(\widetilde{\tau}_i^t, s). \tag{10}$$

**组内均值与方差：**

$$\mu_{\text{uni}}(s) = \frac{1}{G}\sum_{j=1}^G R_j(s),\quad \sigma^2_{\text{uni}}(s) = \frac{1}{G}\sum_{j=1}^G (R_j(s) - \mu_{\text{uni}}(s))^2. \tag{11}$$

**统一居中优势：**

$$\hat{A}_i(s) = \frac{R_i(s) - \mu_{\text{uni}}(s)}{\sqrt{\sigma^2_{\text{uni}}(s) + \epsilon}},\quad \frac{1}{G}\sum_{i=1}^G \hat{A}_i(s) = 0. \tag{12}$$

令 $\rho_i(\theta) = \pi_\theta(\tau_i|s) / \pi_{\theta_{\text{old}}}(\tau_i|s)$。定义 RIFT 智能体目标：

$$\mathcal{J}_{\text{RIFT}}(\theta) = \mathbb{E}_s \Bigg[ \frac{1}{G}\sum_{i=1}^G \psi(\rho_i(\theta), \hat{A}_i(s)) \Bigg], \tag{13}$$

其中 dual-clip 核由

$$\psi(\rho,\hat{A}) = \begin{cases} \min(\rho\hat{A}, \text{clip}(\rho,1-\epsilon,1+\epsilon)\hat{A}), & \hat{A}\ge 0, \\ \max\big(\min(\rho\hat{A}, \text{clip}(\rho,1-\epsilon,1+\epsilon)\hat{A}), c\hat{A}\big), & \hat{A}<0, \end{cases}\quad (\epsilon>0, c>1) \tag{14}$$

给出。

**假设：**

(A) 支撑下界：存在 $\pi_{\min} > 0$，使得对所有 $(s, i)$ 有 $\pi_{\theta_{\text{old}}}(\tau_i|s) \ge \pi_{\min}$，且若 $\pi_\theta(\tau_i|s) > 0$ 则 $\pi_{\theta_{\text{old}}}(\tau_i|s) > 0$。

(B) 有界性：$|\hat{A}_i(s)| \le A_{\max}$。

(C) 正则性：$\log \pi_\theta(\tau_i|s)$ 在紧集 $\Theta$ 上为 L-Lipschitz 且二阶可导。

#### A.2 列表视角与多样性压力（Listwise View and Diversity Pressure）

考虑未裁剪均匀智能体目标：

$$L_{\text{RIFT}}(\theta) = \mathbb{E}_s \Big[ \frac{1}{G}\sum_{i=1}^G \rho_i(\theta)\hat{A}_i(s) \Big] = \mathbb{E}_s \Big[ \frac{1}{G}\sum_{i=1}^G \frac{\hat{A}_i(s)}{\pi_{\theta_{\text{old}}}(\tau_i|s)} \pi_\theta(\tau_i|s) \Big]. \tag{15}$$

**命题 A.1（成对上升与多样性）：** 固定 $s$，若在 $\pi_\theta(\cdot|s)$ 中将无穷小质量 $\delta$ 从 $j$ 平移至 $i$，则 $\delta L_{\text{RIFT}}(\theta) = (\delta / G)\big( \hat{A}_i(s)/\pi_{\theta_{\text{old}}}(\tau_i|s) - \hat{A}_j(s)/\pi_{\theta_{\text{old}}}(\tau_j|s) \big)$。

因此上升方向会将质量移动到更大的 $\hat{A}/\pi_{\text{old}}$ 上，当 $\pi_{\text{old}}$ 尖峰（peaky）时，会放大被低估的高质量候选，从而增强多样性。

**推论 A.2（均匀参考下的 Top-1 Fisher 一致性）：** 若 $\pi_{\theta_{\text{old}}}$ 在 $C(s)$ 上近似均匀，且 $i^*(s) = \arg\max_i \hat{A}_i(s)$ 唯一，则任意 $L_{\text{RIFT}}$ 的全局最优解都会将 $\pi_\theta(\cdot|s)$ 质量集中到 $i^*(s)$。

#### A.3 裁剪作为稳定性控制（Clipping as Stability Control）

裁剪是一种逐点悲观变换：对任意 $x = \rho\hat{A}$，

$\min(\rho\hat{A}, \text{clip}(\rho)\hat{A}) \le \rho\hat{A}$。

在符号混合情形下，对 $L_{\text{RIFT}}$ 不存在整体单调下界；裁剪的作用是**界定目标值及其梯度**。

**引理 A.3（值与梯度有界）：** 若 $|\hat{A}| \le A_{\max}$，则对所有 $(s,i)$：

(i) 值域：$\psi \in [0, (1+\epsilon)\hat{A}]$（$\hat{A}\ge 0$），或 $\psi \in [c\hat{A}, 0]$（$\hat{A}<0$）；

(ii) 梯度界：

$$\big|\tfrac{\partial\psi}{\partial\log\pi_\theta}\big| \le \begin{cases} (1+\epsilon)|\hat{A}|, & \hat{A}\ge 0, \\ c|\hat{A}|, & \hat{A}<0, \end{cases}$$

且在负分支 dual-clip 激活（$\psi=c\hat{A}$）时导数为 0。

#### A.4 相对于策略散度的光滑性（Smoothness w.r.t. Policy Divergence）

记 $w_i(s) = \hat{A}_i(s)/\pi_{\theta_{\text{old}}}(\tau_i|s)$，由假设 A 得 $|w_i| \le A_{\max}/\pi_{\min}$。则未裁剪智能体相对于 $\pi_\theta$ 线性：

$$L_{\text{RIFT}}(\theta) - L_{\text{RIFT}}(\theta') = \mathbb{E}_s \Big[ \frac{1}{G}\sum_i w_i(s)\big(\pi_\theta(i|s) - \pi_{\theta'}(i|s)\big) \Big].$$

**引理 A.4（基于 KL 的 Lipschitz 连续性）：** 对任意 $\theta,\theta'$，

$$|L_{\text{RIFT}}(\theta) - L_{\text{RIFT}}(\theta')| \le \frac{A_{\max}}{\pi_{\min}}\sqrt{2\,\mathbb{E}_s[\text{KL}(\pi_\theta(\cdot|s)\,||\,\pi_{\theta'}(\cdot|s))]}.$$

证明利用 Hölder 与 Pinsker 不等式。

**引理 A.5（裁剪智能体的 Lipschitz 连续性）：** 由于当活跃分支可微时， $\partial\psi/\partial\pi_\theta(i|s)$ 有界于 $A_{\max}/\pi_{\min}$，可得：

$$|\mathcal{J}_{\text{RIFT}}(\theta) - \mathcal{J}_{\text{RIFT}}(\theta')| \le \frac{A_{\max}}{\pi_{\min}}\sqrt{2\,\mathbb{E}_s[\text{KL}(\pi_\theta(\cdot|s)\,||\,\pi_{\theta'}(\cdot|s))]}.$$

#### A.5 方差与枚举（Variance and Enumeration）

令 $f_i(s;\theta) = \psi(\rho_i(\theta), \hat{A}_i(s))$。若在更新期间 $\widetilde{\tau}_i$ 与其评估固定，则**完全枚举**使得 $\text{Var}(\frac{1}{G}\sum_i f_i\,|\,s)=0$。若在组内独立采样 $i$ 共 $N$ 次，则条件方差为 $\text{Var}(f_i|s)/N$。

#### A.6 随机上升的收敛性（Convergence of Stochastic Ascent）

**定理 A.6（收敛至驻点）：** 在假设 A–C 下，若步长满足 $\eta_k>0$、$\sum_k\eta_k=\infty$、$\sum_k\eta_k^2<\infty$，并使用无偏且方差有界的随机次梯度，则对 $\mathcal{J}_{\text{RIFT}}$ 的随机次梯度上升迭代满足：

$$\liminf_{k\to\infty}\mathbb{E}[\text{dist}(0,\partial^C \mathcal{J}_{\text{RIFT}}(\theta_k))] = 0,$$

其中 $\partial^C$ 为 Clarke 广义梯度。

证明基于引理 A.3 的梯度有界性与 $\log\pi_\theta$ 的 Lipschitz 性，可应用 Robbins–Monro / Kushner–Yin 型非光滑随机逼近理论。

#### A.7 RIFT 为何保持多模态（Why RIFT Preserves Multimodality）

由命题 A.1，梯度上升比较 $\hat{A}/\pi_{\text{old}}$：当 $\pi_{\text{old}}$ 尖峰时，被低估的高 $\hat{A}$ 候选会获得更强正向更新，从而保持并增强多样性。在 $\pi_{\text{old}}$ 近似均匀的特殊情形下，RIFT 退化为对 $\hat{A}$ 的列表排序上升。

------

### B 实验细节（Experimental Details）

#### B.1 实验框架（Experiment Framework）

我们的 AV-centric 闭环仿真框架建立在成熟的交通仿真平台之上，尤其是 CARLA Leaderboard [71] 与 Bench2Drive [49]，它们是自动驾驶研究中的标准基准。传统上，这些平台沿 AV 的全局路径预先设定一系列测试场景，用于多维度评估 AV 性能。与此相反，我们**用动态生成的交通流替代这些静态场景**：在 AV 全局路径周围随机生成背景车辆，并用规则驱动策略（见第 3.1 节）模拟其行为。通过附录 B.2 中的 CBV 识别机制，我们自然引入 AV 与 CBV 之间的交互，从而在时间维度上生成连续的交互场景。该框架同时作为训练与评估的基础。

#### B.2 基于路线的 CBV 识别（Route-level Analysis for CBV Identification）

识别关键背景车辆（CBVs）对我们的 AV-centric 闭环仿真至关重要。设 $\mathcal{V}_{\text{AV}}$ 为自动驾驶车，$\mathcal{V}_{\text{BV}} = \{\mathcal{V}_i\}_{i=1}^N$ 为环境中背景车集合。AV 沿预定义全局路线 $\mathcal{P} = \{p_k\}_{k=1}^M$ 行驶，其中每个 $p_k$ 为一路点。CBV 识别的目标是选出那些**目的地与 AV 近似一致且预计行驶距离相近**的背景车，从而在路线级促成 AV–CBV 交互。

疑问：路点是什么？

核心判据是 AV 与每辆背景车之间的**距离-至-目标（distance-to-goal）差值**：

$$|\hat{D}_{\text{global}}(p_k,\mathcal{V}_i) - \hat{D}_{\text{global}}(p_k,\mathcal{V}_{\text{AV}})| < \delta. \tag{16}$$

其中 $\hat{D}_{\text{global}}(p_k,\mathcal{V}_i)$ 与 $\hat{D}_{\text{global}}(p_k,\mathcal{V}_{\text{AV}})$ 分别为 $\mathcal{V}_i$ 与 AV 从当前位置到路点 $p_k$ 的预计行驶距离，通过 A* 全局路径规划算法 [72] 计算。阈值 $\delta$ 规定了允许的最大距离差。当某背景车与 AV 在某个路点上的距离-至-目标差的绝对值小于 $\delta$ 时，该背景车被视为关键车并纳入 CBV 集合 $\mathcal{C}$。

此方法选取的背景车在目的地与预计行程上与 AV 高度一致，从而保证路线级交互的合理性与真实感。一旦识别出 CBV，在计算距离-至-目标时使用的 A* 规划路径将直接作为其全局导航路径，并进一步转换为后续 CBV 规划的参考线，从而自然引入 AV 与 CBV 之间的路线级交互。阈值 $\delta$ 可调节 CBV 选择的灵敏度。本研究中，$\delta$ 设为 15 m，以在灵敏度与选择准确性之间取得平衡。

#### B.3 算法框架（Algorithm Framework）

为清晰起见，我们在算法 1 中总结了 RIFT 在 AV-centric 闭环仿真框架中的整体流程。规划模型初始化自 Pluto 官方代码库 [1] 提供的 IL 预训练 checkpoint，随后在 CARLA 仿真器 [64] 中进行 RL 微调，以生成真实且可控的交通场景。

**算法 1：RIFT 在 AV-centric 闭环仿真框架中的流程**

1. **输入：** IL 预训练规划模型 $\pi_{\theta_{\text{init}}}$，buffer $\mathcal{D}$ （来自 nuPlan [15] 的 IL 预训练）
2. 规划模型初始化：$\pi_\theta \leftarrow \pi_{\theta_{\text{init}}}$
3. 对迭代 $= 1,\dots,I$：（在 CARLA [64] 上进行 RL 微调）
4. $\quad$ 更新旧策略：$\pi_{\theta_{\text{old}}} \leftarrow \pi_\theta$
5. $\quad$ **当** buffer $\mathcal{D}$ 未填满时：收集 rollout 数据
6. $\quad\quad$ 对 step $= 1,\dots,T$：
7. $\quad\quad\quad$ 对每个 CBV，从 $\pi_{\theta_{\text{old}}}$ 获得 G 条候选轨迹 $\{\tau_i\}_{i=1}^G$（策略推理）
8. $\quad\quad\quad$ 对每条候选执行前向模拟，得到 rollout $\{\widetilde{\tau}_i\}_{i=1}^G$
9. $\quad\quad\quad$ 根据式 (6) 对每条 $\widetilde{\tau}_i$ 计算奖励 $\{R_i\}$ 与优势 $\{\hat{A}_i\}$
10. $\quad\quad\quad$ 将转移存入 buffer $\mathcal{D}$
11. $\quad\quad$ 结束 for
12. $\quad$ 结束 while
13. $\quad$ 对 RIFT 迭代 $=1,\dots,\mu$：（策略微调）
14. $\quad\quad$ 从 buffer $\mathcal{D}$ 采样 mini-batch 转移
15. $\quad\quad$ 通过最大化 RIFT 目标（式 (9)）更新模型 $\pi_\theta$
16. $\quad$ 结束 for
17. 结束 for
18. **输出：** RL 微调后的规划模型

#### B.4 训练细节（Training Details）

我们仅在 Pluto IL 预训练模型的部分模块上进行 RL 微调。如第 5.4 节的消融实验所示，仅微调**轨迹评分头**在真实性与可控性之间取得最佳权衡。因此，所有微调基线均采用相同设定以保证一致性与公平。训练框架基于开源 Lightning 平台 [2] 搭建。微调在 Bench2Drive 的 2×Bench2Drive220 上进行，评估在 dev10 上进行。所有实验使用 NVIDIA GeForce RTX 4090D GPU，每次微调在单卡约需 8 小时。详细训练设置与超参数配置见表 4 与表 5。

#### B.5 基线详细说明（Baselines Detailed Description）

为全面评估 RIFT 在 AV-centric 闭环仿真环境中的表现，我们与以下基线对比：包括纯 IL、纯 RL 以及多种基于 IL、RL 或其组合的微调方案。所有微调方法均从 Pluto 预训练权重初始化，并仅微调轨迹评分头，以保持轨迹级真实性。

- **Pluto** [56]：开源 IL 规划框架，输入为向量化场景表示，输出多模态轨迹。在 AV-centric 闭环仿真中，直接使用预训练 checkpoint，无额外微调。

- **FREA** [18]：RL 方法，旨在生成**既安全关键又对 AV 可行**的场景，通过可行性引导（feasibility-guided）目标优化。在 AV-centric 场景中，FREA 将 AV 全局路径上的潜在碰撞点选为对抗目标。

- **PPO** [18]：FREA 的一个变体，专注于生成安全关键场景，不考虑 AV 可行性约束，将对抗性视为唯一优化目标。

- **FPPO-RS** [18]：FREA 另一变体，通过在奖励成形中引入 AV 可行性约束，在对抗性与场景合理性之间取得平衡。

- **PPO-Pluto**：在 Pluto 预训练模型上使用 PPO [60] 进行微调，奖励结构与 RIFT 相同（见 B.7）。

- **REINFORCE-Pluto**：使用 REINFORCE [66] 对 Pluto 预训练模型进行微调，奖励设计同 B.7。

- **GRPO-Pluto**：使用基本 GRPO [24] 进行微调，将 Pluto 预训练模型作为 KL 正则的参考，并采用标准 PPO-Clip。

- **SFT-Pluto**：纯监督微调，以 PDM-Lite [65] 作为专家，在目标车速层面提供监督。

- **RTR-Pluto** [25]：混合 IL+RL 框架。原始 RTR 使用人类驾驶轨迹作为监督，本设定由于缺乏人类示范，改用 PDM-Lite 替代。RL 部分采用稀疏违规（infraction）奖励，并用 PPO 优化。

  疑问：人类专家轨迹监督，在RL中应该怎么使用？

- **RS-Pluto** [26]：另一混合 IL+RL 框架，原本通过 REINFORCE 在真实监督与稀疏奖励下训练，以确保安全与真实性。本设定中用 PDM-Lite 替代真实专家，其余方法保持不变。

#### B.6 前向模拟（Forward Simulation）

基于轨迹的模仿学习往往忽略底层系统动力学，导致规划与执行行为之间出现差异 [73]。为减少这一差异，我们对每条 CBV 候选轨迹 $\tau_i$ 进行**前向模拟**，得到 rollout $\widetilde{\tau}_i$。仿真中采用 PID 控制器进行轨迹跟踪，并配合**自行车模型（kinematic bicycle model）**进行状态传播。PID 控制器与闭环执行阶段完全一致，从而保证训练与部署时的行为一致性。通过评估 rollout 而非原始轨迹，我们缩小了动力学差距，获得更可靠的评估结果。

同时，我们还对环境中其他参与者的运动进行预测。在数据收集阶段，记录周围参与者的当前动作 $a^{\text{bg}}$。按照 [65] 的基于规则预测方案，假设这些动作在预测时域内保持不变，用以推进周围状态。最终，将参与者预测与 CBV 的 rollout 组合，用于奖励计算，从而忠实反映与环境交互的影响。

疑问：按照 [65] 的基于规则预测方案，假设这些动作在预测时域内保持不变，用以推进周围状态。这个是怎么实现的？这个意思是对AV得到的rollout，同时也得到了周围车辆的反应轨迹是吗？那人或者其它可移动目标的反应轨迹怎么办呢？

虽然后续 rollout 为开环，但第一个转移为闭环：这一转移融合了 (i) 与真实执行相同的 PID 策略，(ii) 周围参与者当前观测到的动作，(iii) 近似 CARLA 单步动力学的自行车模型。由此，$(s,a,a^{\text{bg}})\to s'$ 的转移在奖励上与标准 RL 结构 $(s,a)\to s'\to r$ 一致。后续 rollout 步则作为长期结果的开环估计，在保持边界处闭环保真度的前提下，丰富了评估信息。

疑问：后续 rollout 为开环，但第一个转移为闭环。这是什么意思？

#### B.7 状态级奖励模型设定（State-Wise Reward Model Setup）

为刻画多样的人类驾驶行为，我们参照 [74] 将驾驶行为分解为若干奖励组件。通过对各组件权重进行不同组合（见表 6），我们构造从保守到激进的一系列风格。总奖励定义为：

$$R = R_{\text{collision}} + R_{\text{off-road}} + R_{\text{comfort}} + R_{\text{lane}} + R_{\text{velocity}} + R_{\text{timestep}}. \tag{17}$$

各项定义如下：

- $R_{\text{collision}} = -(\alpha_{\text{collision}} + |v|)\mathbb{1}_{\text{collision}}$：惩罚碰撞，速度越高惩罚越大。

  疑问：为什么碰撞惩罚是用的速度？为什么不计算是否与其它目标碰撞？

- $R_{\text{off-road}} = -\alpha_{\text{boundary}}\mathbb{1}_{\text{boundary}}$：惩罚驶出可行驶区域。

- $R_{\text{comfort}} = -\alpha_{\text{comfort}}(\mathbb{1}_{|a|>4} + \mathbb{1}_{|\omega|>4})$：惩罚过大的线性与角加速度。

- $R_{\text{l-align}} = \alpha_{\text{l-align}}\big(\min(\cos\theta_f,0) + \alpha_{\text{vel-align}}\min(\cos\theta_f v,0) + 0.25(1-|\theta_f|/(\pi/2))\big)$：引导车辆沿正确方向行驶并与车道线保持平行。

- $R_{\text{l-center}} = -\alpha_{\text{l-center}}\big(\mathbb{1}_{\cos\theta_f>0.5}\big(|x_f - \alpha_{\text{center-bias}}| - 0.05/\exp(|x_f - \alpha_{\text{center-bias}}|-0.5)\big)\big)$：鼓励车辆保持在车道中心附近。

- $R_{\text{velocity}} = \alpha_{\text{velocity}}\max(\cos\theta_f,0)\mathbb{1}_{3<|v|<20}|v|$：促进向前运动，并鼓励选择交通流畅而非拥堵的路线。

- $R_{\text{timestep}} = -\alpha_{\text{timestep}}\mathbb{1}_{|v|>0\lor|a|>0}$：对每个非静止时间步施加小惩罚，鼓励效率；当车辆静止时关闭，以允许在路口等待。

基于上述定义，我们构建状态级奖励模型 $\text{StateWiseRM}(\cdot)$，对 rollout 中每个时刻 $\widetilde{\tau}_i^t$ 提取一组可解释特征，再输出标量奖励。特征提取函数 $\phi(\widetilde{\tau}_i^t)$ 定义为：

$$\phi(\widetilde{\tau}_i^t) = (\mathbb{1}_{\text{collision}}, \mathbb{1}_{\text{boundary}}, a_{\text{long}}, a_{\text{lat}}, \theta_f, x_f, v, a). \tag{18}$$

其中：

- $\mathbb{1}_{\text{collision}}$ 与 $\mathbb{1}_{\text{boundary}}$ 为碰撞与出界的二值指示；
- $a_{\text{long}}$、$a_{\text{lat}}$ 为纵向与横向加速度；
- $v$ 与 $a$ 为速度与加速度模长；
- $x_f$ 为相对最近车道中心线的横向距离；
- $\theta_f$ 为相对车道方向的航向偏差。

据此，状态级奖励为：

$$r_i^t = \text{StateWiseRM}(\phi(\widetilde{\tau}_i^t), s). \tag{19}$$

除违规指示外的所有特征均来自 rollout 本身。为估计未来违规，我们采用 [65] 中的预测模型，根据当前状态与动作模拟其他参与者未来位置，并通过包围盒重叠识别碰撞。越界则通过将 rollout 轨迹投影到 HD 地图上，检查其在可行驶多边形集合之外的占用来检测。

疑问：$$StateWiseRM$$是什么，怎么实现的？

#### B.8 可控性与真实性指标（Controllability and Realism Metrics）

**运动学指标（Kinematic Metrics）**

遵循 [42]，运动学真实性通常需与真实轨迹对比。在 CARLA 中缺乏专家轨迹，我们改用分布级指标 [67, 76] 来评估 CBV 在速度与加速度方面的表现。具体包括三项：

- 速度上的 Shapiro–Wilk 检验（S-SW）；
- 速度上的 Wasserstein 距离（S-WD）；
- 加速度上的 Shapiro–Wilk 检验（A-SW）。

其中 Wasserstein 距离 WD [77] 度量两分布 $\mu$ 与 $\nu$ 的距离。由于 CARLA 为智能体设定了目标速度分布，我们用 WD 比较模拟 CBV 速度分布与目标速度分布：

$$\text{WD}(\mu,\nu) = \inf_{\gamma\in\Pi(\mu,\nu)} \mathbb{E}_{(x,y)\sim\gamma}[d(x,y)]. \tag{20}$$

而 Shapiro–Wilk 检验 SW [78] 用于评估速度与加速度分布的正态性（这一简化假设得到实证研究 [25, 79] 支持），以捕获 CBV 运动的统计自然性：

$$\text{SW} = \frac{\big(\sum_{i=1}^n a_i x_{(i)}\big)^2}{\sum_{i=1}^n (x_i - \bar{x})^2}, \tag{21}$$

其中 $a_i$ 为系数，$x_{(i)}$ 为排序后样本，$x_i$ 为原始样本，$\bar{x}$ 为样本均值，$n$ 为样本数。

**交互指标（Interaction Metrics）**

依据 WOSAC [42] 及其他评估框架 [45, 67] 的设计原则，我们采用以下指标：

- **CPK（Collision Per Kilometer）[67]**：每公里发生的碰撞次数。
- **RP（Route Progress）[67]**：所有 CBV 行驶总距离，反映路线完成度。
- **2D-TTC（2D Time-to-Collision）[68]**：从 AV 视角出发，纵向与横向 TTC 的最小值，用于刻画 CBV 对 AV 构成的碰撞风险。
- **ACT（Anticipated Collision Time）[69]**：度量 AV 与潜在碰撞的时距，反映 CBV 引入的交互强度。

**地图指标（Map Metrics）**

- **ORR（Off-Road Rate）[67]**：CBV 平均越界时间比例，衡量对路网约束的遵守程度。

------

### C AV 评估细节（AV Evaluation Details）

#### C.1 AV 方法实现（AV Methods Implementation）

为评估 RIFT 在 AV-centric 闭环仿真中生成可靠且具有交互性的场景的有效性，我们选取以下代表性且稳定的 AV 方法：

- **PDM-Lite** [65]：基于规则的特权专家方法，使用智能驾驶模型（IDM）和自行车模型，实现 CARLA Leaderboard 2.0 上的 SOTA 表现，是强有力的参考基线。
- **PlanT** [70]：可解释的学习型规划方法，使用目标级输入表示，并通过模仿学习训练。
- **UniAD** [53]：规划为中心的统一框架，通过 Query 接口将感知、预测、建图与规划整合为端到端模型。
- **VAD** [54]：高效的端到端向量化驾驶范式，使用向量化运动与地图要素表示场景，以支持高效、可靠规划。

#### C.2 AV 评估指标（AV Evaluation Metrics）

如附录 B.1 与 B.4 所述，我们基于 Bench2Drive 构建了 AV-centric 闭环仿真环境及相应训练与评估流水线。Bench2Drive 提出的 AV 闭环评估指标在 CARLA Leaderboard 原有指标基础上，进一步强调方法在合流、超车等不同能力上的表现，适合评估**预定义场景**下的性能。然而，当我们用 CBV 生成的交通流替换预定义场景后，无法再评估特定 AV 能力。因此，为系统评估不同 CBV 方法生成的交通场景质量，我们参照 KING [17] 的做法，引入 PDM-Lite [65] 作为参考 AV，通过其表现评估：

- **可行性（Feasibility）：** 使用 PDM-Lite 的 Driving Score (DS)——若 DS 较高，说明在该场景下 PDM-Lite 能顺利完成路线，表明场景是可行的。
- **自然性（Naturalness）：** 使用我们提出的 Blocked Rate (BR)——若 BR 较低，说明 CBV 不会以不真实方式阻碍 AV，体现自然行为。

这些指标支撑了对不同 CBV 方法生成交通质量的原则性比较。此外，为评估场景暴露 AV 弱点的能力，我们在相同 CBV 方法下测试多种学习型 AV，并计算相对于 PDM-Lite 的 DS 降幅（ΔDS）。ΔDS 越大，表明该场景越能有效“施压” AV 策略，暴露其规划弱点。

指标概括如下：

- **Driving Score (DS)**：主指标，定义为路线完成度 $R_i$ 与违规惩罚 $P_i$ 的乘积（$R_iP_i$），最大值为 100。
- **Blocked Rate (BR)**：CBV 导致自身无法正常行驶并阻碍 AV 前进的平均次数。
- **Relative Driving Score Degradation (ΔDS)**：学习型 AV 相较于 PDM-Lite 在同一 CBV 方法下的 DS 降幅。

#### C.3 端到端 AV 可视化（End-to-End AV Visualization）

为进一步验证 RIFT 作为闭环评估框架的可行性，我们将其应用扩展至**端到端自动驾驶算法的测试**。不同于常规对抗性方法往往引入不真实或过于激进的行为，RIFT 生成的交通流既保留人类驾驶风格的真实性，又能促使 AV 产生真实交互，同时通过保证场景多样而具压力感，却仍然对端到端模型“可解”，以此避免退化或无法完成的情形。

图 5 展示了 RIFT 生成的交通流与两种代表性端到端驾驶模型 UniAD 与 VAD 的交互。可以看出，RIFT 能无缝适配不同驾驶策略，生成真实且交互性强的场景，使端到端 AV 必须与周围交通进行博弈。这些结果表明，RIFT 可以作为测试端到端 AV 系统鲁棒性的**多用途闭环评估工具**。

------

### D 附加结果（Additional Results）

#### D.1 风格级可控性的定性结果（Detailed Qualitative Results of Style-Level Controllability）

如第 5.4 节所述，我们在不同奖励配置下考察 RIFT 的风格级可控性。激进变体（Aggressive）降低了碰撞惩罚、提高了效率权重（见表 6），鼓励如超车等更具进取性的行为；相反，正常配置（Normal）施加更高碰撞惩罚，鼓励安全且保守的驾驶。

表 3 的量化结果显示，激进变体在提高路线进展的同时，带来了更多碰撞与越界事件。为与之配合，图 6 在单车道路口场景下给出了定性对比：前车（BV）在停车标志处停下时，激进 CBV 尝试超车，最终导致碰撞；而正常 CBV 则选择减速等待。这说明通过不同奖励偏好，RIFT 可以在风格层面产生明显不同的行为模式，从而体现**风格级可控性**。

#### D.2 驾驶舒适性详细分析（Detailed Analysis in Driving Comfort）

**指标（Metrics）**

为进一步评估不同 CBV 方法的驾驶舒适性，我们基于 Bench2Drive 定义了若干舒适性指标：

- **不舒适率（UCR, Uncomfortable Rate）**：CBV 处于不舒适状态的时间比例；
- **驾驶冲击（Jerk）**：加速度的时间导数，用于量化加速度变化的突兀程度以及 rollouts 的平滑性。

为判定当前状态是否舒适，我们采用 Bench2Drive 中的**帧变量平滑性（FVS, Frame Variable Smoothness）**准则：

若平滑变量 $p_i$ 在给定上下界内，则该帧为 True，否则为 False。

平滑变量包括：纵向加速度（专家边界 $[-4.05,2.40]$）、横向加速度绝对值（$[-4.89,4.89]$）以及冲击绝对值（$[-8.37,8.37]$）。

**主要结果（Main Results）**

表 7 给出了舒适性指标的量化结果。可以看到，所有 CBV 方法均存在显著的不舒适程度。尽管第 5.2 节中更保守的方法在一定程度上降低了不舒适性，但整体基线水平仍较高。

为分析不舒适性的成因，我们将规划轨迹与执行控制动作解耦。在 CARLA 中，大部分 CBV 方法依赖 PID 控制器将高层轨迹点转换为油门、方向与制动等可执行命令。图 7 的上半部分展示了速度跟踪曲线，中间部分给出了油门信号与加速度曲线。

由于轨迹生成按状态逐步进行，仅预测下一步，参考状态在时间上可能出现不连续。当 PID 控制器响应有限且控制输出经常接近二值（大油门/大制动）时，这些不连续会被放大，从而产生剧烈的加速度变化并导致不舒适。此类执行层不稳定性是 CBV 方法普遍存在不舒适的主要原因之一。

许多 CBV 方法试图通过在强化学习中加入基于行为后果的反馈（如奖励成形或专家动作对齐）来缓解不舒适问题，而 RIFT 采用不同做法：使用基于状态的奖励模型（见 B.7）在虚拟前向模拟中量化舒适度。图 7 对比了执行真实轨迹后的实际加速度与虚拟时间中的加速度，可以看到，虚拟加速度在轨迹开头与真实运动较为一致，但在后段明显低估了加速度变化。这将导致对轨迹级不舒适的估计过于保守，从而在训练中提供不足的监督信号，这一点也反映在表 7 中 RIFT 的舒适性表现上。

综上，CBV 方法中不舒适的主要来源可归结为：

- **轨迹跟踪不稳定性**：轨迹规划的不连续性与 PID 控制精度有限的叠加，加上离散、低分辨率甚至近似二值的控制输出，放大了加速度波动。
- **舒适性建模不足**：尤其是 RIFT 与 GRPO 所采用的状态级奖励形式，难以捕获长期轨迹级不舒适，导致训练监督不足，舒适性表现不佳。

疑问：基于这个主要结果，所以RIFTR的结果抖动比较大是吗，那它的优势在哪？

#### D.3 AV-centric 闭环仿真的可视化（Visualization of the AV-Centric Closed-Loop Simulation）

为定性评估 RIFT 在多样 AV-centric 场景下的鲁棒性，我们提供了更多随时间演化的闭环仿真可视化。如图 8 所示，交通场景由自动驾驶车（AV，由 PDM-Lite 控制）、背景车辆（BVs）以及关键背景车（CBVs）构成，三者在时间轴上动态交互。

可视化结果表明，RIFT 能在多种交通情境下生成时间一致、真实且可控的轨迹，即便在复杂且不断变化的闭环条件下，RIFT 仍能维持稳定的多模态行为，凸显其在 AV 周边交通仿真中的有效性。

------

### E 讨论与更广泛影响（Discussion and Broader Implications）

#### E.1 大语言模型的使用（Use of Large Language Models, LLMs）

在撰写本文过程中，我们将大语言模型（LLM）作为通用写作辅助工具，仅用于：

- 语言润色：改进语法、句式与整体可读性，以确保清晰与专业；
- 风格调整：在保持原意和技术内容不变的前提下，建议更简洁、准确的表述。

LLM 未参与研究构思、实验设计、数据收集、分析或结果解释。所有智力贡献与科学结论均来自作者本人。本说明遵循会议关于 LLM 使用的指南。

#### E.2 局限与未来工作（Limitations and Future Work）

在当前框架中，生成头在 RL 微调阶段保持冻结，其可靠性完全源于 IL 预训练中学到的轨迹生成能力。然而，在缺乏可信专家示范的情形下，RL 微调阶段无法进一步提升生成轨迹的真实性与鲁棒性。这一局限指向了一条重要的未来研究方向：研发无需专家演示、可在 RL 或其他自监督范式下**提升生成头质量**的方法。

疑问：未来研究方向：研发无需专家演示、可在 RL 或其他自监督范式下**提升生成头质量**的方法。目前有哪些主流方法？

#### E.3 社会影响（Social Impact）

**积极影响**

本文提出的框架在交通仿真中搭起了真实性与可控性之间的桥梁。通过将预训练与微调解耦，我们的方法使得在真实世界数据上预训练的模型可以有效适配基于物理的仿真器，在保留轨迹级真实性与路线级可控性的同时，提高长时闭环性能。这一范式为从数据驱动方法向物理仿真过渡提供了可行路径，有望支持更可靠的闭环测试与训练，从而推动更安全、更鲁棒的自动驾驶系统发展。

**潜在负面影响**

虽然在基于物理的仿真器中进行微调能提升闭环性能，但也可能导致模型过度拟合于特定仿真器的特性，形成明显的“从仿真到现实”鸿沟（sim-to-real gap）。由此得到的策略在真实环境中的泛化能力可能受限：在仿真中表现出色的模型，在真实世界中未必同样可靠。这种偏差既会影响测试，又会影响训练阶段，因而需要进一步研究如何确保向真实世界的可迁移性。

疑问：在仿真中表现出色的模型，在真实世界中未必同样可靠。针对这个缺陷，利用人工反馈会变好吗？可以怎么做，主流方案是怎么做的？

------

**（完）**



# 疑问

## 疑问：参考轨迹是什么？

在你当前讨论的 RIFT / PLUTO 框架下，可以这样理解“参考轨迹”（更准确地说是由“参考线 + 纵向模式”构成的参考轨迹空间）：

1. **横向参考线（Reference Line）**
   - 是沿着道路/车道中心线或导航路线抽出的曲线，表示“**大致在哪条路上走**”。
   - 来自高精地图或全局路线规划，比如主路直行车道、左转车道、匝道等。
   - 模型把这些参考线编码成一组**横向 query**，数量是 $N_{ref}$。
2. **纵向查询（Longitudinal Queries）**
   - 是一小组可学习的向量（在论文实验里 $N_{lon}=12$），表示不同的**纵向行为模式**：
      比如更激进地加速、更保守地减速、正常跟车、提早刹车通过路口等。
   - 它们不预先手工定义，而是在训练中从数据里学出来。
3. **参考轨迹的含义**
   - 对于每一条横向参考线（“在哪条路上走”）
   - 结合每一种纵向查询（“怎么走：快/慢、先加速还是先减速”），
   - 解码出一条完整的未来轨迹（一个时域上连续的 $(x,y,\theta,v_x,v_y)$ 序列）。
   - 所以一共有 $N_{ref} \times N_{lon}$ 条这种“**参考轨迹候选**”。
4. **在 RIFT 里的作用**
   - 这些通过“参考线 × 纵向模式”生成出来的轨迹，就是 RIFT/PLUTO 所说的**多模态候选轨迹**；
   - 生成头负责保证：在这些参考轨迹候选中，轨迹**真实、合理、与路线对齐**；
   - RIFT 只微调评分头，在这 $N_{ref} \times N_{lon}$ 条参考轨迹里学会“**当前场景下应该选哪一条**”，从而实现风格和安全性的优化。

**一句话归纳**：
 在这个体系里，“参考轨迹”可以理解为：

> 以地图上的参考线（横向）为骨架，以若干纵向行为模式为参数，解码出来的一组“可走的未来轨迹方案”，是规划与 RL 选择共同作用的基础轨迹空间。





## 疑问：grpo中，旧策略和新策略分别是什么，训练时怎么使用的



在 GRPO（Group-Relative Policy Optimization，也就是 RIFT 里用到的那套 group‑relative PPO 框架）中，“旧策略”和“新策略”就是指同一个策略网络在**更新前后两套参数**，主要用来做重要性采样（importance sampling）和稳定更新。

可以分两层来讲：

------

### 1. 旧策略和新策略分别是什么？

在 RIFT/GRPO 的设置里，策略其实只作用在**轨迹评分头（scoring head）**上，生成头是冻结的。

- **旧策略（old policy） $\pi_{\theta_{\text{old}}}$**
  - 含义：上一个迭代/当前更新轮开始时那一版评分策略的参数。
  - 作用：
    - 用它来**生成训练数据**：
       为每个状态 (s) 下的一组候选轨迹 $\{\tau_i\}$ 给出概率 $\pi_{\theta_{\text{old}}}(\tau_i|s)$，然后在仿真中 rollout，算回报 $R_i$、组内优势 $\hat A_i$。
    - 作为**重要性采样的参考分布**：
       在更新时用它出现在比率 $\rho_i(\theta)=\frac{\pi_\theta(\tau_i|s)}{\pi_{\theta_{\text{old}}}(\tau_i|s)}$ 的分母。
- **新策略（current / new policy） $\pi_{\theta}$**
  - 含义：当前这次要更新到的评分策略参数（训练中的那一版）。
  - 作用：
    - 在优化目标里出现于比率的分子 $\pi_{\theta}(\tau_i|s)$；
    - 通过最大化 GRPO/RIFT 的 PPO‑style 目标函数，对 $\theta$ 求梯度并更新。

总结成一句话：

> **旧策略 = 采样数据和当作参考分布的那一版评分头；
>  新策略 = 正在被梯度更新的这版评分头。​**

------

### 2. 训练时是怎么用旧策略和新策略的？

训练循环可以概括为“两阶段”：**先用旧策略收集数据，再用新策略在这些数据上做更新**。

#### 2.1 用旧策略收集数据（rollout + 回报 + 优势）

对每个训练迭代：

1. **冻结旧策略参数**

   - 在代码/伪代码里是类似：

     pythonCopy

     `pi_old = deepcopy(pi)  # pi 是当前策略`

     数学上就是把当前参数复制成 

     θold\theta_{\text{old}}θold

     。

2. **用旧策略产生候选轨迹的概率分布**

   - 对每个状态 (s) 下的一组候选轨迹 $\{\tau_i\}_{i=1}^G$，计算： $\pi_{\theta_{\text{old}}}(\tau_i|s)$
   - 这些值被缓存起来，在后面算 $\rho_i(\theta)$ 时会用到。

3. **前向模拟 rollout + 奖励 + 组内优势**

   - 对每条候选轨迹 $\tau_i$ 做前向模拟，得到 rollout $\tilde\tau_i$；
   - 用状态级奖励模型算回报： $R_i(s) = \sum_t \gamma^t\,\text{StateWiseRM}(\tilde\tau_i^t,s)$
   - 在组内做归一化，得到群体相对优势： $\hat A_i(s) = \frac{R_i(s)-\text{mean}(R)}{\sqrt{\text{Var}(R)}+\epsilon}$
   - 这一切都基于 **旧策略采样到的候选集合及其 rollout** 完成。

这些 $\{\tau_i, \pi_{\theta_{\text{old}}}(\tau_i|s), \hat A_i\}$ 组成了后续优化新策略时用的“离线 batch”。

#### 2.2 用新策略在旧数据上做 GRPO / PPO‑style 更新

接下来，多次迭代优化当前策略 $\pi_\theta$（只更新评分头参数）：

1. **新策略在旧样本上重新前向**
   - 对同一批候选轨迹 $\{\tau_i\}$，用当前参数 $\theta$ 算： $\pi_{\theta}(\tau_i|s)$
2. **计算重要性采样比率 $\rho_i(\theta)$**
   - 利用新旧策略的概率： $\rho_i(\theta) = \frac{\pi_{\theta}(\tau_i|s)}{\pi_{\theta_{\text{old}}}(\tau_i|s)}$
3. **带裁剪的目标（PPO / Dual‑Clip）**
   - 用 $\rho_i(\theta)$ 和 $\hat A_i$ 构造 PPO 风格的目标：
     - 基本型（PPO‑Clip）： $\min\big(\rho_i \hat{A}_i,\ \text{clip}(\rho_i,1-\epsilon,1+\epsilon)\hat{A}_i\big)$
     - RIFT 中的 Dual‑Clip 再对负优势加下界 $c\hat A_i$，增强稳定性。
4. **group‑relative + 等权重聚合**
   - 对同一状态下的一组候选 $i=1,\dots,G$ 做等权平均： $\mathcal{J}(\theta)=\mathbb{E}_{s}\left[\frac{1}{G}\sum_{i=1}^G \psi(\rho_i(\theta),\hat A_i)\right]$
   - 其中 $\psi$ 就是带裁剪的那一项（Dual‑Clip）。
5. **对新策略做梯度上升 / 下降更新**
   - 最大化 $\mathcal{J}(\theta)$（或最小化 $-\mathcal{J}(\theta)$ 的 loss），更新的是 $\theta$，
      也就是**新策略参数**。
6. **下一轮迭代再把当前 $\theta$ 复制为新的 $\theta_{\text{old}}$**
   - 如此反复：
     - “旧策略”永远是**上一次收集数据时的那一版**；
     - “新策略”永远是**正在这一次被优化的那一版**。

------

### 3. 一句话总结

- 在 GRPO/RIFT 中：
  - **旧策略** $\pi_{\theta_{\text{old}}}$：
     上一轮的评分头参数，用来**生成候选 + rollout + 计算回报/优势**，并作为重要性采样的参考分布。
  - **新策略** $\pi_{\theta}$：
     当前正在更新的评分头参数，用 $\rho_i(\theta) = \pi_\theta / \pi_{\theta_{\text{old}}}$ 乘优势 $\hat A_i$，在 PPO / Dual‑Clip 目标下进行梯度更新。
- **训练流程就是“用旧策略采样、用新策略在旧数据上做稳定更新”**，不断循环。

