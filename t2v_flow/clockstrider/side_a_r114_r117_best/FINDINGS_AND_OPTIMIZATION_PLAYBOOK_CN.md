# ClockStrider 跨硬件发现、根因分析与统一优化手册（FlexSP / Arachne / Megatron / RL）

> 本手册汇总 `H100`、`H200`、`B300`、`RTX 5090` 四个平台与 `FlexSP`、`Arachne`、`Megatron` 均匀并行以及 `verl` / `RollPacker` / `RLinf` / `Seer` 强化学习框架上的已核实规律、根因发现与统一代码规范。严格区分实测事实、基于实测的复算/模拟与机制推断；不含任何私有主机名、IP、本地路径。

---

## 1. 跨四代硬件功耗—频率—负载核心物理规律

| 平台 | 单卡功耗上限 | 满频/Boost 行为 | 推荐空闲/屏障驻车档位 | 正锁频候选档位（MHz） | 典型恢复提前量 | 关键硬件约束 |
|---|---:|---|---|---|---|---|
| **H100** | `700 W` | 默认解锁 `0`（~`1980 MHz`） | **`900 MHz`**（实测空闲约 `73.3 W/卡`） | `(0, 1650, 1500, 1350, 1200)` | `80 ms` | 高负载 `1980↔1650 MHz` 顶部较平；`900 MHz` 驻车较旧 `1350 MHz` 降功耗提升 `1.69×–1.80×` |
| **H200** | `700 W` | 默认解锁 `0`（~`1980 MHz`） | **`900 MHz`**（约 `80 W/卡`） | `(0, 1650, 1500, 1350, 1200)` | `80 ms` | `4.8 TB/s` HBM3e 将计算受限拐点右推；短序列并行通信/访存主导区间更宽 |
| **B300** | **`1100 W`**（实测管理上限，**不是 `1400 W`**） | **严格默认解锁 `0`（`-rgc`，`2032 MHz`）** | **`1102 MHz`**（实测空载约 `194.2 W/卡` vs 解锁 `233.9 W/卡`） | `(0, 1650, 1500, 1350, 1200, 1102)` | `50 ms` | **铁律（T04）**：显式锁定 `1950 / 2032 MHz` 会被固件钳制到 **`1905 MHz`（降频 `6.25%`）**，拖慢关键路径 `+2.09%..+5.43%`。关键路径**必须永远传 `0`（解锁 Boost）**。重载 `Hunyuan` 720p/1080p Ulysses 自身功耗墙降至 `1670 / 1585 MHz`，**必须裁剪所有 `>= sm_eff_mhz_boost` 的无效高档位**；`3996 MHz` HBM3e 单频点暴露。 |
| **RTX 5090** | `575 W` | 默认解锁 `0`（~`2875 MHz`） | `1650 MHz`（校验器允许时 `RL/FlexSP` 可用 `1200 MHz`） | `(0, 2100, 1800, 1650)` | `40 ms` | `2875→1786 MHz` 陡峭斜率；双机多卡跨网惩罚极高 |

### 核心启示
1. **统一采用 `f_delivered` 实测交付频率，严禁拿标称峰值直接外推**：B300 `Hunyuan 60L SP=6` 解锁均值从 `360p` 的 `2003 MHz`（Ring `2032`）降至 `720p` 的 `1670 MHz`、`1080p` 的 `1585 MHz`（`0x4` 功率限制占比达 `97.8%–98.7%`）。若仍用固定 `2032 MHz` 估 `1500 MHz` 拉伸系数，会高估 **`3.13×`（720p）至 `6.23×`（1080p）**。
2. **决定“保满频还是降频”的本质是“硬件算力/带宽比 × 负载序列长度与精度”**：
   - `B300` 低精度张量核心把有效算力密度大幅推高：`BF16 GEMM` 弹性仅约 `0.19`（高省能空间），`FP8` 跃至 `0.83`，`NVFP4` 达 `0.94`。
   - 通信（Ulysses All-to-All）在所有硬件上的频率敏感斜率 $\beta$ 均保持在低位（`0.13–0.50`），因此通信主导相位与非关键等待天然适合深度降频。
3. **B300 切频耗时是 `O(k)` 逐卡串行代价，且 ACK ≠ 交付完成**：
   - 实测 `sm-delta-v1` 在 8 卡主机上随变化卡数 `k` 近似线性增长（Flex lock/reset 斜率 `27.0 / 21.7 ms/卡`；video `37.6 / 32.3 ms/卡`）。
   - 严禁把提交应答（ACK）当作固件稳态交付；所有切换预算须使用实测 `switch_ms`，并将锁频写入严格置于非关键路径与异步差量队列（`cw_wait` 压至接近 `0`）。
   - 若单轮迭代内出现多次窗口切换，先检查 `phase_ms >= min_settle_ms`（`Theta` 门禁）与变更卡数最小化。

---

## 2. 计算占比 `σ` 与通信非弹性 `(1 − σ)` 定律 + 增量切换能耗

1. **为什么不能把整段耗时按纯计算拉伸**：
   - 设某阶段计算占比为 $\sigma = T_{\text{sm}} / (T_{\text{sm}} + T_{\text{comm}})$，通信占比为 $1 - \sigma$。
   - 通信部分（如 Ulysses All-to-All、跨机 NCCL 集合通信）对 SM 频率极不敏感（`comm_alpha = 0.05`）。
   - 因此预测降频时长必须使用：
     $$T(f) = T_{\text{boost}} \cdot \left[\sigma \cdot s_{\text{comp}}(f) + (1 - \sigma) \cdot (1 + \alpha_{\text{comm}} \cdot (s_{\text{comp}}(f) - 1))\right]$$
   - 这一公式在双机 `16×RTX 5090` 上显著解锁了通信占比高阶段的深档位（在 `CogVideoX 1080p` 单单元相对纯计算准入额外再省能）。
2. **修正虚高 14× 的切换能耗计费**：
   - 旧控制器用 `2 × 15 ms × TDP`（`21 J/GPU`）计费，严重高估切换开销并扼杀了大量有利的短/中余量驻车。
   - 应改为基于实测斜坡积分的**增量切换能耗**（默认 `H100/H200: 1.5 J/GPU`、`B300: 2.2 J/GPU`、`RTX 5090: 1.2 J/GPU`），仅当净省能 `net_saved_j > n_gpus × switch_j_per_gpu` 且满足时间安全余量时准入降频。

---

## 3. 双机 `2×8` 拓扑切分 Bug 与机内优先排布（`FLOP_r == 1.0000`）

1. **已定位上游 Bug**：
   - `Arachne_artifact` `t2v_flow/planner/scheduler.py:164-184` 的 `all(v > 0 for v in p.values())` 过滤逻辑**显式删掉了所有单机切分**（`4+0 / 0+4 / 6+0 / 0+6 / 8+0 / 0+8`），导致双机集群上全部 `SP <= 8` 多卡任务被迫跨机走慢网！
   - 我们在双机 `16×H100` TCP 上直接观察到上游遗传算法吐出跨机 `3+3` 任务（`1_125_656_352_r0_DIT_g567121314`），在 `16×RTX 5090` 上观察到全部 `1,674/1,674` 原生多卡任务被迫跨机。
   - 在 `16×H100` TCP 实测上，盲目跨机 `SP=16`（`Qwen2.5-7B`）有 **`81.2%–83.6%`** 是纯网络等待，单机 `SP=4/8` 快 **`1.66×–2.34×`**；`Wan2.1-1.3B 720p` 单机 `SP=6` 比跨机 `SP=12` 快 **`2.06×–5.85×`** 并直接省整机总电量 **`32.4%–73.6%`**。
2. **统一修复（`clockstrider_unified_r123.py` & `build_arachne_net_comm_plans_r122.py`）**：
   - `feasible_splits(width, free0, free1)`：枚举包括 `k+0` 与 `0+k` 在内的**全部**合法切分。
   - `FIXED_PERM_2X8 = (0,1,2,3, 8,9,10,11, 4,5,6,7, 12,13,14,15)`：保持计算量比例严格 `1.0000` 与 DAG 依赖不变的前提下，将 `Hunyuan 720p / 1080p` 跨机 Ulysses 流量模型值分别削减 **`78.2%` / `89.4%`**（单机可达 `81%–99.6%` 削减）。

---

## 4. 关键路径保护、`<50 ms` 桥接保持、非关键屏障驻车与零钩子提前解锁

1. **关键路径免锁保护（`critical_lock_guard`）**：
   - 凡 `path_slack_ms <= max(min_slack_ms, 2 × switch_ms)` 或 `phase_ms < min_settle_ms`（且 B300 禁止任何 `>= 1905 MHz` 显式高锁）一律强制保持 `0`（解锁 Boost）。
   - **重要教训**：不能“先按满频优化放置，再事后贴频率”。在联合规划时直接以 `min(E_Open, E_L2)` 为能量约束，防止重排反而把可降频暴露时长压缩掉。
2. **`<50 ms` 短阶段三明治桥接保持（`sandwich_hold_filter`）**：
   - 对两个低频阶段之间 `<50 ms` 的短过渡/解锁间隙，采用保持低频（`inherited_hold` / `extended_bridge`），消除无收益的“降-升-降”抖动。
3. **非关键路径栅栏、DP 屏障与 RL 长尾驻车（`noncritical_barrier_park_plan`）**：
   - 上游在 `deps.before(task)` 等待上游排序栅栏、跨机依赖数据、迭代前 `dist.barrier` 或 RL rollout drain 时，早到卡仍停留在上一阶段 Boost 高功耗状态（实测 `H100 Hunyuan 720p` 等待间隙高达 `2,774 GPU·ms/轮`，最长 `4,275 ms`；`B300` 早期 NCCL 自旋可达 `382.8 W @ 2031 MHz`）。
   - 仅当 **(a) 下一阶段不冲突（或预测到安全到达下界前有充足恢复时间）、(b) 异步发送队列已排空、(c) `net_saved_j > n_gpus × switch_j_per_gpu`** 三个守卫全部满足时，才下探至平台最低合规驻车档（`H100/H200: 900 MHz`、`B300: 1102 MHz`、`5090: 1650 MHz`），并在 `t_straggler × arrival_safety_factor − restore_lead_ms` 时通过**零钩子常驻条件变量线程 `PersistentUnlockTimer`** 提前恢复（零 PyTorch 反向 hook、零逐层 CUDA Event）。
   - 仅在 `next_mhz == 0` 升频方向启用 `lookahead_upshift`（计算同步完成后立即异步提交恢复，与下游依赖发布重叠）。
4. **保守尾部剩余时间下界**：
   - 禁止因为批内有一个未见形状就放弃整轮尾部驻车（旧bug导致 `35–40/50` 轮被误关）。未见形状按 `0.0` 下界计入，已知未完成任务取最长路径下界。

---

## 5. 阶段归因在线闭环反馈（`PhaseAttributedClosedLoop`）

- **旧版问题**：将物理预测键与具体卡组/依赖键绑死，导致绝大多数形状仅出现 1 次、无法累积样本；同时用整轮墙钟总时长作为否决依据，导致混合批里**其他剪辑**的抖动误杀当前受控阶段（例如 `H100 Hunyuan 360p` 曾因 5 次跨剪辑误否决损失 `+0.5123 kJ/轮`，而其余 45 轮实际净省能）。
- **新版修复**：
  - 将可迁移物理键 `PhysicsKey = (op_kind, shape_bucket)` 与安全性键 `PlacementKey` 解耦；
  - 预热后在线更新缺失形状的 Boost 时长与实测 `σ`（避免单次冷启动缺失永久屏蔽锁频）；
  - 仅当**受控阶段自身**的归因实测耗时超出自身历史匹配预测时才触发否决/升档，绝不因无关剪辑或无关 actor 波动而误回滚。

---

## 6. 各框架接入清单与**强制代码提交 Review 规范**

### 6.1 框架接入要点
- **Arachne**（`arachne_best_r122_portable.py` + `build_arachne_net_comm_plans_r122.py`）：
  - 保持上游前反向、阻塞式 CPU 梯度累加、每层 Ulysses `all_to_all_single` 与基线 100% 一致；
  - 双机（`2×8 H200` / `16×5090` / `16×H100`）必开 `feasible_splits` + `FIXED_PERM_2X8` 机内优先排布；
  - 统一接入 `lookahead_upshift`、`fence_park`、`critical_lock_guard`、`conservative_tail_park`、`online_duration_update`、`phase_attributed_feedback`、`timer_pre_unlock`；
  - 单机 `8×H100` / `1×8 H200` 须保证 `CogVideoX 48` 头纯 Ulysses 合法宽度 `{1,2,3,6}`、`Hunyuan 24` 头 `{1,2,3,4,6,8}`、`Wan2.1 12` 头 `{1,2,3,4,6}` 对称开放给基线和联合方法；双机 `2×8` 允许 `{1,2,3,4,6,8,12,16}` 中整除头数的宽度。
- **FlexSP**（`flexsp_comm_barrier_r123.py`）：
  - 严格保持 `sum(L_i)` 与 `sum(L_i^2)`（`FLOP_r == 1.0000`）以及真实全量梯度 DP AllReduce；
  - 默认修复截距基线仅保留上游 `nd.dynamic_strategy()` 的 1 行截距修正（`cost_model.py:17: 0 -> strategy['c']`），严禁把确定性 LPT、直接插值或 DVFS 偷偷送给基线；
  - 联合层启用 `(1 - σ)` 通信非弹性选频、`sandwich_hold_filter`、异构 SP→DP 屏障驻车、B300 重载降频点裁剪与 `PhaseAttributedClosedLoop`。
- **Uniform Static Megatron 对比实验**（`megatron_uniform_l2_portable_r123.py`）：
  - 固定完全相同的均匀并行切分（关闭 `L1`），严格以 **Matched-Kernel `Megatron_Boost`（全解锁 `0`） vs `Megatron_L2_DVFS`（仅动态调频与屏障驻车）** 做 `ABBA/BAAB` 平衡配对测试；
  - 覆盖 12 组 `FlexSP` 语言数据集（`3` 模型 × `{github, commoncrawl, wikipedia, balanced}`）与 9 组 `Arachne` 视频数据集（`3` 模型 × `{360p, 720p, 1080p}`），`FLOP_r == 1.0000`。
- **RL 框架（`verl` / `RollPacker` / `RLinf` / `Seer`）**（`unified_r123.py`）：
  - **`verl`**：HBM 受限 decode 禁止盲目 `[2]*8` 均摊（实测反而增耗 `+4.97%`），改为按 KV 合并至 `K_active < N` 卡并把空卡驻车至平台最低合规档（`900 MHz` H100/H200、`1102 MHz` B300），在 `rollout ↔ train` 切换窗口执行异步差量复位；
  - **`RollPacker`**：将仅按完成请求数触发的 `W//2` 切半升级为剩余 KV 感知的联合 `(ρ*, K_roll*, f_phases*)` 规划 + 多卡全卡 NVML 总能量计量；
  - **`RLinf`**：利用 `rollout` vs `train` 实测时长比做 TP 对齐池划分 + 非关键池等时线降频；
  - 全部 RL 框架端到端统一报告**每轮平均时间（s/iter）与每轮平均能耗（kJ/iter）**，并把旧的跨引擎逐 bit `torch.equal()` logprob 门禁替换为同引擎确定性 + token/mask 一致性 + 有限 loss 门禁。

### 6.2 强制代码提交与 Review 流程（所有执行端必守）
1. **先拉取再改动**：每次开始改造前，先在对应仓库拉取本分支最新提交，直接基于 `clockstrider_unified_r123.py`（RL 仓库为 `unified_r123.py`）和本手册改造；严禁退回旧代理模型、硬编码 `1400 W` 或显式顶档锁。
2. **提交可审代码（必须推送）**：每次修改完成后，把所有代码变动、适配脚本、单元测试与配置提交并推送到你的专用分支（不要覆写 `main` 或本分支 `clockstrider-freq-codesign`），并在对应 `exp-exchange` Issue 上回复：
   - **分支名与完整 Commit SHA**
   - **改动文件清单与核心 diff 摘要**
   - **CPU 单元测试结果输出**
   - **实机预热剔除（默认 `10` 轮预热 + `50` 轮正式测量）逐轮原始回执（`iter_ts`、`iter_es`、`sm_mhz`、`0x4`、`cw_wait_ms`、显卡归零复位记录 `0 MiB`）**
   - **三轴根因归因**（代码轴 / 硬件轴 / 负载执行轴）
3. **等待 Review 放行与闭环迭代**：收到你的 Commit SHA 与回执后，我们将逐行 Review 代码与逐轮 Trace；若发现可继续优化或口径问题，将直接在对应 Issue 下反馈并推进下一轮收敛。
