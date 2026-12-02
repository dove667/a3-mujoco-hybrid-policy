# A3「Fill in the box」— 当前最佳系统（迁移起点）

这个仓库只包含**当前最好的一个版本**，用于在新服务器上直接继续优化迭代。
没有历史发布、历史实验结果、docs、日志、过程帧、逐帧轨迹，
也没有绑定旧服务器的运行脚本。

## 当前最佳版本

- **factory**：`placement_ledger_continuity_policy:make_candidate`
- **源码**：`src/placement-ledger-continuity-r1/placement_ledger_continuity_policy.py`
- **组成**：`FrozenIntegratedTransportDiagnostic` + 放置账本连续性诊断
  （在公开释放／件数证据下补写 `target_local_bounds` 与 `completed_indices`）。
  **只补账本，不改验证结论、不制造假通过。**
- **对照基线 factory**：`consistent_rim_policy:make_candidate`
  （`src/consistent-rim-camera-r1/consistent_rim_policy.py`）
- **ACT 未启用**：`ACT_action_head_enabled: false`。ACT checkpoint 不属于当前混合系统，
  本仓库**不包含**；读取它的 course-140 诊断代码也不在交付评测路径上。
  14 个实际使用的权重已放在 `models/`（合计约 30 MB）。

## 当前水平（旧服务器观测值，仅供参考，不是新环境的假设）

- 冻结基线两批完整 100 例：**78/100、74/100**。
- 当前最佳版本在开发集 8 世界配对（16 案例）上：
  **通过 3/8 → 6/8，入盒 95 → 116，`technical_errors=0`**（见 `results/current-best/`）。
- 硬目标（同一冻结系统、两批独立新种子、每批 100 例、整体通过率均 ≥90%）**尚未达到**。
- 以上数字来自旧硬件与旧环境，**不能当作新服务器的预期值**，迁移后必须重测。

## 已知弱项 / 继续迭代的起点

失败集中在**取料阶段**，不是放置验证：

- 稀疏大盒 `2x10-sparse-exact-twenty`：0／5／19／20 强种子分化
- `2x10-cross-column`：多个种子 0/20（也有 20/20，双峰）
- `variable-prefill`：部分增益但整体未通过
- `2x10-tilted`：个别种子 15→11 退步
- 主因：源区重观测位姿 FOV/IK 可达性、近景指尖间隙／组几何估计置信

**已验证不要重复的方向**（避免走回头路；新环境仍建议用少量对照重新确认，不要直接套用旧结论）：

- 降低 0.45 组置信下探门：单种子 10→12 但引入 68 次力保护恢复，新种子零增益
- 放宽 `placement_audit` 门限：26 条 VERIFY 观测中 valid 0

## 仓库内容

| 路径 | 内容 |
|---|---|
| `src/` | 当前系统的模块集合（**85 个活跃目录**，已删除 164 个从未加载的历史目录）；结构成因与分组导航见 `src/README.md` |
| `tests/` | **68 个**：当前最佳策略 2 个 + 系统级回归集 66 个，见 `tests/README.md` |
| `models/` | 当前系统使用的 **14 个权重**（约 30 MB，已去除 ACT） |
| `config/pythonpath.txt` | 84 个活跃模块的**生效顺序**（同名模块靠顺序解析；换环境按它重建） |
| `config/models.json` | 配置键 → 权重相对路径 + sha256 |
| `config/env.example.sh` | 参数化环境变量模板（按 `pythonpath.txt` 生成 PYTHONPATH，无硬编码绝对路径） |
| `config/system-contract.json` | 任务／评测／输入契约（从冻结发布提取，已去掉历史结果） |
| `results/current-best/` | 当前最佳版本的一份配对结果证据 |
| `MANIFEST.json` | 全仓文件 sha256 与字节数 |

## 外部依赖（需随迁移带上，路径由你决定）

本仓库**不含**以下内容，也不假设它们的路径：

1. **仿真器** `a3_dual_arm_sim`（MuJoCo 环境与
   `a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli`）。
   旧服务器用的 commit 是 `2c36be484fe4f3eb5abc1c73c03597a887ef68fd`；
   **请核对你新环境的 checkout，不要假定一致**。
2. **shared-hybrid-system 模块树**：系统是 hook 链，`src/` 之外还有
   旧服务器 `a3-moe-act-scratch-20261118/shared-hybrid-system/` 下的模块在
   PYTHONPATH 上。迁移时一并拷贝，用自定义路径加入 `PYTHONPATH`。
3. Python 环境（旧服务器为 3.12 + MuJoCo／渲染依赖）。

评测通过 `benchmark_cookie_batch_cli --policy <factory> --episodes 1
--seed-start <seed> --workers 1` 逐例启动；`config/env.example.sh` 给出
权重变量模板，`src/` 与模块树由 `PYTHONPATH` 提供。

## 新环境必须重新确定（旧服务器的值不是可复用的假设）

> 旧服务器为 2×4090、`/data1` 共享盘、EGL 渲染、每 lane 16 并发、
> 20 GiB 磁盘准入、small 6000 / large 12000 步预算。
> **这些是那台机器上的观测值，不是默认值。**
> 旧服务器共享盘被占满时曾用过 8 GiB 准入的 dev 副本，
> 那是临时旁路，**没有带进本仓库，也不要在新环境照搬**。

迁移后请重新确定：

- GPU 数量／型号、显存、渲染后端与设备映射方式
- 并发度、每 lane worker 数、CPU／内存余量
- 步数预算、每批规模（先小规模校准，再定完整评测）
- 磁盘路径与剩余空间策略
- 所有路径、用户、锁／租约机制
- 评测场景覆盖、计分规则、种子生成，以及**开发集与最终验收种子的隔离**

## 契约与输入合法性

`config/system-contract.json` 记录旧环境的评测契约（全 basic、
standard 20 / expanded 60 / bonus 20、双目标盒每盒 10 块、
失败与技术错误计入分母）。**在新环境请先确认这套契约仍适用**；
若规则更新，记录版本变化并保留旧结果以便比较。

策略动作输入只能是**公开 RGB、机器人状态、末端位姿、接触反馈、
名义 CAD／相机标定、自身历史**；任务 ID、评测种子、配额、
环境对象真值不得作为动作决策输入。仿真真值仅用于离线监督／诊断。

## 起步建议

1. 装好仿真器与模块树，用 `config/env.example.sh` 把权重变量指向本仓库 `models/`。
2. 用 `config/env.example.sh`（它按 `config/pythonpath.txt` 的顺序拼 `PYTHONPATH`）配好模块路径，跑 `tests/` 的 68 个测试，确认 hook 链按预期解析、策略能加载。
3. 跑一小批 smoke（少量全新种子、两个 factory 对照），确认结果量级与
   `results/current-best/` 可比，再据此校准并发／预算／渲染。
4. 从「已知弱项」开始改：每次保留假设、配置、代码版本、模型引用、对照与结论，
   失败与退步一并保留；开发集与最终验收种子严格分离。
