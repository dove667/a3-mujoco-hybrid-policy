# src/ — 当前系统的模块集合

## 为什么是「很多目录、每个目录几个文件」

这是 **hook / 特性叠加链** 的架构，不是没整理：每个目录是一个独立特性模块
（通常 1 个 `.py`，少数带资源文件）。运行时 `PYTHONPATH` 把这些目录全部加进
搜索路径，各模块在被 import 时对基础控制器做 monkeypatch / 注册 hook，
叠加成当前系统行为。

**两个硬约束（改结构前务必知道）**

1. **目录顺序决定行为**：存在同名模块
   （`neural_same_column_policy.py` 5 处、`upright_memory.py` 4 处、
   `neural_source_geometry.py` 2 处、`high_preinsert_target_ablation.py` 2 处…）。
   `import` 解析到哪个版本由 `PYTHONPATH` 顺序决定。当前生效顺序保存在
   `config/pythonpath.txt`，**换环境请按它重建**。
2. **不能平铺或合并目录**：同名会冲突；部分模块按相对路径读同目录资源
   （如 `hybrid-baseline-r3/source-manifest.json`）；`hybrid-baseline-r3`
   内部还有 77 个嵌套模块（`v10_leaves_*/`），本身是一棵子树，不要拆。

目录名里的 `-r1/-r2/...` 是模块版本标识，不是历史结果文件。

**已做的精简**：原来 249 个目录中只有 84 个在当前 PYTHONPATH 上；另外 165 个
（含整棵 `hybrid-baseline-r2`，596 文件）从未被加载，已从本仓库删除。
当前保留 84 个活跃目录 + 当前最佳策略目录 `placement-ledger-continuity-r1`
（它在 PYTHONPATH 最前）。

## 分组导航（按功能，非实际目录层级；完整顺序见 `config/pythonpath.txt`）

| 组 | 代表目录 |
|---|---|
| 相机 / 视觉感知 / 容量几何 | `consistent-rim-camera-r1`, `public-rim-template-r1`, `public-column-geometry-r1`, `public-geometric-center-r1`, `neural-source-geometry-r1/r2`, `target-scene-supervision-r1`, `target-scene-refinement-r1/r2`, `wrist-payload-tracking-r1`, `standard-neural-payload-r1`, `variable-neural-geometry-r1`, `variable-neural-payload-r1` |
| 源区观测 / 取料 / 网格与稀疏 | `source-*-course-*`, `source-grid-*`, `source-retry-*`, `source-slot-*`, `source-window-fallback-r1`, `retained-source-grid-r1`, `whole-source-packet-order-r1`, `sparse-complete-route-r1`, `large-sparse-complete-route-r1`, `neural-source-upright-course-r1..r5`, `local-source-policy-r1/r2`, `public-source-view-bridge-r1`, `confidence-source-planning-r1/r2` |
| 目标 / 放置 / 传输 / 双臂调度 | `combined-public-fill-r1`, `public-nonempty-target-plan-r1`, `public-high-preinsert-r1`, `high-preinsert-target-ablation-r1/r2`, `packet-placement-spacing-r1`, `joint-payload-spacing-r1`, `placement-residual-rl-r4`, `transport-step-cap-r2`, `target-origin-course-r1/r2`, `public-multitarget-continuation-r1/r2`, `public-multitarget-routing-r1`, `held-center-*`, `variable-fill-policy-r1`, `variable-packet-controller-r1`, `variable-target-fill-r1`, `contact-debounce-r1` |
| 基线控制器主体 | `hybrid-baseline-r3`（含 `v10_leaves_*/` 子树） |
| **当前最佳策略（改这里开始）** | `placement-ledger-continuity-r1/placement_ledger_continuity_policy.py` |

## 继续迭代的注意点

- 新增特性沿用「一个目录一个模块」并**追加**到 `config/pythonpath.txt` 的
  正确位置（顺序敏感），不要靠改已有模块名来覆盖。
- 换服务器后，先用 `tests/` 的回归集确认 hook 链仍按预期解析，再改行为。
