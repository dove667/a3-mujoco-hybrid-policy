# 测试

| 文件 | 内容 |
|---|---|
| `test_placement_ledger_continuity.py` | 当前最佳策略（放置账本连续性）的 10 项回归单测 |
| `check_placement_ledger_continuity_startup.py` | 公开首帧启动 / 挂接复核 |
| `test_*.py`（66 个） | 当前系统的**系统级回归集**：冻结评测启动前跑的就是这 66 个 |

66 个系统级测试已核对**不含旧服务器绝对路径**，但会 import `src/` 模块
（部分还依赖外部 `shared-hybrid-system` 模块树）。在新环境：

```bash
# 先按 config/pythonpath.txt 配好 PYTHONPATH（顺序敏感），装好仿真器依赖
python -m pytest -q tests/
```

把它当作「迁移后系统没有跑偏」的第一道检查：先确认 hook 链仍按预期解析，
再开始改策略。

**注意**：其中少数测试覆盖的是旧评测框架的行为（16 并发磁盘准入、
100 例 population 生成、原生调度分发）。新服务器若换了并发／调度方式，
应写等价的新框架测试替换，不要照搬旧结论——「新服务器不假设过去经验
可复用」对测试同样成立。
