# Neural source confidence gates R1

比较同一源几何提案在三个置信度门槛下的完整执行。源位置、存在与直立模型权重、运动流程和独立抓取检查保持相同。

| 入口 | 存在门槛 | 直立门槛 |
| --- | --- | --- |
| neural_confidence_gate_policy:make_strict | .95 | .98 |
| neural_confidence_gate_policy:make_posture85 | .95 | .85 |
| neural_confidence_gate_policy:make_joint90_85 | .90 | .85 |

门槛只写入当前helper实例。初始父类事件保留严格默认值，后续configure_public_neural_source_confidence_gate事件记录实际配置。reset后重新配置，不修改类全局值。checks/test_neural_confidence_gates.py验证真实helper的准入与实例隔离，共8项。

选择依据来自冻结验证集360上下文中的612个大盒选中窗口：严格399接受、398正确；只放宽直立480接受、479正确；联合放宽481接受、480正确。三者均有同一个缺失误收，无倾斜误收。窗口重叠，运行时其他守卫未在组件校准中重建。测试集未使用，未更新权重。

完整执行：experiments/2026-11-28-neural-confidence-gate9-r1，三个已知跨列世界乘三个门槛，共9原生回合，全部basic、每局12000步外部上限。包含验证集已知误判350298148；它用于检查实际抓取数量、邻块扰动和自身记账，不作为泛化样本。任务允许取不同身份的五块饼干，身份差异本身不判任务失败。

PYTHONPATH将本目录及neural-source-geometry-r2置于R1之前。父类接管的无接触、未用源列、80步上限和原慢下降/双侧力/宽度/试抬检查全部保留。actor使用RGB、名义CAD、机器人状态与接触、自身历史；评测标签留在离线分析。报告由checks/audit_neural_confidence_gate9.py在作业闭合后生成，当前未采用。
