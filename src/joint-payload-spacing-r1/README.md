# 携物姿态与有界留缝组合

入口：`joint_payload_spacing_policy:make_candidate`。

在无静态目标微调的 full-neural 携物候选上，安装已有 PacketPlacementSpacing。视觉模型提供中心和旋转，留缝模块沿目标盒局部 Y 分配最多 ±4 mm 的有界偏移。权重、准入条件和各自算法均沿用已冻结实现；不启用单块旋转覆盖。仅在 variable branch 安装，reset/close 先恢复自身包装，再交回父级。

输入仍为公开 RGB、机器人状态、接触、名义 CAD 与自身历史。没有新增环境真值、任务 ID 或配额输入。原 ACT 动作头未启用。

验证包含组合及恢复顺序检查，以及大小盒真实 factory/reset/首动作/close 冒烟。开发四世界实验和全新种子的配对 complete100 分别见 `experiments/2026-11-29-joint-payload-spacing4-r1` 与 `experiments/2026-11-29-joint-full100-paired-r1`。开发结果不能代替完整分布结果，默认 release 未变。
