# Confidence source scene probe

为冻结的confidence R2增加公开内部决策日志，记录group/local_align、缓存对齐、实际开度、计划索引与自身阶段。复用SourceSceneProbe，不修改返回动作；只运行450动作诊断前缀，不作完整任务评测。

两个已知跨列世界1780891647和1401936887。原始actor输入、模型和控制均沿用R2；输出public-control-scenes.jsonl位于对应case。将其与原生R2的实际动作前缀比较后，再解释近场视觉差异。目的在于解释初始RGB几何约.2mm仍无法完成第二次对齐的原因。

实验入口：experiments/2026-11-28-confidence-source-scene-probe2-r1/。不增加benchmark分母，不从450步停止推断整局失败。
