# Neural source geometry R2

在相同confidence R2系统内，比较关闭/启用模型位置抓取提案。源网格、存在和直立模型权重保持不变。当前父系统在公开容量模型推断的大盒重规划路径提供这些源模型；源窗口编号来自自身视觉计划。

当两次近场观察后原组置信度仍低于.45，初始存在>=.95、直立>=.98且当前无接触时，模型XY与名义CAD高度给出抓取位置。仅处理尚未接触的源列，排除已完成位置、已验证抓取和携带状态，每源列一次，自开始计时超出80控制步时回到原受控退路。模型提案与旧选中位置差不得超过30mm。

动作顺序为原位竖直抬高、在清空高度横移、再接近预插入点；到位后交回原慢下降。原双侧力、开度/宽度、试抬与视觉数量检查继续执行。alignment_verified保持false，模型提案单独记录，不制造视觉对齐成功。已发生预抓接触的源列随后不再使用初始几何提案。

入口neural_source_geometry_policy_r2:make_control/make_candidate；PYTHONPATH中本目录先于R1。R2仅修正原控制器首次恢复前缺少_carrying_recovery字段的兼容问题。checks/test_neural_source_real_controller.py用真实新控制器复现R1失败并验证R2，连同原控制检查共14项。

两条500步诊断完成：实际接管与第一次动作分叉分别为motor330和77，32步后交回原下降。精确物理回放确认对应44–48和27–31各五块真实载荷，搬运质心变化最大.472/.439mm。16张真实公开相机帧已查看，同时观察到未抓邻块的扰动。这些是已知场景过程证据，完整任务增益待验证。

完整四条件×control/candidate共8回合：experiments/2026-11-28-neural-source-geometry-native8-r1/，同源权重、完整12000步上限；当前未采用。报告入口为checks/neural-source-pilot2-final-r2.json、neural-source-pilot-payloads-final-r1.json与neural-source-pilot-visual-review-r1.json。训练权重未增加，ACT动作头仍未参与执行。
