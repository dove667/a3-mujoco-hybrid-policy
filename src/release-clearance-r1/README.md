# 按持物宽度限制释放张开余量

离线固定动作诊断定位到第三次OPEN时，外侧指尖L_finger_outer_geom触碰target_bin_right_wall，最大法向力.468N；RETRACT继续上移，目标盒本体升高18.36mm，15块有效饼干失稳。标签来自动作锁定后的仿真诊断，不参与策略。

保持原1073条手臂命令，仅限制这一批的夹爪释放张开：原6mm余量静置240步后2块有效，4.5mm与3mm都全程保留15块；3mm的目标盒最高位置更低。见checks/release-clearance-causal-summary-r1.json及对应counterfactual实验。这是局部反事实结果，完整系统效果由原生对照检验。

ReleaseClearance在经过抓取验证的PLACE→OPEN转换后，将释放间隙限制为公开持物宽度估计加3mm。只处理1..5块的自身计划，修复路径和无效宽度保持原行为；保留原手臂返回动作、接触、计数、试提、释放与摆放核验。它不读取环境对象、任务ID、源物体真值或评测成功标记。

release_clearance_policy提供三种factory：
- reference：完整62/52基准中的冻结名义几何系统；
- control：已有联合选料系统，安装关闭的释放组件；
- candidate：同一联合选料系统，启用3mm组件。

同一控制器组件的10项检查通过，三个真实factory reset/首动作检查通过，control与candidate首动作完全一致。experiments/2026-11-28-release-clearance-native30-r1运行4个已知世界及6个新种子场景×3角色，共30局；全部basic，小6000/大12000步，GPU5最多6并发，157项启动回归与1项独立构造检查通过。新场景含小盒、大盒整列倾斜、大盒间隙、旋转盒、双盒、预填。默认release未修改，尚未采用。

入口与配置由实验run.sh、plan.json、inputs.sha256及models.sha256记录；准备入口execution/prepare_release_clearance30.py，实际factory检查checks/probe_release_clearance_start.py。实验与源码只留服务器。
