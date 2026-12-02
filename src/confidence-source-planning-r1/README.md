# Confidence source planning R1

在同一源位置RGB概率上，按列内区间动态规划组合恰好四个互不重叠的五块窗口，最大化各选中位置的log概率和。概率在.999封顶，置信度饱和时保留原有列可达顺序与起点顺序。先用.95阈值，无完整方案时才试.90。两包小盒规划保持原逻辑。

纯规划入口为confidence_source_windows.py；confidence_plan_switch.py负责保持关闭/小盒路径及未变化对象；confidence_source_policy.py提供同父系统的control/candidate工厂。它接入原occupancy planning，可能同时打开原先依赖完整源计划的抓取换窗和几何模块。低于.95的单组仍不满足原GridX门槛。原始概率与原始阈值事件保留，新增事件单列本次实际采用阈值。

运行输入仅初始公开RGB概率、自身计划数量和名义源格点。模型、任务ID、seed、GT均不增加。每个进程只创建一个actor。

验证360场景上，正确完整计划302→306，错误计划8→6，四增零退；这是组件标签检查。真实夹取可能带出相邻物体，因此采用与否取决于完整闭环、载荷和视频结果。参见checks/confidence-source-validation-r1.json及experiments/2026-11-28-confidence-source-native8-r1/。这8回合是已知开发世界，不用于独立泛化结论。

测试：checks/test_confidence_source_windows.py与checks/test_confidence_plan_switch.py，共10项。冻结源码保留I001/C408风格豁免；逻辑检查通过，运行后不自动格式化。
