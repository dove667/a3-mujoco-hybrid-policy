# 大盒完整源包的显式规划候选

全量复测中，缺列和跨列大盒各0/5通过。15个相关大盒世界的公开初始事件审计显示：其中这10例均有四个置信度至少.95的完整五块源包、至少16个明确空源槽，目标容量20且全部20槽明确为空；父系统仍按complete_fixed_packet_plan_available保留标准源区流程。其余五例稀疏世界已在变长包分支，本候选保持它们的路线。

新候选只为单个空大盒的上述公开库存启用已有显式packet controller，目标为四个五块包、20个互不重复的目标槽。沿用RGB源几何、载荷姿态与公开接触反馈，全部权重和阈值不变。容量来自RGB；actor不接触task ID、seed、quota或环境真值。保留原small route、dense、nonempty、dual与fragment路径。

## 代码与检查

- large_sparse_complete_plan.py：检查公开容量、实例、空位与完整源包，生成四个五块操作。
- large_sparse_complete_policy.py：在父系统初始化期间嵌套安装large route，结束或抛异常时恢复原别名；父small route继续工作。
- checks/test_large_sparse_complete_route.py：11项新检查，连同7项父route检查共18项通过。
- checks/smoke_large_sparse_startup.py：真实factory/reset/startup/close；四个保存的公开观测分别核验缺列、跨列启用，大盒dense不启用，原small route继续启用。

真实初始化结果位于experiments/2026-11-29-large-sparse-startup4-r1。它不运行物理、不增加原生回合。失败模式审计原文和生产脚本位于experiments/2026-11-29-large-source-route-diagnosis-r1，15例均是已闭合开发世界。

## 在途原生验证

execution/prepare_large_sparse4_gpu.py登记四个新candidate：大盒缺列1019038889、跨列1019038889，密集大盒1025095366，以及小盒缺列1489671104。control复用源路由已闭合的同世界NVIDIA结果，原有总计2/4通过、50/70；没有重新跑四个control，也不把这四个世界称为独立泛化样本。

目录experiments/2026-11-29-large-sparse4-gpu-r1，单张GPU5、2048MiB、四并发。370项策略及1项构造预检通过。所有native保留原6000/12000预算。输入和参照初始图像、公开记录、原生报告SHA预登记，不复制权重。最终必须通过checks/audit_large_sparse4_gpu.py，验证新旧三路初始RGB及公开状态相同、原生通过/入盒、源与模型末校验和租约释放，并检查执行过程。当前未采用。

## 已闭合开发过程

缺列新例10/20、875步失败，原5/20、1327步；前650动作图像已查看，motor12分叉前的公开EEF/force及初始三图一致。精确回放确认四包各5块，20块在盒区域，后两包约24–25度倾斜，仅10块有效。首次PLACE当前盒中心误差10.14mm，初始估计.42mm；后续将先验证大盒当前视觉目标定位，不直接扩大抓取门限。

小盒保留案例两次均10/10、403步，但初始右腕RGB有5个通道相差1，故原严格逐像素输入gate未通过。最终审计记录每视图差异并保持gate失败，整批paired gains/regressions不输出数值；原生分数仍作为描述性结果保存。单通道差1的回归检查验证门槛未被放宽。当前三个世界闭合、两个通过，cross仍运行，未采用。
