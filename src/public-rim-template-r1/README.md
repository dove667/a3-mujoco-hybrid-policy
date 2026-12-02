# 固定初始容量，跟踪当前盒沿

大盒完整源包路线已能在已知缺列世界实际搬运四包各5块，但最后只有10块原生有效。精确回放发现首个PLACE的运行中目标XY误差10.14mm，初始公开估计误差.42mm；盒子随后移动约8mm。重新读取保存的搬运图像，R2边界几何仍较准确，但全图scene head在放入饼干后把同一个大盒判为小盒。

本组件保留首次高置信RGB推断的容量与盒沿尺寸，用当前RGB边界跟踪位置和角度。容量由公开模型得出，后续不因填入物体而重新分类。规则约束刚性盒子的形状和相邻观测变化，不使用task ID、seed或环境真值。

## 职责与约束

- public_rim_template.py：使用已有R2边界拟合。初始为单个高置信空cap20；当前轮廓面积比至少.8，相对初始边长变化不超过10%，相对上次可信位置跳变不超过20mm、角度不超过15度。只有位姿更新，容量和初始占用保持。
- rim_transport_refresh.py：仅在TRANSPORT/PREPLACE_OBSERVE调用跟踪，按当前帧更新可见盒沿标记和几何；helper缓存最多30自身步，每包重新要求近期观测。既有视觉anchor保存自己的历史，PLACE期间沿用原冻结目标。
- public_rim_policy.py：只在父large complete-packet路线已启用且初始盒沿支持时安装。父small/dense/nonempty/dual/fragment分支、所有权重、源抓与接触/滑移规则保持。

17项组件检查通过，包括容量头后来误报10时仍保留初始20、形状/跳变/遮挡拒绝、缓存过期、源盒和Z保留、PLACE不接管及hook精确恢复。四个真实factory/reset/startup/close已验证缺列/跨列启用，密集大盒与原small不启用。

## 保存图像探测

一个已知失败的四个TRANSPORT快照：

| motor | 当前全图容量预测 | 当前盒沿跟踪XY误差 |
| --- | --- | --- |
| 200 | 20 | 1.049mm |
| 450 | 10 | 1.335mm |
| 650 | 10 | .362mm |
| 825 | 10 | .350mm |

输入为保存的JPEG，初始帧为无损PNG；这些数值不替代运行时原始RGB闭环结果。跟踪先独立写入公开预测，再读取875步精确回放标签评估；GT仅用于离线误差计算。checks/public-rim-saved-transport-final-r1.json保存产物与源码SHA，完整探测位于experiments/2026-11-29-large-current-target-probe-r1。

## 原生开发对照

experiments/2026-11-29-public-rim6-gpu-r1在GPU6使用六并发、3072MiB，共三个全新执行的control/candidate配对：大盒缺列1019038889，密集大盒1025095366，小盒缺列1489671104。control为父large-source路线；不是复用旧control。386策略+1构造预检通过。三个世界均为已知开发世界，不记作独立泛化确认。

所有原生预算保持6000/12000。登记时已明确：随机初始化metadata与公开机器人状态须精确一致，初始RGB每通道差异全部保存，不声称逐像素完全重现。旧四例的严格输入gate失败记录保留，未回改。末态使用checks/audit_public_rim6_gpu.py核对全部6例、输入/模型SHA、实际命令、首次动作分叉及实际hook事件，再通过回放和图像核对收益及撤手稳定性。当前未采用。

新试验可在旧GPU5慢回合收尾时使用第二张卡，总卡数不超过两张；每批结束立即释放租约。所有源、权重、图像和报告只保存服务器。

## 首轮闭合与后续修正

六例开发对照已闭合：control2/3、45/50，candidate3/3、50/50，1增0退。缺列15→20且240步撤手保持20；dense和small成功均保留。检查checks/public-rim6-gpu-final-r1.json与public-rim-first-gain-physics-final-r1.json。

实际在线PLACE仍约10mm绝对偏差。相机坐标核查发现在线使用了旧source-adjusted camera，与初始目标名义投影不同；因此本版尚未送完整资格，后续实验转向consistent-rim-camera-r1。保存JPEG精度与native成功分开保留，不把它们合成同一精度结论。
